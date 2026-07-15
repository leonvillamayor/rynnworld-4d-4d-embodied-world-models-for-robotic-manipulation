"""
Training-stack reference for RynnWorld-4D (section 4.1).

- FSDP-2 (torch.distributed.fsdp.fully_shard) over 64×H100 80GB
- BF16 forward, FP8 e4m3 activations inside the DA3 backbone (transformer-engine >= 1.7)
- AdamW(β=(0.9, 0.95), wd=0.05), lr=1.5e-4
- Linear warmup over 2_000 iters -> cosine decay to 1e-5
- Gradient clipping at 1.0
- EMA of the backbone every 10 steps

Run with: torchrun --nproc_per_node=8 train_rynnworld_4d.py  (scale to 64 nodes)
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy, ShardingStrategy
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR, SequentialLR, LinearLR, CosineAnnealingLR

# transformer-engine >= 1.7 provides FP8 e4m3/fp5 helpers + autocast.
# In a real backbone you would wrap DA3 with te.TransformerLayer; here we only
# illustrate the autocast that activates the FP8 activations path.
import transformer_engine.pytorch as te  # noqa: F401


# ---------------------------------------------------------------------------
# 1. Model factory
# ---------------------------------------------------------------------------
@dataclass
class TrainConfig:
    lr: float = 1.5e-4
    warmup_iters: int = 2_000
    min_lr: float = 1e-5
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ema_every: int = 10


def build_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> AdamW:
    """AdamW with weight-decay applied only to multi-Dim parameters."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or name.endswith(".bias") else decay).append(p)
    return AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=cfg.betas,
        eps=1e-8,
        fused=True,  # CUDA-fused AdamW on H100
    )


def build_scheduler(optimizer: AdamW, cfg: TrainConfig, total_iters: int) -> LambdaLR:
    """Linear warmup -> cosine decay to cfg.min_lr."""
    warmup = LinearLR(
        optimizer,
        start_factor=1e-8,
        end_factor=1.0,
        total_iters=cfg.warmup_iters,
    )
    cosine = CosineAnnealingLR(
        optimizer,
        T_max=max(1, total_iters - cfg.warmup_iters),
        eta_min=cfg.min_lr,
    )
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[cfg.warmup_iters])


# ---------------------------------------------------------------------------
# 2. Backbone EMA helper (decoupled from optimizer, updated every N steps)
# ---------------------------------------------------------------------------
class BackboneEMA:
    """Maintains an exponential moving average of the DA3 backbone params."""

    def __init__(self, backbone: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        # Store on 'meta' first to avoid duplicating HBM until we copy.
        self.shadow = {
            name: torch.empty_like(p, device="meta")
            for name, p in backbone.named_parameters()
            if p.requires_grad
        }
        self._copy_to(backbone)

    @torch.no_grad()
    def _copy_to(self, src: torch.nn.Module) -> None:
        for name, p in src.named_parameters():
            if name in self.shadow:
                self.shadow[name] = p.detach().clone()

    @torch.no_grad()
    def update(self, backbone: torch.nn.Module) -> None:
        for name, p in backbone.named_parameters():
            if name not in self.shadow:
                continue
            self.shadow[name].mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.cpu() for k, v in self.shadow.items()}


# ---------------------------------------------------------------------------
# 3. FSDP-2 wrapping (PyTorch >= 2.4)
# ---------------------------------------------------------------------------
def shard_with_fsdp2(
    model: torch.nn.Module,
    backbone_param_dtype: torch.dtype = torch.bfloat16,
) -> torch.nn.Module:
    """Apply FSDP-2 to every transformer block; BF16 params, FP32 reduce.

    The DA3 backbone activations are cast to FP8 e4m3 inside the forward via
    transformer-engine's autocast — see train_step().
    """
    mp = MixedPrecisionPolicy(
        param_dtype=backbone_param_dtype,            # BF16 storage
        reduce_dtype=torch.float32,                  # FP32 gradient reduction
        output_dtype=torch.bfloat16,                 # BF16 outputs
    )
    for module in model.modules():
        # Wrap transformer blocks; leaf modules like heads stay replicated.
        if isinstance(module, te.TransformerLayer):
            fully_shard(module, mp_policy=mp, reshard_after_forward=True)
    fully_shard(model, reshard_after_forward=True)
    return model


# ---------------------------------------------------------------------------
# 4. Training step
# ---------------------------------------------------------------------------
def train_step(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    optimizer: AdamW,
    scheduler: LambdaLR,
    ema: BackboneEMA,
    cfg: TrainConfig,
    step: int,
) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)

    # BF16 forward outside the backbone; FP8 e4m3 activations inside DA3.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        with te.autocast(  # enables FP8 (e4m3 forward, e5m2 backward) in te.layers
            enabled=True,
            recipe="transformerengine.common.recipe.DelayedScaling",
            fp8_format="e4m3",
        ):
            loss = model(batch)  # forward returns a scalar loss

    loss.backward()
    # FSDP-2 already keeps grads in FP32; we clip per-param by global norm.
    clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)

    optimizer.step()
    scheduler.step()

    if step % cfg.ema_every == 0:
        # EMA only the backbone (model.backbone); here we update all for brevity.
        ema.update(model)

    return loss.detach()