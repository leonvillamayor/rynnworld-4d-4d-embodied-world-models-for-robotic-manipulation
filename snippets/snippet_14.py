"""
RynnWorld-4D: core training loss (Eq. in §"0 + tϵ" of arXiv:2607.06559).

A weighted sum of three flow-matching objectives (RGB, depth, optical flow)
evaluated over predicted frames t=1..T-1. Frame 0 is the clean conditioning
context and never receives gradient.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ModalityWeights:
    """Per-modality loss weights λ_m for the total objective."""
    rgb: float = 1.0
    depth: float = 1.0
    flow: float = 0.5

    def as_dict(self) -> Dict[str, float]:
        return {"rgb": self.rgb, "depth": self.depth, "flow": self.flow}


# A single flow-matching velocity predictor: v̂^m_θ(z^m_t, t, c)
FlowVelocityNet = Callable[[Tensor, Tensor, Tensor], Tensor]


def flow_matching_per_frame_loss(
    v_net: FlowVelocityNet,
    z_target: Tensor,          # (B, C, H, W) — ground-truth latent for frame t
    eps: Tensor,               # (B, C, H, W) — sampled noise (ε^m)
    t: Tensor,                 # () scalar in (0, 1]
    context: Tensor,           # (B, C_ctx, ...) — frame 0 conditioning embedding
    reduction: str = "mean",
) -> Tensor:
    """‖ v̂_θ(z_t, t, c)[1:] - (ε - z_target) ‖² for one frame."""
    z_t = (1.0 - t) * z_target + t * eps          # linear interpolation z_t^m
    v_pred = v_net(z_t, t, context)
    # Drop the conditioning channel (index 0) so frame 0 carries no gradient
    target = eps - z_target
    return nn.functional.mse_loss(v_pred[:, 1:], target[:, 1:], reduction=reduction)


def rynnworld4d_loss(
    v_nets: Mapping[str, FlowVelocityNet],
    latents: Mapping[str, Tensor],                # (B, T, C_m, H, W) per modality
    noises: Mapping[str, Tensor],                 # (B, T, C_m, H, W) per modality
    times: Tensor,                                # (B, T) uniform on (0, 1]
    context_frame0: Tensor,                       # (B, C_ctx, H, W) — detached
    weights: ModalityWeights = ModalityWeights(),
) -> Dict[str, Tensor]:
    """
    L_total = Σ_m λ_m · E[ ‖ v̂^m(z_t^m, t, c)[1:] - (ε^m - z_0^m) ‖² ]
    evaluated on t = 1..T-1. Frame 0 is conditioning only — no grad.
    """
    # Frame 0 is clean conditioning: stop gradient and exclude from loss.
    context = context_frame0.detach()

    per_modality: Dict[str, Tensor] = {}
    B, T = next(iter(latents.values())).shape[:2]

    for modality, v_net in v_nets.items():
        z_seq = latents[modality]   # (B, T, C, H, W)
        e_seq = noises[modality]    # (B, T, C, H, W)
        t_seq = times               # (B, T)

        frame_losses = []
        for tau in range(1, T):     # frames 1..T-1 only
            loss_t = flow_matching_per_frame_loss(
                v_net=v_net,
                z_target=z_seq[:, tau],
                eps=e_seq[:, tau],
                t=t_seq[:, tau],
                context=context,
            )
            frame_losses.append(loss_t)

        per_modality[modality] = torch.stack(frame_losses).mean()

    total = sum(weights.as_dict()[m] * per_modality[m] for m in per_modality)
    return {"total": total, "per_modality": per_modality}


# ---------------------------------------------------------------------------
# Toy usage with dummy models, just to show the forward / backward wiring.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, C, H, W = 2, 4, 3, 8, 8

    def make_net() -> FlowVelocityNet:
        head = nn.Conv2d(3, 3, kernel_size=3, padding=1)
        def f(z: Tensor, t: Tensor, c: Tensor) -> Tensor:
            return head(z) + 0.1 * t  # dummy time conditioning
        return f

    v_nets = {m: make_net() for m in ("rgb", "depth", "flow")}
    latents = {m: torch.randn(B, T, C, H, W) for m in v_nets}
    noises  = {m: torch.randn(B, T, C, H, W) for m in v_nets}
    times   = torch.rand(B, T).clamp(min=1e-3)
    ctx0    = torch.randn(B, C, H, W)

    out = rynnworld4d_loss(v_nets, latents, noises, times, ctx0)
    out["total"].backward()
    print({k: v.item() for k, v in out["per_modality"].items()},
          "total:", out["total"].item())