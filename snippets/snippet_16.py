"""
Illustrative evaluation harness for a "RynnWorld-4D style" experiment.

Compares a baseline (no 4D conditioning) against a full 4D world model
ablation, and reports the per-component contribution
(depth, flow, channel concat, action chunking).

This is illustrative code for an article — metrics are computed on a
synthetic proxy task, not on real robot rollouts.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Callable, Sequence

import torch
from torch import Tensor


# ----------------------------- toy world model ----------------------------- #

@dataclass
class WorldModelConfig:
    """Configuration flags mimicking the ablations in §4."""
    use_depth: bool = True
    use_flow: bool = True
    channel_concat: bool = True   # if False, FiLM-style fusion is used instead
    action_chunk: int = 4         # number of future actions predicted at once


class TinyWorldModel(torch.nn.Module):
    """
    A deliberately small 4D world model:
    - 4D conditioning = RGB + depth + optical-flow channels
    - predicts the next-frame RGB residual and the next-k action deltas
    """

    def __init__(self, cfg: WorldModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        in_channels = 3 + (1 if cfg.use_depth else 0) + (2 if cfg.use_flow else 0)
        self.encoder = torch.nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.policy_head = torch.nn.Linear(32 * 8 * 8, cfg.action_chunk * 2)
        self.value_head = torch.nn.Linear(32 * 8 * 8, 1)

    def forward(self, rgb: Tensor, depth: Tensor | None, flow: Tensor | None) -> Tensor:
        feats = [rgb]
        if self.cfg.use_depth:
            assert depth is not None, "depth tensor required when use_depth=True"
            feats.append(depth)
        if self.cfg.use_flow:
            assert flow is not None, "flow tensor required when use_flow=True"
            feats.append(flow)
        x = torch.cat(feats, dim=1) if self.cfg.channel_concat else torch.stack(feats, dim=1).mean(1)
        h = torch.relu(self.encoder(x)).flatten(1)
        actions = self.policy_head(h).view(-1, self.cfg.action_chunk, 2)
        values = self.value_head(h)
        return actions, values


# ----------------------------- fake environment ---------------------------- #

@dataclass
class RolloutBatch:
    rgb: Tensor          # (B, T, 3, H, W)
    depth: Tensor        # (B, T, 1, H, W)
    flow: Tensor         # (B, T, 2, H, W)
    actions: Tensor      # (B, T, 2)   — ground-truth expert actions


def make_synthetic_batch(batch_size: int = 8, horizon: int = 5) -> RolloutBatch:
    """Generate a synthetic rollout batch for the toy proxy task."""
    rgb = torch.rand(batch_size, horizon, 3, 64, 64)
    depth = torch.rand(batch_size, horizon, 1, 64, 64)
    flow = torch.randn(batch_size, horizon, 2, 64, 64) * 0.1
    actions = torch.randn(batch_size, horizon, 2) * 0.05
    return RolloutBatch(rgb=rgb, depth=depth, flow=flow, actions=actions)


# ----------------------------- evaluation ---------------------------------- #

@dataclass
class EvalReport:
    name: str
    action_mse: float
    success_rate: float
    inference_ms: float
    delta_vs_baseline: dict[str, float] = field(default_factory=dict)


def evaluate(
    name: str,
    cfg: WorldModelConfig,
    batch: RolloutBatch,
    *,
    device: torch.device | None = None,
    seed: int = 0,
) -> EvalReport:
    """Evaluate one ablation variant on the proxy task."""
    torch.manual_seed(seed)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TinyWorldModel(cfg).to(device).eval()
    rgb = batch.rgb.to(device)
    depth = batch.depth.to(device) if cfg.use_depth else None
    flow = batch.flow.to(device) if cfg.use_flow else None
    gt_actions = batch.actions.to(device)

    # warm-up (CUDA lazy init, JIT, etc.)
    with torch.no_grad():
        _ = model(rgb[:, 0], depth[:, 0] if depth is not None else None,
                  flow[:, 0] if flow is not None else None)

    latencies_ms: list[float] = []
    sq_errors: list[float] = []
    successes = 0
    total = 0

    with torch.no_grad():
        for t in range(rgb.shape[1] - 1):
            for event in (torch.cuda.synchronize,) if device.type == "cuda" else (lambda: None,):
                start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
                if start is not None:
                    start.record()
                else:
                    t0 = __import__("time").perf_counter()

                pred_actions, _ = model(
                    rgb[:, t],
                    depth[:, t] if depth is not None else None,
                    flow[:, t] if flow is not None else None,
                )

                if start is not None:
                    end.record(); torch.cuda.synchronize(); lat = start.elapsed_time(end)
                else:
                    lat = (__import__("time").perf_counter() - t0) * 1000.0
                latencies_ms.append(lat)

            # compare only the first predicted chunk vs the immediate next action
            err = (pred_actions[:, 0] - gt_actions[:, t + 1]).pow(2).mean().item()
            sq_errors.append(err)
            successes += int(err < 0.01)
            total += 1

    return EvalReport(
        name=name,
        action_mse=statistics.mean(sq_errors),
        success_rate=successes / max(total, 1),
        inference_ms=statistics.mean(latencies_ms),
    )


# ----------------------------- ablation table ------------------------------ #

ABLATIONS: dict[str, WorldModelConfig] = {
    "A. baseline (no depth/flow)":  WorldModelConfig(use_depth=False, use_flow=False,
                                                   channel_concat=False, action_chunk=1),
    "B. + depth":                   WorldModelConfig(use_depth=True,  use_flow=False,
                                                   channel_concat=True,  action_chunk=1),
    "C. + depth + flow":            WorldModelConfig(use_depth=True,  use_flow=True,
                                                   channel_concat=True,  action_chunk=1),
    "D. + channel concat (4D)":     WorldModelConfig(use_depth=True,  use_flow=True,
                                                   channel_concat=True,  action_chunk=1),
    "E. + action chunking (full)":  WorldModelConfig(use_depth=True,  use_flow=True,
                                                   channel_concat=True,  action_chunk=4),
}


def run_ablation(batch: RolloutBatch) -> list[EvalReport]:
    reports: list[EvalReport] = []
    for name, cfg in ABLATIONS.items():
        report = evaluate(name, cfg, batch)
        reports.append(report)

    # fill in delta_vs_baseline for every report except the first
    base = reports[0]
    for r in reports[1:]:
        r.delta_vs_baseline = {
            "Δ action_mse": r.action_mse - base.action_mse,
            "Δ success_rate": r.success_rate - base.success_rate,
            "Δ inference_ms": r.inference_ms - base.inference_ms,
        }
    return reports


# ----------------------------- pretty print -------------------------------- #

def print_table(reports: Sequence[EvalReport]) -> None:
    print(f"{'ablation':<32} {'MSE':>10} {'success%':>10} {'ms/step':>10}")
    print("-" * 64)
    for r in reports:
        print(f"{r.name:<32} {r.action_mse:>10.4f} "
              f"{r.success_rate * 100:>9.2f}% {r.inference_ms:>10.2f}")


if __name__ == "__main__":
    batch = make_synthetic_batch()
    results = run_ablation(batch)
    print_table(results)