"""
RW-4D Block: dos rutas de atención cruzada activas (m↔v y m↔a),
reshape co-temporal y RoPE-3D por ruta.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RoPE-3D: rotación 3D separable sobre los ejes (t, y, x) en el reshape
# co-temporal. Aquí asumimos ejes ya permutados como [B, H, N, D] con D par.
# ---------------------------------------------------------------------------
def rope3d(
    x: Tensor,            # [B, H, N, D], D divisible por 3
    pos: Tensor,          # [B, N, 3] -> (t, y, x)
    base: float = 10000.0,
) -> Tensor:
    assert x.shape[-1] % 6 == 0, "RoPE-3D requiere D divisible por 6 (pares por eje)"
    d = x.shape[-1] // 6
    # Mitades por eje -> concatenamos rotaciones independientes en t, y, x
    x_t, x_y, x_x = x[..., :2 * d], x[..., 2 * d : 4 * d], x[..., 4 * d :]
    cos_t, sin_t = _rope_half(pos[..., 0:1], d, base)  # [B, N, d]
    cos_y, sin_y = _rope_half(pos[..., 1:2], d, base)
    cos_x, sin_x = _rope_half(pos[..., 2:3], d, base)

    rt = _apply_rot(x_t, cos_t, sin_t)
    ry = _apply_rot(x_y, cos_y, sin_y)
    rx = _apply_rot(x_x, cos_x, sin_x)
    return torch.cat([rt, ry, rx], dim=-1)


def _rope_half(coord: Tensor, d: int, base: float) -> Tuple[Tensor, Tensor]:
    # coord: [B, N, 1] -> frec exponenciales -> [B, N, d]
    inv_freq = 1.0 / (base ** (torch.arange(0, d, device=coord.device, dtype=torch.float32) / d))
    ang = coord.to(torch.float32) * inv_freq                          # [B, N, d]
    cos = ang.cos().repeat_interleave(2, dim=-1)                      # [B, N, 2d]
    sin = ang.sin().repeat_interleave(2, dim=-1)
    # Broadcast a [B, 1, N, 2d] para aplicar sobre [B, H, N, 2d]
    return cos.unsqueeze(1), sin.unsqueeze(1)


def _apply_rot(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    # x: [B, H, N, 2d]; cos/sin: [B, 1, N, 2d]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rot = torch.stack([x_even * cos[..., 0::2] - x_odd * sin[..., 0::2],
                       x_even * sin[..., 1::2] + x_odd * cos[..., 1::2]], dim=-1)
    return rot.flatten(-2)


# ---------------------------------------------------------------------------
# Cabeza de atención cruzada con RoPE-3D aplicado a Q y K.
# ---------------------------------------------------------------------------
@dataclass
class CrossAttnConfig:
    d_model: int = 384
    n_heads: int = 6
    dropout: float = 0.0


class CrossAttn3D(nn.Module):
    """Atención cruzada con RoPE-3D: la geometría se ancla vía `pos_q` y `pos_k`."""

    def __init__(self, cfg: CrossAttnConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_head = cfg.d_model // cfg.n_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x_q: Tensor, x_kv: Tensor, pos_q: Tensor, pos_k: Tensor,
                attn_mask: Tensor | None = None) -> Tensor:
        B, Nq, _ = x_q.shape
        Nk = x_kv.shape[1]
        H, Dh = self.cfg.n_heads, self.d_head

        q = self.q_proj(x_q).view(B, Nq, H, Dh).transpose(1, 2)       # [B,H,Nq,Dh]
        k = self.k_proj(x_kv).view(B, Nk, H, Dh).transpose(1, 2)      # [B,H,Nk,Dh]
        v = self.v_proj(x_kv).view(B, Nk, H, Dh).transpose(1, 2)

        # RoPE-3D solo en Q y K (V no se rota)
        q = rope3d(q, pos_q)
        k = rope3d(k, pos_k)

        attn = (q @ k.transpose(-1, -2)) / math.sqrt(Dh)              # [B,H,Nq,Nk]
        if attn_mask is not None:
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        attn = self.drop(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).contiguous().view(B, Nq, -1)
        return self.o_proj(out)


# ---------------------------------------------------------------------------
# Bloque RW-4D: dos rutas activas (m->v y m->a), salida fusionada.
# ---------------------------------------------------------------------------
class RW4DBlock(nn.Module):
    """Una capa '2 por bloque': m asiste con v y con a en paralelo."""

    def __init__(self, cfg: CrossAttnConfig) -> None:
        super().__init__()
        # Dos rutas independientes: parámetros no compartidos => cada una
        # aprende una geometría/asociación distinta.
        self.mv = CrossAttn3D(cfg)
        self.ma = CrossAttn3D(cfg)
        # Fusión: gate por token sobre las dos rutas -> [B, N, 2D] -> D
        self.gate = nn.Linear(2 * cfg.d_model, 1)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, m: Tensor, v: Tensor, a: Tensor,
                pos_m: Tensor, pos_v: Tensor, pos_a: Tensor) -> Tensor:
        h_mv = self.mv(m, v, pos_m, pos_v)   # m ↔ v (rama 1)
        h_ma = self.ma(m, a, pos_m, pos_a)   # m ↔ a (rama 2)
        # Concatenación co-temporal + gate por token (soft-fusion "2 por bloque")
        g = torch.sigmoid(self.gate(torch.cat([h_mv, h_ma], dim=-1)))    # [B,N,1]
        h = g * h_mv + (1.0 - g) * h_ma
        # Residual + pre-norm
        return self.norm(m + h)


# ---------------------------------------------------------------------------
# Cabeza de predicción: del estado fusionado -> acción latente siguiente paso.
# Aprende Δa (delta de acción) condicionada a la geometría co-temporal.
# ---------------------------------------------------------------------------
class ActionHead(nn.Module):
    def __init__(self, d_model: int, d_action: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_action),
        )

    def forward(self, h: Tensor, pos: Tensor | None = None) -> Tensor:
        # La cabeza ignora `pos` durante inferencia (RoPE ya inyectó geometría).
        return self.net(h)


# ---------------------------------------------------------------------------
# Pérdida entrenable extremo a extremo:
#   L = MSE(a_hat, a) + λ * L_consist (consistencia geométrica entre rutas).
# ---------------------------------------------------------------------------
def rw4d_loss(
    a_hat: Tensor, a_gt: Tensor,
    h_mv: Tensor, h_ma: Tensor,
    lam: float = 0.05,
) -> dict[str, Tensor]:
    mse = F.mse_loss(a_hat, a_gt)
    # Consistencia: ambas rutas deben predecir el mismo "futuro" latente
    # para un mismo instante t (dropout/aug iguales => invariancia).
    consist = F.mse_loss(h_mv, h_ma.detach()) + F.mse_loss(h_ma, h_mv.detach())
    consist = 0.5 * consist
    loss = mse + lam * consist
    return {"loss": loss, "mse": mse.detach(), "consist": consist.detach()}


# ---------------------------------------------------------------------------
# Demostración de forward + backward (sin datos reales: tensores sintéticos).
# ---------------------------------------------------------------------------
def _demo() -> None:
    torch.manual_seed(0)
    cfg = CrossAttnConfig(d_model=384, n_heads=6)
    block = RW4DBlock(cfg)
    head = ActionHead(cfg.d_model, d_action=7)

    B, Nm, Nv, Na = 2, 16, 12, 12
    m = torch.randn(B, Nm, cfg.d_model)
    v = torch.randn(B, Nv, cfg.d_model)
    a = torch.randn(B, Na, cfg.d_model)

    # Posiciones co-temporales 3D: (t, y, x) en [0, Tmax] × [0, Ymax] × [0, Xmax]
    pos_m = torch.stack([torch.rand(B, Nm), torch.rand(B, Nm), torch.rand(B, Nm)], dim=-1) * 10
    pos_v = pos_m[:, :Nv]                                   # mismas coords temporales
    pos_a = pos_m[:, :Na]

    out = block(m, v, a, pos_m, pos_v, pos_a)
    print("Salida bloque:", tuple(out.shape))              # (2, 16, 384)

    a_gt = torch.randn(B, Nm, 7)
    # Para la pérdida necesitamos también las salidas crudas de cada ruta:
    h_mv = block.mv(m, v, pos_m, pos_v)
    h_ma = block.ma(m, a, pos_m, pos_a)
    a_hat = head(out)
    losses = rw4d_loss(a_hat, a_gt, h_mv, h_ma)
    print({k: float(v) for k, v in losses.items()})

    # Backward para verificar entrenabilidad
    losses["loss"].backward()
    print("Backward OK, grad normeada:", sum(p.grad.norm().item()
          for p in block.parameters() if p.grad is not None))


if __name__ == "__main__":
    _demo()