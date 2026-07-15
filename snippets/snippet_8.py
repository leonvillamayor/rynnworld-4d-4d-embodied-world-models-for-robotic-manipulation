# Pseudocódigo simplificado del flujo JA
z_norm = LN_m(z_l + e_m)                 # Eq. (3): per-modality norm + embedding
Q_m = RMSNorm(QProj(z_norm))             # Eq. (4): query normalizada
KV_shared = KVProj(z_norm)               # K,V compartido entre ramas
K_cross, V_cross = concat([K_m for m in rgb,depth,flow])

A_m = Attn(RoPE3D(Q_m), RoPE3D(K_cross), V_cross)  # Eq. (5): misma posición espacial

z_out = z_l + tanh(g_m) * OutProj(A_m)   # Eq. (6): zero-init warm start + gate