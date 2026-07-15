# pseudo-código del truco crítico
eps_shared = torch.randn_like(z0_rgb)        # UN solo sample gaussiano
eps_rgb   = eps_shared                       # ε compartido a las 3 modalidades
eps_depth = eps_shared                       # NO muestras independientes
eps_flow  = eps_shared                       # alineación temporal garantizada

# cada modalidad hace su path lineal con el MISMO ruido
zt_rgb   = (1-t) * z0_rgb   + t * eps_rgb
zt_depth = (1-t) * z0_depth + t * eps_depth
zt_flow  = (1-t) * z0_flow  + t * eps_flow

# targets: v* = ε - z0, CONSTANTE a lo largo del path
target_rgb   = (eps_rgb   - z0_rgb)   # constante en t
target_depth = (eps_depth - z0_depth) # constante en t
target_flow  = (eps_flow  - z0_flow)  # constante en t

loss = (
    lam_rgb   * F.mse_loss(v_pred_rgb[1:],   target_rgb[1:])
  + lam_depth * F.mse_loss(v_pred_depth[1:], target_depth[1:])
  + lam_flow  * F.mse_loss(v_pred_flow[1:],  target_flow[1:])
)