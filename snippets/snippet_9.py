# Loop de inferencia imaginativa + acción
for t_step in range(k_denoise):
    v_pred = model(z_t, t)               # 1 forward → 3 campos de velocidad
    z_t = z_t + dt * v_pred              # Euler integrator
action = policy_head(z_t[:, -1])         # último frame latente → acción