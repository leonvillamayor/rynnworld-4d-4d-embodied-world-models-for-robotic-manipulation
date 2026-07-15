def rollout(z0, v_net, n_steps=32, dt=1.0/n_steps):
    z = z0                      # arranca SIEMPRE en el estado limpio actual
    for _ in range(n_steps):
        v = v_net(z, t=...)     # predice velocidad
        z = z + dt * v          # integración determinista
    return z                    # decode → frame futuro