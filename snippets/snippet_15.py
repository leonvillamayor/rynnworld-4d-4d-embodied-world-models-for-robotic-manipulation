# Pseudocódigo simplificado del loop de evaluación (lo que correrás tú en prod)
def evaluate(env, world_model, policy, K=10):
    for trial in range(n_trials):
        obs = env.reset(); done = False; action_buffer = deque(maxlen=K)
        while not done:
            if not action_buffer:                       # re-plan
                with torch.no_grad(), autocast(dtype=torch.bfloat16):
                    z = world_model.encode(obs)         # ←≈990ms aquí
                    actions = policy.plan(z, horizon=K)  # policy head sobre latente
                action_buffer.extend(actions)
            a = action_buffer.popleft()                 # 9 Hz effective
            obs = env.step(a)                            # robot @50Hz, PID @500Hz
        yield success_rate