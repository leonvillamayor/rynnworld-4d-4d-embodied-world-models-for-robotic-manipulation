# pseudocódigo del training loop
for step in range(150_000):
    batch_real = replay.sample(mix_ratio=0.75)        # 75% real, 25% imaginación
    batch_imag = rollouts.sample(K=10)                # chunks de 10 acciones
    batch = interleave(batch_real, batch_imag, p=0.25)

    with autocast(dtype=torch.bfloat16):
        da3_out = da3_fp8(batch.frames)               # FP8 e4m3
        z = vae.encode(da3_out.rgb, da3_out.depth, da3_out.flow)
        logits = flow_former(z, batch.actions, attn3)
        v_pred = flow_head(z, logits)                  # 4 ODE steps Euler

    loss = flow_matching_loss(v_pred, batch.target_v)  # MSE en velocity field
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step(); ema.update()