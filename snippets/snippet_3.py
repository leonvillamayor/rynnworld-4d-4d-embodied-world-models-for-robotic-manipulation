# Pseudocódigo del forward (esquema)
def denoise_step(x_t, t, cond):
    # x_t: tupla (rgb_noisy, depth_noisy, flow_noisy)
    tokens = patchify_4d(x_t)              # (B, T_patches, D)
    tokens = cross_attn(tokens, cond.text)  # conditioning lingüístico
    tokens = dit_block(tokens, t)           # trunk compartido
    rgb_hat, d_hat, f_hat = unpatchify_4d(tokens)
    return rgb_hat, d_hat, f_hat