# Pseudo-código de los tres flujos de inferencia
def run_free4d(image):
    views = viewcrafter(image, n_views=25, depth_model="DUSt3R")
    poses, pts = colmap(views)
    gs4d = optimize_4dgs(pts, n_iter=10_000, deform="HexPlane")
    return render(gs4d, camera=original)  # RGB + depth (escala arbitraria)

def run_4dnex(image, prompt):
    full_prompt = prompt + " POINTMAP_STYLE"
    rgb, pointmap = wan_lora_i2v(
        image, full_prompt,
        n_steps=50, cfg=5.0, seed=42, lora_rank=64, lora_scale=0.5
    )
    depth = normalize_minmax(pointmap[..., 2])  # canal Z
    return rgb, depth

def run_tesseract(image):
    depth0 = mono_depth(image)
    normal0 = mono_normal(image)
    cond = concat([image, depth0, normal0], dim=channel)  # 9 ch
    out = cogvideox_i2v(cond, n_steps=50, cfg=7.5, img_cfg=1.5)
    rgb, depth, normal = split_width(out)  # ¡cuidado con la dimensión!
    return rgb, depth, normal