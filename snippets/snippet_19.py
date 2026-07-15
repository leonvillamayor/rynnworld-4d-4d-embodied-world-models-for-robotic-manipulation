# En producción, esto se traduce en un único forward pass:
rollout = rynn_world_model(
    obs=rgb_frame,           # (B, 3, H, W)
    horizon=8,
    return_dict=True,        # devuelve todas las modalities
)
video   = rollout.rgb       # listo para policy π (Diffusion Policy, π0, etc.)
depth   = rollout.depth     # listo para cost-volume / point cloud
flow    = rollout.flow      # listo para SE(3) prediction o ego-motion