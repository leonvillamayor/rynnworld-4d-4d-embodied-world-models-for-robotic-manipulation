# Back-projection per pixel (u, v) at time t
x_cam = inverse_intrinsics @ depth[t, u, v] * [u, v, 1]
scene_flow_3d = flow[t, u, v] * (depth[t, u, v] / fx)  # pinhole model
# Concatenate RGB[u,v], depth[u,v], scene_flow_3d → policy input