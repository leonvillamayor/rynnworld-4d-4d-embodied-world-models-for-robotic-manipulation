# Cada step de denoising, las tres ramas colaboran
for t in reversed(range(T)):
    rgb_feat   = rgb_branch(x_rgb_t,   shared_kv, q_rgb)
    depth_feat = depth_branch(x_depth_t, shared_kv, q_depth)
    flow_feat  = flow_branch(x_flow_t,  shared_kv, q_flow)
    # Joint Cross-Modal Attention intercambia info
    rgb_feat, depth_feat, flow_feat = joint_xattn(rgb_feat, depth_feat, flow_feat)
    # un paso de denoising para cada x_{...}_{t}