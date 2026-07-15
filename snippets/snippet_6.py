P_t     = D_t(u, v)       * K_inv @ [u, v, 1]
P_t1    = D_t1(u+du, v+dv)* K_inv @ [u+du, v+dv, 1]
f_3D    = P_t1 - P_t      # scene flow métrico