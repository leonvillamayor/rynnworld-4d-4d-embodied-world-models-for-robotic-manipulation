import numpy as np

def unproject(D_t, K_inv, u, v):
    p = np.array([u, v, 1.0])
    z = D_t[u, v]
    P = z * (K_inv @ p)  # punto en metros en el frame de la cámara
    return P