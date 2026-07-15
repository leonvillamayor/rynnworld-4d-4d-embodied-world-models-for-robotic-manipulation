def test_linear_path():
    z0 = torch.randn(2, 16, 64)        # latente limpio
    eps = torch.randn(2, 16, 64)       # ruido
    t = torch.tensor([0.0, 0.5, 1.0])
    zt = (1 - t[:, None, None]) * z0 + t[:, None, None] * eps
    assert torch.allclose(zt[0], z0, atol=1e-6)   # t=0 → z0 exacto
    assert torch.allclose(zt[2], eps, atol=1e-6)  # t=1 → eps exacto
    assert torch.allclose(zt[1], 0.5*(z0+eps))     # t=0.5 → midpoint