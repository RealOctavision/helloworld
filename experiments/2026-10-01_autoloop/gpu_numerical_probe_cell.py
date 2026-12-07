from cesnet_models.architectures.multimodal_cesnet_enhanced import AdaptiveGeM
for exponent in [6.23935079574585, 7.268554210662842, 7.5, 8.]:
    for dtype in [torch.float32, torch.float64]:
        diagnostic_pool = AdaptiveGeM(1, p=exponent, learnable_p=True).to(device='cuda', dtype=dtype)
        diagnostic_output = diagnostic_pool(torch.zeros(2, 3, 5, device='cuda', dtype=dtype))
        diagnostic_output.sum().backward()
        print('A100_GEM_NUMERICS:', exponent, str(dtype), 'forward_finite', bool(torch.isfinite(diagnostic_output).all()),
            'exponent_gradient_finite', bool(torch.isfinite(diagnostic_pool.p.grad).all()))
print('Mechanism reproduction only: terminal failed training batch was not saved.')
