def mel_xt_v(x0, x1, t, sr, rho=2.0, sigma_mel=20.0):
    """
    1D audio rectified-flow target with mel-aligned low-pass path.
    t in [0,1], t=1→pure noise (x0), t=0→pure data (x1).
    Returns (xt, v=dx/dt).
    """
    def hz2mel(f): return 2595.0 * torch.log10(1.0 + f / 700.0)
    B, C, T = x0.shape
    t = t.view(B, *([1] * (x0.ndim - 1)))                            # (B,1,1)
    f = torch.fft.rfftfreq(T, d=1.0/sr, device=x0.device)[None,None,:]
    m = hz2mel(f)
    mmax = hz2mel(torch.tensor(sr/2.0, device=x0.device))
    cm = (1 - t).clamp(0,1).pow(rho) * mmax                           # cutoff (mel)
    M = torch.sigmoid((cm - m) / sigma_mel)                           # (B,1,F)
    dcm_dt = -rho * (1 - t).clamp_min(1e-6).pow(rho - 1) * mmax
    dM_dt = (M * (1 - M) / sigma_mel) * dcm_dt

    X0 = torch.fft.rfft(x0, dim=-1, norm='ortho')
    X1 = torch.fft.rfft(x1, dim=-1, norm='ortho')
    Xt = M * X1 + (1 - M) * X0
    Vt = dM_dt * (X1 - X0)

    xt = torch.fft.irfft(Xt, n=T, dim=-1, norm='ortho')
    v  = torch.fft.irfft(Vt, n=T, dim=-1, norm='ortho')
    return xt, v
