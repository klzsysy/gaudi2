#!/usr/bin/env python3
"""Quick microbench #4: GDN inv/block8, fp8_sdpa fast vs fp32, MoE two-pass estimate, GDN norm."""
from __future__ import annotations
import time, torch, torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels.Fp8FusedSDPA import gqa_input_reshape_fwd, gqa_output_reshape
from vllm_gaudi.ops.hpu_gdn_pytorch import _rec2x2_inv_unit_tril_fp32

dev = torch.device("hpu")
FP8_MAX = 224.0


def qs(x):
    s = ((x.abs().max() + 1e-8) / FP8_MAX).float().reshape(1)
    return torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / s, False, False, torch.float8_e4m3fn)[0], s


def bench(fn, args=(), iters=8, warm=2):
    f = torch.compile(fn, backend="hpu_backend", dynamic=False)
    for _ in range(warm):
        out = f(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000, out


def main():
    D = 256
    sc = D ** -0.5
    qss = torch.tensor([128.0], device=dev, dtype=torch.float32)
    dss = torch.tensor([1.0 / 128.0], device=dev, dtype=torch.float32)
    qa = torch.randn(64, 16, 16, D, device=dev, dtype=torch.bfloat16) * 0.5
    ka = torch.randn(64, 2, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    va = torch.randn(64, 2, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    ba = torch.zeros(64, 1, 16, 8192, device=dev, dtype=torch.bfloat16)
    qa8, sqa = qs(qa); ka8, ska = qs(ka); va8, sva = qs(va)
    for sm in ("fast", "fp32"):
        def run_s(q_, k_, v_, b_, _sm=sm):
            qr, kr, vr, br = gqa_input_reshape_fwd(q_, k_, v_, b_)
            return gqa_output_reshape(torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
                qr, kr, vr, br, 0.0, sc, False, False, _sm,
                sqa, ska, sva, qss, None, dss, False, False, None, "none", (-1, -1), None)[0])
        m, _ = bench(run_s, (qa8, ka8, va8, ba), iters=4, warm=2)
        print(f"FP8 SDPA TU[64,16,8192] sm={sm}: {m*8:.2f}ms/L (10L={m*80:.0f}ms)", flush=True)
    del qa, ka, va, ba, qa8, ka8, va8

    # GDN inv
    Lf = torch.eye(128, device=dev, dtype=torch.float32).unsqueeze(0).expand(2048, 128, 128).contiguous()
    m_f32, _ = bench(_rec2x2_inv_unit_tril_fp32, (Lf,))

    def inv_bf(Lf_):
        _, tc, _ = Lf_.shape
        b = 8
        Ld = torch.stack([Lf_[:, i:i + b, i:i + b] for i in range(0, tc, b)], dim=1)
        eye8 = torch.eye(b, dtype=torch.float32, device=dev)
        X = eye8 - Ld; ib = eye8 + X
        P = torch.matmul(X, X); ib = ib + torch.matmul(ib, P)
        P = torch.matmul(P, P); ib = ib + torch.matmul(ib, P)
        ib = ib.to(torch.bfloat16); Lfb = Lf_.to(torch.bfloat16)
        while b < tc:
            step = 2 * b
            L10 = Lfb[:, b:tc, 0:b].unsqueeze(1) if step == tc else torch.stack(
                [Lfb[:, i + b:i + step, i:i + b] for i in range(0, tc, step)], dim=1)
            i00, i11 = ib[:, 0::2], ib[:, 1::2]
            i10 = -torch.matmul(torch.matmul(i11, L10), i00)
            ib = torch.cat([torch.cat([i00, torch.zeros_like(i00)], -1), torch.cat([i10, i11], -1)], -2)
            b = step
        return ib.squeeze(1)

    m_bf, _ = bench(inv_bf, (Lf,))
    # Collinear test
    kv = torch.ones(4, 128, 128, device=dev) / (128 ** 0.5)
    gc = torch.cumsum(torch.full((4, 128), -0.02, device=dev), -1)
    tr = torch.tril(torch.ones(128, 128, device=dev), -1)
    pd = torch.exp((gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp(max=0)) * tr
    Lc = torch.eye(128, device=dev) + 0.5 * (kv @ kv.transpose(-1, -2)) * pd
    r32 = _rec2x2_inv_unit_tril_fp32(Lc)
    rbf = inv_bf(Lc).float()
    print(f"GDN inv: fp32={m_f32:.3f}ms ({m_f32*30:.1f}) | bf16_merge={m_bf:.3f}ms ({m_bf*30:.1f}) | "
          f"collin_cos={F.cosine_similarity(r32.flatten(), rbf.flatten(), dim=0).item():.6f} "
          f"max_diff={(r32-rbf).abs().max().item():.4e}", flush=True)

    # Even harsher collinear test: beta=0.95, g=0.0!
    Lc2 = torch.eye(128, device=dev) + 0.95 * (kv @ kv.transpose(-1, -2)) * tr
    r32_2 = _rec2x2_inv_unit_tril_fp32(Lc2)
    rbf_2 = inv_bf(Lc2).float()
    print(f"GDN inv harsh(b=0.95,g=0): cos={F.cosine_similarity(r32_2.flatten(), rbf_2.flatten(), dim=0).item():.6f} "
          f"max_diff={(r32_2-rbf_2).abs().max().item():.4e} ref_max={r32_2.abs().max().item():.2f}", flush=True)

    # Recurrence seq vs 2-level block8 (strictly <= 4D!)
    R = torch.randn(1, 64, 32, 128, 128, device=dev, dtype=torch.bfloat16) * 0.01
    N_ = torch.randn(1, 64, 32, 128, 128, device=dev, dtype=torch.bfloat16) * 0.01
    al = torch.full((1, 64, 32, 1, 1), 0.9, device=dev, dtype=torch.float32)
    st0 = torch.zeros(1, 32, 128, 128, device=dev, dtype=torch.float32)

    def rec_seq(R_, N__, al_, s0):
        st = s0; sts = []
        for ci in range(64):
            sb = st.to(torch.bfloat16); sts.append(sb)
            st = al_[:, ci] * st - torch.matmul(R_[:, ci], sb).float() + N__[:, ci].float()
        return torch.stack(sts, 1), st

    def rec_b8(R_, N__, al_, s0):
        nb, bs, HV, K = 8, 8, 32, 128
        Rf = R_.reshape(nb, bs, HV, K, K).transpose(1, 2).reshape(nb * HV, bs, K, K)
        Nf = N__.reshape(nb, bs, HV, K, K).transpose(1, 2).reshape(nb * HV, bs, K, K)
        af = al_.reshape(nb, bs, HV, 1, 1).transpose(1, 2).reshape(nb * HV, bs, 1, 1)
        eye = torch.eye(K, device=dev, dtype=torch.float32).unsqueeze(0)
        Ma = eye.expand(nb * HV, K, K).clone()
        Pa = torch.zeros(nb * HV, K, K, device=dev, dtype=torch.float32)
        Ml, Pl = [], []
        for j in range(bs):
            Ml.append(Ma.to(torch.bfloat16)); Pl.append(Pa.to(torch.bfloat16))
            mj = (af[:, j] * eye - Rf[:, j].float()).to(torch.bfloat16)
            Ma = torch.matmul(mj, Ma.to(torch.bfloat16)).float()
            Pa = Nf[:, j].float() + torch.matmul(mj, Pa.to(torch.bfloat16)).float()
        Ma_b = Ma.reshape(nb, HV, K, K).to(torch.bfloat16)
        Pa_b = Pa.reshape(nb, HV, K, K)
        st = s0.squeeze(0); bst = []
        for bi in range(nb):
            bst.append(st.to(torch.bfloat16))
            st = torch.matmul(Ma_b[bi], st.to(torch.bfloat16)).float() + Pa_b[bi]
        bst_f = torch.stack(bst, 0).reshape(nb * HV, 1, K, K).expand(nb * HV, bs, K, K)
        all_st = (torch.matmul(torch.stack(Ml, 1), bst_f) + torch.stack(Pl, 1))
        return all_st.reshape(nb, HV, bs, K, K).transpose(1, 2).reshape(1, 64, HV, K, K), st.unsqueeze(0)

    ms, (as_, _) = bench(rec_seq, (R, N_, al, st0))
    mb8, (ab8, _) = bench(rec_b8, (R, N_, al, st0))
    print(f"GDN rec: seq64={ms:.3f}ms ({ms*30:.1f}) | block8={mb8:.3f}ms ({mb8*30:.1f}) | "
          f"cos={F.cosine_similarity(as_.float().flatten(), ab8.float().flatten(), dim=0).item():.6f}", flush=True)

    # GDN norm + gate (x30)
    co = torch.randn(8192 * 32, 128, device=dev, dtype=torch.bfloat16)
    zz = torch.randn(8192 * 32, 128, device=dev, dtype=torch.bfloat16)
    nw = torch.ones(128, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
    def gdn_norm_pt(x, z, w, wo_):
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * w.float() * torch.sigmoid(z.float())).to(torch.bfloat16)
        return F.linear(xn.view(8192, 4096), wo_)
    def gdn_norm_bf(x, z, w, wo_):
        xf = x.float()
        xn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16) * w * torch.sigmoid(z)
        return F.linear(xn.view(8192, 4096), wo_)
    mn1, _ = bench(gdn_norm_pt, (co, zz, nw, wo))
    mn2, _ = bench(gdn_norm_bf, (co, zz, nw, wo))
    print(f"GDN norm+sig+out_proj (x30): f32={mn1:.3f}ms ({mn1*30:.1f}) | bf_mul={mn2:.3f}ms ({mn2*30:.1f})", flush=True)


if __name__ == "__main__":
    main()
