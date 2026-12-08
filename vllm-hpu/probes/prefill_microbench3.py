#!/usr/bin/env python3
"""Targeted microbenchmark #3: fp8_sdpa_recomp_fwd + GDN tc=128 + GDN norm + HC crossover."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels import FusedSDPA

FP8_MAX = 224.0


def bench(fn, args=(), iters=8, warm=2, compile_it=True):
    f = torch.compile(fn, backend="hpu_backend", dynamic=False) if compile_it else fn
    for _ in range(warm):
        out = f(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0, out


def quant_s(x):
    s = ((x.abs().max() + 1e-8) * (1.0 / FP8_MAX)).float().reshape(1)
    return torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / s, False, False, torch.float8_e4m3fn)[0], s


from habana_frameworks.torch.hpex.kernels.Fp8FusedSDPA import (
    gqa_input_reshape_fwd,
    gqa_output_reshape,
)


def call_fp8_sdpa(q8, k8, v8, bias, scale, qs, ks, vs, q_s_s, d_s_s):
    q_, k_, v_, b_ = gqa_input_reshape_fwd(q8, k8, v8, bias)
    out = torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
        q_, k_, v_, b_, 0.0, scale, False, False, "fast",
        qs, ks, vs, q_s_s, None, d_s_s, False, False, None, "none", (-1, -1), None
    )[0]
    return gqa_output_reshape(out)


def test_fp8_sdpa(dev):
    print("\n=== B. hpu.fp8_sdpa_recomp_fwd accuracy & speed (T=8192, Hq=16, Hkv=2, D=256) ===", flush=True)
    L, Hq, Hkv, D = 8192, 16, 2, 256
    sc = D ** -0.5
    q_s_s = torch.tensor([224.0], device=dev, dtype=torch.float32)
    d_s_s = torch.tensor([1.0 / 224.0], device=dev, dtype=torch.float32)

    q_bf = torch.randn(1, Hq, 2048, D, device=dev, dtype=torch.bfloat16) * 0.5
    k_bf = torch.randn(1, Hkv, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    v_bf = torch.randn(1, Hkv, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    bias = torch.where(torch.rand(1, 1, 2048, 8192, device=dev) < 0.25,
                       torch.zeros((), device=dev, dtype=torch.bfloat16),
                       torch.full((), -1e9, device=dev, dtype=torch.bfloat16))
    ref = FusedSDPA.apply(q_bf, k_bf, v_bf, bias, 0.0, False, sc, "fast", False)
    q8, qs = quant_s(q_bf)
    k8, ks = quant_s(k_bf)
    v8, vs = quant_s(v_bf)
    for tag, qss, dss in [("s=224,d=1/224", q_s_s, d_s_s), ("s=None,d=None", None, None)]:
        try:
            out = call_fp8_sdpa(q8, k8, v8, bias, sc, qs, ks, vs, qss, dss)
            torch.hpu.synchronize()
            cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
            rel = (ref.float() - out.float()).norm().item() / (ref.float().norm().item() + 1e-8)
            print(f"  [{tag}] cos={cos:.6f} rrmse={rel:.5f} dtype={out.dtype} max={out.abs().max().item():.3f} ref_max={ref.abs().max().item():.3f}", flush=True)
        except Exception as e:
            print(f"  [{tag}] failed: {type(e).__name__}: {str(e)[:180]}", flush=True)

    # Also test without bias scaling differences (large realistic logits, std=2.0)
    q_r = torch.randn(1, Hq, 512, D, device=dev, dtype=torch.bfloat16) * 2.0
    k_r = torch.randn(1, Hkv, 2048, D, device=dev, dtype=torch.bfloat16) * 2.0
    v_r = torch.randn(1, Hkv, 2048, D, device=dev, dtype=torch.bfloat16) * 1.0
    br = torch.where(torch.rand(1, 1, 512, 2048, device=dev) < 0.25,
                     torch.zeros((), device=dev, dtype=torch.bfloat16),
                     torch.full((), -1e9, device=dev, dtype=torch.bfloat16))
    ref_r = FusedSDPA.apply(q_r, k_r, v_r, br, 0.0, False, sc, "fast", False)
    qr8, qrs = quant_s(q_r); kr8, krs = quant_s(k_r); vr8, vrs = quant_s(v_r)
    outr = call_fp8_sdpa(qr8, kr8, vr8, br, sc, qrs, krs, vrs, q_s_s, d_s_s)
    torch.hpu.synchronize()
    print(f"  [std=2.0 peaked softmax] cos={F.cosine_similarity(ref_r.float().flatten(), outr.float().flatten(), dim=0).item():.6f} "
          f"rrmse={(ref_r.float()-outr.float()).norm().item()/ref_r.float().norm().item():.5f}", flush=True)

    # Regime-1 speed: BF16 vs FP8
    for kv_len, qt in ((8192, 2048), (16384, 2048), (32768, 1024), (65536, 512)):
        qa = torch.randn(1, Hq, L, D, device=dev, dtype=torch.bfloat16) * 0.5
        ka = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
        va = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
        q8a, qsa = quant_s(qa); k8a, ksa = quant_s(ka); v8a, vsa = quant_s(va)
        ba = torch.zeros(1, 1, qt, kv_len, device=dev, dtype=torch.bfloat16)
        def run_f8(q_, k_, v_, b_, qs_, ks_, vs_, _qt=qt):
            outs = []
            for s in range(0, L, _qt):
                outs.append(call_fp8_sdpa(q_[:, :, s:s + _qt], k_, v_, b_, sc, qs_, ks_, vs_, q_s_s, d_s_s))
            return torch.cat(outs, dim=2)
        def run_f8_unm(q_, k_, v_, qs_, ks_, vs_):
            return call_fp8_sdpa(q_, k_, v_, None, sc, qs_, ks_, vs_, q_s_s, d_s_s)
        mf, _ = bench(run_f8, (q8a, k8a, v8a, ba, qsa, ksa, vsa), iters=5, warm=2)
        mu, _ = bench(run_f8_unm, (q8a, k8a, v8a, qsa, ksa, vsa), iters=5, warm=2)
        print(f"  FP8 kv={kv_len//1024:2d}K qt={qt:4d}: masked={mf:.2f}ms/L (10L={mf*10:.0f}ms) | unmasked={mu:.2f}ms/L (10L={mu*10:.0f}ms)", flush=True)
        del qa, ka, va, q8a, k8a, v8a, ba

    # Sparse tile 256 x 2052 (x32=1L): full gather + SDPA!
    kc_bf = torch.randn(65536, 4, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
    vc_bf = torch.randn(65536, 4, Hkv, D, device=dev, dtype=torch.bfloat16) * 0.5
    kc_f8, kcs = quant_s(kc_bf)
    vc_f8, vcs = quant_s(vc_bf)
    gids = torch.randint(0, 65536, (256 * 513,), device=dev, dtype=torch.long)
    qt_bf = torch.randn(256, Hq, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
    qt_f8, qts = quant_s(qt_bf)
    bt = torch.zeros(256, 1, 1, 2052, device=dev, dtype=torch.bfloat16)

    def tile_bf(q_, kc_, vc_, g_, b_):
        ks_ = kc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2)
        vs_ = vc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2)
        return FusedSDPA.apply(q_, ks_, vs_, b_, 0.0, False, sc, "fast", False)

    def tile_f8(q_, kc_, vc_, g_, b_, qs_, ks_s, vs_s):
        ks_ = kc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2)
        vs_ = vc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2)
        return call_fp8_sdpa(q_, ks_, vs_, b_, sc, qs_, ks_s, vs_s, q_s_s, d_s_s)

    def tile_f8_bmm(q_, kc_, vc_, g_, b_, qs_, ks_s, vs_s):
        # Also test direct fp8_gemm_v2 GQA: q [256*2, 8, 256] @ k [256*2, 2052, 256]^T!
        ks_ = kc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2).reshape(512, 2052, D)
        vs_ = vc_.index_select(0, g_).view(256, 2052, Hkv, D).transpose(1, 2).reshape(512, 2052, D)
        qr_ = q_.view(512, 8, D)
        s_ = torch.ops.hpu.fp8_gemm_v2(qr_, False, ks_, True, None, torch.bfloat16, qs_ * sc, ks_s, None, False)
        p_ = torch.softmax((s_ + b_.view(256, 1, 1, 2052).expand(256, 2, 1, 2052).reshape(512, 1, 2052)).float(), dim=-1)
        p8_ = torch.ops.hpu.cast_to_fp8_v2(p_, q_s_s, False, False, torch.float8_e4m3fn)[0]
        return torch.ops.hpu.fp8_gemm_v2(p8_, False, vs_, False, None, torch.bfloat16, d_s_s, vs_s, None, False)

    m_tbf, _ = bench(tile_bf, (qt_bf, kc_bf, vc_bf, gids, bt), iters=6, warm=2)
    m_tf8, _ = bench(tile_f8, (qt_f8, kc_f8, vc_f8, gids, bt, qts, kcs, vcs), iters=6, warm=2)
    m_tbmm, _ = bench(tile_f8_bmm, (qt_f8, kc_f8, vc_f8, gids, bt, qts, kcs, vcs), iters=6, warm=2)
    mq_kv, _ = bench(lambda k_, v_: (quant_s(k_), quant_s(v_)), (kc_bf, vc_bf), iters=6, warm=2)
    print(f"  full sparse tile 256x2052 (x32=1L): BF16={m_tbf*32:.2f}ms/L (10L={m_tbf*320:.0f}) | "
          f"FP8_sdpa={m_tf8*32:.2f}ms/L (10L={m_tf8*320:.0f}) | FP8_bmm={m_tbmm*32:.2f}ms/L (10L={m_tbmm*320:.0f}) | "
          f"quant_256K_kv={mq_kv:.2f}ms/L (10L={mq_kv*10:.1f})", flush=True)

    # Tile-union gather + SDPA for t_q=16, u_cap=2048, 3072
    for u_cap in (1536, 2048, 3072):
        u_tok = u_cap * 4
        M = 64 if u_cap <= 2048 else 32
        nm = 512 // M
        gu = torch.randint(0, 65536, (M * u_cap,), device=dev, dtype=torch.long)
        qu_bf = torch.randn(M, Hq, 16, D, device=dev, dtype=torch.bfloat16) * 0.5
        qu_f8, qus = quant_s(qu_bf)
        bu = torch.zeros(M, 1, 16, u_tok, device=dev, dtype=torch.bfloat16)
        def tu_bf(q_, kc_, vc_, g_, b_, _M=M, _ut=u_tok):
            ks_ = kc_.index_select(0, g_).view(_M, _ut, Hkv, D).transpose(1, 2)
            vs_ = vc_.index_select(0, g_).view(_M, _ut, Hkv, D).transpose(1, 2)
            return FusedSDPA.apply(q_, ks_, vs_, b_, 0.0, False, sc, "fast", False)
        def tu_f8(q_, kc_, vc_, g_, b_, qs_, kss, vss, _M=M, _ut=u_tok):
            ks_ = kc_.index_select(0, g_).view(_M, _ut, Hkv, D).transpose(1, 2)
            vs_ = vc_.index_select(0, g_).view(_M, _ut, Hkv, D).transpose(1, 2)
            return call_fp8_sdpa(q_, ks_, vs_, b_, sc, qs_, kss, vss, q_s_s, d_s_s)
        mb, _ = bench(tu_bf, (qu_bf, kc_bf, vc_bf, gu, bu), iters=5, warm=2)
        mf, _ = bench(tu_f8, (qu_f8, kc_f8, vc_f8, gu, bu, qus, kcs, vcs), iters=5, warm=2)
        print(f"  tile_union tq=16 u_cap={u_cap} (gather+SDPA): BF16={mb*nm:.2f}ms/L (10L={mb*nm*10:.0f}) | "
              f"FP8={mf*nm:.2f}ms/L (10L={mf*nm*10:.0f})", flush=True)


def test_gdn(dev):
    print("\n=== E. GDN Prefill core tc=128 + norm/gate (T=8192, H=16, HV=32, D=128, 30L) ===", flush=True)
    from vllm_gaudi.ops.hpu_gdn_pytorch import _hpu_chunk_gdr_euler6_fp32st, _l2norm_fp32_rsqrt, _rec2x2_inv_unit_tril_fp32

    q = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 8192, 32, 128, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.2
    beta = torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.3
    st0 = torch.zeros(1, 32, 128, 128, device=dev, dtype=torch.bfloat16)

    def gdn_opt(q, k, v, g, beta, st0, mode="batch"):
        B, T, H, Kdim = q.shape
        HV, Vdim, S, tc = 32, 128, 1, 128
        num_chunks = T // tc
        q16 = _l2norm_fp32_rsqrt(q).to(torch.bfloat16).reshape(S, num_chunks, tc, H, Kdim).permute(0, 1, 3, 2, 4)
        k16 = _l2norm_fp32_rsqrt(k).to(torch.bfloat16).reshape(S, num_chunks, tc, H, Kdim).permute(0, 1, 3, 2, 4)
        vh = v.reshape(S, num_chunks, tc, HV, Vdim).permute(0, 1, 3, 2, 4)
        gh = g.reshape(S, num_chunks, tc, HV).permute(0, 1, 3, 2)
        bh = beta.reshape(S, num_chunks, tc, HV).permute(0, 1, 3, 2)

        kk = torch.matmul(k16, k16.transpose(-1, -2)).to(torch.float32).repeat_interleave(2, dim=2)
        qk = torch.matmul(q16, k16.transpose(-1, -2)).repeat_interleave(2, dim=2)
        qh = q16.repeat_interleave(2, dim=2)
        kh = k16.repeat_interleave(2, dim=2)

        g_cs = torch.cumsum(gh, dim=-1)
        causal_bool = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.bool), diagonal=0)
        strict_f32 = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.float32), diagonal=-1)
        causal_mask = causal_bool.to(torch.bfloat16)
        eye_f32 = torch.eye(tc, device=dev, dtype=torch.float32)

        g_diff = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
        g_diff_safe = torch.where(causal_bool, g_diff, torch.zeros_like(g_diff))
        pair_decay = torch.where(causal_bool, torch.exp(g_diff_safe), torch.zeros_like(g_diff_safe))

        N_mat = (kk * bh.unsqueeze(-1) * pair_decay) * strict_f32
        L_flat = (eye_f32 + N_mat).reshape(S * num_chunks * HV, tc, tc)
        inv = _rec2x2_inv_unit_tril_fp32(L_flat).reshape(S, num_chunks, HV, tc, tc).to(torch.bfloat16)

        g_exp_f = torch.exp(g_cs)
        rhs_u = vh * bh.to(torch.bfloat16).unsqueeze(-1)
        rhs_w = kh * (bh * g_exp_f).to(torch.bfloat16).unsqueeze(-1)
        u = torch.matmul(inv, rhs_u)
        w = torch.matmul(inv, rhs_w)

        g_last = g_cs[..., -1:]
        g_exp = g_exp_f.to(torch.bfloat16)
        delta_exp = torch.exp(g_last - g_cs).to(torch.bfloat16)

        scale = Kdim ** -0.5
        A = (qk * pair_decay.to(torch.bfloat16)) * causal_mask
        core = torch.matmul(A, u) * scale
        C_h = (qh * g_exp.unsqueeze(-1) - torch.matmul(A, w)) * scale

        u_dec = u * delta_exp.unsqueeze(-1)
        w_dec = w * delta_exp.unsqueeze(-1)
        N_t = torch.matmul(kh.transpose(-1, -2), u_dec)
        R_t = torch.matmul(kh.transpose(-1, -2), w_dec)
        alpha_f = torch.exp(g_last).unsqueeze(-1)

        st = st0.to(torch.float32).transpose(-1, -2)
        if mode == "batch":
            sts = []
            for ci in range(num_chunks):
                st_bf = st.to(torch.bfloat16)
                sts.append(st_bf)
                st = alpha_f[:, ci] * st - torch.matmul(R_t[:, ci], st_bf).float() + N_t[:, ci].float()
            all_st = torch.stack(sts, dim=1)
            out = core + torch.matmul(C_h, all_st)
        elif mode == "scan":
            eye_k = torch.eye(Kdim, device=dev, dtype=torch.float32).view(1, 1, 1, Kdim, Kdim)
            M = alpha_f * eye_k - R_t.float()
            P = N_t.float()
            step = 1
            while step < num_chunks:
                M_hi = M[:, step:].to(torch.bfloat16)
                M_new = torch.matmul(M_hi, M[:, :-step].to(torch.bfloat16)).float()
                P_new = P[:, step:] + torch.matmul(M_hi, P[:, :-step].to(torch.bfloat16)).float()
                M = torch.cat([M[:, :step], M_new], dim=1)
                P = torch.cat([P[:, :step], P_new], dim=1)
                step <<= 1
            after = torch.matmul(M.to(torch.bfloat16), st.to(torch.bfloat16).unsqueeze(1).expand(S, num_chunks, HV, Kdim, Vdim)).float() + P
            all_st = torch.cat([st.unsqueeze(1), after[:, :-1]], dim=1).to(torch.bfloat16)
            st = after[:, -1]
            out = core + torch.matmul(C_h, all_st)
        elif mode == "block8":
            # 2-level blocked scan: 8 blocks of 8 chunks (8 parallel + 8 sequential = 16 steps!)
            nb, bs = 8, 8
            eye_k = torch.eye(Kdim, device=dev, dtype=torch.float32).view(1, 1, 1, Kdim, Kdim)
            ab = alpha_f.view(S, nb, bs, HV, 1, 1)
            Rb = R_t.view(S, nb, bs, HV, Kdim, Kdim)
            Nb = N_t.view(S, nb, bs, HV, Kdim, Vdim)
            M_acc = eye_k.expand(S, nb, HV, Kdim, Kdim).clone()
            P_acc = torch.zeros(S, nb, HV, Kdim, Vdim, device=dev, dtype=torch.float32)
            # Local prefix inside each block in parallel: 7 steps
            M_loc, P_loc = [], []
            for j in range(bs):
                M_loc.append(M_acc.to(torch.bfloat16))
                P_loc.append(P_acc.to(torch.bfloat16))
                mj = ab[:, :, j] * eye_k - Rb[:, :, j].float()
                mj_bf = mj.to(torch.bfloat16)
                M_acc = torch.matmul(mj_bf, M_acc.to(torch.bfloat16)).float()
                P_acc = Nb[:, :, j].float() + torch.matmul(mj_bf, P_acc.to(torch.bfloat16)).float()
            # Block-level sequential scan: 8 steps
            bst = []
            for bi in range(nb):
                bst.append(st.to(torch.bfloat16))
                st = torch.matmul(M_acc[:, bi].to(torch.bfloat16), st.to(torch.bfloat16)).float() + P_acc[:, bi]
            bst_t = torch.stack(bst, dim=1).unsqueeze(2).expand(S, nb, bs, HV, Kdim, Vdim)
            Ml = torch.stack(M_loc, dim=2)
            Pl = torch.stack(P_loc, dim=2)
            all_st = (torch.matmul(Ml, bst_t) + Pl).view(S, num_chunks, HV, Kdim, Vdim)
            out = core + torch.matmul(C_h, all_st)
        elif mode == "no_inv_only_rec":
            out = core
        return out.permute(0, 1, 3, 2, 4).reshape(B, T, HV, Vdim).to(torch.bfloat16), st.to(torch.bfloat16).transpose(-1, -2)

    m0, (o0, s0) = bench(lambda q, k, v, g, b, s: _hpu_chunk_gdr_euler6_fp32st(q, k, v, g, b, None, s, True, 128, 1, 8192, True),
                         (q, k, v, g, beta, st0))
    print(f"  base_128          : {m0:.3f}ms/L (30L={m0*30:.1f}ms)", flush=True)
    for mode in ("batch", "scan", "block8", "no_inv_only_rec"):
        mm, (om, sm) = bench(lambda q, k, v, g, b, s, _m=mode: gdn_opt(q, k, v, g, b, s, _m), (q, k, v, g, beta, st0))
        co = F.cosine_similarity(o0.float().flatten(), om.float().flatten(), dim=0).item()
        cs = F.cosine_similarity(s0.float().flatten(), sm.float().flatten(), dim=0).item()
        print(f"  16H+{mode:14s}: {mm:.3f}ms/L (30L={mm*30:.1f}ms) | o_cos={co:.6f} s_cos={cs:.6f}", flush=True)

    # Just _rec2x2_inv_unit_tril_fp32 cost
    L_flat = torch.eye(128, device=dev, dtype=torch.float32).unsqueeze(0).expand(2048, 128, 128).contiguous()
    m_inv, _ = bench(_rec2x2_inv_unit_tril_fp32, (L_flat,))
    print(f"  _rec2x2_inv FP32 [2048,128,128]: {m_inv:.3f}ms/L (30L={m_inv*30:.1f}ms)", flush=True)
    # Test FP32 8x8 base + BF16 2x2 merges vs pure FP32
    def inv_hybrid_bf(Lf):
        N, tc, _ = Lf.shape
        b = 8
        Ld = torch.stack([Lf[:, i:i + b, i:i + b] for i in range(0, tc, b)], dim=1)
        eye8 = torch.eye(b, dtype=torch.float32, device=dev)
        X = eye8 - Ld
        ib = eye8 + X
        P = torch.matmul(X, X); ib = ib + torch.matmul(ib, P)
        P = torch.matmul(P, P); ib = ib + torch.matmul(ib, P)
        ib = ib.to(torch.bfloat16)
        Lf_bf = Lf.to(torch.bfloat16)
        while b < tc:
            step = 2 * b
            L10 = Lf_bf[:, b:tc, 0:b].unsqueeze(1) if step == tc else torch.stack(
                [Lf_bf[:, i + b:i + step, i:i + b] for i in range(0, tc, step)], dim=1)
            i00 = ib[:, 0::2]; i11 = ib[:, 1::2]
            i10 = -torch.matmul(torch.matmul(i11, L10), i00)
            ib = torch.cat([torch.cat([i00, torch.zeros_like(i00)], -1), torch.cat([i10, i11], -1)], -2)
            b = step
        return ib.squeeze(1)
    m_inv_bf, _ = bench(inv_hybrid_bf, (L_flat,))
    print(f"  _rec2x2_inv F32->BF16 merges   : {m_inv_bf:.3f}ms/L (30L={m_inv_bf*30:.1f}ms)", flush=True)


if __name__ == "__main__":
    dev = torch.device("hpu")
    test_fp8_sdpa(dev)
    test_gdn(dev)
