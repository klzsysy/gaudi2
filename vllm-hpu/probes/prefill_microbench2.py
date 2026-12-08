#!/usr/bin/env python3
"""Targeted microbenchmark #2: test exact high-leverage prefill candidates on Gaudi2."""
from __future__ import annotations

import inspect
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


def test_moe(dev):
    print("\n=== A. MoE per-channel vs scalar quant & PyTorch SiLU SRAM bundling ===", flush=True)
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    E, H, I, K, T = 256, 2048, 512, 8, 8192
    w13 = (torch.randn(E, 2 * I, H, device=dev) * 20).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w2 = (torch.randn(E, H, I, device=dev) * 20).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    s13_ch = torch.rand(E, 2 * I, device=dev, dtype=torch.float32) * 0.01 + 0.001
    s2_ch = torch.rand(E, H, device=dev, dtype=torch.float32) * 0.01 + 0.001
    s_glob = torch.tensor([0.005], device=dev, dtype=torch.float32)

    for cap in (256, 384, 512):
        a = (torch.randn(E, cap, H, device=dev) * 20).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        as_row = torch.full((E, cap, 1), 0.005, device=dev, dtype=torch.float32)
        as_exp = torch.full((E, 1, 1), 0.005, device=dev, dtype=torch.float32)

        def f_ch_pt_glob(a, w13, s13, w2, s2, sg):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, sg, s13.unsqueeze(1), None, False)
            g_, u_ = p.split(I, dim=-1)
            y = F.silu(g_) * u_
            ys = ((y.abs().max() + 1e-8) * (1.0 / FP8_MAX)).float().reshape(1)
            q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
            return torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, s2.unsqueeze(1), None, False)

        def f_ch_pt_exp(a, as_e, w13, s13, w2, s2):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_e, s13.unsqueeze(1), None, False)
            g_, u_ = p.split(I, dim=-1)
            y = F.silu(g_) * u_
            ys = ((y.abs().amax(dim=(1, 2), keepdim=True) + 1e-8) * (1.0 / FP8_MAX)).float()
            q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
            return torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, s2.unsqueeze(1), None, False)

        def f_ch_pt_row(a, as_r, w13, s13, w2, s2):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_r, s13.unsqueeze(1), None, False)
            g_, u_ = p.split(I, dim=-1)
            y = F.silu(g_) * u_
            ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / FP8_MAX)).float()
            q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
            return torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, s2.unsqueeze(1), None, False)

        def f_ch_pt_row_f32(a, as_r, w13, s13, w2, s2):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_r, s13.unsqueeze(1), None, False)
            g_, u_ = p.split(I, dim=-1)
            y = (F.silu(g_.float()) * u_.float()).to(torch.bfloat16)
            ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / FP8_MAX)).float()
            q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
            return torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, s2.unsqueeze(1), None, False)

        def f_bf16_g2(a, as_r, w13, s13, w2, s2):
            # Test just g2 per-channel vs scalar
            return torch.ops.hpu.fp8_gemm_v2(a[:, :, :I], False, w2, True, None, torch.bfloat16, as_r, s2.unsqueeze(1), None, False)

        m_g, _ = bench(f_ch_pt_glob, (a, w13, s13_ch, w2, s2_ch, s_glob))
        try:
            m_e, _ = bench(f_ch_pt_exp, (a, as_exp, w13, s13_ch, w2, s2_ch))
        except Exception as e:
            m_e = -1.0
            print(f"  per_exp failed: {str(e)[:100]}")
        try:
            m_r, _ = bench(f_ch_pt_row, (a, as_row, w13, s13_ch, w2, s2_ch))
        except Exception as e:
            m_r = -1.0
            print(f"  per_row failed: {str(e)[:100]}")
        try:
            m_rf, _ = bench(f_ch_pt_row_f32, (a, as_row, w13, s13_ch, w2, s2_ch))
        except Exception as e:
            m_rf = -1.0
        m_g2, _ = bench(f_bf16_g2, (a, as_row, w13, s13_ch, w2, s2_ch))
        print(f"  cap={cap:3d} (per_ch W!): pt_glob={m_g:.3f}ms (40L={m_g*40:.0f}) | "
              f"pt_exp={m_e:.3f}ms (40L={m_e*40:.0f}) | pt_row_bf={m_r:.3f}ms (40L={m_r*40:.0f}) | "
              f"pt_row_f32={m_rf:.3f}ms (40L={m_rf*40:.0f}) | g2_row_ch={m_g2:.3f}ms", flush=True)

    # Permute & unpermute cost at T=8192, cap=256 (65536 slots)
    x_f8 = torch.randint(-50, 50, (T + 1, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    grid = torch.randint(0, T, (E * 256,), device=dev, dtype=torch.long)
    e_out = torch.randn(E * 256 + 1, H, device=dev, dtype=torch.bfloat16)
    slot = torch.randint(0, E * 256, (T * K,), device=dev, dtype=torch.long)
    tw = torch.full((T, 1, K), 0.125, device=dev, dtype=torch.bfloat16)
    tw_f = torch.full((T, K), 0.125, device=dev, dtype=torch.float32)
    ids_i = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
    xs = torch.full((T, 1), 0.005, device=dev, dtype=torch.float32)
    mp, _ = bench(lambda x, g: x.index_select(0, g), (x_f8, grid))
    mu_pt, _ = bench(lambda e, s, w: torch.bmm(w, e.index_select(0, s).view(T, K, H)).view(T, H), (e_out, slot, tw))
    mu_tpc, _ = bench(lambda e, s, id_, w, xf, xs_, w13_, s13_, w2_, s2_: qtpc.moe_unpermute_reduce(
        e[:E * 256], s.to(torch.int32).view(T, K), id_, w, xf[:T], xs_, w13_, s13_, w2_, s2_, FP8_MAX),
        (e_out, slot, ids_i, tw_f, x_f8, xs, w13, s13_ch, w2, s2_ch))
    # Also weight gather of 128 tiles
    teid = torch.randint(0, E, (128,), device=dev, dtype=torch.long)
    mwg, _ = bench(lambda w1, w2_, idx: (w1.index_select(0, idx), w2_.index_select(0, idx)), (w13, w2, teid))
    print(f"  permute_f8(65K)={mp:.3f}ms | unperm_bmm={mu_pt:.3f}ms | unperm_tpc={mu_tpc:.3f}ms | w_gather(128)={mwg:.3f}ms", flush=True)

    # Also test pigeonhole with PyTorch silu (no tpc silu_quant) on T=8192? And check 160-tile ovf GEMM!
    a_ov = torch.randint(-50, 50, (160, 128, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w13_ov = w13[:160].contiguous()
    w2_ov = w2[:160].contiguous()
    s13_ov = s13_ch[:160].contiguous()
    s2_ov = s2_ch[:160].contiguous()
    def f_ov(a, w1, s1, w2_, s2_, sg):
        p = torch.ops.hpu.fp8_gemm_v2(a, False, w1, True, None, torch.bfloat16, sg, s1.unsqueeze(1), None, False)
        g_, u_ = p.split(I, dim=-1)
        y = F.silu(g_) * u_
        ys = ((y.abs().max() + 1e-8) * (1.0 / FP8_MAX)).float().reshape(1)
        q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
        return torch.ops.hpu.fp8_gemm_v2(q, False, w2_, True, None, torch.bfloat16, ys, s2_.unsqueeze(1), None, False)
    mov, _ = bench(f_ov, (a_ov, w13_ov, s13_ov, w2_ov, s2_ov, s_glob))
    print(f"  ovf_pass(160x128, pt_glob)={mov:.3f}ms", flush=True)


def test_fp8_sdpa(dev):
    print("\n=== B. hpu.fp8_sdpa_recomp_fwd schema, accuracy & speed ===", flush=True)
    print("  default schema:", torch.ops.hpu.fp8_sdpa_recomp_fwd.default._schema, flush=True)
    print("  scalar schema :", torch.ops.hpu.fp8_sdpa_recomp_fwd.scalar._schema, flush=True)
    L, Hq, Hkv, D = 8192, 16, 2, 256
    q_bf = torch.randn(1, Hq, 2048, D, device=dev, dtype=torch.bfloat16) * 0.5
    k_bf = torch.randn(1, Hkv, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    v_bf = torch.randn(1, Hkv, 8192, D, device=dev, dtype=torch.bfloat16) * 0.5
    bias = torch.where(torch.rand(1, 1, 2048, 8192, device=dev) < 0.25,
                       torch.zeros((), device=dev, dtype=torch.bfloat16),
                       torch.full((), -1e9, device=dev, dtype=torch.bfloat16))
    ref = FusedSDPA.apply(q_bf, k_bf, v_bf, bias, 0.0, False, D**-0.5, "fast", False)
    def quant_s(x):
        s = ((x.abs().max() + 1e-8) / FP8_MAX).float().reshape(1)
        return torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / s, False, False, torch.float8_e4m3fn)[0], s
    q8, qs = quant_s(q_bf)
    k8, ks = quant_s(k_bf)
    v8, vs = quant_s(v_bf)
    try:
        # Use FusedSDPA.apply or direct op
        s_s = torch.tensor([1.0], device=dev, dtype=torch.float32)
        d_s = torch.tensor([1.0 / 224.0], device=dev, dtype=torch.float32)
        inv_ds = torch.tensor([224.0], device=dev, dtype=torch.float32)
        out_t = torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
            q8, k8, v8, bias, 0.0, D**-0.5, False, False, "fast",
            qs, ks, vs, d_s, None, inv_ds, None, None, None, None, None, 0, "none", False)
        out = out_t[0]
        cos = F.cosine_similarity(ref.float().flatten(), out.float().flatten(), dim=0).item()
        print(f"  fp8_sdpa_recomp_fwd accuracy cos={cos:.6f}, dtype={out.dtype}", flush=True)

        for kv_len, qt in ((8192, 2048), (16384, 2048), (32768, 1024), (65536, 512)):
            qa = torch.randn(1, Hq, L, D, device=dev, dtype=torch.bfloat16) * 0.5
            ka = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
            va = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
            q8a, qsa = quant_s(qa); k8a, ksa = quant_s(ka); v8a, vsa = quant_s(va)
            ba = torch.zeros(1, 1, qt, kv_len, device=dev, dtype=torch.bfloat16)
            def run_fp8_r1(q_, k_, v_, b_, qs_, ks_, vs_, _qt=qt):
                outs = []
                for s in range(0, L, _qt):
                    outs.append(torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
                        q_[:, :, s:s + _qt], k_, v_, b_, 0.0, D**-0.5, False, False, "fast",
                        qs_, ks_, vs_, d_s, None, inv_ds, None, None, None, None, None, 0, "none", False)[0])
                return torch.cat(outs, dim=2)
            mf, _ = bench(run_fp8_r1, (q8a, k8a, v8a, ba, qsa, ksa, vsa), iters=5, warm=2)
            print(f"  FP8 masked kv={kv_len//1024:2d}K qt={qt:4d}: {mf:.2f}ms/L (10L={mf*10:.0f}ms)", flush=True)
            del qa, ka, va, q8a, k8a, v8a, ba

        # Sparse tile q_tile=256 (32 tiles/layer) BF16 vs FP8
        qt_bf = torch.randn(256, Hq, 1, D, device=dev, dtype=torch.bfloat16) * 0.5
        kt_bf = torch.randn(256, Hkv, 2052, D, device=dev, dtype=torch.bfloat16) * 0.5
        vt_bf = torch.randn(256, Hkv, 2052, D, device=dev, dtype=torch.bfloat16) * 0.5
        bt = torch.zeros(256, 1, 1, 2052, device=dev, dtype=torch.bfloat16)
        qt8, qts = quant_s(qt_bf); kt8, kts = quant_s(kt_bf); vt8, vts = quant_s(vt_bf)
        ms_bf, _ = bench(lambda q_, k_, v_, b_: FusedSDPA.apply(q_, k_, v_, b_, 0.0, False, D**-0.5, "fast", False),
                         (qt_bf, kt_bf, vt_bf, bt))
        ms_f8, _ = bench(lambda q_, k_, v_, b_, qs_, ks_, vs_: torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
            q_, k_, v_, b_, 0.0, D**-0.5, False, False, "fast",
            qs_, ks_, vs_, d_s, None, inv_ds, None, None, None, None, None, 0, "none", False)[0],
            (qt8, kt8, vt8, bt, qts, kts, vts))
        print(f"  sparse tile 256x2052 (x32=1L): BF16={ms_bf:.3f}ms (10L={ms_bf*320:.0f}ms) | FP8={ms_f8:.3f}ms (10L={ms_f8*320:.0f}ms)", flush=True)

        # Tile-union macro [64, 16, 16, u_tok] BF16 vs FP8
        for u_cap in (2048, 3072):
            u_tok = u_cap * 4
            M = 64 if u_cap <= 2048 else 32
            n_mac = 512 // M
            qu = torch.randn(M, Hq, 16, D, device=dev, dtype=torch.bfloat16) * 0.5
            ku = torch.randn(M, Hkv, u_tok, D, device=dev, dtype=torch.bfloat16) * 0.5
            vu = torch.randn(M, Hkv, u_tok, D, device=dev, dtype=torch.bfloat16) * 0.5
            bu = torch.zeros(M, 1, 16, u_tok, device=dev, dtype=torch.bfloat16)
            qu8, qus = quant_s(qu); ku8, kus = quant_s(ku); vu8, vus = quant_s(vu)
            mu_bf, _ = bench(lambda q_, k_, v_, b_: FusedSDPA.apply(q_, k_, v_, b_, 0.0, False, D**-0.5, "fast", False),
                             (qu, ku, vu, bu), iters=5, warm=2)
            mu_f8, _ = bench(lambda q_, k_, v_, b_, qs_, ks_, vs_: torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
                q_, k_, v_, b_, 0.0, D**-0.5, False, False, "fast",
                qs_, ks_, vs_, d_s, None, inv_ds, None, None, None, None, None, 0, "none", False)[0],
                (qu8, ku8, vu8, bu, qus, kus, vus), iters=5, warm=2)
            print(f"  tile_union tq=16 u_cap={u_cap} (M={M} x{n_mac}=1L): BF16={mu_bf*n_mac:.2f}ms/L (10L={mu_bf*n_mac*10:.0f}) | "
                  f"FP8={mu_f8*n_mac:.2f}ms/L (10L={mu_f8*n_mac*10:.0f})", flush=True)
            del qu, ku, vu, bu, qu8, ku8, vu8
    except Exception as e:
        print(f"  fp8_sdpa failed: {type(e).__name__}: {e}", flush=True)


def test_indexer_pt(dev):
    print("\n=== C. QSA Indexer: PyTorch topk vs chunk sizes ===", flush=True)
    L, H, D, G = 8192, 4, 128, 8192
    q = torch.randn(1, L * H, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, G, D, device=dev, dtype=torch.bfloat16)
    summed = F.relu(torch.bmm(q, k.transpose(1, 2)).view(1, L, H, G)).sum(dim=2)
    mtk, _ = bench(lambda s: torch.topk(s, 512, dim=-1, sorted=False), (summed,), iters=6, warm=2)
    mcomb, _ = bench(lambda q_, k_: torch.topk(F.relu(torch.bmm(q_, k_.transpose(1, 2)).view(1, L, H, G)).sum(dim=2), 512, dim=-1, sorted=False),
                     (q, k), iters=6, warm=2)
    # Also test G=16384 (4 chunks at 256K = 40x)
    k16 = torch.randn(1, 16384, D, device=dev, dtype=torch.bfloat16)
    mrs16, _ = bench(lambda q_, k_: F.relu(torch.bmm(q_, k_.transpose(1, 2)).view(1, L, H, 16384)).sum(dim=2),
                     (q, k16), iters=6, warm=2)
    # Also FP8 bmm -> relu -> sum
    q8 = q.clamp(-200, 200).to(torch.float8_e4m3fn)
    k8 = k.clamp(-200, 200).to(torch.float8_e4m3fn)
    sc = torch.tensor([0.05], device=dev, dtype=torch.float32)
    mrs_f8, _ = bench(lambda q_, k_, s_: F.relu(torch.ops.hpu.fp8_gemm_v2(q_, False, k_, True, None, torch.bfloat16, s_, s_, None, False).view(1, L, H, G)).sum(dim=2),
                      (q8, k8, sc), iters=6, warm=2)
    print(f"  pt topk(8192->512, BF16, unsorted): {mtk:.3f}ms (80x={mtk*80:.1f}ms)", flush=True)
    print(f"  bmm+relu+sum+pt_topk(8192->512)   : {mcomb:.3f}ms (80x={mcomb*80:.1f}ms)", flush=True)
    print(f"  bmm+relu+sum G=16384 (40x=256K)   : {mrs16:.3f}ms (40x={mrs16*40:.1f}ms)", flush=True)
    print(f"  fp8_gemm+relu+sum G=8192 (80x)    : {mrs_f8:.3f}ms (80x={mrs_f8*80:.1f}ms)", flush=True)


def test_hc_pt(dev):
    print("\n=== D. HC pure PyTorch SRAM-bundled vs TPC-C (T=8192, x81) ===", flush=True)
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    T = 8192
    h = torch.randn(T, 8192, device=dev, dtype=torch.bfloat16)
    po = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)
    pi = torch.ones(T, 4, device=dev, dtype=torch.bfloat16)
    wp1 = torch.ones(1, 4, 2048, device=dev, dtype=torch.float32)
    wp1_f = wp1.reshape(-1).contiguous()
    wp1_bf = wp1.to(torch.bfloat16)
    wd260 = torch.randn(260, 8192, device=dev, dtype=torch.bfloat16)
    wd256 = torch.randn(256, 8192, device=dev, dtype=torch.bfloat16)
    wd4 = torch.randn(4, 8192, device=dev, dtype=torch.bfloat16)
    wu = torch.randn(8192, 256, device=dev, dtype=torch.bfloat16)

    def hc_tpc(h, po, pi, wf, wd, wu):
        ho, xn = qtpc.hc_combine_rmsnorm(h, po, pi, wf, 1, 1, 1e-6)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = qtpc.hc_gate_mix(up, xn)
        return ho, mx, inj

    def hc_pt_all(h, po, pi, w, wd, wu):
        xg = h.view(T, 4, 2048) + po.view(T, 1, 2048) * pi.view(T, 4, 1)
        xf = xg.float()
        xn_g = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * w).to(torch.bfloat16)
        xn = xn_g.view(T, 8192)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn_g).mean(dim=1)
        return xg.view(T, 8192), mx, inj

    def hc_pt_up_only(h, po, pi, wf, wd, wu):
        ho, xn = qtpc.hc_combine_rmsnorm(h, po, pi, wf, 1, 1, 1e-6)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn.view(T, 4, 2048)).mean(dim=1)
        return ho, mx, inj

    def hc_pt_all_256(h, po, pi, w, w256, w4, wu):
        xg = h.view(T, 4, 2048) + po.view(T, 1, 2048) * pi.view(T, 4, 1)
        xf = xg.float()
        xn_g = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * w).to(torch.bfloat16)
        xn = xn_g.view(T, 8192)
        dn = F.silu(F.linear(xn, w256))
        inj = 2.0 * torch.sigmoid(F.linear(xn, w4))
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn_g).mean(dim=1)
        return xg.view(T, 8192), mx, inj

    mt, _ = bench(hc_tpc, (h, po, pi, wp1_f, wd260, wu))
    mp, _ = bench(hc_pt_all, (h, po, pi, wp1, wd260, wu))
    mu, _ = bench(hc_pt_up_only, (h, po, pi, wp1_f, wd260, wu))
    mp2, _ = bench(hc_pt_all_256, (h, po, pi, wp1, wd256, wd4, wu))
    print(f"  HC full (x81): tpc={mt:.3f}ms ({mt*81:.1f}) | pt_all={mp:.3f}ms ({mp*81:.1f}) | "
          f"tpc_norm+pt_gmix={mu:.3f}ms ({mu*81:.1f}) | pt_all_256+4={mp2:.3f}ms ({mp2*81:.1f})", flush=True)


def test_gdn_stages(dev):
    print("\n=== E. GDN Prefill core optimization candidates (T=8192, H=16, HV=32, D=128, 30L) ===", flush=True)
    from vllm_gaudi.ops.hpu_gdn_pytorch import _hpu_chunk_gdr_euler6_fp32st, _l2norm_fp32_rsqrt, _rec2x2_inv_unit_tril_fp32

    q = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 8192, 32, 128, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.2
    beta = torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.3
    st0 = torch.zeros(1, 32, 128, 128, device=dev, dtype=torch.bfloat16)

    def gdn_opt(q, k, v, g, beta, st0, tc=128, use_scan=False):
        B, T, H, Kdim = q.shape
        HV, Vdim = 32, 128
        S = 1
        num_chunks = T // tc
        # L2 norm on 16 heads BEFORE repeat!
        q16 = _l2norm_fp32_rsqrt(q).to(torch.bfloat16).reshape(S, num_chunks, tc, H, Kdim).permute(0, 1, 3, 2, 4)
        k16 = _l2norm_fp32_rsqrt(k).to(torch.bfloat16).reshape(S, num_chunks, tc, H, Kdim).permute(0, 1, 3, 2, 4)
        vh = v.reshape(S, num_chunks, tc, HV, Vdim).permute(0, 1, 3, 2, 4)
        gh = g.reshape(S, num_chunks, tc, HV).permute(0, 1, 3, 2)
        bh = beta.reshape(S, num_chunks, tc, HV).permute(0, 1, 3, 2)

        # kk & qk on 16 heads (2x less!)
        kk16 = torch.matmul(k16, k16.transpose(-1, -2)).to(torch.float32)
        qk16 = torch.matmul(q16, k16.transpose(-1, -2))
        kk = kk16.repeat_interleave(2, dim=2)
        qk = qk16.repeat_interleave(2, dim=2)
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
        if not use_scan:
            # Batch ALL output matmuls outside the recurrence!
            sts = []
            for ci in range(num_chunks):
                st_bf = st.to(torch.bfloat16)
                sts.append(st_bf)
                st = alpha_f[:, ci] * st - torch.matmul(R_t[:, ci], st_bf).float() + N_t[:, ci].float()
            all_st = torch.stack(sts, dim=1)
            out = core + torch.matmul(C_h, all_st)
        else:
            # Exact log2(C) Blelloch/Hillis-Steele parallel affine scan in BF16 MME + FP32 add!
            eye_k = torch.eye(Kdim, device=dev, dtype=torch.float32).view(1, 1, 1, Kdim, Kdim)
            M = alpha_f * eye_k - R_t.float()  # [S, C, H, K, K]
            P = N_t.float()                    # [S, C, H, K, V]
            step = 1
            while step < num_chunks:
                M_hi = M[:, step:].to(torch.bfloat16)
                M_lo = M[:, :-step].to(torch.bfloat16)
                P_lo = P[:, :-step].to(torch.bfloat16)
                M_new = torch.matmul(M_hi, M_lo).float()
                P_new = P[:, step:] + torch.matmul(M_hi, P_lo).float()
                M = torch.cat([M[:, :step], M_new], dim=1)
                P = torch.cat([P[:, :step], P_new], dim=1)
                step <<= 1
            # State AFTER chunk ci is M[:, ci] @ st0 + P[:, ci]
            st0_bf = st.to(torch.bfloat16).unsqueeze(1).expand(S, num_chunks, HV, Kdim, Vdim)
            after = torch.matmul(M.to(torch.bfloat16), st0_bf).float() + P
            all_st = torch.cat([st.unsqueeze(1), after[:, :-1]], dim=1).to(torch.bfloat16)
            st = after[:, -1]
            out = core + torch.matmul(C_h, all_st)
        return out.permute(0, 1, 3, 2, 4).reshape(B, T, HV, Vdim).to(torch.bfloat16), st.to(torch.bfloat16).transpose(-1, -2)

    m0, (o0, s0) = bench(lambda q, k, v, g, b, s: _hpu_chunk_gdr_euler6_fp32st(q, k, v, g, b, None, s, True, 128, 1, 8192, True),
                         (q, k, v, g, beta, st0))
    m1, (o1, s1) = bench(lambda q, k, v, g, b, s: gdn_opt(q, k, v, g, b, s, 128, False), (q, k, v, g, beta, st0))
    m2, (o2, s2) = bench(lambda q, k, v, g, b, s: gdn_opt(q, k, v, g, b, s, 128, True), (q, k, v, g, beta, st0))
    m3, (o3, s3) = bench(lambda q, k, v, g, b, s: gdn_opt(q, k, v, g, b, s, 256, False), (q, k, v, g, beta, st0))
    m4, (o4, s4) = bench(lambda q, k, v, g, b, s: gdn_opt(q, k, v, g, b, s, 256, True), (q, k, v, g, beta, st0))
    for name, ms, o, s in [("base_128", m0, o0, s0), ("16H+batchOut_128", m1, o1, s1),
                           ("16H+parScan_128", m2, o2, s2), ("16H+batchOut_256", m3, o3, s3),
                           ("16H+parScan_256", m4, o4, s4)]:
        co = F.cosine_similarity(o0.float().flatten(), o.float().flatten(), dim=0).item()
        cs = F.cosine_similarity(s0.float().flatten(), s.float().flatten(), dim=0).item()
        print(f"  {name:18s}: {ms:.3f}ms/L (30L={ms*30:.1f}ms) | o_cos={co:.6f} s_cos={cs:.6f}", flush=True)


if __name__ == "__main__":
    dev = torch.device("hpu")
    test_moe(dev)
    test_fp8_sdpa(dev)
    test_indexer_pt(dev)
    test_hc_pt(dev)
    test_gdn_stages(dev)
