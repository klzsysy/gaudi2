#!/usr/bin/env python3
"""Comprehensive Gaudi2 prefill component microbenchmark for Qwen4-35B-A3B.

Measures every major prefill bottleneck at T=8192 (and MoE at T=16384) against
Gaudi2 HL-225 theoretical roofline (FP8 MME 865 TF, BF16 MME 432 TF, HBM 2.45 TB/s).
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels import FusedSDPA

FP8_MAX = 224.0


def bench(fn, args=(), iters=10, warm=3, compile_it=True):
    f = torch.compile(fn, backend="hpu_backend", dynamic=False) if compile_it else fn
    for _ in range(warm):
        out = f(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0, out


def sec_ops():
    print("\n=== Available HPU MoE & SDPA overloads ===", flush=True)
    for name in ("mixture_of_experts", "sdpa_recomp_fwd", "fp8_sdpa_recomp_fwd",
                 "sdpa_fwd", "fp8_sdpa_fwd", "fp8_gemm_v2", "batch_gemm"):
        op = getattr(torch.ops.hpu, name, None)
        if op is not None:
            print(f"  hpu.{name}: {op.overloads()}", flush=True)


def sec_moe(dev):
    print("\n=== 1. MoE FP8 GEMM & Routing (E=256, H=2048, I=512, K=8, 40 layers) ===", flush=True)
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc
    from vllm_gaudi.ops.hpu_moe_combine import pigeonhole_batched_gaudi2_fp8_moe

    E, H, I, K = 256, 2048, 512, 8
    w13 = torch.randint(-100, 100, (E, 2 * I, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w2 = torch.randint(-100, 100, (E, H, I), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    s13_ch = torch.full((E, 2 * I), 0.01, device=dev, dtype=torch.float32)
    s2_ch = torch.full((E, H), 0.01, device=dev, dtype=torch.float32)
    s13_ex = torch.full((E, 1, 1), 0.01, device=dev, dtype=torch.float32)
    s2_ex = torch.full((E, 1, 1), 0.01, device=dev, dtype=torch.float32)
    s_glob = torch.tensor([0.01], device=dev, dtype=torch.float32)

    for cap in (256, 320, 384, 512):
        a = torch.randint(-50, 50, (E, cap, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
        a_s_row = torch.full((E, cap, 1), 0.01, device=dev, dtype=torch.float32)
        act = torch.randint(-50, 50, (E, cap, I), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
        act_s_row = torch.full((E, cap, 1), 0.01, device=dev, dtype=torch.float32)
        fl1 = E * cap * 2 * H * 2 * I
        fl2 = E * cap * 2 * I * H
        fl = fl1 + fl2

        def f_ch(a, as_, w13, s13, w2, s2):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_, s13.unsqueeze(1), None, False)
            q, qs = qtpc.moe_silu_mul_quant(p.view(E * cap, 2 * I), FP8_MAX)
            return torch.ops.hpu.fp8_gemm_v2(q.view(E, cap, I), False, w2, True, None, torch.bfloat16, qs.view(E, cap, 1), s2.unsqueeze(1), None, False)

        def f_ex(a, as_, w13, s13, w2, s2):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_, s13, None, False)
            q, qs = qtpc.moe_silu_mul_quant(p.view(E * cap, 2 * I), FP8_MAX)
            return torch.ops.hpu.fp8_gemm_v2(q.view(E, cap, I), False, w2, True, None, torch.bfloat16, qs.view(E, cap, 1), s2, None, False)

        def f_gl(a, w13, w2, sg):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, sg, sg, None, False)
            q, qs = qtpc.moe_silu_mul_quant(p.view(E * cap, 2 * I), FP8_MAX)
            return torch.ops.hpu.fp8_gemm_v2(q.view(E, cap, I), False, w2, True, None, torch.bfloat16, qs.view(E, cap, 1), sg, None, False)

        def f_gl_both(a, w13, w2, sg):
            p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, sg, sg, None, False)
            g_, u_ = p.split(I, dim=-1)
            y = F.silu(g_) * u_
            ys = ((y.abs().max() + 1e-8) * (1.0 / FP8_MAX)).float().reshape(1)
            q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
            return torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, sg, None, False)

        def f_raw_g1_gl(a, w13, sg):
            return torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, sg, sg, None, False)

        def f_raw_g1_ch(a, as_, w13, s13):
            return torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, as_, s13.unsqueeze(1), None, False)

        m_ch, _ = bench(f_ch, (a, a_s_row, w13, s13_ch, w2, s2_ch), iters=8, warm=2)
        m_ex, _ = bench(f_ex, (a, a_s_row, w13, s13_ex, w2, s2_ex), iters=8, warm=2)
        m_gl, _ = bench(f_gl, (a, w13, w2, s_glob), iters=8, warm=2)
        m_gb, _ = bench(f_gl_both, (a, w13, w2, s_glob), iters=8, warm=2)
        mg1_gl, _ = bench(f_raw_g1_gl, (a, w13, s_glob), iters=8, warm=2)
        mg1_ch, _ = bench(f_raw_g1_ch, (a, a_s_row, w13, s13_ch), iters=8, warm=2)
        print(f"  cap={cap:3d} (full 256E): per_ch={m_ch:.3f}ms ({fl/m_ch/1e9:.0f}TF, 40L={m_ch*40:.0f}ms) | "
              f"per_ex={m_ex:.3f}ms | glob_b={m_gl:.3f}ms | glob_ab={m_gb:.3f}ms ({fl/m_gb/1e9:.0f}TF, 40L={m_gb*40:.0f}ms) | "
              f"g1_ch={mg1_ch:.3f}ms g1_gl={mg1_gl:.3f}ms ({fl1/mg1_gl/1e9:.0f}TF)", flush=True)

    # Pigeonhole at T=8192
    T = 8192
    x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    p = (torch.arange(E).float() + 1).pow(-0.42)
    p /= p.sum()
    ids = torch.multinomial(p.expand(T, E), K, replacement=False, generator=g).to(dev)
    tw = torch.full((T, K), 0.125, device=dev, dtype=torch.bfloat16)
    mp, _ = bench(lambda x, ids, tw: pigeonhole_batched_gaudi2_fp8_moe(w13, s13_ch, w2, s2_ch, x, ids, tw),
                  (x, ids, tw), iters=6, warm=2)
    print(f"  pigeonhole T=8192: {mp:.3f}ms/L (40L={mp*40:.0f}ms)", flush=True)

    # Measure Habana mixture_of_experts scalar-scale overload if available
    w13_l = tuple(w13[i] for i in range(E))
    w2_l = tuple(w2[i] for i in range(E))
    s13_sc = tuple(torch.tensor(0.01, device=dev, dtype=torch.float32) for _ in range(E))
    s2_sc = tuple(torch.tensor(0.01, device=dev, dtype=torch.float32) for _ in range(E))
    x_f8 = torch.randint(-50, 50, (T, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    xs_row = torch.full((T, 1), 0.01, device=dev, dtype=torch.float32)
    xs_sc = torch.tensor(0.01, device=dev, dtype=torch.float32)
    try:
        def f_hab_sc(xf, id_, w_):
            return torch.ops.hpu.mixture_of_experts.fp8_fused_weights(
                hidden_states=xf, expert_routing_table=id_.to(torch.int64),
                router_weights=w_, w12=w13_l, w3=w2_l,
                d_scale_hidden_states=xs_sc, d_scale_intermediate_hidden_states=s13_sc,
                d_scale_w12=s13_sc, d_scale_w3=s2_sc,
                permuted_weights=True, activation="silu",
                experts_min=0, experts_max=E - 1, total_experts=E)
        mhs, _ = bench(f_hab_sc, (x_f8, ids, tw), iters=6, warm=2)
        print(f"  habana.fp8_fused_weights (static scalar) T=8192: {mhs:.3f}ms/L (40L={mhs*40:.0f}ms)", flush=True)
    except Exception as e:
        print(f"  habana.fp8_fused_weights: {type(e).__name__}: {str(e)[:120]}", flush=True)
    try:
        def f_hab_dyn_sc(xf, id_, w_):
            return torch.ops.hpu.mixture_of_experts.fp8_fused_weights_dynamic(
                hidden_states=xf, expert_routing_table=id_.to(torch.int64),
                router_weights=w_, w12=w13_l, w3=w2_l,
                d_scale_hidden_states=xs_row,
                d_scale_w12=s13_sc, d_scale_w3=s2_sc,
                permuted_weights=True, activation="silu",
                experts_min=0, experts_max=E - 1, total_experts=E)
        mhds, _ = bench(f_hab_dyn_sc, (x_f8, ids, tw), iters=6, warm=2)
        print(f"  habana.fp8_fused_weights_dynamic (scalar w) T=8192: {mhds:.3f}ms/L (40L={mhds*40:.0f}ms)", flush=True)
    except Exception as e:
        print(f"  habana.fp8_fused_weights_dynamic (scalar w): {type(e).__name__}: {str(e)[:120]}", flush=True)
    # Test non-permuted? Or T=16384!
    del x, w13, w2


def sec_indexer(dev):
    print("\n=== 2. QSA Indexer 1 chunk (T=8192, H=4, D=128, n_grps=8192 = 256 blks; 256K = 8 chunks x 10L = 80x) ===", flush=True)
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    L, H, D, G = 8192, 4, 128, 8192
    q_bf = torch.randn(1, L * H, D, device=dev, dtype=torch.bfloat16)
    k_bf = torch.randn(1, G, D, device=dev, dtype=torch.bfloat16)
    q_f8 = q_bf.clamp(-200, 200).to(torch.float8_e4m3fn)
    k_f8 = k_bf.clamp(-200, 200).to(torch.float8_e4m3fn)
    sc = torch.tensor([0.05], device=dev, dtype=torch.float32)
    vis = torch.full((1, L), 65536, device=dev, dtype=torch.int32)
    g_start = torch.tensor([8192], device=dev, dtype=torch.int32)
    ps = torch.rand(1, L, 512, device=dev, dtype=torch.float32)
    pg = torch.arange(512, device=dev, dtype=torch.int32).view(1, 1, 512).expand(1, L, 512).contiguous()

    mbmm, logits = bench(lambda q, k: torch.bmm(q, k.transpose(1, 2)).view(1, L, H, G), (q_bf, k_bf), iters=8, warm=2)
    mfp8_bf, _ = bench(lambda q, k, s: torch.ops.hpu.fp8_gemm_v2(q, False, k, True, None, torch.bfloat16, s, s, None, False).view(1, L, H, G),
                       (q_f8, k_f8, sc), iters=8, warm=2)
    mfp8_f8, _ = bench(lambda q, k, s: torch.ops.hpu.fp8_gemm_v2(q, False, k, True, None, torch.float8_e4m3fn, s, s, None, False),
                       (q_f8, k_f8, sc), iters=8, warm=2)
    mtpc0, _ = bench(lambda lg, v, gs, ps_, pg_: qtpc.qsa_prefill_score_topk(lg, v, gs, ps_, pg_, 0),
                     (logits, vis, g_start, ps[:, :1], pg[:, :1]), iters=8, warm=2)
    mtpc1, _ = bench(lambda lg, v, gs, ps_, pg_: qtpc.qsa_prefill_score_topk(lg, v, gs, ps_, pg_, 1),
                     (logits, vis, g_start, ps, pg), iters=8, warm=2)
    m_comb, _ = bench(lambda q, k, v, gs, ps_, pg_: qtpc.qsa_prefill_score_topk(
                          torch.bmm(q, k.transpose(1, 2)).view(1, L, H, G), v, gs, ps_, pg_, 1),
                      (q_bf, k_bf, vis, g_start, ps, pg), iters=8, warm=2)
    m_relu_sum, _ = bench(lambda q, k: F.relu(torch.bmm(q, k.transpose(1, 2)).view(1, L, H, G)).sum(dim=2),
                          (q_bf, k_bf), iters=8, warm=2)
    fl = 2 * L * H * G * D
    print(f"  bmm BF16->BF16       : {mbmm:.3f} ms ({fl/mbmm/1e9:.0f}TF, 80x={mbmm*80:.1f}ms)", flush=True)
    print(f"  fp8_gemm FP8->BF16   : {mfp8_bf:.3f} ms ({fl/mfp8_bf/1e9:.0f}TF, 80x={mfp8_bf*80:.1f}ms)", flush=True)
    print(f"  fp8_gemm FP8->FP8    : {mfp8_f8:.3f} ms ({fl/mfp8_f8/1e9:.0f}TF, 80x={mfp8_f8*80:.1f}ms)", flush=True)
    print(f"  bmm + relu + sum(dim2): {m_relu_sum:.3f} ms (80x={m_relu_sum*80:.1f}ms) [checks MME-TPC SRAM fusion!]", flush=True)
    print(f"  tpc topk first (no p): {mtpc0:.3f} ms (80x={mtpc0*80:.1f}ms)", flush=True)
    print(f"  tpc topk merge (prev): {mtpc1:.3f} ms (80x={mtpc1*80:.1f}ms)", flush=True)
    print(f"  bmm + tpc merge fused: {m_comb:.3f} ms (80x={m_comb*80:.1f}ms)", flush=True)
    del logits


def sec_qsa_attn(dev):
    print("\n=== 3. QSA Attention: Regime-1 Dense/Masked FusedSDPA (T=8192, Hq=16, Hkv=2, D=256, 10L) ===", flush=True)
    L, Hq, Hkv, D = 8192, 16, 2, 256
    q = torch.randn(1, Hq, L, D, device=dev, dtype=torch.bfloat16)
    for kv_len, qt in ((8192, 2048), (16384, 2048), (32768, 1024), (65536, 512)):
        k = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16)
        bias = torch.zeros(1, 1, qt, kv_len, device=dev, dtype=torch.bfloat16)

        def f_r1(q, k, v, b, _qt=qt):
            outs = []
            for s in range(0, L, _qt):
                outs.append(FusedSDPA.apply(q[:, :, s:s + _qt], k, v, b, 0.0, False, D**-0.5, "fast", False))
            return torch.cat(outs, dim=2)

        def f_dense_nocausal(q, k, v):
            return FusedSDPA.apply(q, k, v, None, 0.0, False, D**-0.5, "fast", False)

        m_r1, _ = bench(f_r1, (q, k, v, bias), iters=5, warm=2)
        m_nc, _ = bench(f_dense_nocausal, (q, k, v), iters=5, warm=2)
        fl = 4 * L * Hq * kv_len * D
        print(f"  kv={kv_len//1024:2d}K qt={qt:4d}: masked_fsdpa={m_r1:.2f}ms/L (10L={m_r1*10:.0f}ms, {fl/m_r1/1e9:.0f}TF) | "
              f"unmasked={m_nc:.2f}ms/L (10L={m_nc*10:.0f}ms, {fl/m_nc/1e9:.0f}TF)", flush=True)
        del k, v, bias

    # Also test sparse tile gather vs SDPA at q_tile=256 (32 tiles per layer -> 8192)
    kc = torch.randn(65536, 4, Hkv, D, device=dev, dtype=torch.bfloat16)  # 256K ctx groups
    vc = torch.randn(65536, 4, Hkv, D, device=dev, dtype=torch.bfloat16)
    gids = torch.randint(0, 65536, (256 * 513,), device=dev, dtype=torch.long)
    mg_bf, _ = bench(lambda kc, vc, g: (kc.index_select(0, g), vc.index_select(0, g)), (kc, vc, gids), iters=8, warm=2)
    kc8 = kc.clamp(-200, 200).to(torch.float8_e4m3fn)
    vc8 = vc.clamp(-200, 200).to(torch.float8_e4m3fn)
    mg_f8, _ = bench(lambda kc, vc, g: (kc.index_select(0, g), vc.index_select(0, g)), (kc8, vc8, gids), iters=8, warm=2)
    print(f"  per-tok gather 256q x 513g (x32=1L, x320=10L): BF16={mg_bf:.3f}ms (1L={mg_bf*32:.1f}ms, 10L={mg_bf*320:.0f}ms) | "
          f"FP8={mg_f8:.3f}ms (1L={mg_f8*32:.1f}ms, 10L={mg_f8*320:.0f}ms)", flush=True)


def sec_fixed(dev):
    print("\n=== 4. Fixed per-chunk modules (T=8192) ===", flush=True)
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    T = 8192
    # HC (81x)
    h = torch.randn(T, 8192, device=dev, dtype=torch.bfloat16)
    po = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)
    pi = torch.ones(T, 4, device=dev, dtype=torch.bfloat16)
    wp1 = torch.ones(8192, device=dev, dtype=torch.float32)
    wd260 = torch.randn(260, 8192, device=dev, dtype=torch.bfloat16)
    wd256 = torch.randn(256, 8192, device=dev, dtype=torch.bfloat16)
    wd4 = torch.randn(4, 8192, device=dev, dtype=torch.bfloat16)
    wd384 = torch.randn(384, 8192, device=dev, dtype=torch.bfloat16)
    wd256_f8 = wd256.clamp(-200, 200).to(torch.float8_e4m3fn)
    wu = torch.randn(8192, 256, device=dev, dtype=torch.bfloat16)
    wu_f8 = wu.clamp(-200, 200).to(torch.float8_e4m3fn)
    sc = torch.tensor([0.05], device=dev, dtype=torch.float32)
    dn = torch.randn(T, 256, device=dev, dtype=torch.bfloat16)

    m_hcn, (_, xn) = bench(lambda h, po, pi, w: qtpc.hc_combine_rmsnorm(h, po, pi, w, 1, 1, 1e-6), (h, po, pi, wp1), iters=10, warm=3)
    m_d260, _ = bench(lambda x, w: F.linear(x, w), (xn, wd260), iters=10, warm=3)
    m_d256, _ = bench(lambda x, w: F.linear(x, w), (xn, wd256), iters=10, warm=3)
    m_d384, _ = bench(lambda x, w: F.linear(x, w), (xn, wd384), iters=10, warm=3)
    m_d256s, _ = bench(lambda x, w1, w2: (F.linear(x, w1), F.linear(x, w2)), (xn, wd256, wd4), iters=10, warm=3)
    m_df8, _ = bench(lambda x, w, s: torch.ops.hpu.fp8_gemm_v2(
        torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / ((x.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1), False, False, torch.float8_e4m3fn)[0],
        False, w, True, None, torch.bfloat16, s, s, None, False), (xn, wd256_f8, sc), iters=10, warm=3)
    m_up, up = bench(lambda d, w: F.linear(d, w), (dn, wu), iters=10, warm=3)
    m_upf8, _ = bench(lambda d, w, s: torch.ops.hpu.fp8_gemm_v2(
        torch.ops.hpu.cast_to_fp8_v2(d, 1.0 / ((d.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1), False, False, torch.float8_e4m3fn)[0],
        False, w, True, None, torch.bfloat16, s, s, None, False), (dn, wu_f8, sc), iters=10, warm=3)
    m_hcg, _ = bench(lambda u, x: qtpc.hc_gate_mix(u, x), (up, xn), iters=10, warm=3)
    print(f"  HC (x81): norm={m_hcn:.3f}ms ({m_hcn*81:.1f}) | down260={m_d260:.3f} ({m_d260*81:.1f}) "
          f"down256={m_d256:.3f} ({m_d256*81:.1f}) down384={m_d384:.3f} down256+4={m_d256s:.3f} down_fp8={m_df8:.3f} ({m_df8*81:.1f}) | "
          f"up_bf={m_up:.3f} ({m_up*81:.1f}) up_fp8={m_upf8:.3f} ({m_upf8*81:.1f}) | gmix={m_hcg:.3f} ({m_hcg*81:.1f})", flush=True)

    # GDN out_proj & QSA o_proj [8192, 4096 -> 2048] (40x total)
    a4 = torch.randn(T, 4096, device=dev, dtype=torch.bfloat16)
    wo = torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16)
    wo8 = wo.clamp(-200, 200).to(torch.float8_e4m3fn)
    m_obf, _ = bench(lambda x, w: F.linear(x, w), (a4, wo), iters=10, warm=3)
    m_of8, _ = bench(lambda x, w, s: torch.ops.hpu.fp8_gemm_v2(
        torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / ((x.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1), False, False, torch.float8_e4m3fn)[0],
        False, w, True, None, torch.bfloat16, s, s, None, False), (a4, wo8, sc), iters=10, warm=3)
    print(f"  out_proj [8192,4096->2048] (x40): BF16={m_obf:.3f}ms ({m_obf*40:.1f}) | scalar_FP8={m_of8:.3f}ms ({m_of8*40:.1f})", flush=True)

    # MoE router [8192, 2048 -> 1281 vs 1280 vs 1408] + softmax/topk vs TPC (40x)
    x2 = torch.randn(T, 2048, device=dev, dtype=torch.bfloat16)
    w1281 = torch.randn(1281, 2048, device=dev, dtype=torch.bfloat16)
    w1280 = torch.randn(1280, 2048, device=dev, dtype=torch.bfloat16)
    w1280_f8 = w1280.clamp(-200, 200).to(torch.float8_e4m3fn)
    rl = torch.randn(T, 256, device=dev, dtype=torch.bfloat16)
    m_r1281, _ = bench(lambda x, w: F.linear(x, w), (x2, w1281), iters=10, warm=3)
    m_r1280, _ = bench(lambda x, w: F.linear(x, w), (x2, w1280), iters=10, warm=3)
    m_r1280f8, _ = bench(lambda x, w, s: torch.ops.hpu.fp8_gemm_v2(
        torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / ((x.abs().max() + 1e-8) * (1.0 / 224.0)).float().reshape(1), False, False, torch.float8_e4m3fn)[0],
        False, w, True, None, torch.bfloat16, s, s, None, False), (x2, w1280_f8, sc), iters=10, warm=3)
    m_tk_pt, _ = bench(lambda r: torch.topk(F.softmax(r.float(), dim=-1), k=8, dim=-1), (rl,), iters=10, warm=3)
    m_tk_tpc, _ = bench(lambda r: qtpc.moe_router_topk(r, 8, 1), (rl,), iters=10, warm=3)
    print(f"  MoE router (x40): lin1281={m_r1281:.3f}ms ({m_r1281*40:.1f}) lin1280={m_r1280:.3f}ms ({m_r1280*40:.1f}) "
          f"lin1280_fp8={m_r1280f8:.3f}ms ({m_r1280f8*40:.1f}) | topk_pt={m_tk_pt:.3f} ({m_tk_pt*40:.1f}) topk_tpc={m_tk_tpc:.3f} ({m_tk_tpc*40:.1f})", flush=True)


def sec_gdn(dev):
    print("\n=== 5. GDN Prefill core (T=8192, H=16, HV=32, D=128, 30L) ===", flush=True)
    from vllm_gaudi.ops.hpu_gdn_pytorch import _hpu_chunk_gdr_euler6_fp32st
    q = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, 8192, 32, 128, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.5
    beta = torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.5
    st0 = torch.zeros(1, 32, 128, 128, device=dev, dtype=torch.bfloat16)
    m_base, _ = bench(lambda q, k, v, g, b, s: _hpu_chunk_gdr_euler6_fp32st(q, k, v, g, b, None, s, True, 128, 1, 8192, True),
                      (q, k, v, g, beta, st0), iters=8, warm=2)
    print(f"  GDN core baseline tc=128: {m_base:.3f}ms/L (30L={m_base*30:.1f}ms)", flush=True)

    # Row-major conv1d vs transpose conv1d
    x = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    st_c = torch.zeros(3, 8192, device=dev, dtype=torch.bfloat16)
    w_c = torch.randn(4, 8192, device=dev, dtype=torch.bfloat16)
    def conv_rm(x, st, w):
        xi = torch.cat([st, x], dim=0)
        y = xi[0:8192] * w[0] + xi[1:8193] * w[1] + xi[2:8194] * w[2] + xi[3:8195] * w[3]
        return F.silu(y)
    m_crm, _ = bench(conv_rm, (x, st_c, w_c), iters=10, warm=3)
    print(f"  GDN row-major PyTorch conv+silu: {m_crm:.3f}ms/L (30L={m_crm*30:.1f}ms)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default="ops,moe,idx,qsa,fixed,gdn")
    args = ap.parse_args()
    dev = torch.device("hpu")
    secs = set(args.sections.split(","))
    if "ops" in secs:
        sec_ops()
    if "moe" in secs:
        sec_moe(dev)
    if "idx" in secs:
        sec_indexer(dev)
    if "qsa" in secs:
        sec_qsa_attn(dev)
    if "fixed" in secs:
        sec_fixed(dev)
    if "gdn" in secs:
        sec_gdn(dev)


if __name__ == "__main__":
    main()
