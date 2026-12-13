#!/usr/bin/env python3
"""Fine-grained sub-stage latency breakdown on Gaudi2 for the top 4 Prefill bottlenecks:
  1. MoE _sort_pigeonhole_gaudi2_fp8_moe (4.20 ms/L -> where does every 0.1 ms go?)
  2. GDN _hpu_chunk_gdr_euler6_fp32st (3.64 ms/L -> exact 6-stage split)
  3. QSA Indexer G=16384 (5.65 ms/chunk -> unpack vs bmm vs vec_mask vs TPC topk @ varying hit rates)
  4. QSA Tile-Union t_q=16 (sort vs scatter vs gather vs bias vs fp8_sdpa)
"""
from __future__ import annotations

import os
import time
import types
import torch
import torch.nn.functional as F

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE", "0")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels.Fp8FusedSDPA import (
    gqa_input_reshape_fwd,
    gqa_output_reshape,
)
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

FP8_MAX = 224.0
_UID = 0


def _u(fn):
    global _UID
    _UID += 1
    name = f"{fn.__name__}_s{_UID}"
    return types.FunctionType(fn.__code__.replace(co_name=name), fn.__globals__, name, fn.__defaults__, fn.__closure__)


def bench(fn, args=(), iters=8, warm=2):
    f = torch.compile(_u(fn), backend="hpu_backend", dynamic=False)
    for _ in range(warm):
        out = f(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0, out


def break_moe(dev):
    print("\n================ 1. MoE SUB-STAGE BREAKDOWN (T=8192, m_tiles=768, tile_sz=128) ================", flush=True)
    T, E, H, I, K = 8192, 256, 2048, 512, 8
    mt, ts = 768, 128
    N = T * K
    x = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
    xf = x.clamp(-200, 200).to(torch.float8_e4m3fn)
    xs = torch.full((T, 1), 0.01, device=dev, dtype=torch.float32)
    w13 = torch.randint(-100, 100, (E, 2 * I, H), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w13_nt = w13.transpose(1, 2).contiguous()  # [E, H, 2I] for trans_B=False!
    s13 = torch.full((E, 2 * I), 0.01, device=dev, dtype=torch.float32)
    w2 = torch.randint(-100, 100, (E, H, I), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    w2_nt = w2.transpose(1, 2).contiguous()  # [E, I, H]
    s2 = torch.full((E, H), 0.01, device=dev, dtype=torch.float32)
    s_sc = torch.tensor([0.01], device=dev, dtype=torch.float32)
    ids = torch.randint(0, E, (T, K), device=dev, dtype=torch.int64)
    tw = torch.full((T, 1, K), 0.125, device=dev, dtype=torch.bfloat16)

    # A. Routing sort + tile mapping + inv_sort
    def routing_part(ids_):
        ids_f = ids_.reshape(-1)
        se, order = torch.sort(ids_f.to(torch.int16))
        se32 = se.to(torch.int32)
        e_rng = torch.arange(E, dtype=torch.int32, device=dev)
        e_ends = torch.searchsorted(se32, e_rng, right=True).to(torch.int32)
        e_starts = F.pad(e_ends[:-1], (1, 0), value=0)
        counts = e_ends - e_starts
        tpe = torch.div(counts + (ts - 1), ts, rounding_mode="floor").to(torch.int32)
        tends = torch.cumsum(tpe, dim=0, dtype=torch.int32)
        tstarts = tends - tpe
        tidx = torch.arange(mt, dtype=torch.int32, device=dev)
        teid = torch.searchsorted(tends, tidx, right=True).clamp(0, E - 1).long()
        tloc = tidx - tstarts.index_select(0, teid)
        pos_in_e = tloc.unsqueeze(1) * ts + torch.arange(ts, dtype=torch.int32, device=dev).unsqueeze(0)
        spos = (e_starts.index_select(0, teid).unsqueeze(1) + pos_in_e).reshape(-1).clamp(0, N - 1).long()
        gtok = torch.div(order.index_select(0, spos), K, rounding_mode="floor").long()
        sidx = torch.arange(N, dtype=torch.int32, device=dev)
        sel = se32.long()
        dst = (tstarts.index_select(0, sel) * ts + (sidx - e_starts.index_select(0, sel))).clamp(0, mt * ts - 1)
        _, inv = torch.sort(order.to(torch.int32))
        oslot = dst.index_select(0, inv).long()
        return teid, gtok, oslot

    m_rt, (teid, gtok, oslot) = bench(routing_part, (ids,))
    m_ag, (a_fp8, a_sc) = bench(lambda xf_, xs_, gt: (xf_.index_select(0, gt).view(mt, ts, H), xs_.index_select(0, gt).view(mt, ts, 1)), (xf, xs, gtok))
    m_wg1, (w13_c, s13_c) = bench(lambda w, s, e: (w.index_select(0, e), s.index_select(0, e)), (w13, s13, teid))
    m_wg2, (w2_c, s2_c) = bench(lambda w, s, e: (w.index_select(0, e), s.index_select(0, e)), (w2, s2, teid))
    m_g1_ch, proj = bench(lambda a, as_, w, s: torch.ops.hpu.fp8_gemm_v2(a, False, w, True, None, torch.bfloat16, as_, s.unsqueeze(1), None, False), (a_fp8, a_sc, w13_c, s13_c))
    m_g1_sc, _ = bench(lambda a, w, sc: torch.ops.hpu.fp8_gemm_v2(a, False, w, True, None, torch.bfloat16, sc, sc, None, False), (a_fp8, w13_c, s_sc))
    w13_nt_c = w13_nt.index_select(0, teid)
    m_g1_nt, _ = bench(lambda a, as_, w, s: torch.ops.hpu.fp8_gemm_v2(a, False, w, False, None, torch.bfloat16, as_, s.unsqueeze(1), None, False), (a_fp8, a_sc, w13_nt_c, s13_c))
    def silu_q(p):
        g_, u_ = p.split(I, dim=-1)
        act = F.silu(g_) * u_
        asc = act.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * (1.0 / FP8_MAX)
        af8 = torch.ops.hpu.cast_to_fp8_v2(act, 1.0 / asc, False, False, torch.float8_e4m3fn)[0]
        return af8, asc
    m_sq, (act_f8, act_sc) = bench(silu_q, (proj,))
    m_g2_ch, eo = bench(lambda a, as_, w, s: torch.ops.hpu.fp8_gemm_v2(a, False, w, True, None, torch.bfloat16, as_, s.unsqueeze(1), None, False).view(mt * ts, H), (act_f8, act_sc, w2_c, s2_c))
    m_g2_sc, _ = bench(lambda a, w, sc: torch.ops.hpu.fp8_gemm_v2(a, False, w, True, None, torch.bfloat16, sc, sc, None, False).view(mt * ts, H), (act_f8, w2_c, s_sc))
    m_unp, _ = bench(lambda e_, os_, tw_: torch.bmm(tw_, e_.index_select(0, os_).view(T, K, H)).squeeze(1), (eo, oslot, tw))

    # Also measure PURE in-place [E=256, C=256] GEMM1+SiLU+GEMM2 (no w_gather!)
    a256 = xf[:256].unsqueeze(0).expand(E, 256, H).contiguous()
    as256 = xs[:256].unsqueeze(0).expand(E, 256, 1).contiguous()
    def pure_256(a, as_, w1, s1, w2_, s2_):
        p = torch.ops.hpu.fp8_gemm_v2(a, False, w1, True, None, torch.bfloat16, as_, s1.unsqueeze(1), None, False)
        g_, u_ = p.split(I, dim=-1)
        y = F.silu(g_) * u_
        ys = y.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * (1.0 / FP8_MAX)
        q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
        return torch.ops.hpu.fp8_gemm_v2(q, False, w2_, True, None, torch.bfloat16, ys, s2_.unsqueeze(1), None, False)
    m_p256, _ = bench(pure_256, (a256, as256, w13, s13, w2, s2))

    # Also test fused full block with global scalar A_scale + per-ch B_scale vs current per-row A_scale
    def gemm_chain_cur(a, as_, w1, s1, w2_, s2_):
        p = torch.ops.hpu.fp8_gemm_v2(a, False, w1, True, None, torch.bfloat16, as_, s1.unsqueeze(1), None, False)
        g_, u_ = p.split(I, dim=-1)
        y = F.silu(g_) * u_
        ys = y.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * (1.0 / FP8_MAX)
        q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
        return torch.ops.hpu.fp8_gemm_v2(q, False, w2_, True, None, torch.bfloat16, ys, s2_.unsqueeze(1), None, False)
    m_chain_cur, _ = bench(gemm_chain_cur, (a_fp8, a_sc, w13_c, s13_c, w2_c, s2_c))

    def gemm_chain_sc(a, w1, w2_, sc):
        p = torch.ops.hpu.fp8_gemm_v2(a, False, w1, True, None, torch.bfloat16, sc, sc, None, False)
        g_, u_ = p.split(I, dim=-1)
        y = F.silu(g_) * u_
        ys = ((y.abs().max() + 1e-8) * (1.0 / FP8_MAX)).float().reshape(1)
        q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
        return torch.ops.hpu.fp8_gemm_v2(q, False, w2_, True, None, torch.bfloat16, ys, sc, None, False)
    m_chain_sc, _ = bench(gemm_chain_sc, (a_fp8, w13_c, w2_c, s_sc))

    print(f"  routing (2x sort+search) : {m_rt:.3f} ms (40L={m_rt*40:5.1f} ms)", flush=True)
    print(f"  a_gather (768x128x2048)  : {m_ag:.3f} ms (40L={m_ag*40:5.1f} ms)", flush=True)
    print(f"  w13_gather (768x1024x2K) : {m_wg1:.3f} ms (40L={m_wg1*40:5.1f} ms)", flush=True)
    print(f"  w2_gather  (768x2Kx512)  : {m_wg2:.3f} ms (40L={m_wg2*40:5.1f} ms)", flush=True)
    print(f"  gemm1 per_ch (trans_B=T) : {m_g1_ch:.3f} ms (40L={m_g1_ch*40:5.1f} ms) | trans_B=F: {m_g1_nt:.3f} | scalar: {m_g1_sc:.3f}", flush=True)
    print(f"  silu+row_quant (768x128) : {m_sq:.3f} ms (40L={m_sq*40:5.1f} ms)", flush=True)
    print(f"  gemm2 per_ch (trans_B=T) : {m_g2_ch:.3f} ms (40L={m_g2_ch*40:5.1f} ms) | scalar: {m_g2_sc:.3f}", flush=True)
    print(f"  unperm + bmm (65536x2K)  : {m_unp:.3f} ms (40L={m_unp*40:5.1f} ms)", flush=True)
    print(f"  fused gemm_chain(768x128): per_ch={m_chain_cur:.3f}ms ({m_chain_cur*40:.1f}) | scalar_all={m_chain_sc:.3f}ms ({m_chain_sc*40:.1f})", flush=True)
    print(f"  fused pure_256(256x256)  : per_ch={m_p256:.3f}ms ({m_p256*40:.1f})  [ZERO w_gather!]", flush=True)
    del x, xf, w13, w13_nt, w2, w2_nt, a_fp8, w13_c, w2_c, proj, eo, a256


def break_gdn(dev):
    print("\n================ 2. GDN CORE SUB-STAGE BREAKDOWN (30L, T=8192, tc=128) ================", flush=True)
    from vllm_gaudi.ops.hpu_gdn_pytorch import _l2norm_fp32_rsqrt, _rec2x2_inv_unit_tril_fp32
    C, tc, Hk, HV, D = 64, 128, 16, 32, 128
    q = torch.randn(1, 8192, Hk, D, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 8192, Hk, D, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 8192, HV, D, device=dev, dtype=torch.bfloat16) * 0.5
    g = -torch.rand(1, 8192, HV, device=dev, dtype=torch.float32) * 0.2
    beta = torch.rand(1, 8192, HV, device=dev, dtype=torch.float32) * 0.3
    st0 = torch.zeros(1, HV, D, D, device=dev, dtype=torch.float32)

    def s1_prep(q_, k_, v_, g_, b_):
        qf = _l2norm_fp32_rsqrt(q_).to(torch.bfloat16).view(1, C, tc, Hk, D).permute(0, 1, 3, 2, 4)
        kf = _l2norm_fp32_rsqrt(k_).to(torch.bfloat16).view(1, C, tc, Hk, D).permute(0, 1, 3, 2, 4)
        vh = v_.view(1, C, tc, HV, D).permute(0, 1, 3, 2, 4)
        gh = g_.view(1, C, tc, HV).permute(0, 1, 3, 2)
        bh = b_.view(1, C, tc, HV).permute(0, 1, 3, 2)
        g_cs = torch.cumsum(gh, dim=-1)
        cb = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.bool), 0)
        sf32 = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.float32), -1)
        eye = torch.eye(tc, device=dev, dtype=torch.float32)
        gd = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
        pd = torch.where(cb, torch.exp(torch.where(cb, gd, torch.zeros_like(gd))), torch.zeros_like(gd))
        kk = torch.matmul(kf, kf.transpose(-1, -2)).to(torch.float32).repeat_interleave(2, dim=2)
        qk = torch.matmul(qf, kf.transpose(-1, -2)).repeat_interleave(2, dim=2)
        L_flat = (eye + (kk * bh.unsqueeze(-1) * pd) * sf32).reshape(C * HV, tc, tc)
        return qf.repeat_interleave(2, dim=2), kf.repeat_interleave(2, dim=2), vh, g_cs, bh, pd, qk, L_flat

    m1, (qh, kh, vh, g_cs, bh, pd, qk, L_flat) = bench(s1_prep, (q, k, v, g, beta))
    m2, inv_f32 = bench(_rec2x2_inv_unit_tril_fp32, (L_flat,))
    inv_bf = inv_f32.reshape(1, C, HV, tc, tc).to(torch.bfloat16)

    def s3_chunk_mats(qh_, kh_, vh_, g_cs_, bh_, pd_, qk_, inv_):
        g_exp_f = torch.exp(g_cs_)
        u = torch.matmul(inv_, vh_ * bh_.to(torch.bfloat16).unsqueeze(-1))
        w = torch.matmul(inv_, kh_ * (bh_ * g_exp_f).to(torch.bfloat16).unsqueeze(-1))
        g_last = g_cs_[..., -1:]
        g_exp = g_exp_f.to(torch.bfloat16)
        d_exp = torch.exp(g_last - g_cs_).to(torch.bfloat16)
        cm = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.bfloat16), 0)
        A = (qk_ * pd_.to(torch.bfloat16)) * cm
        core = torch.matmul(A, u) * (D ** -0.5)
        C_h = (qh_ * g_exp.unsqueeze(-1) - torch.matmul(A, w)) * (D ** -0.5)
        kht = kh_.transpose(-1, -2)
        N_t = torch.matmul(kht, u * d_exp.unsqueeze(-1))
        R_t = torch.matmul(kht, w * d_exp.unsqueeze(-1))
        al = torch.exp(g_last).unsqueeze(-1)
        return core, C_h, N_t, R_t, al

    m3, (core, C_h, N_t, R_t, al) = bench(s3_chunk_mats, (qh, kh, vh, g_cs, bh, pd, qk, inv_bf))

    def s4_rec(R_, N__, al_, st_):
        st = st_
        sts = []
        for ci in range(C):
            sb = st.to(torch.bfloat16)
            sts.append(sb)
            st = al_[:, ci] * st - torch.matmul(R_[:, ci], sb).float() + N__[:, ci].float()
        return torch.stack(sts, dim=1), st

    m4, (all_st, st_f) = bench(s4_rec, (R_t, N_t, al, st0))
    m5, _ = bench(lambda core_, ch_, ast_: (core_ + torch.matmul(ch_, ast_)).permute(0, 1, 3, 2, 4).reshape(1, 8192, HV, D), (core, C_h, all_st))
    print(f"  S1 prep (l2norm+pd+kk+qk+L): {m1:.3f}ms/L (30L={m1*30:5.1f}ms)", flush=True)
    print(f"  S2 rec2x2_inv FP32         : {m2:.3f}ms/L (30L={m2*30:5.1f}ms)", flush=True)
    print(f"  S3 chunk mats (u,w,A,N,R)  : {m3:.3f}ms/L (30L={m3*30:5.1f}ms)", flush=True)
    print(f"  S4 64-step recurrence      : {m4:.3f}ms/L (30L={m4*30:5.1f}ms)", flush=True)
    print(f"  S5 out (core + C_h@all_st) : {m5:.3f}ms/L (30L={m5*30:5.1f}ms)", flush=True)
    print(f"  SUM S1..S5                 : {m1+m2+m3+m4+m5:.3f}ms/L (30L={(m1+m2+m3+m4+m5)*30:5.1f}ms)", flush=True)


def break_indexer(dev):
    print("\n================ 3. QSA INDEXER SUB-STAGE BREAKDOWN (G=16384 = 512 blks; 256K=40x, 512K=80x) ================", flush=True)
    L, H, D, n_blks, gpb = 8192, 4, 128, 512, 32
    G = n_blks * gpb
    q_flat = torch.randn(1, L * H, D, device=dev, dtype=torch.bfloat16) * 0.5
    # Packed layout-B comp cache [4096, 32, 128]
    comp_3d = torch.randn(4096, gpb, D, device=dev, dtype=torch.bfloat16) * 0.5
    blk_slice = torch.arange(n_blks, device=dev, dtype=torch.int32).unsqueeze(0)
    vis = torch.full((1, L), 65536, device=dev, dtype=torch.int32)
    g_start = torch.tensor([16384], device=dev, dtype=torch.int32)
    bit16_w = (1 << torch.arange(16, dtype=torch.int32, device=dev)).view(1, 1, 1, 16)
    prev_s = torch.full((1, L, 512), 2.0, device=dev, dtype=torch.float32)
    prev_g = torch.arange(512, dtype=torch.int32, device=dev).view(1, 1, 512).expand(1, L, 512).contiguous()

    m_unp, k_chunk = bench(lambda c, bs: qtpc.unpack_qsa_comp_cache(c.index_select(0, bs.reshape(-1).long())).view(1, G, D), (comp_3d, blk_slice))
    m_bmm, summed = bench(lambda q_, k_: F.relu(torch.bmm(q_, k_.transpose(1, 2)).view(1, L, H, G)).sum(dim=2), (q_flat, k_chunk))

    def build_mask(summed_, ps_, b16):
        n_vec = G // 128
        gmax = summed_.view(1, L, n_vec, 128).amax(dim=-1)
        rmax = gmax.amax(dim=-1).clamp(min=0.0)
        pmin_bf = ps_.amin(dim=-1).clamp(min=-1.0).to(torch.bfloat16)
        pmax_bf = ps_.amax(dim=-1).clamp(min=0.0).to(torch.bfloat16)
        hit = (gmax > pmin_bf.unsqueeze(-1)).to(torch.int32)
        vm = (hit.view(1, L, 8, 16) * b16).sum(dim=-1, dtype=torch.int32)
        lo = pmin_bf.view(torch.int16).to(torch.int32)
        hi = torch.maximum(pmax_bf, rmax).view(torch.int16).to(torch.int32).clamp(0, 0x7F80)
        rb = torch.stack([lo, hi], dim=-1)
        return vm, rb

    m_msk, (vm, rb) = bench(build_mask, (summed, prev_s, bit16_w))
    print(f"  gather+unpack_qsa_comp (512 blks)  : {m_unp:.3f}ms (40x={m_unp*40:5.1f}ms, 80x={m_unp*80:5.1f}ms)", flush=True)
    print(f"  bmm+relu+sum BF16 (8192x16384)     : {m_bmm:.3f}ms (40x={m_bmm*40:5.1f}ms, 80x={m_bmm*80:5.1f}ms)", flush=True)
    print(f"  gmax+vec_mask+row_bounds           : {m_msk:.3f}ms (40x={m_msk*40:5.1f}ms, 80x={m_msk*80:5.1f}ms)", flush=True)

    # Measure Kernel #20 at varying hit rates (0%, 10%, 30%, 60%, 100%)
    for hr_label, pmin_val in [("0% hit", 100.0), ("~10% hit", 3.5), ("~30% hit", 2.5), ("~60% hit", 1.8), ("100% hit (first)", 0.0)]:
        ps_t = torch.full((1, L, 512), pmin_val, device=dev, dtype=torch.float32)
        vm_t, rb_t = build_mask(summed, ps_t, bit16_w)
        has_p = 0 if "first" in hr_label else 1
        # Check actual hit fraction
        gmax_c = summed.view(1, L, 128, 128).amax(dim=-1)
        act_hr = float((gmax_c > pmin_val).float().mean().item()) * 100
        mt, _ = bench(lambda s_, v_, gs_, ps__, pg_, vm__, rb__, _hp=has_p: qtpc.qsa_prefill_topk_summed(s_, v_, gs_, ps__, pg_, vm__, rb__, _hp),
                      (summed, vis, g_start, ps_t, prev_g, vm_t, rb_t))
        print(f"  Kernel #20 ({hr_label:16s} act={act_hr:4.1f}%): {mt:.3f}ms (40x={mt*40:5.1f}ms, 80x={mt*80:5.1f}ms)", flush=True)


def break_qsa_tu(dev):
    print("\n================ 4. QSA TILE-UNION SUB-STAGE BREAKDOWN (10L, T=8192, t_q=16, n_tiles=512) ================", flush=True)
    from vllm_gaudi.models.qwen4_moe import _qsa_tile_sort_and_rank, _qsa_scatter_tile_union
    nt, tq, k_blk, Hq, Hkv, D = 512, 16, 512, 16, 2, 256
    sc = D ** -0.5
    qss = torch.tensor([128.0], device=dev, dtype=torch.float32)
    dss = torch.tensor([1.0 / 128.0], device=dev, dtype=torch.float32)

    gids = torch.randint(0, 65536, (nt, tq, k_blk), device=dev, dtype=torch.int32)
    vis = torch.full((nt, tq), 65536, device=dev, dtype=torch.int32)
    pos = torch.full((nt, tq), 262140, device=dev, dtype=torch.int32)

    m_sort, (sv, si, vs, us, nu) = bench(lambda g, v, p: _qsa_tile_sort_and_rank(g, v, p, 4), (gids, vis, pos))
    print(f"  sort_and_rank (512 x 8208 int32) : {m_sort:.3f}ms/L (10L={m_sort*10:5.1f}ms)", flush=True)

    kc = torch.randint(-100, 100, (65536, 4, Hkv, D), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    vc = torch.randint(-100, 100, (65536, 4, Hkv, D), device=dev, dtype=torch.int8).to(torch.float8_e4m3fn)
    dk = torch.tensor([0.05], device=dev, dtype=torch.float32)
    dv = torch.tensor([0.05], device=dev, dtype=torch.float32)

    for u_cap in (1536, 2048, 3072, 3584):
        m_sc, (ug, um) = bench(lambda sv_, si_, vs_, us_, _uc=u_cap: _qsa_scatter_tile_union(sv_, si_, vs_, us_, tq, k_blk + 1, _uc), (sv, si, vs, us))
        M = 64 if u_cap <= 2560 else 32
        nm = nt // M
        u_tok = u_cap * 4
        slots = torch.randint(0, 65536, (M, u_cap), device=dev, dtype=torch.long)
        qm_ = torch.randn(M, Hq, tq, D, device=dev, dtype=torch.bfloat16) * 0.5
        sq = torch.tensor([0.05], device=dev, dtype=torch.float32)
        qm8 = torch.ops.hpu.cast_to_fp8_v2(qm_, 1.0 / sq, False, False, torch.float8_e4m3fn)[0]
        bias = torch.zeros(M, 1, tq, u_tok, device=dev, dtype=torch.bfloat16)

        m_gath, (km, vm) = bench(lambda k_, v_, s_, _M=M, _ut=u_tok: (
            k_.index_select(0, s_.reshape(-1)).view(_M, _ut, Hkv, D).transpose(1, 2),
            v_.index_select(0, s_.reshape(-1)).view(_M, _ut, Hkv, D).transpose(1, 2)), (kc, vc, slots), iters=6, warm=2)
        def pure_fp8_sdpa(q_, k_, v_, b_, sq_, sk_, sv_):
            qr, kr, vr, br = gqa_input_reshape_fwd(q_, k_, v_, b_)
            return gqa_output_reshape(torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
                qr, kr, vr, br, 0.0, sc, False, False, "fast",
                sq_, sk_, sv_, qss, None, dss, False, False, None, "none", (-1, -1), None)[0])
        m_sdpa, _ = bench(pure_fp8_sdpa, (qm8, km, vm, bias, sq, dk, dv), iters=6, warm=2)
        m_bias, _ = bench(lambda um_, ug_, pm_, _M=M, _uc=u_cap, _ut=u_tok: torch.where(
            (um_.unsqueeze(-1).expand(_M, tq, _uc, 4).reshape(_M, tq, _ut) & ((ug_.unsqueeze(-1)*4 + torch.arange(4, device=dev, dtype=torch.int32)).reshape(_M, 1, _ut) <= pm_.unsqueeze(-1))).unsqueeze(1),
            torch.zeros((), dtype=torch.bfloat16, device=dev), torch.full((), -1e9, dtype=torch.bfloat16, device=dev)),
            (um[:M], ug[:M], pos[:M]), iters=6, warm=2)
        print(f"  u_cap={u_cap:4d} (M={M:2d} x{nm:2d}): scatter={m_sc*10:4.1f}ms | gather={m_gath*nm*10:5.1f}ms | bias={m_bias*nm*10:4.1f}ms | fp8_sdpa={m_sdpa*nm*10:5.1f}ms | SUM_10L={(m_sort+m_sc+(m_gath+m_bias+m_sdpa)*nm)*10:5.1f}ms", flush=True)


if __name__ == "__main__":
    dev = torch.device("hpu")
    break_moe(dev)
    break_gdn(dev)
    break_indexer(dev)
    break_qsa_tu(dev)
