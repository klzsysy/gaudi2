#!/usr/bin/env python3
"""Phase 11 comprehensive Gaudi2 microbenchmark for W1/W2/W3 Prefill candidates.

Tests compiled HPU latency AND numerical accuracy for:
  1. W1.1 HyperConnection (81x): baseline vs token micro-tiling (512/1024/2048)
     vs rms_norm_fast vs 256+4 split vs scalar FP8 down/up.
  2. W1.2 MoE Routed (40L FP8): current sort-pigeonhole vs 2-pass zero-weight-copy
     In-Place [256, C_main] + bounded overflow (T=8192 & T=16384), plus Router 1281 vs 1280+1.
  3. W1.3 GDN Core (30L): baseline vs SRAM macro-chunking (macro_c=8/16)
     vs block8 2-level scan vs hybrid FP32-8x8/BF16-merge rec2x2_inv.
  4. W2 QSA Indexer: BF16 bmm vs FP8 fp8_gemm_v2 + relu + sum (speed + Top-512 recall)
     and q_sub SRAM tiling.
  5. W3 QSA Sparse Attn: FP8 Regime-1 at 32K (256 blocks) vs Tile-Union, plus
     incremental single-chunk FP8 KV quant cost.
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

FP8_MAX = 224.0
_UID = 0


def _unique_fn(fn):
    global _UID
    _UID += 1
    name = f"{fn.__name__}_u{_UID}"
    code = fn.__code__.replace(co_name=name)
    return types.FunctionType(code, fn.__globals__, name, fn.__defaults__, fn.__closure__)


def bench(fn, args=(), iters=8, warm=2):
    f = torch.compile(_unique_fn(fn), backend="hpu_backend", dynamic=False)
    for _ in range(warm):
        out = f(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = f(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0, out


def cos_sim(a, b):
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


def sec_w1_hc(dev):
    print("\n================ W1.1 HyperConnection (T=8192, x81) ================", flush=True)
    T, HC, H, LR = 8192, 4, 2048, 256
    HH = HC * H
    h = torch.randn(T, HH, device=dev, dtype=torch.bfloat16) * 0.5
    po = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
    pi = torch.sigmoid(torch.randn(T, HC, device=dev, dtype=torch.bfloat16)) * 2.0
    wp1_f32 = (1.0 + torch.randn(1, HC, H, device=dev) * 0.1).float()
    wp1_bf = wp1_f32.to(torch.bfloat16).view(HC, H).contiguous()
    wp1_bf_1d = wp1_bf.view(HH).contiguous()
    wd260 = (torch.randn(LR + HC, HH, device=dev) * 0.02).to(torch.bfloat16)
    wd256 = wd260[:LR].contiguous()
    wd4 = wd260[LR:].contiguous()
    wu = (torch.randn(HH, LR, device=dev) * 0.02).to(torch.bfloat16)
    # Scalar FP8 weights for down256 & up
    s_wd = (wd256.abs().max().float() / FP8_MAX).reshape(1)
    wd256_f8 = torch.ops.hpu.cast_to_fp8_v2(wd256, 1.0 / s_wd, False, False, torch.float8_e4m3fn)[0]
    s_wu = (wu.abs().max().float() / FP8_MAX).reshape(1)
    wu_f8 = torch.ops.hpu.cast_to_fp8_v2(wu, 1.0 / s_wu, False, False, torch.float8_e4m3fn)[0]

    def hc_base(h, po, pi, w, wd, wu):
        xg = (h.view(T, 4, 2048) + po.view(T, 1, 2048) * pi.view(T, 4, 1)).to(torch.bfloat16)
        xf = xg.float()
        xn_g = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * w).to(torch.bfloat16)
        xn = xn_g.view(T, 8192)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
        return xg.view(T, 8192), mx, inj

    m_base, (ho_ref, mx_ref, inj_ref) = bench(hc_base, (h, po, pi, wp1_f32, wd260, wu))
    print(f"  baseline (PT full 8192)           : {m_base:.3f} ms/call (81x = {m_base*81:.1f} ms)", flush=True)

    def hc_rmsnorm_fast(h, po, pi, wbf, wd, wu):
        xg = (h.view(T, 4, 2048) + po.view(T, 1, 2048) * pi.view(T, 4, 1)).to(torch.bfloat16)
        # Per-branch rms_norm_fast on [T*4, 2048] with weight=1, then * wbf!
        ones = torch.ones((2048,), device=h.device, dtype=torch.bfloat16)
        xn_g = torch.ops.hpu.rms_norm_fast(xg.view(T * 4, 2048), ones, 1e-6)[0].view(T, 4, 2048) * wbf
        xn = xn_g.view(T, 8192)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
        return xg.view(T, 8192), mx, inj

    m_rn, (ho, mx, inj) = bench(hc_rmsnorm_fast, (h, po, pi, wp1_bf, wd260, wu))
    print(f"  full 8192 + rms_norm_fast         : {m_rn:.3f} ms/call (81x = {m_rn*81:.1f} ms) | mx_cos={cos_sim(mx_ref, mx):.6f} inj_cos={cos_sim(inj_ref, inj):.6f}", flush=True)

    for t_tile in (512, 1024, 2048):
        def hc_tiled(h, po, pi, wbf, wd, wu, _tt=t_tile):
            ones = torch.ones((2048,), device=h.device, dtype=torch.bfloat16)
            hos, mxs, injs = [], [], []
            for s in range(0, T, _tt):
                e = s + _tt
                xg = (h[s:e].view(_tt, 4, 2048) + po[s:e].view(_tt, 1, 2048) * pi[s:e].view(_tt, 4, 1)).to(torch.bfloat16)
                xn_g = torch.ops.hpu.rms_norm_fast(xg.view(_tt * 4, 2048), ones, 1e-6)[0].view(_tt, 4, 2048) * wbf
                xn = xn_g.view(_tt, 8192)
                di = F.linear(xn, wd)
                dn = F.silu(di[:, :256])
                inj = 2.0 * torch.sigmoid(di[:, 256:])
                up = F.linear(dn, wu)
                mx = (torch.sigmoid(up).view(_tt, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
                hos.append(xg.view(_tt, 8192))
                mxs.append(mx)
                injs.append(inj)
            return torch.cat(hos, dim=0), torch.cat(mxs, dim=0), torch.cat(injs, dim=0)

        mt, (ho, mx, inj) = bench(hc_tiled, (h, po, pi, wp1_bf, wd260, wu))
        print(f"  tiled(t={t_tile:4d}) + rms_norm_fast     : {mt:.3f} ms/call (81x = {mt*81:.1f} ms) | mx_cos={cos_sim(mx_ref, mx):.6f}", flush=True)

        def hc_tiled_fp8(h, po, pi, wbf, wd8, swd, w4, wu8, swu, _tt=t_tile):
            ones = torch.ones((2048,), device=h.device, dtype=torch.bfloat16)
            inv = 1.0 / FP8_MAX
            hos, mxs, injs = [], [], []
            for s in range(0, T, _tt):
                e = s + _tt
                xg = (h[s:e].view(_tt, 4, 2048) + po[s:e].view(_tt, 1, 2048) * pi[s:e].view(_tt, 4, 1)).to(torch.bfloat16)
                xn_g = torch.ops.hpu.rms_norm_fast(xg.view(_tt * 4, 2048), ones, 1e-6)[0].view(_tt, 4, 2048) * wbf
                xn = xn_g.view(_tt, 8192)
                xs = ((xn.abs().max() + 1e-8) * inv).float().reshape(1)
                x8 = torch.ops.hpu.cast_to_fp8_v2(xn, 1.0 / xs, False, False, torch.float8_e4m3fn)[0]
                dn = F.silu(torch.ops.hpu.fp8_gemm_v2(x8, False, wd8, True, None, torch.bfloat16, xs, swd, None, False))
                inj = 2.0 * torch.sigmoid(F.linear(xn, w4))
                ds = ((dn.abs().max() + 1e-8) * inv).float().reshape(1)
                d8 = torch.ops.hpu.cast_to_fp8_v2(dn, 1.0 / ds, False, False, torch.float8_e4m3fn)[0]
                up = torch.ops.hpu.fp8_gemm_v2(d8, False, wu8, True, None, torch.bfloat16, ds, swu, None, False)
                mx = (torch.sigmoid(up).view(_tt, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
                hos.append(xg.view(_tt, 8192))
                mxs.append(mx)
                injs.append(inj)
            return torch.cat(hos, dim=0), torch.cat(mxs, dim=0), torch.cat(injs, dim=0)

        mt8, (ho, mx, inj) = bench(hc_tiled_fp8, (h, po, pi, wp1_bf, wd256_f8, s_wd, wd4, wu_f8, s_wu))
        print(f"  tiled(t={t_tile:4d}) + rms_norm_fast+FP8 : {mt8:.3f} ms/call (81x = {mt8*81:.1f} ms) | mx_cos={cos_sim(mx_ref, mx):.6f}", flush=True)

    # Also test 256+4 split without FP8 at full 8192 & tiled 1024
    def hc_split256_4(h, po, pi, wbf, w256, w4, wu):
        ones = torch.ones((2048,), device=h.device, dtype=torch.bfloat16)
        xg = (h.view(T, 4, 2048) + po.view(T, 1, 2048) * pi.view(T, 4, 1)).to(torch.bfloat16)
        xn_g = torch.ops.hpu.rms_norm_fast(xg.view(T * 4, 2048), ones, 1e-6)[0].view(T, 4, 2048) * wbf
        xn = xn_g.view(T, 8192)
        dn = F.silu(F.linear(xn, w256))
        inj = 2.0 * torch.sigmoid(F.linear(xn, w4))
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(T, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
        return xg.view(T, 8192), mx, inj

    ms2, (ho, mx, inj) = bench(hc_split256_4, (h, po, pi, wp1_bf, wd256, wd4, wu))
    print(f"  full 8192 + rms_norm_fast + 256+4 : {ms2:.3f} ms/call (81x = {ms2*81:.1f} ms) | mx_cos={cos_sim(mx_ref, mx):.6f}", flush=True)

    # Test single-tile compiled helper called in Python loop (avoids unrolling 8x into one giant graph)
    def hc_one_tile(h, po, pi, wbf, wd, wu):
        tt = h.shape[0]
        ones = torch.ones((2048,), device=h.device, dtype=torch.bfloat16)
        xg = (h.view(tt, 4, 2048) + po.view(tt, 1, 2048) * pi.view(tt, 4, 1)).to(torch.bfloat16)
        xn_g = torch.ops.hpu.rms_norm_fast(xg.view(tt * 4, 2048), ones, 1e-6)[0].view(tt, 4, 2048) * wbf
        xn = xn_g.view(tt, 8192)
        di = F.linear(xn, wd)
        dn = F.silu(di[:, :256])
        inj = 2.0 * torch.sigmoid(di[:, 256:])
        up = F.linear(dn, wu)
        mx = (torch.sigmoid(up).view(tt, 4, 2048) * xn_g).mean(dim=1).to(torch.bfloat16)
        return xg.view(tt, 8192), mx, inj

    for tt in (1024, 2048):
        cfn = torch.compile(_unique_fn(hc_one_tile), backend="hpu_backend", dynamic=False)
        for _ in range(2):
            for s in range(0, T, tt):
                cfn(h[s:s+tt], po[s:s+tt], pi[s:s+tt], wp1_bf, wd260, wu)
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            hos, mxs, injs = [], [], []
            for s in range(0, T, tt):
                a, b, c = cfn(h[s:s+tt], po[s:s+tt], pi[s:s+tt], wp1_bf, wd260, wu)
                hos.append(a); mxs.append(b); injs.append(c)
            ho = torch.cat(hos, 0); mx = torch.cat(mxs, 0); inj = torch.cat(injs, 0)
        torch.hpu.synchronize()
        dt = (time.perf_counter() - t0) / 8 * 1000.0
        print(f"  loop-compiled(t={tt:4d}) + rn_fast  : {dt:.3f} ms/call (81x = {dt*81:.1f} ms) | mx_cos={cos_sim(mx_ref, mx):.6f}", flush=True)


def sec_w1_moe(dev):
    print("\n================ W1.2 MoE Routed (40L FP8, T=8192 & T=16384) ================", flush=True)
    from vllm_gaudi.ops.hpu_moe_combine import _sort_pigeonhole_gaudi2_fp8_moe

    E, H, I, K = 256, 2048, 512, 8
    g = torch.Generator().manual_seed(0)

    def qw(sh):
        w = torch.randn(*sh, generator=g) * 0.02
        s = w.abs().amax(dim=-1) / FP8_MAX
        return (w / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(dev), s.float().to(dev)

    w13, s13 = qw((E, 2 * I, H))
    w2, s2 = qw((E, H, I))

    def make_dist(kind, T):
        gg = torch.Generator().manual_seed(7)
        if kind == "uniform":
            p = torch.ones(E) / E
        elif kind == "real_L00":
            p = (torch.arange(E).float() + 1).pow(-1.05); p /= p.sum()
        else:  # real_L20 skew (top expert ~1500 @ 8K)
            p = (torch.arange(E).float() + 1).pow(-1.35); p /= p.sum()
        ids = torch.multinomial(p.expand(T, E), K, replacement=False, generator=gg).to(dev)
        tw = torch.rand(T, K, generator=gg) + 0.1
        return ids, (tw / tw.sum(-1, keepdim=True)).to(torch.bfloat16).to(dev)

    def inplace_twopass_moe(w13, s13, w2, s2, x, topk_ids, topk_weights, c_main: int, m_ovf: int, ovf_tile: int = 128):
        """Zero-weight-copy Pass 1 [E, c_main] + bounded pigeonhole Pass 2 [m_ovf, ovf_tile]."""
        T = x.shape[0]
        N = T * K
        inv_fp8 = 1.0 / FP8_MAX
        xs = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * inv_fp8
        xf = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / xs, False, False, torch.float8_e4m3fn)[0]
        xf_pad = torch.cat([xf, torch.zeros((1, H), dtype=xf.dtype, device=dev)], dim=0)
        xs_pad = torch.cat([xs, torch.zeros((1, 1), dtype=torch.float32, device=dev)], dim=0)

        ids_flat = topk_ids.clamp(0, E - 1).reshape(-1)
        sorted_eid, order = torch.sort(ids_flat.to(torch.int16))
        sorted_eid_i32 = sorted_eid.to(torch.int32)
        e_arange = torch.arange(E, dtype=torch.int32, device=dev)
        e_ends = torch.searchsorted(sorted_eid_i32, e_arange, right=True).to(torch.int32)
        e_starts = F.pad(e_ends[:-1], (1, 0), value=0)
        counts = e_ends - e_starts

        order_i32 = order.to(torch.int32)
        order_tok_pad = torch.cat([
            torch.div(order_i32, K, rounding_mode="floor"),
            torch.full((1,), T, dtype=torch.int32, device=dev),
        ], dim=0)

        # Pass 1: IN-PLACE [E, c_main] directly using w13 [E, 2I, H] and w2 [E, H, I] (ZERO weight copy!)
        col = torch.arange(c_main, dtype=torch.int32, device=dev).unsqueeze(0)
        v1 = col < counts.unsqueeze(1)
        ord1 = torch.where(v1, e_starts.unsqueeze(1) + col, torch.full_like(col, N)).reshape(-1).long()
        tok1 = order_tok_pad.index_select(0, ord1).long()
        a1 = xf_pad.index_select(0, tok1).view(E, c_main, H)
        as1 = xs_pad.index_select(0, tok1).view(E, c_main, 1)
        p1 = torch.ops.hpu.fp8_gemm_v2(a1, False, w13, True, None, torch.bfloat16, as1, s13.unsqueeze(1), None, False)
        g1, u1 = p1.split(I, dim=-1)
        y1 = F.silu(g1) * u1
        ys1 = y1.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * inv_fp8
        q1 = torch.ops.hpu.cast_to_fp8_v2(y1, 1.0 / ys1, False, False, torch.float8_e4m3fn)[0]
        eo1 = torch.ops.hpu.fp8_gemm_v2(q1, False, w2, True, None, torch.bfloat16, ys1, s2.unsqueeze(1), None, False).view(E * c_main, H)

        # Pass 2: Bounded pigeonhole ONLY on overflow items (counts > c_main)
        ovf_cnt = (counts - c_main).clamp_min(0)
        ovf_tpe = torch.div(ovf_cnt + (ovf_tile - 1), ovf_tile, rounding_mode="floor").to(torch.int32)
        ovf_tends = torch.cumsum(ovf_tpe, dim=0, dtype=torch.int32)
        ovf_tstarts = ovf_tends - ovf_tpe
        tidx = torch.arange(m_ovf, dtype=torch.int32, device=dev)
        teid = torch.searchsorted(ovf_tends, tidx, right=True).clamp(0, E - 1).long()
        t_local = tidx - ovf_tstarts.index_select(0, teid)
        scol = torch.arange(ovf_tile, dtype=torch.int32, device=dev).unsqueeze(0)
        r_ovf = c_main + t_local.unsqueeze(1) * ovf_tile + scol
        v2 = (r_ovf < counts.index_select(0, teid).unsqueeze(1)) & (tidx < ovf_tends[-1]).unsqueeze(1)
        ord2 = torch.where(v2, e_starts.index_select(0, teid).unsqueeze(1) + r_ovf, torch.full_like(r_ovf, N)).reshape(-1).long()
        tok2 = order_tok_pad.index_select(0, ord2).long()

        a2 = xf_pad.index_select(0, tok2).view(m_ovf, ovf_tile, H)
        as2 = xs_pad.index_select(0, tok2).view(m_ovf, ovf_tile, 1)
        p2 = torch.ops.hpu.fp8_gemm_v2(
            a2, False, w13.index_select(0, teid), True, None, torch.bfloat16,
            as2, s13.index_select(0, teid).unsqueeze(1), None, False,
        )
        g2, u2 = p2.split(I, dim=-1)
        y2 = F.silu(g2) * u2
        ys2 = y2.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-8) * inv_fp8
        q2 = torch.ops.hpu.cast_to_fp8_v2(y2, 1.0 / ys2, False, False, torch.float8_e4m3fn)[0]
        eo2 = torch.ops.hpu.fp8_gemm_v2(
            q2, False, w2.index_select(0, teid), True, None, torch.bfloat16,
            ys2, s2.index_select(0, teid).unsqueeze(1), None, False,
        ).view(m_ovf * ovf_tile, H)

        eo_all = torch.cat([eo1, eo2], dim=0)
        sorted_idx = torch.arange(N, dtype=torch.int32, device=dev)
        se_l = sorted_eid_i32.long()
        rank = sorted_idx - e_starts.index_select(0, se_l)
        slot1 = sorted_eid_i32 * c_main + rank
        slot2 = E * c_main + ovf_tstarts.index_select(0, se_l) * ovf_tile + (rank - c_main)
        dst_sorted = torch.where(rank < c_main, slot1, slot2).clamp(0, E * c_main + m_ovf * ovf_tile - 1)
        _, inv_order = torch.sort(order_i32)
        orig_slot = dst_sorted.index_select(0, inv_order).long()
        tw = topk_weights.to(torch.bfloat16).unsqueeze(1)
        return torch.bmm(tw, eo_all.index_select(0, orig_slot).view(T, K, H)).squeeze(1), ovf_tends[-1]

    for T, configs in [
        (8192, [(256, 256, 128), (320, 192, 128), (384, 160, 128)]),
        (16384, [(512, 384, 128), (512, 256, 256), (640, 256, 128)]),
    ]:
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)
        ids, tw = make_dist("real_L20", T)
        m_cur, ref = bench(lambda x_, id_, tw_: _sort_pigeonhole_gaudi2_fp8_moe(w13, s13, w2, s2, x_, id_, tw_), (x, ids, tw), iters=6, warm=2)
        scale8k = 8192.0 / T
        print(f"  T={T:5d} cur_sort_pigeonhole     : {m_cur:.3f}ms/L (40L={m_cur*40:.1f}ms, per-8K={m_cur*40*scale8k:.1f}ms)", flush=True)
        for cm, mo, ot in configs:
            m2, (o2, used_ovf) = bench(lambda x_, id_, tw_, _cm=cm, _mo=mo, _ot=ot: inplace_twopass_moe(w13, s13, w2, s2, x_, id_, tw_, _cm, _mo, _ot),
                                       (x, ids, tw), iters=6, warm=2)
            print(f"  T={T:5d} 2pass(C={cm},ovf={mo}x{ot}): {m2:.3f}ms/L (40L={m2*40:.1f}ms, per-8K={m2*40*scale8k:.1f}ms, {m_cur/m2:.2f}x) used_ovf={int(used_ovf.item())}/{mo} cos={cos_sim(ref, o2):.6f}", flush=True)

    # Router + Shared 1281 vs 1280+1
    x8 = (torch.randn(8192, H, device=dev) * 0.5).to(torch.bfloat16)
    w1281 = (torch.randn(1281, H, device=dev) * 0.02).to(torch.bfloat16)
    w1280 = w1281[:1280].contiguous()
    w1 = w1281[1280:].contiguous()
    m1281, _ = bench(lambda x_, w_: F.linear(x_, w_), (x8, w1281))
    m1280_1, _ = bench(lambda x_, w0, w1_: (F.linear(x_, w0), F.linear(x_, w1_)), (x8, w1280, w1))
    print(f"  Router+SE (x40): 1281={m1281:.3f}ms ({m1281*40:.1f}ms) | 1280+1={m1280_1:.3f}ms ({m1280_1*40:.1f}ms)", flush=True)


def sec_w1_gdn(dev):
    print("\n================ W1.3 GDN Core (30L, T=8192) ================", flush=True)
    from vllm_gaudi.ops.hpu_gdn_pytorch import (
        _hpu_chunk_gdr_euler6_fp32st,
        _l2norm_fp32_rsqrt,
        _rec2x2_inv_unit_tril_fp32,
    )

    q = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(1, 8192, 16, 128, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(1, 8192, 32, 128, device=dev, dtype=torch.bfloat16) * 0.5
    g = -torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.2
    beta = torch.rand(1, 8192, 32, device=dev, dtype=torch.float32) * 0.3
    st0 = torch.zeros(1, 32, 128, 128, device=dev, dtype=torch.bfloat16)

    m0, (o0, s0) = bench(lambda q_, k_, v_, g_, b_, s_: _hpu_chunk_gdr_euler6_fp32st(q_, k_, v_, g_, b_, None, s_, True, 128, 1, 8192, True),
                         (q, k, v, g, beta, st0), iters=8, warm=2)
    print(f"  baseline tc=128 (64 seq)          : {m0:.3f}ms/L (30L={m0*30:.1f}ms)", flush=True)

    def inv_hybrid_bf(Lf):
        _, tc, _ = Lf.shape
        b = 8
        Ld = torch.stack([Lf[:, i:i + b, i:i + b] for i in range(0, tc, b)], dim=1)
        eye8 = torch.eye(b, dtype=torch.float32, device=Lf.device)
        X = eye8 - Ld
        ib = eye8 + X
        P = torch.matmul(X, X); ib = ib + torch.matmul(ib, P)
        P = torch.matmul(P, P); ib = ib + torch.matmul(ib, P)
        ib = ib.to(torch.bfloat16)
        Lfb = Lf.to(torch.bfloat16)
        while b < tc:
            step = 2 * b
            L10 = Lfb[:, b:tc, 0:b].unsqueeze(1) if step == tc else torch.stack(
                [Lfb[:, i + b:i + step, i:i + b] for i in range(0, tc, step)], dim=1)
            i00, i11 = ib[:, 0::2], ib[:, 1::2]
            i10 = -torch.matmul(torch.matmul(i11, L10), i00)
            ib = torch.cat([torch.cat([i00, torch.zeros_like(i00)], -1), torch.cat([i10, i11], -1)], -2)
            b = step
        return ib.squeeze(1)

    def gdn_macro_step(q_m, k_m, v_m, g_m, b_m, st_in, use_bf_inv: bool):
        # Single macro-chunk of mc chunks (mc*128 tokens) -> fits in 48 MiB SRAM!
        mc = q_m.shape[0]
        tc = 128
        Hk, HV, Kdim = 16, 32, 128
        qf = _l2norm_fp32_rsqrt(q_m).to(torch.bfloat16).permute(0, 2, 1, 3)  # [mc, 16, 128, 128]
        kf = _l2norm_fp32_rsqrt(k_m).to(torch.bfloat16).permute(0, 2, 1, 3)
        vh = v_m.permute(0, 2, 1, 3)
        gh = g_m.permute(0, 2, 1)
        bh = b_m.permute(0, 2, 1)

        g_cs = torch.cumsum(gh, dim=-1)
        cb = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.bool), 0)
        sf32 = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.float32), -1)
        cm = cb.to(torch.bfloat16)
        eye = torch.eye(tc, device=dev, dtype=torch.float32)

        gd = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
        pd = torch.where(cb, torch.exp(torch.where(cb, gd, torch.zeros_like(gd))), torch.zeros_like(gd))

        kk = torch.matmul(kf, kf.transpose(-1, -2)).to(torch.float32).repeat_interleave(2, dim=1)
        qk = torch.matmul(qf, kf.transpose(-1, -2)).repeat_interleave(2, dim=1)
        qh = qf.repeat_interleave(2, dim=1)
        kh = kf.repeat_interleave(2, dim=1)

        L_flat = (eye + (kk * bh.unsqueeze(-1) * pd) * sf32).reshape(mc * HV, tc, tc)
        inv = (inv_hybrid_bf(L_flat) if use_bf_inv else _rec2x2_inv_unit_tril_fp32(L_flat).to(torch.bfloat16)).reshape(mc, HV, tc, tc)

        g_exp_f = torch.exp(g_cs)
        u = torch.matmul(inv, vh * bh.to(torch.bfloat16).unsqueeze(-1))
        w = torch.matmul(inv, kh * (bh * g_exp_f).to(torch.bfloat16).unsqueeze(-1))

        g_last = g_cs[..., -1:]
        g_exp = g_exp_f.to(torch.bfloat16)
        d_exp = torch.exp(g_last - g_cs).to(torch.bfloat16)
        scale = Kdim ** -0.5
        A = (qk * pd.to(torch.bfloat16)) * cm
        core = torch.matmul(A, u) * scale
        C_h = (qh * g_exp.unsqueeze(-1) - torch.matmul(A, w)) * scale
        kht = kh.transpose(-1, -2)
        N_t = torch.matmul(kht, u * d_exp.unsqueeze(-1))
        R_t = torch.matmul(kht, w * d_exp.unsqueeze(-1))
        alpha_f = torch.exp(g_last).unsqueeze(-1)

        st = st_in
        sts = []
        for ci in range(mc):
            sb = st.to(torch.bfloat16)
            sts.append(sb)
            st = alpha_f[ci] * st - torch.matmul(R_t[ci], sb).float() + N_t[ci].float()
        out = core + torch.matmul(C_h, torch.stack(sts, dim=0))
        return out.permute(0, 2, 1, 3).reshape(mc * tc, HV, Kdim).to(torch.bfloat16), st

    for mc in (8, 16):
        for bfi in (False, True):
            cfn = torch.compile(_unique_fn(lambda qm, km, vm, gm, bm, si, _bfi=bfi: gdn_macro_step(qm, km, vm, gm, bm, si, _bfi)),
                                backend="hpu_backend", dynamic=False)
            n_mac = 64 // mc
            qm_all = q.view(n_mac, mc, 128, 16, 128)
            km_all = k.view(n_mac, mc, 128, 16, 128)
            vm_all = v.view(n_mac, mc, 128, 32, 128)
            gm_all = g.view(n_mac, mc, 128, 32)
            bm_all = beta.view(n_mac, mc, 128, 32)
            for _ in range(2):
                st = st0[0].float().transpose(-1, -2)
                for mi in range(n_mac):
                    _, st = cfn(qm_all[mi], km_all[mi], vm_all[mi], gm_all[mi], bm_all[mi], st)
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            for _ in range(8):
                st = st0[0].float().transpose(-1, -2)
                outs = []
                for mi in range(n_mac):
                    om, st = cfn(qm_all[mi], km_all[mi], vm_all[mi], gm_all[mi], bm_all[mi], st)
                    outs.append(om)
                o_full = torch.cat(outs, dim=0).unsqueeze(0)
                s_full = st.to(torch.bfloat16).transpose(-1, -2).unsqueeze(0)
            torch.hpu.synchronize()
            dt = (time.perf_counter() - t0) / 8 * 1000.0
            print(f"  macro(mc={mc:2d}, bf_inv={str(bfi):5s})       : {dt:.3f}ms/L (30L={dt*30:.1f}ms, {m0/dt:.2f}x) o_cos={cos_sim(o0, o_full):.6f} s_cos={cos_sim(s0, s_full):.6f}", flush=True)

    # Also test single-graph block8 + bf_inv
    def gdn_full_b8(q_, k_, v_, g_, b_, s_, use_bf_inv: bool):
        S, tc, Hk, HV, Kdim = 1, 128, 16, 32, 128
        C = 64
        qf = _l2norm_fp32_rsqrt(q_).to(torch.bfloat16).view(S, C, tc, Hk, Kdim).permute(0, 1, 3, 2, 4)
        kf = _l2norm_fp32_rsqrt(k_).to(torch.bfloat16).view(S, C, tc, Hk, Kdim).permute(0, 1, 3, 2, 4)
        vh = v_.view(S, C, tc, HV, Kdim).permute(0, 1, 3, 2, 4)
        gh = g_.view(S, C, tc, HV).permute(0, 1, 3, 2)
        bh = b_.view(S, C, tc, HV).permute(0, 1, 3, 2)
        g_cs = torch.cumsum(gh, dim=-1)
        cb = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.bool), 0)
        sf32 = torch.tril(torch.ones((tc, tc), device=dev, dtype=torch.float32), -1)
        cm = cb.to(torch.bfloat16)
        eye = torch.eye(tc, device=dev, dtype=torch.float32)
        gd = g_cs.unsqueeze(-1) - g_cs.unsqueeze(-2)
        pd = torch.where(cb, torch.exp(torch.where(cb, gd, torch.zeros_like(gd))), torch.zeros_like(gd))
        kk = torch.matmul(kf, kf.transpose(-1, -2)).to(torch.float32).repeat_interleave(2, dim=2)
        qk = torch.matmul(qf, kf.transpose(-1, -2)).repeat_interleave(2, dim=2)
        qh = qf.repeat_interleave(2, dim=2)
        kh = kf.repeat_interleave(2, dim=2)
        L_flat = (eye + (kk * bh.unsqueeze(-1) * pd) * sf32).reshape(C * HV, tc, tc)
        inv = (inv_hybrid_bf(L_flat) if use_bf_inv else _rec2x2_inv_unit_tril_fp32(L_flat).to(torch.bfloat16)).reshape(S, C, HV, tc, tc)
        g_exp_f = torch.exp(g_cs)
        u = torch.matmul(inv, vh * bh.to(torch.bfloat16).unsqueeze(-1))
        w = torch.matmul(inv, kh * (bh * g_exp_f).to(torch.bfloat16).unsqueeze(-1))
        g_last = g_cs[..., -1:]
        g_exp = g_exp_f.to(torch.bfloat16)
        d_exp = torch.exp(g_last - g_cs).to(torch.bfloat16)
        scale = Kdim ** -0.5
        A = (qk * pd.to(torch.bfloat16)) * cm
        core = torch.matmul(A, u) * scale
        C_h = (qh * g_exp.unsqueeze(-1) - torch.matmul(A, w)) * scale
        kht = kh.transpose(-1, -2)
        N_t = torch.matmul(kht, u * d_exp.unsqueeze(-1))
        R_t = torch.matmul(kht, w * d_exp.unsqueeze(-1))
        alpha_f = torch.exp(g_last).unsqueeze(-1)
        nb, bs = 8, 8
        Rf = R_t.reshape(nb, bs, HV, Kdim, Kdim).transpose(1, 2).reshape(nb * HV, bs, Kdim, Kdim)
        Nf = N_t.reshape(nb, bs, HV, Kdim, Kdim).transpose(1, 2).reshape(nb * HV, bs, Kdim, Kdim)
        af = alpha_f.reshape(nb, bs, HV, 1, 1).transpose(1, 2).reshape(nb * HV, bs, 1, 1)
        ey = eye.unsqueeze(0)
        Ma = ey.expand(nb * HV, Kdim, Kdim).clone()
        Pa = torch.zeros(nb * HV, Kdim, Kdim, device=dev, dtype=torch.float32)
        Ml, Pl = [], []
        for j in range(bs):
            Ml.append(Ma.to(torch.bfloat16)); Pl.append(Pa.to(torch.bfloat16))
            mj = (af[:, j] * ey - Rf[:, j].float()).to(torch.bfloat16)
            Ma = torch.matmul(mj, Ma.to(torch.bfloat16)).float()
            Pa = Nf[:, j].float() + torch.matmul(mj, Pa.to(torch.bfloat16)).float()
        Ma_b = Ma.reshape(nb, HV, Kdim, Kdim).to(torch.bfloat16)
        Pa_b = Pa.reshape(nb, HV, Kdim, Kdim)
        st = s_.to(torch.float32).transpose(-1, -2).squeeze(0)
        bst = []
        for bi in range(nb):
            bst.append(st.to(torch.bfloat16))
            st = torch.matmul(Ma_b[bi], st.to(torch.bfloat16)).float() + Pa_b[bi]
        bst_f = torch.stack(bst, 0).reshape(nb * HV, 1, Kdim, Kdim).expand(nb * HV, bs, Kdim, Kdim)
        all_st = (torch.matmul(torch.stack(Ml, 1), bst_f) + torch.stack(Pl, 1)).reshape(nb, HV, bs, Kdim, Kdim).transpose(1, 2).reshape(1, C, HV, Kdim, Kdim)
        out = (core + torch.matmul(C_h, all_st)).permute(0, 1, 3, 2, 4).reshape(1, 8192, HV, Kdim).to(torch.bfloat16)
        return out, st.to(torch.bfloat16).transpose(-1, -2).unsqueeze(0)

    for bfi in (False, True):
        mb, (ob, sb) = bench(lambda q_, k_, v_, g_, b_, s_, _bfi=bfi: gdn_full_b8(q_, k_, v_, g_, b_, s_, _bfi),
                             (q, k, v, g, beta, st0), iters=8, warm=2)
        print(f"  full_graph block8 (bf_inv={str(bfi):5s}) : {mb:.3f}ms/L (30L={mb*30:.1f}ms, {m0/mb:.2f}x) o_cos={cos_sim(o0, ob):.6f} s_cos={cos_sim(s0, sb):.6f}", flush=True)


def sec_w2_indexer(dev):
    print("\n================ W2 QSA Indexer (1 chunk G=16384 = 512 blks; 256K=40x, 512K=80x) ================", flush=True)
    L, H, D, G = 8192, 4, 128, 16384
    q_bf = torch.randn(1, L * H, D, device=dev, dtype=torch.bfloat16) * 0.5
    k_bf = torch.randn(1, G, D, device=dev, dtype=torch.bfloat16) * 0.5
    inv = 1.0 / FP8_MAX
    sq = ((q_bf.abs().max() + 1e-8) * inv).float().reshape(1)
    q_f8 = torch.ops.hpu.cast_to_fp8_v2(q_bf, 1.0 / sq, False, False, torch.float8_e4m3fn)[0]
    sk = ((k_bf.abs().max() + 1e-8) * inv).float().reshape(1)
    k_f8 = torch.ops.hpu.cast_to_fp8_v2(k_bf, 1.0 / sk, False, False, torch.float8_e4m3fn)[0]

    def bf16_sum(q_, k_):
        return F.relu(torch.bmm(q_, k_.transpose(1, 2)).view(1, L, H, G)).sum(dim=2)

    def fp8_sum(q_, k_, sq_, sk_):
        return F.relu(torch.ops.hpu.fp8_gemm_v2(q_, False, k_, True, None, torch.bfloat16, sq_, sk_, None, False).view(1, L, H, G)).sum(dim=2)

    m_bf, s_bf = bench(bf16_sum, (q_bf, k_bf), iters=6, warm=2)
    m_f8, s_f8 = bench(fp8_sum, (q_f8, k_f8, sq, sk), iters=6, warm=2)
    # Check Top-512 recall on 1024 sample rows
    top_bf = torch.topk(s_bf[0, :1024].float(), 512, dim=-1).indices.cpu()
    top_f8 = torch.topk(s_f8[0, :1024].float(), 512, dim=-1).indices.cpu()
    ov = [len(set(top_bf[i].tolist()) & set(top_f8[i].tolist())) / 512.0 for i in range(1024)]
    print(f"  BF16 bmm+relu+sum (G=16384): {m_bf:.3f}ms (256K 40x={m_bf*40:.1f}ms, 512K 80x={m_bf*80:.1f}ms)", flush=True)
    print(f"  FP8  gemm+relu+sum(G=16384): {m_f8:.3f}ms (256K 40x={m_f8*40:.1f}ms, 512K 80x={m_f8*80:.1f}ms, {m_bf/m_f8:.2f}x) | top512_recall={sum(ov)/len(ov)*100:.2f}%", flush=True)

    # Also test q_sub=2048 inside compiled fp8_sum + gmax
    for q_sub in (2048, 4096):
        def fp8_sum_sub(q_, k_, sq_, sk_, _qs=q_sub):
            outs = []
            for s in range(0, L, _qs):
                qi = q_[:, s*H:(s+_qs)*H]
                outs.append(F.relu(torch.ops.hpu.fp8_gemm_v2(qi, False, k_, True, None, torch.bfloat16, sq_, sk_, None, False).view(1, _qs, H, G)).sum(dim=2))
            return torch.cat(outs, dim=1)
        ms, _ = bench(fp8_sum_sub, (q_f8, k_f8, sq, sk), iters=6, warm=2)
        print(f"  FP8  gemm+relu+sum q_sub={q_sub}: {ms:.3f}ms (256K 40x={ms*40:.1f}ms, 512K 80x={ms*80:.1f}ms)", flush=True)


def sec_w3_qsa(dev):
    print("\n================ W3 QSA Regime-1 @ 32K FP8 & Incr 8K KV Quant ================", flush=True)
    L, Hq, Hkv, D = 8192, 16, 2, 256
    sc = D ** -0.5
    qss = torch.tensor([128.0], device=dev, dtype=torch.float32)
    dss = torch.tensor([1.0 / 128.0], device=dev, dtype=torch.float32)
    inv = 1.0 / FP8_MAX

    q = torch.randn(1, Hq, L, D, device=dev, dtype=torch.bfloat16) * 0.5
    sq = ((q.abs().max() + 1e-8) * inv).float().reshape(1)
    q8 = torch.ops.hpu.cast_to_fp8_v2(q, 1.0 / sq, False, False, torch.float8_e4m3fn)[0]

    for kv_len, qt in ((16384, 2048), (32768, 1024), (32768, 2048)):
        k = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn(1, Hkv, kv_len, D, device=dev, dtype=torch.bfloat16) * 0.5
        sk = ((k.abs().max() + 1e-8) * inv).float().reshape(1)
        sv = ((v.abs().max() + 1e-8) * inv).float().reshape(1)
        k8 = torch.ops.hpu.cast_to_fp8_v2(k, 1.0 / sk, False, False, torch.float8_e4m3fn)[0]
        v8 = torch.ops.hpu.cast_to_fp8_v2(v, 1.0 / sv, False, False, torch.float8_e4m3fn)[0]
        b = torch.zeros(1, 1, qt, kv_len, device=dev, dtype=torch.bfloat16)

        def r1_fp8(q_, k_, v_, b_, sq_, sk_, sv_, _qt=qt):
            outs = []
            for s in range(0, L, _qt):
                qr, kr, vr, br = gqa_input_reshape_fwd(q_[:, :, s:s + _qt], k_, v_, b_)
                o = torch.ops.hpu.fp8_sdpa_recomp_fwd.default(
                    qr, kr, vr, br, 0.0, sc, False, False, "fast",
                    sq_, sk_, sv_, qss, None, dss, False, False, None, "none", (-1, -1), None
                )[0]
                outs.append(gqa_output_reshape(o))
            return torch.cat(outs, dim=2)

        mr, _ = bench(r1_fp8, (q8, k8, v8, b, sq, sk, sv), iters=5, warm=2)
        print(f"  FP8 Regime-1 kv={kv_len//1024:2d}K qt={qt:4d}: {mr:.2f}ms/L (10L={mr*10:.1f}ms)", flush=True)
        del k, v, k8, v8, b

    # Incremental single-chunk (8K) KV quant vs full 512K KV quant
    k8k = torch.randn(8192, Hkv, D, device=dev, dtype=torch.bfloat16)
    m_q8k, _ = bench(lambda x: torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / (((x.abs().max() + 1e-8) * inv).float().reshape(1)), False, False, torch.float8_e4m3fn)[0], (k8k,))
    print(f"  Incr 8K KV quant (K+V x10L): {m_q8k*20:.2f}ms (vs full 512K re-quant 21.9ms!)", flush=True)


def main():
    dev = torch.device("hpu")
    sec_w1_hc(dev)
    sec_w1_moe(dev)
    sec_w1_gdn(dev)
    sec_w2_indexer(dev)
    sec_w3_qsa(dev)


if __name__ == "__main__":
    main()
