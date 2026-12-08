#!/usr/bin/env python3
"""Benchmark sort-based Adaptive Tiered FP8 MoE & Zero-Sync Sort Pigeonhole MoE on Gaudi2."""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpFP8PerChannel

FP8_MAX = 224.0
E, H, I, K = 256, 2048, 512, 8

_PREP_CACHE = {}
_DENSE_CACHE = {}
_TIER_CACHE = {}
_INPLACE_CACHE = {}


def _prep_sort_fn(x: torch.Tensor, topk_ids: torch.Tensor, fp8_max: float):
    T = x.shape[0]
    dev = x.device
    xs = ((x.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    xf = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / xs, False, False, torch.float8_e4m3fn)[0]
    xf_pad = torch.cat([xf, torch.zeros((1, H), dtype=xf.dtype, device=dev)], dim=0)
    xs_pad = torch.cat([xs, torch.zeros((1, 1), dtype=torch.float32, device=dev)], dim=0)

    eid_i16 = topk_ids.reshape(-1).clamp(0, E - 1).to(torch.int16)
    sorted_eid, order = torch.sort(eid_i16)
    e_arange = torch.arange(E, device=dev, dtype=torch.int32)
    e_ends = torch.searchsorted(sorted_eid.to(torch.int32), e_arange, right=True).to(torch.int32)
    e_starts = F.pad(e_ends[:-1], (1, 0), value=0)
    counts = e_ends - e_starts

    order_i32 = order.to(torch.int32)
    _, inv_order = torch.sort(order_i32)
    eid_i32 = eid_i16.to(torch.int32)
    rank = inv_order.to(torch.int32) - e_starts.index_select(0, eid_i32.long())
    order_tok_pad = torch.cat([
        torch.div(order_i32, K, rounding_mode="floor"),
        torch.full((1,), T, dtype=torch.int32, device=dev),
    ], dim=0)
    return xf, xs, xf_pad, xs_pad, eid_i32, e_starts, counts, rank, order_tok_pad


def _dense_tier_fn(xf, xs, w13, s13, w2, s2, eids, valid_mask, topk_ids, topk_weights, fp8_max: float, fp32_act: bool):
    T = xf.shape[0]
    G = eids.shape[0]
    el = eids.long()
    w13_g = w13.index_select(0, el).reshape(G * 2 * I, H)
    s13_g = s13.index_select(0, el).reshape(1, G * 2 * I)
    p = torch.ops.hpu.fp8_gemm_v2(xf, False, w13_g, True, None, torch.bfloat16, xs, s13_g, None, False)
    p = p.view(T, G, 2 * I).transpose(0, 1)
    g_, u_ = p.split(I, dim=-1)
    y = (F.silu(g_.float()) * u_.float()).to(torch.bfloat16) if fp32_act else (F.silu(g_) * u_)
    ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
    eo = torch.ops.hpu.fp8_gemm_v2(
        q, False, w2.index_select(0, el), True, None, torch.bfloat16,
        ys, s2.index_select(0, el).unsqueeze(1), None, False,
    )
    eq = (topk_ids.to(torch.int32).unsqueeze(-1) == eids.view(1, 1, G)) & valid_mask.view(1, 1, G)
    gw = (eq.to(torch.bfloat16) * topk_weights.unsqueeze(-1)).sum(dim=1)
    return torch.bmm(gw.unsqueeze(1), eo.transpose(0, 1)).squeeze(1)


def _sparse_tier_fn(xf_pad, xs_pad, w13, s13, w2, s2, eids, valid_mask,
                    eid_i32, e_starts, counts, rank, order_tok_pad, tw_flat,
                    C: int, fp8_max: float, fp32_act: bool):
    T = xf_pad.shape[0] - 1
    N = T * K
    G = eids.shape[0]
    dev = xf_pad.device
    el = eids.long()
    st_g = e_starts.index_select(0, el).unsqueeze(1)
    cnt_g = counts.index_select(0, el).unsqueeze(1)
    col = torch.arange(C, device=dev, dtype=torch.int32).unsqueeze(0)
    v_gc = (col < cnt_g) & valid_mask.unsqueeze(1)
    ord_idx = torch.where(v_gc, st_g + col, torch.full_like(col, N)).reshape(-1).long()
    tok_idx = order_tok_pad.index_select(0, ord_idx).long()

    a = xf_pad.index_select(0, tok_idx).view(G, C, H)
    a_s = xs_pad.index_select(0, tok_idx).view(G, C, 1)
    p = torch.ops.hpu.fp8_gemm_v2(
        a, False, w13.index_select(0, el), True, None, torch.bfloat16,
        a_s, s13.index_select(0, el).unsqueeze(1), None, False,
    )
    g_, u_ = p.split(I, dim=-1)
    y = (F.silu(g_.float()) * u_.float()).to(torch.bfloat16) if fp32_act else (F.silu(g_) * u_)
    ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
    eo = torch.ops.hpu.fp8_gemm_v2(
        q, False, w2.index_select(0, el), True, None, torch.bfloat16,
        ys, s2.index_select(0, el).unsqueeze(1), None, False,
    ).view(G * C, H)
    eo_pad = torch.cat([eo, torch.zeros((1, H), dtype=eo.dtype, device=dev)], dim=0)

    emap = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
    target_e = torch.where(valid_mask, el, torch.full_like(el, E))
    emap.scatter_(0, target_e, torch.arange(G, dtype=torch.int32, device=dev))
    j = emap.index_select(0, eid_i32.long())
    hit = (j >= 0) & (rank < C)
    slot = torch.where(hit, j * C + rank, torch.full_like(j, G * C)).long()
    w_hit = torch.where(hit, tw_flat, torch.zeros_like(tw_flat)).view(T, 1, K)
    return torch.bmm(w_hit, eo_pad.index_select(0, slot).view(T, K, H)).squeeze(1)


def _inplace_tier_fn(xf_pad, xs_pad, w13, s13, w2, s2,
                     eid_i32, e_starts, counts, rank, order_tok_pad, tw_flat,
                     C: int, fp8_max: float, fp32_act: bool):
    T = xf_pad.shape[0] - 1
    N = T * K
    dev = xf_pad.device
    col = torch.arange(C, device=dev, dtype=torch.int32).unsqueeze(0)
    v_gc = col < counts.unsqueeze(1)
    ord_idx = torch.where(v_gc, e_starts.unsqueeze(1) + col, torch.full_like(col, N)).reshape(-1).long()
    tok_idx = order_tok_pad.index_select(0, ord_idx).long()

    a = xf_pad.index_select(0, tok_idx).view(E, C, H)
    a_s = xs_pad.index_select(0, tok_idx).view(E, C, 1)
    p = torch.ops.hpu.fp8_gemm_v2(a, False, w13, True, None, torch.bfloat16, a_s, s13.unsqueeze(1), None, False)
    g_, u_ = p.split(I, dim=-1)
    y = (F.silu(g_.float()) * u_.float()).to(torch.bfloat16) if fp32_act else (F.silu(g_) * u_)
    ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
    eo = torch.ops.hpu.fp8_gemm_v2(q, False, w2, True, None, torch.bfloat16, ys, s2.unsqueeze(1), None, False).view(E * C, H)
    eo_pad = torch.cat([eo, torch.zeros((1, H), dtype=eo.dtype, device=dev)], dim=0)
    hit = rank < C
    slot = torch.where(hit, eid_i32 * C + rank, torch.full_like(eid_i32, E * C)).long()
    w_hit = torch.where(hit, tw_flat, torch.zeros_like(tw_flat)).view(T, 1, K)
    return torch.bmm(w_hit, eo_pad.index_select(0, slot).view(T, K, H)).squeeze(1)


def _pigeonhole_sort_fn(w13, s13, w2, s2, x, topk_ids, topk_weights, tile_sz: int, fp8_max: float, fp32_act: bool):
    """ZERO-SYNC exact sort-based pigeonhole FP8 MoE with SRAM-bundled PyTorch SiLU+quant."""
    T = x.shape[0]
    N = T * K
    dev = x.device
    m_raw = (N + E * (tile_sz - 1)) // tile_sz
    m_tiles = max(16, ((m_raw + 15) // 16) * 16)
    ec = m_tiles * tile_sz

    xs = ((x.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    xf = torch.ops.hpu.cast_to_fp8_v2(x, 1.0 / xs, False, False, torch.float8_e4m3fn)[0]
    xf_pad = torch.cat([xf, torch.zeros((1, H), dtype=xf.dtype, device=dev)], dim=0)
    xs_pad = torch.cat([xs, torch.zeros((1, 1), dtype=torch.float32, device=dev)], dim=0)

    eid_i16 = topk_ids.reshape(-1).clamp(0, E - 1).to(torch.int16)
    sorted_eid, order = torch.sort(eid_i16)
    e_arange = torch.arange(E, device=dev, dtype=torch.int32)
    e_ends = torch.searchsorted(sorted_eid.to(torch.int32), e_arange, right=True).to(torch.int32)
    e_starts = F.pad(e_ends[:-1], (1, 0), value=0)
    counts = e_ends - e_starts

    tpe = torch.div(counts + (tile_sz - 1), tile_sz, rounding_mode="floor").to(torch.int32)
    tile_ends = torch.cumsum(tpe, dim=0, dtype=torch.int32)
    tile_starts = tile_ends - tpe
    tile_idx = torch.arange(m_tiles, device=dev, dtype=torch.int32)
    tile_eid = torch.searchsorted(tile_ends, tile_idx, right=True).clamp(0, E - 1).long()
    tile_off = (tile_idx - tile_starts.index_select(0, tile_eid)) * tile_sz
    col = torch.arange(tile_sz, device=dev, dtype=torch.int32).unsqueeze(0)
    r_in_e = tile_off.unsqueeze(1) + col
    used_t = tile_idx < tile_ends[-1]
    v_tc = (r_in_e < counts.index_select(0, tile_eid).unsqueeze(1)) & used_t.unsqueeze(1)
    ord_idx = torch.where(v_tc, e_starts.index_select(0, tile_eid).unsqueeze(1) + r_in_e,
                          torch.full_like(r_in_e, N)).reshape(-1).long()
    order_i32 = order.to(torch.int32)
    order_tok_pad = torch.cat([
        torch.div(order_i32, K, rounding_mode="floor"),
        torch.full((1,), T, dtype=torch.int32, device=dev),
    ], dim=0)
    tok_idx = order_tok_pad.index_select(0, ord_idx).long()

    a = xf_pad.index_select(0, tok_idx).view(m_tiles, tile_sz, H)
    a_s = xs_pad.index_select(0, tok_idx).view(m_tiles, tile_sz, 1)
    p = torch.ops.hpu.fp8_gemm_v2(
        a, False, w13.index_select(0, tile_eid), True, None, torch.bfloat16,
        a_s, s13.index_select(0, tile_eid).unsqueeze(1), None, False,
    )
    g_, u_ = p.split(I, dim=-1)
    y = (F.silu(g_.float()) * u_.float()).to(torch.bfloat16) if fp32_act else (F.silu(g_) * u_)
    ys = ((y.abs().amax(dim=-1, keepdim=True) + 1e-8) * (1.0 / fp8_max)).float()
    q = torch.ops.hpu.cast_to_fp8_v2(y, 1.0 / ys, False, False, torch.float8_e4m3fn)[0]
    eo = torch.ops.hpu.fp8_gemm_v2(
        q, False, w2.index_select(0, tile_eid), True, None, torch.bfloat16,
        ys, s2.index_select(0, tile_eid).unsqueeze(1), None, False,
    ).view(ec, H)

    _, inv_order = torch.sort(order_i32)
    eid_l = eid_i16.long()
    rank = inv_order.to(torch.int32) - e_starts.index_select(0, eid_l)
    slot = (tile_starts.index_select(0, eid_l) * tile_sz + rank).long()
    tw = topk_weights.to(torch.bfloat16).view(T, 1, K)
    return torch.bmm(tw, eo.index_select(0, slot).view(T, K, H)).squeeze(1)


_G_BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
_C_BUCKETS = (64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096)


def _ceil_b(v, bs):
    for b in bs:
        if v <= b:
            return b
    return bs[-1]


def plan_tiers(counts: list[int], T: int):
    dense = [e for e, c in enumerate(counts) if c >= int(T * 0.45)]
    rem = sorted([(c, e) for e, c in enumerate(counts) if 0 < c < int(T * 0.45)], reverse=True)
    if not rem:
        return dense, []
    n = len(rem)
    INF = 1e9
    dp = [[(INF, -1, 0, 0) for _ in range(n + 1)] for _ in range(4)]
    dp[0][0] = (0.0, -1, 0, 0)
    for k in range(1, 4):
        for i in range(1, n + 1):
            best = (INF, -1, 0, 0)
            for j in range(i):
                pc = dp[k - 1][j][0]
                if pc >= INF:
                    continue
                cnt = i - j
                cmax = rem[j][0]
                gp = _ceil_b(cnt, _G_BUCKETS)
                cp = _ceil_b(cmax, _C_BUCKETS)
                w_cost = 0.0 if (cnt == E and gp == E) else gp * 0.0035
                cost = pc + 0.48 + w_cost + gp * cp * 2.0e-5
                if cost < best[0]:
                    best = (cost, j, gp, cp)
            dp[k][i] = best
    best_k = min((1, 2, 3), key=lambda k: dp[k][n][0])
    tiers = []
    idx = n
    for k in range(best_k, 0, -1):
        _, j, gp, cp = dp[k][idx]
        tiers.append((gp, cp, [e for _, e in rem[j:idx]]))
        idx = j
    tiers.reverse()
    return dense, tiers


def run_tiered(w13, s13, w2, s2, x, topk_ids, topk_weights, fp32_act=False):
    T = x.shape[0]
    dev = x.device
    if T not in _PREP_CACHE:
        _PREP_CACHE[T] = torch.compile(_prep_sort_fn, backend="hpu_backend", dynamic=False)
    xf, xs, xf_pad, xs_pad, eid_i32, e_starts, counts, rank, order_tok_pad = _PREP_CACHE[T](x, topk_ids, FP8_MAX)
    cnt_cpu = counts.to("cpu").tolist()
    dense, tiers = plan_tiers(cnt_cpu, T)
    tw_bf = topk_weights.to(torch.bfloat16)
    tw_flat = tw_bf.reshape(-1)
    out = None

    if dense:
        gd = _ceil_b(len(dense), (1, 2, 4, 6, 8, 12, 16))
        key = (T, gd, fp32_act)
        if key not in _DENSE_CACHE:
            _DENSE_CACHE[key] = torch.compile(_dense_tier_fn, backend="hpu_backend", dynamic=False)
        n_d = len(dense)
        eids_t = torch.tensor(dense + [0] * (gd - n_d), dtype=torch.int32).to(dev)
        vm_t = torch.tensor([True] * n_d + [False] * (gd - n_d), dtype=torch.bool).to(dev)
        out = _DENSE_CACHE[key](xf, xs, w13, s13, w2, s2, eids_t, vm_t, topk_ids, tw_bf, FP8_MAX, fp32_act)

    for gp, cp, elist in tiers:
        if len(elist) == E and gp == E:
            key = (T, cp, fp32_act)
            if key not in _INPLACE_CACHE:
                _INPLACE_CACHE[key] = torch.compile(_inplace_tier_fn, backend="hpu_backend", dynamic=False)
            c_out = _INPLACE_CACHE[key](xf_pad, xs_pad, w13, s13, w2, s2, eid_i32, e_starts, counts, rank, order_tok_pad, tw_flat, cp, FP8_MAX, fp32_act)
        else:
            key = (T, gp, cp, fp32_act)
            if key not in _TIER_CACHE:
                _TIER_CACHE[key] = torch.compile(_sparse_tier_fn, backend="hpu_backend", dynamic=False)
            n_r = len(elist)
            eids_t = torch.tensor(elist + [0] * (gp - n_r), dtype=torch.int32).to(dev)
            vm_t = torch.tensor([True] * n_r + [False] * (gp - n_r), dtype=torch.bool).to(dev)
            c_out = _TIER_CACHE[key](xf_pad, xs_pad, w13, s13, w2, s2, eids_t, vm_t, eid_i32, e_starts, counts, rank, order_tok_pad, tw_flat, cp, FP8_MAX, fp32_act)
        out = c_out if out is None else (out + c_out)
    return out, len(dense), [(gp, cp, len(el)) for gp, cp, el in tiers]


def make_dist(kind, T, dev):
    g = torch.Generator().manual_seed(7)
    if kind == "uniform":
        p = torch.ones(E) / E
    elif kind == "alpha042":
        p = (torch.arange(E).float() + 1).pow(-0.42); p /= p.sum()
    elif kind == "real_L00":
        p = (torch.arange(E).float() + 1).pow(-1.05); p /= p.sum()
    elif kind == "real_L20":
        p = (torch.arange(E).float() + 1).pow(-1.6); p /= p.sum()
    elif kind == "real_L36":
        p = torch.zeros(E); p[:8] = 0.99; p[8:16] = 0.01; p /= p.sum()
    else:
        ids = torch.arange(K).view(1, K).expand(T, K).contiguous()
        return ids.to(dev), torch.full((T, K), 1.0 / K, dtype=torch.bfloat16, device=dev)
    ids = torch.multinomial(p.expand(T, E), K, replacement=False, generator=g)
    tw = torch.rand(T, K, generator=g) + 0.1
    return ids.to(dev), (tw / tw.sum(-1, keepdim=True)).to(torch.bfloat16).to(dev)


def main():
    dev = torch.device("hpu")
    for T in (8192, 4096, 2048, 512):
        print(f"\n=== T={T} ===", flush=True)
        g = torch.Generator().manual_seed(0)
        def qw(sh):
            w = torch.randn(*sh, generator=g) * 0.02
            s = w.abs().amax(dim=-1) / FP8_MAX
            return (w / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).to(dev), s.float().to(dev)
        w13, s13 = qw((E, 2 * I, H))
        w2, s2 = qw((E, H, I))
        x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)

        op = VllmMixtureOfExpertsOpFP8PerChannel(E, E, 0, E - 1)
        for i in range(E):
            op.w13_list[i].set_weight(w13[i]); op.w13_list[i].set_scale_inv_fp8(s13[i])
            op.w2_list[i].set_weight(w2[i]); op.w2_list[i].set_scale_inv_fp8(s2[i])
        op._cache_weight_lists()
        hab = torch.compile(lambda x_, id_, w_: op(x_, id_, w_, permuted_weights=True, activation="silu"),
                            backend="hpu_backend", dynamic=False)
        tsz = 64 if T <= 1024 else (128 if T <= 4096 else 256)
        pig = torch.compile(lambda w1, s1, w2_, s2_, x_, id_, tw_: _pigeonhole_sort_fn(w1, s1, w2_, s2_, x_, id_, tw_, tsz, FP8_MAX, False),
                            backend="hpu_backend", dynamic=False)

        kinds = ("uniform", "alpha042", "real_L00", "real_L20", "real_L36", "adversarial") if T == 8192 else ("alpha042", "real_L20")
        for kind in kinds:
            ids, tw = make_dist(kind, T, dev)
            for _ in range(2): ref = hab(x, ids, tw)
            torch.hpu.synchronize(); t0 = time.perf_counter()
            for _ in range(6): ref = hab(x, ids, tw)
            torch.hpu.synchronize(); mh = (time.perf_counter() - t0) / 6 * 1000

            for _ in range(2): opig = pig(w13, s13, w2, s2, x, ids, tw)
            torch.hpu.synchronize(); t0 = time.perf_counter()
            for _ in range(8): opig = pig(w13, s13, w2, s2, x, ids, tw)
            torch.hpu.synchronize(); mp = (time.perf_counter() - t0) / 8 * 1000

            for _ in range(2): ot, nd, tl = run_tiered(w13, s13, w2, s2, x, ids, tw)
            torch.hpu.synchronize(); t0 = time.perf_counter()
            for _ in range(8): ot, nd, tl = run_tiered(w13, s13, w2, s2, x, ids, tw)
            torch.hpu.synchronize(); mt = (time.perf_counter() - t0) / 8 * 1000

            cp = F.cosine_similarity(ref.float().flatten(), opig.float().flatten(), dim=0).item()
            ct = F.cosine_similarity(ref.float().flatten(), ot.float().flatten(), dim=0).item()
            fl = T * K * (2 * H * 2 * I + 2 * I * H)
            print(f"  {kind:11s}: hab={mh:5.2f}ms({mh*40:3.0f}) | "
                  f"PIG_SORT(ts={tsz})={mp:5.2f}ms({mp*40:3.0f}, {mh/mp:.2f}x, cos={cp:.5f}) | "
                  f"TIER_SORT={mt:5.2f}ms({mt*40:3.0f}, {mh/mt:.2f}x, {fl/mt/1e9:3.0f}TF, cos={ct:.5f}) d={nd} {tl}", flush=True)


if __name__ == "__main__":
    main()
