"""Candidate: adaptive two-pass capacity FP8 MoE for large-T prefill on Gaudi2.

Pass 1 runs one batched ``fp8_gemm_v2`` over ALL experts with a fixed per-expert
capacity ``C1`` using the expert weights in place (zero weight copies).
Pass 2 handles the overflow (rank >= C1) of the ``G2`` hottest experts with a
second batched GEMM over gathered weights (``G2`` x 3 MiB).
``C1/G2/C2`` are chosen on the host from the exact per-expert counts (one small
D2H copy per layer) and bucketed to bound the number of compiled shapes, so the
result is exact for any routing distribution.
"""
from __future__ import annotations

import torch

_C_BUCKETS = (64, 128, 192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536,
              2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384)
_G_BUCKETS = (0, 4, 8, 16, 32, 64, 128, 256)


def _bucket(v: int, buckets) -> int:
    for b in buckets:
        if v <= b:
            return b
    return ((v + 4095) // 4096) * 4096


def choose_caps(counts_cpu: list[int], E: int, fixed_c1: int | None = None):
    """Host cost model: rows computed + weight-gather penalty for pass 2."""
    best = None
    srt = sorted(counts_cpu, reverse=True)
    cands = [fixed_c1] if fixed_c1 else [c for c in _C_BUCKETS if c <= max(64, srt[0])] + [_bucket(srt[0], _C_BUCKETS)]
    for c1 in cands:
        ovf = [c - c1 for c in srt if c > c1]
        g2 = _bucket(len(ovf), _G_BUCKETS)
        c2 = _bucket(ovf[0], _C_BUCKETS) if ovf else 0
        cost = E * c1 + g2 * c2 + (240 * g2 + 4096 if g2 else 0)
        if best is None or cost < best[0]:
            best = (cost, c1, g2, c2)
    return best[1], best[2], best[3]


def _ranks(eid: torch.Tensor, counts: torch.Tensor, E: int) -> torch.Tensor:
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    N = eid.numel()
    nw = 24
    slice_len = (N + nw - 1) // nw
    pad = nw * slice_len - N
    ids2 = eid if pad == 0 else torch.cat([eid, torch.full((pad,), E, dtype=torch.int32, device=eid.device)])
    ids2 = ids2.view(nw, slice_len)
    sc = torch.zeros((nw, E + 1), dtype=torch.int32, device=eid.device).scatter_add_(
        1, ids2.long(), torch.ones_like(ids2))[:, :E]
    starts = (torch.cumsum(counts, 0, dtype=torch.int32) - counts).to(torch.int32)
    worker_starts = (starts.unsqueeze(0) + torch.cumsum(sc, 0, dtype=torch.int32) - sc).to(torch.int32).contiguous()
    _, orig = qtpc.moe_bin_pack(eid, worker_starts, counts, starts.contiguous(), counts, slice_len, 1, N)
    return orig - starts.index_select(0, eid.long())


def _expert_pass(a_fp8, a_scale, w13, s13, w2, s2, n_e, cap, I, H, out_dtype, fp8_max):
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    proj = torch.ops.hpu.fp8_gemm_v2(
        A=a_fp8.view(n_e, cap, H), trans_A=False, B=w13, trans_B=True, D=None,
        out_dtype=out_dtype, A_scale_inv=a_scale.view(n_e, cap, 1),
        B_scale_inv=s13.unsqueeze(1), bias=None, accumulate=False)
    act, act_s = qtpc.moe_silu_mul_quant(proj.view(n_e * cap, 2 * I), fp8_max)
    return torch.ops.hpu.fp8_gemm_v2(
        A=act.view(n_e, cap, I), trans_A=False, B=w2, trans_B=True, D=None,
        out_dtype=out_dtype, A_scale_inv=act_s.view(n_e, cap, 1),
        B_scale_inv=s2.unsqueeze(1), bias=None, accumulate=False).view(n_e * cap, H)


def capacity_moe_static(w13, s13, w2, s2, x, ids, tw, counts, hot_ids, C1: int, G2: int, C2: int,
                        fp8_max: float = 224.0):
    from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

    T, H = x.shape
    K = ids.shape[1]
    E = w13.shape[0]
    I = w13.shape[1] // 2
    N = T * K
    dev = x.device
    eid = ids.reshape(-1).to(torch.int32).contiguous()
    tok = torch.div(torch.arange(N, device=dev, dtype=torch.int32), K, rounding_mode="floor")
    rank = _ranks(eid, counts, E)

    x_fp8, x_scale = qtpc.quant_fp8(x.contiguous(), fp8_max)
    xq = torch.cat([x_fp8, torch.zeros((1, H), dtype=x_fp8.dtype, device=dev)], 0)
    xs = torch.cat([x_scale.view(T, 1).float(), torch.zeros((1, 1), dtype=torch.float32, device=dev)], 0)

    in1 = rank < C1
    slot1 = torch.where(in1, eid * C1 + rank, torch.full_like(eid, E * C1))
    grid1 = torch.full((E * C1 + 1,), T, dtype=torch.int32, device=dev).scatter_(0, slot1.long(), tok)[: E * C1]
    g1 = grid1.long()
    e1 = _expert_pass(xq.index_select(0, g1), xs.index_select(0, g1), w13, s13, w2, s2,
                      E, C1, I, H, x.dtype, fp8_max)
    e1 = torch.cat([e1, torch.zeros((1, H), dtype=e1.dtype, device=dev)], 0)
    gathered = e1.index_select(0, slot1.long())

    if G2 > 0:
        emap = torch.full((E + 1,), -1, dtype=torch.int32, device=dev)
        emap = emap.scatter_(0, hot_ids.long(), torch.arange(G2, dtype=torch.int32, device=dev))[:E]
        j = emap.index_select(0, eid.long())
        r2 = rank - C1
        in2 = (~in1) & (j >= 0) & (r2 < C2)
        slot2 = torch.where(in2, j * C2 + r2, torch.full_like(eid, G2 * C2))
        grid2 = torch.full((G2 * C2 + 1,), T, dtype=torch.int32, device=dev).scatter_(0, slot2.long(), tok)[: G2 * C2]
        g2 = grid2.long()
        hl = hot_ids.long()
        e2 = _expert_pass(xq.index_select(0, g2), xs.index_select(0, g2),
                          w13.index_select(0, hl), s13.index_select(0, hl),
                          w2.index_select(0, hl), s2.index_select(0, hl),
                          G2, C2, I, H, x.dtype, fp8_max)
        e2 = torch.cat([e2, torch.zeros((1, H), dtype=e2.dtype, device=dev)], 0)
        gathered = torch.where(in1.unsqueeze(-1), gathered, e2.index_select(0, slot2.long()))

    out = torch.bmm(tw.to(x.dtype).view(T, 1, K), gathered.view(T, K, H))
    return out.view(T, H)


_COMPILED: dict = {}


def capacity_fp8_moe(w13, s13, w2, s2, x, ids, tw, cap: int | None = None, fp8_max: float = 224.0,
                     compile_fn=None):
    E = w13.shape[0]
    eid = ids.reshape(-1).to(torch.int32)
    counts = torch.zeros(E, dtype=torch.int32, device=x.device).scatter_add_(
        0, eid.long(), torch.ones_like(eid))
    cnt_cpu = counts.to("cpu").tolist()  # one small D2H sync per layer
    C1, G2, C2 = choose_caps(cnt_cpu, E, cap)
    hot = sorted(range(E), key=lambda e: -cnt_cpu[e])[:G2] if G2 else []
    hot_ids = torch.tensor(hot + [0] * 0, dtype=torch.int32).to(x.device) if G2 else None
    if G2 and len(hot) < G2:
        hot_ids = torch.tensor(hot + [hot[-1]] * (G2 - len(hot)), dtype=torch.int32).to(x.device)
    return capacity_moe_static(w13, s13, w2, s2, x, ids, tw, counts, hot_ids, C1, G2, C2, fp8_max)
