#!/usr/bin/env python3
"""Card 0 parity + A/B latency microbenchmark for S0.1 Transposed Outer-Product TPC-C MoE."""
from __future__ import annotations

import os
import time
import types
import torch
import torch.nn.functional as F

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE", "0")

import habana_frameworks.torch as ht  # noqa: F401
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc
from vllm_gaudi.ops.hpu_moe_combine import GAUDI2_FP8_MAX, gaudi2_dynamic_fp8_quant


def cpu_ref_moe(x, w13, s13, w2, s2, topk_ids, topk_weights):
    xf = x.float()
    w13f = w13.float() * s13.float().unsqueeze(-1)
    w2f = w2.float() * s2.float().unsqueeze(-1)
    T, H = xf.shape
    K = topk_ids.shape[1]
    I = w13f.shape[1] // 2
    out = torch.zeros((T, H), dtype=torch.float32)
    for t in range(T):
        for k in range(K):
            e = int(topk_ids[t, k].item())
            w = float(topk_weights[t, k].item())
            p = F.linear(xf[t : t + 1], w13f[e])
            g, u = p[:, :I], p[:, I:]
            a = F.silu(g) * u
            o = F.linear(a, w2f[e])
            out[t] += w * o[0]
    return out.to(torch.bfloat16)


def main():
    assert qtpc.available, "qtpc not available! Check GC_KERNEL_PATH."
    dev = torch.device("hpu")
    E, H, I, K = 256, 2048, 512, 8
    torch.manual_seed(42)

    print("[1] Allocating Qwen4-sized FP8 MoE weights (E=256, H=2048, I=512)...", flush=True)
    w13_cpu = (torch.randn((E, 2 * I, H), dtype=torch.bfloat16) * 0.4).clamp(-224, 224).to(torch.float8_e4m3fn)
    s13_cpu = (torch.rand((E, 2 * I), dtype=torch.float32) * 0.03 + 0.005)
    w2_cpu = (torch.randn((E, H, I), dtype=torch.bfloat16) * 0.4).clamp(-224, 224).to(torch.float8_e4m3fn)
    s2_cpu = (torch.rand((E, H), dtype=torch.float32) * 0.03 + 0.005)

    w13_nk = w13_cpu.to(dev)
    s13 = s13_cpu.to(dev)
    w2_nk = w2_cpu.to(dev)
    s2 = s2_cpu.to(dev)
    # Chunked uint8 transpose on HPU (test real load-time in-place transpose path!)
    t_tr0 = time.perf_counter()
    w13_kn = torch.empty((E, H, 2 * I), dtype=torch.uint8, device=dev)
    w2_kn = torch.empty((E, I, H), dtype=torch.uint8, device=dev)
    for e0 in range(0, E, 32):
        e1 = min(e0 + 32, E)
        w13_kn[e0:e1].copy_(w13_nk[e0:e1].view(torch.uint8).transpose(1, 2).contiguous())
        w2_kn[e0:e1].copy_(w2_nk[e0:e1].view(torch.uint8).transpose(1, 2).contiguous())
    w13_kn = w13_kn.view(torch.float8_e4m3fn)
    w2_kn = w2_kn.view(torch.float8_e4m3fn)
    torch.hpu.synchronize()
    print(f"    Chunked HPU transpose 1 layer: {(time.perf_counter() - t_tr0)*1000:.2f} ms", flush=True)

    # [2] Parity check across T=1, 3, 6, 12, 36, 128 + adversarial all-zero routing
    print("\n[2] Numerical Parity Verification (new trans_dedup vs CPU FP32 ref & old TPC):", flush=True)
    for label, T, mode in [
        ("T=1  distinct", 1, "rand"),
        ("T=3  MTP-corr", 3, "corr"),
        ("T=6  MTP-corr", 6, "corr"),
        ("T=12 MTP-corr", 12, "corr"),
        ("T=36 MTP-corr", 36, "corr"),
        ("T=128 rand   ", 128, "rand"),
        ("T=16 all-zero", 16, "zero"),
    ]:
        x_c = (torch.randn((T, H), dtype=torch.bfloat16) * 0.5)
        if mode == "zero":
            ids_c = torch.zeros((T, K), dtype=torch.int32)
        elif mode == "corr":
            # Simulate correlated MTP verify/batch routing (~50% expert overlap)
            base = torch.stack([torch.randperm(64, dtype=torch.int32)[:K] for _ in range(T)])
            ids_c = base
        else:
            ids_c = torch.stack([torch.randperm(E, dtype=torch.int32)[:K] for _ in range(T)])
        wts_c = F.softmax(torch.randn((T, K), dtype=torch.float32), dim=-1)

        x = x_c.to(dev)
        ids = ids_c.to(dev)
        wts = wts_c.to(dev)

        x_fp8, x_sc = gaudi2_dynamic_fp8_quant(x, GAUDI2_FP8_MAX)
        out_new = qtpc.moe_fp8_trans_dedup(x_fp8, x_sc, w13_kn, s13, w2_kn, s2, ids, wts, GAUDI2_FP8_MAX)
        act_old, sc_old = qtpc.moe_fp8_w13_silu(x_fp8, x_sc, w13_nk, s13, ids, GAUDI2_FP8_MAX)
        out_old = qtpc.moe_fp8_w2_reduce(act_old, sc_old, w2_nk, s2, ids, wts)
        torch.hpu.synchronize()

        ref = cpu_ref_moe(x_c, w13_cpu, s13_cpu, w2_cpu, s2_cpu, ids_c, wts_c)
        on = out_new.cpu().float()
        oo = out_old.cpu().float()
        rf = ref.float()
        cos_new = F.cosine_similarity(on.flatten().unsqueeze(0), rf.flatten().unsqueeze(0)).item()
        cos_old = F.cosine_similarity(oo.flatten().unsqueeze(0), rf.flatten().unsqueeze(0)).item()
        cos_no = F.cosine_similarity(on.flatten().unsqueeze(0), oo.flatten().unsqueeze(0)).item()
        max_err = (on - rf).abs().max().item()
        finite = torch.isfinite(on).all().item()
        print(
            f"  {label}: finite={finite} cos(new,ref)={cos_new:.6f} cos(old,ref)={cos_old:.6f} "
            f"cos(new,old)={cos_no:.6f} max_err={max_err:.4f}",
            flush=True,
        )
        assert finite and cos_new > 0.998 and cos_no > 0.999, f"PARITY FAILED on {label}: cos_new={cos_new}, cos_no={cos_no}"

    # [3] Compiled A/B Latency Benchmark (Old TPC vs New Transposed Dedup TPC)
    print("\n[3] Compiled HPU A/B Latency Benchmark (40-layer equivalent ms):", flush=True)
    print(f"  {'Shape':18s} | {'Old TPC (us/L)':>14s} | {'New TPC (us/L)':>14s} | {'Old 40L':>8s} | {'New 40L':>8s} | {'Speedup':>7s}", flush=True)
    for label, T, pool_e in [
        ("T=1  (BS=1 K=1)", 1, 256),
        ("T=3  (BS=1 MTP)", 3, 48),
        ("T=4  (BS=1 T4) ", 4, 48),
        ("T=6  (BS=2 MTP)", 6, 64),
        ("T=12 (BS=4 MTP)", 12, 96),
        ("T=24 (BS=8 MTP)", 24, 140),
        ("T=36 (BS=12MTP)", 36, 180),
        ("T=64           ", 64, 220),
        ("T=128          ", 128, 256),
    ]:
        x = (torch.randn((T, H), dtype=torch.bfloat16) * 0.5).to(dev)
        ids = torch.stack([torch.randperm(pool_e, dtype=torch.int32)[:K] for _ in range(T)]).to(dev)
        wts = F.softmax(torch.randn((T, K), dtype=torch.float32), dim=-1).to(dev)

        def run_old(x_, ids_, wts_):
            xf, xs = qtpc.quant_fp8(x_, GAUDI2_FP8_MAX)
            af, asc = qtpc.moe_fp8_w13_silu(xf, xs, w13_nk, s13, ids_, GAUDI2_FP8_MAX)
            return qtpc.moe_fp8_w2_reduce(af, asc, w2_nk, s2, ids_, wts_)

        def run_new(x_, ids_, wts_):
            xf, xs = qtpc.quant_fp8(x_, GAUDI2_FP8_MAX)
            return qtpc.moe_fp8_trans_dedup(xf, xs, w13_kn, s13, w2_kn, s2, ids_, wts_, GAUDI2_FP8_MAX)

        fn_old = torch.compile(
            types.FunctionType(run_old.__code__.replace(co_name=f"run_old_{T}"), run_old.__globals__, f"run_old_{T}", run_old.__defaults__, run_old.__closure__),
            backend="hpu_backend", dynamic=False,
        )
        fn_new = torch.compile(
            types.FunctionType(run_new.__code__.replace(co_name=f"run_new_{T}"), run_new.__globals__, f"run_new_{T}", run_new.__defaults__, run_new.__closure__),
            backend="hpu_backend", dynamic=False,
        )
        for _ in range(5):
            fn_old(x, ids, wts)
            fn_new(x, ids, wts)
        torch.hpu.synchronize()

        iters = 80 if T <= 12 else 40
        t0 = time.perf_counter()
        for _ in range(iters):
            fn_old(x, ids, wts)
        torch.hpu.synchronize()
        us_old = (time.perf_counter() - t0) * 1e6 / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            fn_new(x, ids, wts)
        torch.hpu.synchronize()
        us_new = (time.perf_counter() - t0) * 1e6 / iters

        print(
            f"  {label:18s} | {us_old:11.1f} us | {us_new:11.1f} us | "
            f"{us_old*40/1000:6.2f}ms | {us_new*40/1000:6.2f}ms | {us_old/us_new:6.2f}x",
            flush=True,
        )

    # [4] Prefill fp8_gemm_v2 trans_B=True vs trans_B=False benchmark
    print("\n[4] Prefill fp8_gemm_v2 trans_B=True vs trans_B=False (ct=768, tile=128):", flush=True)
    ct, tile_sz = 768, 128
    a1 = (torch.randn((ct, tile_sz, H), dtype=torch.bfloat16) * 0.5).clamp(-224, 224).to(torch.float8_e4m3fn).to(dev)
    as1 = torch.ones((ct, tile_sz, 1), dtype=torch.float32, device=dev)
    a2 = (torch.randn((ct, tile_sz, I), dtype=torch.bfloat16) * 0.5).clamp(-224, 224).to(torch.float8_e4m3fn).to(dev)
    as2 = torch.ones((ct, tile_sz, 1), dtype=torch.float32, device=dev)
    eids = torch.randint(0, E, (ct,), dtype=torch.long, device=dev)
    s13_c = s13.index_select(0, eids).unsqueeze(1)
    s2_c = s2.index_select(0, eids).unsqueeze(1)

    def pf_true(a1_, as1_, a2_, as2_, eids_, s13c_, s2c_):
        w13c = w13_nk.index_select(0, eids_)
        o1 = torch.ops.hpu.fp8_gemm_v2(A=a1_, trans_A=False, B=w13c, trans_B=True, D=None, out_dtype=torch.bfloat16, A_scale_inv=as1_, B_scale_inv=s13c_, bias=None, accumulate=False)
        w2c = w2_nk.index_select(0, eids_)
        o2 = torch.ops.hpu.fp8_gemm_v2(A=a2_, trans_A=False, B=w2c, trans_B=True, D=None, out_dtype=torch.bfloat16, A_scale_inv=as2_, B_scale_inv=s2c_, bias=None, accumulate=False)
        return o1, o2

    def pf_false(a1_, as1_, a2_, as2_, eids_, s13c_, s2c_):
        w13c = w13_kn.index_select(0, eids_)
        o1 = torch.ops.hpu.fp8_gemm_v2(A=a1_, trans_A=False, B=w13c, trans_B=False, D=None, out_dtype=torch.bfloat16, A_scale_inv=as1_, B_scale_inv=s13c_, bias=None, accumulate=False)
        w2c = w2_kn.index_select(0, eids_)
        o2 = torch.ops.hpu.fp8_gemm_v2(A=a2_, trans_A=False, B=w2c, trans_B=False, D=None, out_dtype=torch.bfloat16, A_scale_inv=as2_, B_scale_inv=s2c_, bias=None, accumulate=False)
        return o1, o2

    fn_pt = torch.compile(pf_true, backend="hpu_backend", dynamic=False)
    fn_pf = torch.compile(pf_false, backend="hpu_backend", dynamic=False)
    o1t, o2t = fn_pt(a1, as1, a2, as2, eids, s13_c, s2_c)
    o1f, o2f = fn_pf(a1, as1, a2, as2, eids, s13_c, s2_c)
    torch.hpu.synchronize()
    print("  Prefill GEMM parity max_diff:", (o1t - o1f).abs().max().item(), (o2t - o2f).abs().max().item(), flush=True)
    for name, fn in [("trans_B=True ([E,N,K])", fn_pt), ("trans_B=False ([E,K,N])", fn_pf)]:
        for _ in range(5):
            fn(a1, as1, a2, as2, eids, s13_c, s2_c)
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(15):
            fn(a1, as1, a2, as2, eids, s13_c, s2_c)
        torch.hpu.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / 15
        print(f"  {name:25s}: {ms:.3f} ms / layer  ({ms*40:.1f} ms / 40L)", flush=True)


if __name__ == "__main__":
    main()
