#!/usr/bin/env python3
"""Card 0 Silicon Parity & Latency Benchmark: Direct 3-Engine 44 MiB Rolling-SRAM FP8 MoE
vs Stage 0 pigeonhole_batched_gaudi2_fp8_moe & exact PyTorch FP32 reference!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
REPO = Path(os.environ.get("VLLM_GAUDI_DIR", Path.home() / "vllm-hpu" / "vllm-gaudi-dev"))
os.environ.setdefault("GC_KERNEL_PATH", str(REPO / "build" / "hpu" / "libvllm_qwen4_tpc_bundle.so"))
sys.path.insert(0, str(REPO))

from vllm_gaudi.ops.hpu_direct import (
    configure_scal_env,
    get_runtime,
    load_direct_ext,
    tensor_device_ptr,
)

configure_scal_env(force=True)

import torch
import torch.nn.functional as F
import habana_frameworks.torch as ht  # noqa: E402, F401
from vllm_gaudi.ops.hpu_moe_combine import pigeonhole_batched_gaudi2_fp8_moe  # noqa: E402


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def reference_moe(x, topk_ids, topk_wt, w13_t, w13_sc, w2_t, w2_sc):
    """Exact CPU FP32 reference on transposed [E, H, 2I] & [E, I, H] FP8 weights."""
    T, H = x.shape
    K = topk_ids.shape[1]
    I = w2_t.shape[1]
    out = torch.zeros((T, H), dtype=torch.float32)
    xf = x.float()
    ids = topk_ids.long()
    wts = topk_wt.float()
    for e in range(w13_t.shape[0]):
        mask = (ids == e)
        if not mask.any():
            continue
        ts, ks = mask.nonzero(as_tuple=True)
        xe = xf[ts]  # [m, H]
        w13e = w13_t[e].float() * w13_sc[e].float().unsqueeze(0)  # [H, 2I]
        gu = xe @ w13e  # [m, 2I]
        a = F.silu(gu[:, :I]) * gu[:, I:]
        w2e = w2_t[e].float() * w2_sc[e].float().unsqueeze(0)  # [I, H]
        ye = a @ w2e  # [m, H]
        out.index_add_(0, ts, ye * wts[ts, ks].unsqueeze(1))
    return out


def main() -> int:
    E, H, I, K = 256, 2048, 512, 8
    torch.manual_seed(123)
    # Touch HPU via PyTorch first
    _ = torch.ones((16,), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    ext = load_direct_ext()
    rt = get_runtime()
    moe = ext.DirectRollingSramMoE(rt, str(REPO / "build" / "hpu"))

    print("[Prewarm] Prewarming 32 MME descriptors (M=32..512 step 32 for W13 & W2)...")
    t0 = time.perf_counter()
    moe.prewarm_mme_buckets(H, I, 32, 512)
    print(f"[Prewarm] Done in {(time.perf_counter() - t0):.2f} s (cached on disk for 0ms future runs!)")

    # Allocate realistic Qwen4-35B-A3B transposed FP8 weights in HBM (512 MiB + 256 MiB)
    w13_fp8 = (torch.randn(E, H, 2 * I) * 0.5).to(torch.float8_e4m3fn).to("hpu")
    w13_sc = (torch.rand(E, 2 * I) * 0.02 + 0.005).to(torch.float32).to("hpu")
    w2_fp8 = (torch.randn(E, I, H) * 0.5).to(torch.float8_e4m3fn).to("hpu")
    w2_sc = (torch.rand(E, H) * 0.02 + 0.005).to(torch.float32).to("hpu")
    torch.hpu.synchronize()

    # Allocate reusable HBM scratch buffers for max T=8192
    T_max = 8192
    tk_pad_cap = T_max * K + E * 32 + 1024
    s_x_fp8 = torch.empty((T_max, H), dtype=torch.float8_e4m3fn, device="hpu")
    s_x_sc = torch.empty((T_max,), dtype=torch.float32, device="hpu")
    s_xp_fp8 = torch.empty((tk_pad_cap, H), dtype=torch.float8_e4m3fn, device="hpu")
    s_xp_sc = torch.empty((tk_pad_cap,), dtype=torch.float32, device="hpu")
    s_act_fp8 = torch.empty((tk_pad_cap, I), dtype=torch.float8_e4m3fn, device="hpu")
    s_wtp = torch.empty((tk_pad_cap,), dtype=torch.float32, device="hpu")
    s_srctk = torch.empty((tk_pad_cap,), dtype=torch.int32, device="hpu")
    s_y2 = torch.empty((tk_pad_cap, H), dtype=torch.bfloat16, device="hpu")
    s_ypart = torch.empty((T_max * K, H), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    sc = ext.DirectMoeScratchAddrs()
    sc.x_fp8 = tensor_device_ptr(s_x_fp8)
    sc.x_scale = tensor_device_ptr(s_x_sc)
    sc.x_perm_fp8 = tensor_device_ptr(s_xp_fp8)
    sc.x_perm_scale = tensor_device_ptr(s_xp_sc)
    sc.act_fp8 = tensor_device_ptr(s_act_fp8)
    sc.wt_perm = tensor_device_ptr(s_wtp)
    sc.src_tk = tensor_device_ptr(s_srctk)
    sc.y2_bf16 = tensor_device_ptr(s_y2)
    sc.y_partials = tensor_device_ptr(s_ypart)
    sc.tk_pad_cap = tk_pad_cap

    # 1. Exact numerical parity check at T=512 (with realistic skewed routing including hotspot > 512!)
    print("\n--- Parity Check (T=512 & T=2048 with realistic skewed routing) ---")
    for T_chk in [512, 2048]:
        x_cpu = (torch.randn(T_chk, H) * 0.5).to(torch.bfloat16)
        # Skewed router logits so experts cover 0 tokens, tiny buckets, medium buckets, AND >512 multi-slice!
        logits = torch.randn(T_chk, E)
        logits[:, 0] += 4.5  # force hotspot expert!
        logits[:, 1:5] += 2.0
        top_v, top_i = torch.topk(logits, K, dim=-1)
        top_w = F.softmax(top_v, dim=-1).to(torch.bfloat16)
        top_i = top_i.to(torch.int32)

        x_h = x_cpu.to("hpu")
        ids_h = top_i.to("hpu")
        wt_h = top_w.to("hpu")
        out_h = torch.zeros((T_chk, H), dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        st = moe.run(
            tensor_device_ptr(x_h), tensor_device_ptr(ids_h), tensor_device_ptr(wt_h),
            tensor_device_ptr(w13_fp8), tensor_device_ptr(w13_sc),
            tensor_device_ptr(w2_fp8), tensor_device_ptr(w2_sc),
            tensor_device_ptr(out_h), sc, T_chk, H, I, E, K, 224.0, 32, 512,
        )
        out_direct = out_h.cpu()

        # Compare against Stage 0 pigeonhole_batched_gaudi2_fp8_moe on the SAME inputs!
        out_s0 = pigeonhole_batched_gaudi2_fp8_moe(
            w13_fp8, w13_sc, w2_fp8, w2_sc, x_h, ids_h, wt_h,
            ep_rank=0, fp8_max=224.0, weights_transposed=True,
        )
        torch.hpu.synchronize()
        cs_s0 = cos_sim(out_direct, out_s0.cpu())

        if T_chk == 512:
            ref = reference_moe(x_cpu, top_i, top_w, w13_fp8.cpu(), w13_sc.cpu(), w2_fp8.cpu(), w2_sc.cpu())
            cs_ref = cos_sim(out_direct, ref)
            cs_s0_ref = cos_sim(out_s0.cpu(), ref)
            print(f"  T={T_chk}: Direct vs FP32 ref cos={cs_ref:.6f} (Stage0 vs ref={cs_s0_ref:.6f}), Direct vs Stage0 cos={cs_s0:.6f} | act_E={st.active_experts} slices={st.total_slices} waves={st.total_waves}")
            assert cs_ref > 0.998, f"Direct MoE parity failed vs ref: {cs_ref}"
        else:
            print(f"  T={T_chk}: Direct vs Stage0 cos={cs_s0:.6f} | act_E={st.active_experts} slices={st.total_slices} waves={st.total_waves}")
        assert cs_s0 > 0.998, f"Direct MoE parity failed vs Stage0: {cs_s0}"

    # 2. Head-to-head latency benchmark at T = 1024, 2048, 4096, 8192 (40L projection!)
    print("\n--- Latency Benchmark: Direct 3-Engine Rolling-SRAM MoE vs Stage 0 (1L & 40L) ---")
    for T in [1024, 2048, 4096, 8192]:
        x_h = (torch.randn(T, H) * 0.5).to(torch.bfloat16).to("hpu")
        logits = torch.randn(T, E)
        top_v, top_i = torch.topk(logits, K, dim=-1)
        top_w = F.softmax(top_v, dim=-1).to(torch.bfloat16).to("hpu")
        ids_h = top_i.to(torch.int32).to("hpu")
        out_h = torch.zeros((T, H), dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        # Warmup Direct
        for _ in range(3):
            st = moe.run(
                tensor_device_ptr(x_h), tensor_device_ptr(ids_h), tensor_device_ptr(top_w),
                tensor_device_ptr(w13_fp8), tensor_device_ptr(w13_sc),
                tensor_device_ptr(w2_fp8), tensor_device_ptr(w2_sc),
                tensor_device_ptr(out_h), sc, T, H, I, E, K, 224.0, 32, 512,
            )
        # Benchmark Direct (10 iters)
        iters = 10
        tot = prep = d2h = bld = exe = 0.0
        for _ in range(iters):
            st = moe.run(
                tensor_device_ptr(x_h), tensor_device_ptr(ids_h), tensor_device_ptr(top_w),
                tensor_device_ptr(w13_fp8), tensor_device_ptr(w13_sc),
                tensor_device_ptr(w2_fp8), tensor_device_ptr(w2_sc),
                tensor_device_ptr(out_h), sc, T, H, I, E, K, 224.0, 32, 512,
            )
            tot += st.total_us
            prep += st.prep_us
            d2h += st.d2h_us
            bld += st.build_us
            exe += st.exec_us
        d_ms = (tot / iters) / 1e3

        # Warmup & benchmark Stage 0 compiled pigeonhole_batched_gaudi2_fp8_moe
        @torch.compile(backend="hpu_backend", dynamic=False)
        def s0_fn(x, ti, tw):
            return pigeonhole_batched_gaudi2_fp8_moe(
                w13_fp8, w13_sc, w2_fp8, w2_sc, x, ti, tw,
                ep_rank=0, fp8_max=224.0, weights_transposed=True,
            )
        for _ in range(3):
            _ = s0_fn(x_h, ids_h, top_w)
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = s0_fn(x_h, ids_h, top_w)
        torch.hpu.synchronize()
        s0_ms = (time.perf_counter() - t0) * 1e3 / iters

        pad_pct = (st.total_padded_rows - T * K) * 100.0 / (T * K)
        print(
            f"  T={T:4d}: Direct={d_ms:.3f}ms/L ({d_ms*40:.1f}ms/40L) "
            f"[prep={prep/iters:.0f}us d2h={d2h/iters:.0f}us bld={bld/iters:.0f}us exec={exe/iters:.0f}us pad={pad_pct:.1f}%] "
            f"| Stage0={s0_ms:.3f}ms/L ({s0_ms*40:.1f}ms/40L) -> {s0_ms/d_ms:.2f}x speedup!"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
