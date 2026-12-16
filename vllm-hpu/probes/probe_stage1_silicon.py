#!/usr/bin/env python3
"""Stage 1 Silicon Verification on Gaudi2 Card 0 (HABANA_VISIBLE_MODULES=7).

Verifies:
  1. Zero-copy PyTorch HPU + SCAL DirectRuntime coexistence & PDMA H2D/D2H.
  2. 5xEDMA (SCAL_EDMA_COMPUTE_GROUP) HBM <-> 48 MiB SRAM bit-exact copy + bandwidth.
  3. 2xMME (SCAL_MME_COMPUTE_GROUP) FP8/BF16 GEMM (1-act & multi-act, HBM & SRAM) + TFLOPS.
  4. 24xTPC (SCAL_TPC_COMPUTE_GROUP) direct ELF launch from SRAM/HBM.
  5. True 3-Engine simultaneous overlap (5xEDMA || 2xMME || 24xTPC) + run_chain().
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# Step 0: Configure SCAL & GC_KERNEL_PATH BEFORE importing habana_frameworks.torch!
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

REPO = Path(os.environ.get("VLLM_GAUDI_DIR", Path.home() / "vllm-hpu" / "vllm-gaudi-dev"))
sys.path.insert(0, str(REPO))

from vllm_gaudi.ops.hpu_direct import (
    configure_scal_env,
    get_runtime,
    load_direct_ext,
    tensor_device_ptr,
)

scal_cfg = configure_scal_env(force=True)
print(f"[Stage1] SCAL_CFG_FILE_PATH={scal_cfg}")

import torch
import habana_frameworks.torch as ht  # noqa: E402, F401
import habana_frameworks.torch.core as htcore  # noqa: E402, F401


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())


def main() -> int:
    # Touch HPU via PyTorch first to verify zero-copy coexistence!
    warm = torch.ones((16,), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()
    print(f"[Test 1] PyTorch HPU init OK, warm ptr={hex(tensor_device_ptr(warm))}")

    ext = load_direct_ext()
    rt = get_runtime()
    print(
        f"[Test 1] DirectRuntime attached! fd={rt.device_fd()} "
        f"sram={hex(rt.sram_base())} usable={rt.sram_usable() / (1024*1024):.3f} MiB "
        f"sobs=[{rt.sob_pool_base()}+{rt.sob_pool_size()}] "
        f"mons=[{rt.mon_pool_base()}+{rt.mon_pool_size()}]"
    )

    # Test 1b: PDMA H2D / D2H round-trip directly on a PyTorch HPU tensor!
    t_pdma = torch.empty((4096,), dtype=torch.int32, device="hpu")
    torch.hpu.synchronize()
    ref_bytes = bytes((i * 37 + 11) & 0xFF for i in range(4096 * 4))
    rt.h2d_bytes(tensor_device_ptr(t_pdma), ref_bytes)
    got_bytes = rt.d2h_bytes(tensor_device_ptr(t_pdma), len(ref_bytes))
    assert got_bytes == ref_bytes, "PDMA H2D/D2H mismatch!"
    # Also verify PyTorch reads the exact bytes we wrote via Direct PDMA!
    t_cpu = t_pdma.cpu().numpy().tobytes()
    assert t_cpu == ref_bytes, "PyTorch read of PDMA-written tensor mismatch!"
    print("[Test 1] PASS: Zero-copy PyTorch <-> Direct PDMA H2D/D2H 100% bit-exact!")

    # =========================================================================
    # Test 2: 5xEDMA (SCAL_EDMA_COMPUTE_GROUP) HBM -> 48 MiB SRAM -> HBM!
    # =========================================================================
    print("\n--- Test 2: 5xEDMA HBM <-> 48 MiB SRAM ---")
    n_bytes = 16 * 1024 * 1024  # 16 MiB
    src_hbm = torch.randint(-128, 127, (n_bytes,), dtype=torch.int8, device="hpu")
    dst_hbm = torch.zeros((n_bytes,), dtype=torch.int8, device="hpu")
    torch.hpu.synchronize()

    sram = rt.sram()
    sram.reset_scratch()
    sram_buf = sram.alloc(n_bytes, 256)

    p_edma = ext.DirectPlan(rt, "edma_roundtrip")
    tok1 = p_edma.add_edma_copy(tensor_device_ptr(src_hbm), sram_buf, n_bytes)
    tok2 = p_edma.add_edma_copy(sram_buf, tensor_device_ptr(dst_hbm), n_bytes, [tok1])
    p_edma.set_terminals([tok2])
    p_edma.finalize()
    p_edma.run()

    assert torch.equal(src_hbm.cpu(), dst_hbm.cpu()), "5xEDMA HBM->SRAM->HBM mismatch!"

    # Measure 5xEDMA unidirectional HBM -> SRAM bandwidth (32 MiB!)
    sram.reset_scratch()
    n_bw = 32 * 1024 * 1024
    src_bw = torch.empty((n_bw,), dtype=torch.int8, device="hpu")
    torch.hpu.synchronize()
    sram_bw = sram.alloc(n_bw, 256)
    p_bw = ext.DirectPlan(rt, "edma_bw_32m")
    t_bw = p_bw.add_edma_copy(tensor_device_ptr(src_bw), sram_bw, n_bw)
    p_bw.set_terminals([t_bw])
    p_bw.finalize()
    us_edma = rt.benchmark_plan_us(p_bw, warmup=5, iters=40)
    gbps = (n_bw / 1e9) / (us_edma / 1e6)
    print(f"[Test 2] PASS: 5xEDMA 16MiB round-trip BIT-EXACT! 32MiB HBM->SRAM: {us_edma:.1f} us ({gbps:.1f} GB/s)")

    # Test 2b: 5xEDMA memset in SRAM -> copy to HBM
    dst_ms = torch.ones((4096,), dtype=torch.int32, device="hpu")
    torch.hpu.synchronize()
    sram.reset_scratch()
    sram_ms = sram.alloc(16384, 256)
    p_ms = ext.DirectPlan(rt, "edma_memset")
    m1 = p_ms.add_edma_memset(sram_ms, 0x0000002A0000002A, 16384)
    m2 = p_ms.add_edma_copy(sram_ms, tensor_device_ptr(dst_ms), 16384, [m1])
    p_ms.set_terminals([m2])
    p_ms.finalize()
    p_ms.run()
    assert torch.all(dst_ms.cpu() == 42), f"5xEDMA memset failed: {dst_ms.cpu()[:8]}"
    print("[Test 2b] PASS: 5xEDMA hardware memset BIT-EXACT!")

    # =========================================================================
    # Test 3: 2xMME FP8 (e4m3fn) & BF16 GEMM (1-act, multi-act, and SRAM!)
    # =========================================================================
    print("\n--- Test 3: 2xMME FP8 & BF16 GEMM (HBM + 48 MiB SRAM) ---")
    for label, M, K, N, in_dt, trans_b in [
        ("FP8 1-act 128x256x256", 128, 256, 256, ext.MmeDtype.FP8_E4M3, False),
        ("FP8 multi-act 512x2048x2048", 512, 2048, 2048, ext.MmeDtype.FP8_E4M3, False),
        ("FP8 transB 256x2048x1024", 256, 2048, 1024, ext.MmeDtype.FP8_E4M3, True),
        ("BF16 128x2048x1024", 128, 2048, 1024, ext.MmeDtype.BF16, False),
    ]:
        torch.manual_seed(42)
        if in_dt == ext.MmeDtype.FP8_E4M3:
            A_cpu = (torch.randn(M, K) * 0.5).to(torch.float8_e4m3fn)
            B_cpu = (torch.randn(N, K) * 0.5).to(torch.float8_e4m3fn) if trans_b else (torch.randn(K, N) * 0.5).to(torch.float8_e4m3fn)
        else:
            A_cpu = (torch.randn(M, K) * 0.5).to(torch.bfloat16)
            B_cpu = (torch.randn(N, K) * 0.5).to(torch.bfloat16) if trans_b else (torch.randn(K, N) * 0.5).to(torch.bfloat16)
        ref = torch.matmul(A_cpu.float(), B_cpu.float().T if trans_b else B_cpu.float())

        A_h = A_cpu.to("hpu")
        B_h = B_cpu.to("hpu")
        C_h = torch.zeros((M, N), dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        key = ext.MmeShapeKey(M, K, N, in_dt, ext.MmeDtype.BF16, False, trans_b)
        t0 = time.perf_counter()
        n_acts = rt.get_mme_num_acts(key)
        t_gen = (time.perf_counter() - t0) * 1e3

        p_mme = ext.DirectPlan(rt, f"mme_{label}")
        tk = p_mme.add_mme_gemm(key, tensor_device_ptr(A_h), tensor_device_ptr(B_h), tensor_device_ptr(C_h))
        p_mme.set_terminals([tk])
        p_mme.finalize()
        p_mme.run()

        C_got = C_h.cpu()
        cs = cos_sim(C_got, ref)
        max_err = float((C_got.float() - ref).abs().max().item())
        us = rt.benchmark_plan_us(p_mme, warmup=5, iters=30)
        tflops = (2.0 * M * K * N) / (us * 1e6)
        print(f"  [{label}] acts={n_acts} desc={t_gen:.1f}ms cos={cs:.6f} max_err={max_err:.4f} time={us:.1f}us ({tflops:.1f} TF/s)")
        assert cs > 0.999, f"MME parity failed for {label}: cos={cs}"

    # Test 3b: Full 5xEDMA -> SRAM -> 2xMME -> SRAM -> 5xEDMA -> HBM pipeline in ONE plan!
    M, K, N = 512, 2048, 2048
    A_s = (torch.randn(M, K) * 0.5).to(torch.float8_e4m3fn).to("hpu")
    B_s = (torch.randn(K, N) * 0.5).to(torch.float8_e4m3fn).to("hpu")
    C_s = torch.zeros((M, N), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()
    ref_s = torch.matmul(A_s.cpu().float(), B_s.cpu().float())

    sram.reset_scratch()
    a_sram = sram.alloc(M * K, 256)
    b_sram = sram.alloc(K * N, 256)
    c_sram = sram.alloc(M * N * 2, 256)
    p_sram = ext.DirectPlan(rt, "edma_mme_sram")
    e_in = p_sram.add_edma_batch([
        ext.EdmaCopyItem(tensor_device_ptr(A_s), a_sram, M * K),
        ext.EdmaCopyItem(tensor_device_ptr(B_s), b_sram, K * N),
    ])
    m_op = p_sram.add_mme_gemm(
        ext.MmeShapeKey(M, K, N, ext.MmeDtype.FP8_E4M3, ext.MmeDtype.BF16),
        a_sram, b_sram, c_sram, 0, [e_in]
    )
    e_out = p_sram.add_edma_copy(c_sram, tensor_device_ptr(C_s), M * N * 2, [m_op])
    p_sram.set_terminals([e_out])
    p_sram.finalize()
    p_sram.run()
    cs_s = cos_sim(C_s.cpu(), ref_s)
    # Also benchmark pure SRAM->SRAM MME FP8 peak TFLOPS!
    p_peak = ext.DirectPlan(rt, "mme_sram_peak")
    # Copy A, B into SRAM once first
    p_load = ext.DirectPlan(rt, "load_ab")
    p_load.add_edma_copy(tensor_device_ptr(A_s), a_sram, M * K)
    p_load.add_edma_copy(tensor_device_ptr(B_s), b_sram, K * N)
    p_load.finalize()
    p_load.run()
    # 4 back-to-back FP8 512x2048x2048 GEMMs in SRAM
    prev = []
    for _ in range(4):
        tk = p_peak.add_mme_gemm(
            ext.MmeShapeKey(M, K, N, ext.MmeDtype.FP8_E4M3, ext.MmeDtype.BF16),
            a_sram, b_sram, c_sram, 0, prev
        )
        prev = [tk]
    p_peak.set_terminals(prev)
    p_peak.finalize()
    us_peak = rt.benchmark_plan_us(p_peak, warmup=5, iters=30) / 4.0
    tflops_peak = (2.0 * M * K * N) / (us_peak * 1e6)
    print(f"[Test 3b] PASS: 5xEDMA->SRAM->2xMME->SRAM->HBM cos={cs_s:.6f}! Pure SRAM FP8 MME: {us_peak:.1f} us ({tflops_peak:.1f} TF/s)")
    assert cs_s > 0.999

    # =========================================================================
    # Test 4: 24xTPC Direct ELF Launch (using our real Stage 0 qwen4_vllm_moe_sum_k.o!)
    # =========================================================================
    print("\n--- Test 4: 24xTPC Direct ELF Launch ---")
    obj_path = REPO / "build" / "hpu" / "qwen4_vllm_moe_sum_k.o"
    kern_addr = rt.load_tpc_elf(str(obj_path), "main")
    print(f"  Loaded qwen4_vllm_moe_sum_k.o ELF -> HBM {hex(kern_addr)}")

    # vllm_moe_sum_k(tensor ys[H, K, T], tensor out[H, T], int tokens, int topk, int hidden_size)
    T_tok, K_top, H_dim = 192, 8, 2048
    part_cpu = (torch.randn(T_tok, K_top, H_dim) * 0.25).to(torch.bfloat16)
    ref_sum = part_cpu.float().sum(dim=1).to(torch.bfloat16)
    part_h = part_cpu.to("hpu")
    out_h = torch.zeros((T_tok, H_dim), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    launch = ext.TpcKernelLaunch()
    launch.kernel_addr = kern_addr
    launch.tensors = [
        ext.TpcTensorSpec(tensor_device_ptr(part_h), ext.TpcDtype.BF16, [H_dim, K_top, T_tok]),
        ext.TpcTensorSpec(tensor_device_ptr(out_h), ext.TpcDtype.BF16, [H_dim, T_tok]),
    ]
    launch.srfs = [T_tok, K_top, H_dim]
    launch.grid_size = [T_tok * (H_dim // 128), 1, 1, 1, 1]
    launch.num_cores = 24
    launch.split_dim = 0
    launch.tpc_cmd_flags = 0x0F  # invalidate I/D/L/T caches on first run

    p_tpc = ext.DirectPlan(rt, "tpc_moe_sum_k")
    tk_tpc = p_tpc.add_tpc_grid(launch)
    p_tpc.set_terminals([tk_tpc])
    p_tpc.finalize()
    p_tpc.run()

    cs_tpc = cos_sim(out_h.cpu(), ref_sum)
    max_tpc = float((out_h.cpu().float() - ref_sum.float()).abs().max().item())
    us_tpc = rt.benchmark_plan_us(p_tpc, warmup=5, iters=50)
    print(f"[Test 4] PASS: 24xTPC Direct vllm_moe_sum_k cos={cs_tpc:.6f} max_err={max_tpc:.4f} time={us_tpc:.1f} us")
    assert cs_tpc > 0.9999

    # =========================================================================
    # Test 5: TRUE 3-ENGINE SIMULTANEOUS OVERLAP (5xEDMA || 2xMME || 24xTPC) + run_chain!
    # =========================================================================
    print("\n--- Test 5: True 3-Engine Overlap (5xEDMA || 2xMME || 24xTPC) & run_chain ---")
    # Balance all 3 engines around ~160-200 us so theoretical 3-engine speedup approaches 3.0x!
    # - 5xEDMA: 6x 16 MiB HBM->SRAM (~130 us)
    # - 2xMME: 18x FP8 512x2048x2048 in SRAM (~150 us, also measures peak FP8 TFLOPS!)
    # - 24xTPC: 3x T=768 moe_sum_k (~165 us)
    sram.reset_scratch()
    s_edma_dst = sram.alloc(16 * 1024 * 1024, 256)
    s_mme_a = sram.alloc(512 * 2048, 256)
    s_mme_b = sram.alloc(2048 * 2048, 256)
    s_mme_c = sram.alloc(512 * 2048 * 2, 256)

    p_pre = ext.DirectPlan(rt, "pre_mme")
    p_pre.add_edma_copy(tensor_device_ptr(A_s), s_mme_a, 512 * 2048)
    p_pre.add_edma_copy(tensor_device_ptr(B_s), s_mme_b, 2048 * 2048)
    p_pre.finalize()
    p_pre.run()

    T_ov = 768
    part_ov = (torch.randn(T_ov, K_top, H_dim) * 0.25).to(torch.bfloat16).to("hpu")
    out_ov = torch.zeros((T_ov, H_dim), dtype=torch.bfloat16, device="hpu")
    edma_src_ov = torch.randint(-128, 127, (16 * 1024 * 1024,), dtype=torch.int8, device="hpu")
    edma_dst_ov = torch.zeros((16 * 1024 * 1024,), dtype=torch.int8, device="hpu")
    C_ov = torch.zeros((512, 2048), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    launch_ov = ext.TpcKernelLaunch()
    launch_ov.kernel_addr = kern_addr
    launch_ov.tensors = [
        ext.TpcTensorSpec(tensor_device_ptr(part_ov), ext.TpcDtype.BF16, [H_dim, K_top, T_ov]),
        ext.TpcTensorSpec(tensor_device_ptr(out_ov), ext.TpcDtype.BF16, [H_dim, T_ov]),
    ]
    launch_ov.srfs = [T_ov, K_top, H_dim]
    launch_ov.grid_size = [T_ov * (H_dim // 128), 1, 1, 1, 1]
    launch_ov.num_cores = 24
    launch_ov.split_dim = 0
    launch_ov.tpc_cmd_flags = 0x0E

    REPS_E, REPS_M, REPS_T = 8, 22, 3
    p_solo_edma = ext.DirectPlan(rt, "solo_edma")
    prev = []
    for _ in range(REPS_E):
        prev = [p_solo_edma.add_edma_copy(tensor_device_ptr(edma_src_ov), s_edma_dst, 16 * 1024 * 1024, prev)]
    p_solo_edma.set_terminals(prev)
    p_solo_edma.finalize()

    p_solo_mme = ext.DirectPlan(rt, "solo_mme")
    prev = []
    for _ in range(REPS_M):
        prev = [p_solo_mme.add_mme_gemm(ext.MmeShapeKey(512, 2048, 2048, ext.MmeDtype.FP8_E4M3, ext.MmeDtype.BF16), s_mme_a, s_mme_b, s_mme_c, 0, prev)]
    p_solo_mme.set_terminals(prev)
    p_solo_mme.finalize()

    p_solo_tpc = ext.DirectPlan(rt, "solo_tpc")
    prev = []
    for _ in range(REPS_T):
        prev = [p_solo_tpc.add_tpc_grid(launch_ov, prev)]
    p_solo_tpc.set_terminals(prev)
    p_solo_tpc.finalize()

    # Run ALL THREE IN PARALLEL in ONE DirectPlan!
    p_3eng = ext.DirectPlan(rt, "overlap_3engine")
    pe, pm, pt = [], [], []
    for _ in range(REPS_E):
        pe = [p_3eng.add_edma_copy(tensor_device_ptr(edma_src_ov), s_edma_dst, 16 * 1024 * 1024, pe)]
    for _ in range(REPS_M):
        pm = [p_3eng.add_mme_gemm(ext.MmeShapeKey(512, 2048, 2048, ext.MmeDtype.FP8_E4M3, ext.MmeDtype.BF16), s_mme_a, s_mme_b, s_mme_c, 0, pm)]
    for _ in range(REPS_T):
        pt = [p_3eng.add_tpc_grid(launch_ov, pt)]
    fin_e = p_3eng.add_edma_batch([
        ext.EdmaCopyItem(s_edma_dst, tensor_device_ptr(edma_dst_ov), 16 * 1024 * 1024),
        ext.EdmaCopyItem(s_mme_c, tensor_device_ptr(C_ov), 512 * 2048 * 2),
    ], pe + pm)
    p_3eng.set_terminals([fin_e] + pt)
    p_3eng.finalize()

    us_e = rt.benchmark_plan_us(p_solo_edma, warmup=5, iters=30)
    us_m = rt.benchmark_plan_us(p_solo_mme, warmup=5, iters=30)
    us_t = rt.benchmark_plan_us(p_solo_tpc, warmup=5, iters=30)

    # Pure 3-engine overlapped benchmark (without readback copy)
    p_3eng_bench = ext.DirectPlan(rt, "overlap_3engine_bench")
    pe, pm, pt = [], [], []
    for _ in range(REPS_E):
        pe = [p_3eng_bench.add_edma_copy(tensor_device_ptr(edma_src_ov), s_edma_dst, 16 * 1024 * 1024, pe)]
    for _ in range(REPS_M):
        pm = [p_3eng_bench.add_mme_gemm(ext.MmeShapeKey(512, 2048, 2048, ext.MmeDtype.FP8_E4M3, ext.MmeDtype.BF16), s_mme_a, s_mme_b, s_mme_c, 0, pm)]
    for _ in range(REPS_T):
        pt = [p_3eng_bench.add_tpc_grid(launch_ov, pt)]
    p_3eng_bench.set_terminals(pe + pm + pt)
    p_3eng_bench.finalize()

    p_3eng.run()
    assert torch.equal(edma_src_ov.cpu(), edma_dst_ov.cpu()), "3-engine EDMA corrupted!"
    assert cos_sim(C_ov.cpu(), ref_s) > 0.999, "3-engine MME corrupted!"
    assert cos_sim(out_ov.cpu(), part_ov.cpu().float().sum(dim=1)) > 0.9999, "3-engine TPC corrupted!"

    us_ov = rt.benchmark_plan_us(p_3eng_bench, warmup=5, iters=30)
    us_sum = us_e + us_m + us_t
    speedup = us_sum / us_ov
    mme_tf = (REPS_M * 2.0 * 512 * 2048 * 2048) / (us_m * 1e6)
    edma_gbps = (REPS_E * 16 * 1024 * 1024 / 1e9) / (us_e / 1e6)
    print(
        f"[Test 5] PASS: 3-ENGINE OVERLAP VERIFIED BIT-CLEAN!\n"
        f"         Solo: 5xEDMA={us_e:.1f}us ({edma_gbps:.1f} GB/s), 2xMME={us_m:.1f}us ({mme_tf:.1f} TF/s), 24xTPC={us_t:.1f}us\n"
        f"         Serial sum={us_sum:.1f}us vs Overlapped (5xEDMA || 2xMME || 24xTPC)={us_ov:.1f}us -> {speedup:.2f}x true 3-engine concurrency!"
    )
    assert speedup > 1.9, f"Expected >1.9x overlap speedup, got {speedup:.2f}x"

    # Test 5b: run_chain() on-device plan chaining!
    t0 = time.perf_counter()
    rt.run_chain([p_solo_edma, p_solo_mme, p_solo_tpc])
    t_ch = (time.perf_counter() - t0) * 1e6
    print(f"[Test 5b] PASS: run_chain([edma, mme, tpc]) completed cleanly in {t_ch:.1f} us!")

    # Test 6: Verify PyTorch HPU ops STILL work seamlessly AFTER Direct plans!
    post_a = torch.randn((256, 256), dtype=torch.bfloat16, device="hpu")
    post_b = torch.randn((256, 256), dtype=torch.bfloat16, device="hpu")
    post_c = torch.matmul(post_a, post_b)
    torch.hpu.synchronize()
    assert cos_sim(post_c.cpu(), torch.matmul(post_a.cpu().float(), post_b.cpu().float())) > 0.999
    print("[Test 6] PASS: PyTorch HPU post-Direct coexistence 100% healthy!")
    print("\n=== ALL STAGE 1 SILICON GATES PASSED! ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
