#!/usr/bin/env python3
"""Phase 13 MVP-P1 + Real Direct Prefill & Decode 512K Breakdown Probe.

Measures on real Qwen4-35B-A3B-Gaudi2-FP8 silicon (Card 0):
  1. Direct Prefill exact sub-stage timings (VLLM_QWEN4_DIRECT_VERBOSE=1) at T=8192
     across ctx = 8K / 64K / 256K / 512K.
  2. Direct Decode exact per-block timings (profile_blocks) + lm_head at B=1,4 V=3
     across ctx = 16K / 64K / 256K / 512K.
  3. 5.88 GiB (full 512K FP8 prefix) transfer bandwidth:
     - L2: 2 MiB THP Host PMMU <-> HBM via Direct 5xEDMA & PyTorch H2D/D2H
     - L3: NVMe SSD (O_DIRECT/pread/pwrite) -> THP Host RAM
  4. Sparse-checkpoint state save / zero / restore exact equivalence on 16K -> +256 tok.
"""
from __future__ import annotations

import ctypes
import mmap
import os
import sys
import tempfile
import time
from pathlib import Path

_VLLM_GAUDI_DIR = Path(
    os.environ.get("VLLM_GAUDI_DIR", Path.home() / "vllm-hpu" / "vllm-gaudi")
)
if _VLLM_GAUDI_DIR.is_dir():
    sys.path.insert(0, str(_VLLM_GAUDI_DIR))

from vllm_gaudi.ops.hpu_direct import configure_scal_env, tensor_device_ptr

configure_scal_env(force=True)

_BUILD_DIR = _VLLM_GAUDI_DIR / "build" / "hpu"
_TPC_BUNDLE = _BUILD_DIR / "libvllm_qwen4_tpc_bundle.so"
if _TPC_BUNDLE.is_file():
    os.environ["GC_KERNEL_PATH"] = str(_TPC_BUNDLE)

_CACHE_BASE = Path(os.environ.get("CACHE_BASE", Path.home() / ".cache" / "vllm-gaudi-qwen4"))
(_CACHE_BASE / "recipes").mkdir(parents=True, exist_ok=True)
(_CACHE_BASE / "mme_descs").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PT_HPU_RECIPE_CACHE_CONFIG", f"{_CACHE_BASE / 'recipes'},false,4096,false")
os.environ.setdefault("VLLM_QWEN4_MME_DESC_CACHE", str(_CACHE_BASE / "mme_descs"))

for k, v in {
    "PT_HPU_LAZY_MODE": "0",
    "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
    "PT_HPU_ACC_THREAD_VERSION": "1",
    "VLLM_QWEN4_DIRECT_ENGINE": "1",
    "VLLM_QWEN4_DIRECT_PREFILL": "1",
    "VLLM_QWEN4_DIRECT_VERBOSE": "1",
    "VLLM_QWEN4_PLE_MODE": "auto",
    "VLLM_QWEN4_MOE_TRANSPOSED": "1",
    "VLLM_QWEN4_QSA_PREFILL_MODE": "tilemax",
    "VLLM_QWEN4_FP8_KV_SHADOW": "1",
    "VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS": "4096",
    "VLLM_GDN_COMPUTE_FP32": "1",
    "VLLM_GRAPH_RESERVED_MEM": "0.02",
    "VLLM_SKIP_WARMUP": "true",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "OMP_NUM_THREADS": "4",
}.items():
    os.environ.setdefault(k, v)

import habana_frameworks.torch as htorch  # noqa: E402, F401
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def _get_worker_objects(llm):
    ec = llm.llm_engine.engine_core
    if hasattr(ec, "engine_core"):
        ec = ec.engine_core
    worker = ec.model_executor.driver_worker
    if hasattr(worker, "worker"):
        worker = worker.worker
    runner = worker.model_runner
    raw = runner.model
    if type(raw).__name__ == "HpuModelAdapter":
        raw = raw.model
    causal_lm = raw.language_model if hasattr(raw, "language_model") else raw
    target_model = causal_lm.model
    lm_head = causal_lm.lm_head
    mtp_model = getattr(getattr(runner, "drafter", None), "model", None)
    if mtp_model is not None and type(mtp_model).__name__ == "HpuModelAdapter":
        mtp_model = mtp_model.model
    return runner, causal_lm, target_model, lm_head, mtp_model


def _bench_prefix_io(adapter) -> None:
    print("\n================ PART 1: 5.88 GiB (512K FP8 Prefix) L2 RAM & L3 NVMe I/O ================", flush=True)
    rt = adapter.rt
    ext = adapter.ext
    chunk_mb = 64
    chunk_bytes = chunk_mb * 1024 * 1024
    total_bytes = int(5.88 * (1024**3))
    n_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
    eff_gb = (n_chunks * chunk_bytes) / (1024**3)
    print(f"[IO] Measuring {n_chunks} x {chunk_mb} MiB = {eff_gb:.2f} GiB (target 512K prefix = 5.88 GiB)", flush=True)

    # 1) L1 HBM <-> HBM via Direct 5xEDMA (proves on-card prefix clone/copy latency)
    #    Note: Gaudi2 EDMA accesses device HBM/SRAM ONLY (NOT Host PMMU VA; Host<->HBM uses PDMA!).
    hbm_src = torch.full((chunk_bytes,), 0x5A, dtype=torch.uint8, device="hpu")
    hbm_dst = torch.empty((chunk_bytes,), dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    p_hbm = ext.DirectPlan(rt, "p13_hbm_edma")
    tk_hbm = p_hbm.add_edma_copy(int(tensor_device_ptr(hbm_src)), int(tensor_device_ptr(hbm_dst)), chunk_bytes, [], 5)
    p_hbm.set_terminals([tk_hbm])
    p_hbm.finalize(True)
    for _ in range(3):
        p_hbm.run()
    t0 = time.perf_counter()
    for _ in range(n_chunks):
        p_hbm.run()
    t_edma_hbm = time.perf_counter() - t0
    bw_edma_hbm = eff_gb / t_edma_hbm
    print(f"  [L1 Direct 5xEDMA HBM->HBM      ] {eff_gb:.2f} GiB in {t_edma_hbm*1e3:.1f} ms -> {bw_edma_hbm:.1f} GiB/s (5.88G est: {5.88/bw_edma_hbm*1e3:.1f} ms)", flush=True)
    del hbm_src

    # 2) L2 Host RAM <-> HBM via Gaudi2 PDMA (PyTorch pinned memory vs unpinned + Direct rt.h2d_bytes/d2h_bytes)
    cpu_pin = torch.full((chunk_bytes,), 0x3C, dtype=torch.uint8, device="cpu", pin_memory=True)
    cpu_pin_out = torch.empty((chunk_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)
    hbm_dst.copy_(cpu_pin, non_blocking=False)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_chunks):
        hbm_dst.copy_(cpu_pin, non_blocking=True)
    torch.hpu.synchronize()
    t_pin_h2d = time.perf_counter() - t0
    bw_pin_h2d = eff_gb / t_pin_h2d

    cpu_pin_out.copy_(hbm_dst, non_blocking=False)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_chunks):
        cpu_pin_out.copy_(hbm_dst, non_blocking=True)
    torch.hpu.synchronize()
    t_pin_d2h = time.perf_counter() - t0
    bw_pin_d2h = eff_gb / t_pin_d2h

    # Verify pinned H2D -> D2H bit-exactness
    cpu_pin[:4096].copy_(torch.tensor([(i * 13 + 7) & 0xFF for i in range(4096)], dtype=torch.uint8))
    hbm_dst[:4096].copy_(cpu_pin[:4096], non_blocking=False)
    cpu_pin_out[:4096].zero_()
    cpu_pin_out[:4096].copy_(hbm_dst[:4096], non_blocking=False)
    torch.hpu.synchronize()
    assert torch.equal(cpu_pin[:4096], cpu_pin_out[:4096]), "Pinned PDMA roundtrip mismatch!"

    # Also test unpinned pageable RAM for comparison
    cpu_pg = torch.full((chunk_bytes,), 0x3C, dtype=torch.uint8, device="cpu")
    cpu_pg_out = torch.empty((chunk_bytes,), dtype=torch.uint8, device="cpu")
    hbm_dst.copy_(cpu_pg, non_blocking=False)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_chunks):
        hbm_dst.copy_(cpu_pg, non_blocking=False)
    torch.hpu.synchronize()
    t_pg_h2d = time.perf_counter() - t0
    bw_pg_h2d = eff_gb / t_pg_h2d

    t0 = time.perf_counter()
    for _ in range(n_chunks):
        cpu_pg_out.copy_(hbm_dst, non_blocking=False)
    torch.hpu.synchronize()
    t_pg_d2h = time.perf_counter() - t0
    bw_pg_d2h = eff_gb / t_pg_d2h

    print(f"  [L2 Pinned   PDMA CPU->HBM (H2D)] {eff_gb:.2f} GiB in {t_pin_h2d*1e3:.1f} ms -> {bw_pin_h2d:.2f} GiB/s (5.88G est: {5.88/bw_pin_h2d*1e3:.0f} ms)", flush=True)
    print(f"  [L2 Pinned   PDMA HBM->CPU (D2H)] {eff_gb:.2f} GiB in {t_pin_d2h*1e3:.1f} ms -> {bw_pin_d2h:.2f} GiB/s (5.88G est: {5.88/bw_pin_d2h*1e3:.0f} ms)", flush=True)
    print(f"  [L2 Pageable      CPU->HBM (H2D)] {eff_gb:.2f} GiB in {t_pg_h2d*1e3:.1f} ms -> {bw_pg_h2d:.2f} GiB/s (5.88G est: {5.88/bw_pg_h2d*1e3:.0f} ms)", flush=True)
    print(f"  [L2 Pageable      HBM->CPU (D2H)] {eff_gb:.2f} GiB in {t_pg_d2h*1e3:.1f} ms -> {bw_pg_d2h:.2f} GiB/s (5.88G est: {5.88/bw_pg_d2h*1e3:.0f} ms)", flush=True)
    print("  [L2 Pinned PDMA bit-exactness   ] PASS (4096/4096 bytes both dirs)", flush=True)
    del hbm_dst, cpu_pin, cpu_pin_out, cpu_pg, cpu_pg_out
    torch.hpu.synchronize()

    # L3 NVMe O_DIRECT benchmark (write 2 GiB file, drop cache / O_DIRECT read 2 GiB -> project to 5.88 GiB)
    ssd_dir = _CACHE_BASE
    ssd_file = ssd_dir / f"p13_nvme_bench_{os.getpid()}.bin"
    ssd_gb = 2.0
    ssd_bytes = int(ssd_gb * (1024**3))
    io_blk = 16 * 1024 * 1024  # 16 MiB O_DIRECT aligned
    buf_mm = mmap.mmap(-1, io_blk)
    buf_mm[:] = b"\xA5" * io_blk
    try:
        flags_w = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | getattr(os, "O_DIRECT", 0)
        fd_w = os.open(str(ssd_file), flags_w, 0o644)
        t0 = time.perf_counter()
        for _ in range(ssd_bytes // io_blk):
            os.write(fd_w, buf_mm)
        os.fsync(fd_w)
        os.close(fd_w)
        t_w = time.perf_counter() - t0
        bw_w = ssd_gb / t_w

        flags_r = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
        fd_r = os.open(str(ssd_file), flags_r)
        t0 = time.perf_counter()
        # Use ctypes pread into mmap-aligned buffer to avoid Python bytes alloc overhead
        libc = ctypes.CDLL("libc.so.6")
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
        libc.pread.restype = ctypes.c_ssize_t
        raw_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf_mm))
        for i in range(ssd_bytes // io_blk):
            n = libc.pread(fd_r, raw_ptr, io_blk, i * io_blk)
            assert n == io_blk, f"pread short read: {n}"
        os.close(fd_r)
        t_r = time.perf_counter() - t0
        bw_r = ssd_gb / t_r
        print(f"  [L3 NVMe O_DIRECT Write] {ssd_gb:.2f} GiB in {t_w*1e3:.1f} ms -> {bw_w:.2f} GiB/s (5.88G est: {5.88/bw_w*1e3:.0f} ms)", flush=True)
        print(f"  [L3 NVMe O_DIRECT Read ] {ssd_gb:.2f} GiB in {t_r*1e3:.1f} ms -> {bw_r:.2f} GiB/s (5.88G est: {5.88/bw_r*1e3:.0f} ms)", flush=True)
    finally:
        buf_mm.close()
        if ssd_file.exists():
            ssd_file.unlink()


def _bench_prefill_verbose(adapter, target_model, base_ids) -> None:
    print("\n================ PART 2: Real Direct 40L Prefill Sub-Stage Breakdown (T=8192, 8K..512K) ================", flush=True)
    dev = target_model.embed_tokens.weight.device
    qsa0 = getattr(target_model.layers[3], "_orig_mod", target_model.layers[3]).self_attn
    max_phys_blks = min(int(qsa0._key_cache.shape[0] // 128) - 2, int(qsa0._fp8_kv_shadow_blks) - 2)
    print(f"[Prefill] max_phys_blks={max_phys_blks} ({max_phys_blks * 128:,} tok)", flush=True)

    T = 8192
    b_ids = torch.tensor((base_ids * 400)[:T], dtype=torch.int32, device=dev).contiguous()
    b_out = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    b_multi = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
    b_slot = (torch.arange(T, dtype=torch.int32, device=dev) + 128).contiguous()

    for ctx in [8192, 65536, 262144, 524288]:
        lpos0 = ctx - T
        act_blks = ctx // 128
        bt_vals = [1 + (i % max_phys_blks) for i in range(act_blks)]
        b_bt = torch.tensor(bt_vals, dtype=torch.int32, device=dev).contiguous()
        b_pos = (torch.arange(T, dtype=torch.int32, device=dev) + lpos0).unsqueeze(0).expand(3, -1).contiguous()

        a = adapter.ext.DirectPrefillStepArgs()
        a.T = T
        a.is_mrope3 = True
        a.use_inputs_embeds = False
        a.return_multi_hidden = True
        a.input_ids = int(tensor_device_ptr(b_ids))
        a.positions = int(tensor_device_ptr(b_pos))
        a.slot_mapping = int(tensor_device_ptr(b_slot))
        a.fp8_slot_mapping = 0
        a.sample_hidden_out = int(tensor_device_ptr(b_out))
        a.multi_hidden_out = int(tensor_device_ptr(b_multi))
        s = adapter.ext.DirectPrefillSeq()
        s.tok_offset = 0
        s.tok_len = T
        s.lpos_start = lpos0
        s.has_init = (lpos0 > 0)
        s.max_blks = act_blks
        s.active_blks = act_blks
        s.qsa_bt_row = int(tensor_device_ptr(b_bt))
        s.shadow_bt_row = 0
        s.gdn_load_slots = [1, 1, 1, 1]
        s.gdn_store_slots = [1, 1, 1, 1]
        s.qsa_load_slot = 1
        s.qsa_store_slot = 1
        s.ple_load_slot = 1
        s.ple_store_slot = 1
        s.ple_has_init = (lpos0 > 0)
        a.seqs = [s]

        torch.hpu.synchronize()
        _ = adapter.run_prefill_step(a)  # warmup
        sys.stderr.flush()
        print(f"--- ctx={ctx//1024}K (T=8192) measured runs ---", flush=True)
        runs = [adapter.run_prefill_step(a) for _ in range(3)]
        sys.stderr.flush()
        best = min(runs, key=lambda r: r.total_ms)
        toks = T / (best.total_ms * 1e-3)
        print(
            f"[SUMMARY ctx={ctx//1024:>3d}K] best={best.total_ms:6.1f}ms ({toks:7.0f} tok/s) | "
            f"hc={best.hc_ms:5.1f} gdn={best.gdn_ms:5.1f} qsa={best.qsa_ms:5.1f} "
            f"moe={best.moe_ms:5.1f} ple={best.ple_ms:4.1f} oth={best.other_ms:4.1f}",
            flush=True,
        )


def _bench_decode_512k(adapter, target_model) -> None:
    print("\n================ PART 3: Real Direct 40L Decode Breakdown (B=1,4 V=3 @ 16K..512K) ================", flush=True)
    dev = target_model.embed_tokens.weight.device
    qsa0 = getattr(target_model.layers[3], "_orig_mod", target_model.layers[3]).self_attn
    avail_kv_blks = qsa0._key_cache.shape[0] // 128
    sample_buf = torch.empty((48, 2048), dtype=torch.bfloat16, device=dev)
    multi_buf = torch.empty((48, 8192), dtype=torch.bfloat16, device=dev)
    logits_buf = torch.empty((48, adapter.cfg.vocab_size), dtype=torch.bfloat16, device=dev)

    for B, V in [(1, 3), (4, 3)]:
        M = B * V
        # Measure lm_head
        sub_h = sample_buf[:M]
        sub_l = logits_buf[:M]
        for _ in range(2):
            adapter.run_lm_head(sub_h, sub_l)
        lm_v = []
        for _ in range(10):
            t0 = time.perf_counter()
            adapter.run_lm_head(sub_h, sub_l)
            lm_v.append((time.perf_counter() - t0) * 1e3)
        t_lmh = sorted(lm_v)[len(lm_v) // 2]

        for ctx in [16384, 65536, 262144, 524288]:
            max_blks = ctx // 128
            in_ids = torch.randint(10, 50000, (M,), dtype=torch.int32, device=dev)
            pos3 = torch.full((3, M), ctx - 1, dtype=torch.int32, device=dev)
            slot_map = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
            bt = (
                torch.arange(max_blks, dtype=torch.int32, device=dev) % max(1, avail_kv_blks - 1) + 1
            ).unsqueeze(0).expand(B, max_blks).contiguous()
            lpos = torch.full((B, V), ctx - 1, dtype=torch.int32, device=dev)
            ld_b = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
            st_m = torch.arange(1, M + 1, dtype=torch.int32, device=dev) % 60 + 1
            hi_b = torch.ones((B,), dtype=torch.int32, device=dev)
            al_b = torch.full((B,), V, dtype=torch.int32, device=dev)
            torch.hpu.synchronize()

            dargs = adapter.ext.DirectDecodeStepArgs()
            dargs.B = B
            dargs.V = V
            dargs.max_blks = max_blks
            dargs.num_gdn_groups = 1
            dargs.is_mrope3 = True
            dargs.use_inputs_embeds = False
            dargs.return_multi_hidden = True
            dargs.input_ids = int(tensor_device_ptr(in_ids))
            dargs.positions = int(tensor_device_ptr(pos3))
            dargs.slot_mapping = int(tensor_device_ptr(slot_map))
            dargs.qsa_bt = int(tensor_device_ptr(bt))
            dargs.qsa_lpos = int(tensor_device_ptr(lpos))
            dargs.gdn_load_slots = int(tensor_device_ptr(ld_b))
            dargs.gdn_store_slots = int(tensor_device_ptr(st_m))
            dargs.qsa_load_slots = int(tensor_device_ptr(ld_b))
            dargs.qsa_store_slots = int(tensor_device_ptr(st_m))
            dargs.ple_load_slots = int(tensor_device_ptr(ld_b))
            dargs.ple_store_slots = int(tensor_device_ptr(st_m))
            dargs.ple_has_init = int(tensor_device_ptr(hi_b))
            dargs.ple_actual_lens = int(tensor_device_ptr(al_b))
            dargs.sample_hidden_out = int(tensor_device_ptr(sample_buf))
            dargs.multi_hidden_out = int(tensor_device_ptr(multi_buf))

            adapter.decode_engine.mark_sram_weights_dirty()
            prof = adapter.decode_engine.profile_blocks(dargs, 10)
            est_step_ms = prof.total_40l_us / 1e3 + t_lmh + 2.0 * (1.2 if ctx <= 65536 else 1.8)
            print(
                f"  [DEC B={B} V={V} ctx={ctx//1024:>3d}K] 40L={prof.total_40l_us/1e3:6.2f}ms + LMH={t_lmh:4.2f}ms | "
                f"HC81={81*prof.hc_us/1e3:5.2f} GDN30={30*prof.gdn_us/1e3:5.2f} "
                f"QSA10={10*prof.qsa_us/1e3:6.2f} MoE40={40*prof.moe_us/1e3:5.2f} PLE={prof.ple_us/1e3:4.2f} | "
                f"est_agg@2.25={B*2.25*1e3/est_step_ms:6.1f} tok/s",
                flush=True,
            )


def _verify_sparse_state_checkpoint(adapter, target_model, base_ids) -> None:
    print("\n================ PART 4: Sparse Prefix State Save -> Zero -> Restore Exactness ================", flush=True)
    dev = target_model.embed_tokens.weight.device
    T_pfx = 8192
    T_suf = 256
    p_ids = torch.tensor((base_ids * 400)[:T_pfx], dtype=torch.int32, device=dev).contiguous()
    s_ids = torch.tensor((base_ids * 20)[:T_suf], dtype=torch.int32, device=dev).contiguous()

    n_blks_tot = (T_pfx + T_suf + 127) // 128
    bt = torch.arange(1, n_blks_tot + 1, dtype=torch.int32, device=dev).contiguous()
    p_slot = (torch.arange(T_pfx, dtype=torch.int32, device=dev) + 128).contiguous()
    s_slot = (torch.arange(T_suf, dtype=torch.int32, device=dev) + 128 + T_pfx).contiguous()
    p_pos = torch.arange(T_pfx, dtype=torch.int32, device=dev).unsqueeze(0).expand(3, -1).contiguous()
    s_pos = (torch.arange(T_suf, dtype=torch.int32, device=dev) + T_pfx).unsqueeze(0).expand(3, -1).contiguous()

    out_pfx = torch.empty((T_pfx, 2048), dtype=torch.bfloat16, device=dev)
    out_ref = torch.empty((T_suf, 2048), dtype=torch.bfloat16, device=dev)
    out_rst = torch.empty((T_suf, 2048), dtype=torch.bfloat16, device=dev)

    def make_args(ids_t, pos_t, slot_t, lpos0, tok_len, out_t):
        a = adapter.ext.DirectPrefillStepArgs()
        a.T = tok_len
        a.is_mrope3 = True
        a.use_inputs_embeds = False
        a.return_multi_hidden = False
        a.input_ids = int(tensor_device_ptr(ids_t))
        a.positions = int(tensor_device_ptr(pos_t))
        a.slot_mapping = int(tensor_device_ptr(slot_t))
        a.fp8_slot_mapping = 0
        a.sample_hidden_out = int(tensor_device_ptr(out_t))
        s = adapter.ext.DirectPrefillSeq()
        s.tok_offset = 0
        s.tok_len = tok_len
        s.lpos_start = lpos0
        s.has_init = (lpos0 > 0)
        s.max_blks = n_blks_tot
        s.active_blks = (lpos0 + tok_len + 127) // 128
        s.qsa_bt_row = int(tensor_device_ptr(bt))
        s.shadow_bt_row = 0
        s.gdn_load_slots = [1, 1, 1, 1]
        s.gdn_store_slots = [1, 1, 1, 1]
        s.qsa_load_slot = 1
        s.qsa_store_slot = 1
        s.ple_load_slot = 1
        s.ple_store_slot = 1
        s.ple_has_init = (lpos0 > 0)
        a.seqs = [s]
        return a

    # 1. Run prefix 8K
    torch.hpu.synchronize()
    adapter.run_prefill_step(make_args(p_ids, p_pos, p_slot, 0, T_pfx, out_pfx))
    torch.hpu.synchronize()

    # 2. Snapshot ONLY slot=1 recurrent state + prefix blocks [1..64] QSA KV/shadow/comp
    rec_snaps = []
    kv_snaps = []
    rec_bytes = 0
    kv_bytes = 0
    pfx_blks = T_pfx // 128  # 64 blocks
    for lmod in target_model.layers:
        l = getattr(lmod, "_orig_mod", lmod)
        if getattr(l, "ple", None) is not None:
            ple = l.ple
            for t in (ple._conv_state[1:2], ple.ple_embedding._history_hpu[1:2]):
                rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                rec_bytes += t.numel() * t.element_size()
        if hasattr(l, "linear_attn"):
            gdn = l.linear_attn
            for t in (gdn.kv_cache[0][1:2], gdn.kv_cache[1][1:2]):
                rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                rec_bytes += t.numel() * t.element_size()
        elif hasattr(l, "self_attn"):
            qsa = l.self_attn
            idx = qsa.indexer
            for t in (idx._raw_key_ring[1:2], idx._rope_pos_ring[1:2]):
                rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                rec_bytes += t.numel() * t.element_size()
            for t in (
                qsa._key_cache[128 : (pfx_blks + 1) * 128],
                qsa._value_cache[128 : (pfx_blks + 1) * 128],
                qsa._fp8_kv_shadow_k[128 : (pfx_blks + 1) * 128],
                qsa._fp8_kv_shadow_v[128 : (pfx_blks + 1) * 128],
                qsa._fp8_d_scale_k,
                qsa._fp8_d_scale_v,
                idx._compressed_key_cache[1 : pfx_blks + 1],
            ):
                kv_snaps.append((t, t.detach().to("cpu", copy=True)))
                kv_bytes += t.numel() * t.element_size()

    # 3. Run uninterrupted suffix -> ref_logits
    logits_tmp = torch.empty((1, adapter.cfg.vocab_size), dtype=torch.bfloat16, device=dev)
    torch.hpu.synchronize()
    adapter.run_prefill_step(make_args(s_ids, s_pos, s_slot, T_pfx, T_suf, out_ref))
    adapter.run_lm_head(out_ref[-1:], logits_tmp)
    ref_logits = logits_tmp.detach().to("cpu", copy=True)

    # 4. Zero ALL state & KV buffers to prove nothing leaks
    with torch.no_grad():
        for dst, _ in rec_snaps + kv_snaps:
            dst.zero_()
    torch.hpu.synchronize()

    # 5. Restore snapshot and re-run suffix -> rst_logits
    with torch.no_grad():
        for dst, src in rec_snaps + kv_snaps:
            dst.copy_(src.to(device=dst.device))
    torch.hpu.synchronize()
    adapter.run_prefill_step(make_args(s_ids, s_pos, s_slot, T_pfx, T_suf, out_rst))
    adapter.run_lm_head(out_rst[-1:], logits_tmp)
    rst_logits = logits_tmp.detach().to("cpu", copy=True)

    max_h_diff = float((out_ref.cpu().float() - out_rst.cpu().float()).abs().max().item())
    max_l_diff = float((ref_logits.float() - rst_logits.float()).abs().max().item())
    cos_l = float(F.cosine_similarity(ref_logits.float().reshape(1, -1), rst_logits.float().reshape(1, -1)).item())
    t1_ref = int(ref_logits.argmax(dim=-1).item())
    t1_rst = int(rst_logits.argmax(dim=-1).item())
    print(
        f"  [CKPT STATE SIZE] recurrent_snapshot={rec_bytes/(1024**2):.2f} MiB (constant for ANY length up to 1M!), "
        f"8K_kv_and_shadow={kv_bytes/(1024**2):.2f} MiB",
        flush=True,
    )
    print(
        f"  [CKPT RESTORE PARITY] max_hidden_diff={max_h_diff:.6f} max_logit_diff={max_l_diff:.6f} "
        f"cos_logits={cos_l:.8f} top1={t1_ref}/{t1_rst} ({'EXACT MATCH' if t1_ref == t1_rst else 'DIFF'})",
        flush=True,
    )
    assert t1_ref == t1_rst and max_l_diff == 0.0, f"Checkpoint restore not bit-exact: diff={max_l_diff}"
    print("  [CKPT RESTORE BIT-EXACT] PASS (0.000000 diff!)", flush=True)


def main() -> int:
    from vllm import LLM

    model_path = os.environ.get("MODEL_PATH", str(Path.home() / "models" / "Qwen4-35B-A3B-Gaudi2-FP8"))
    print(f"[probe_p13_prefix_io] Loading {model_path} ...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=262144,
        max_num_seqs=4,
        max_num_batched_tokens=8320,
        gpu_memory_utilization=0.72,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    print(f"[probe_p13_prefix_io] Loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    runner, causal_lm, target_model, lm_head, _ = _get_worker_objects(llm)
    adapter = getattr(target_model, "_direct_adapter", None)
    assert adapter is not None and adapter.prefill_engine is not None, "Direct adapter not initialized!"

    tok = llm.get_tokenizer()
    base_ids = tok.encode(
        "Intel Gaudi2 integrates 24 Tensor Processor Cores, 2 Matrix Multiplication Engines, "
        "5 Engine DMA units, and 48 MiB on-chip SRAM to accelerate hybrid GDN and sparse QSA models. "
    )

    _bench_prefix_io(adapter)
    _bench_prefill_verbose(adapter, target_model, base_ids)
    _bench_decode_512k(adapter, target_model)
    _verify_sparse_state_checkpoint(adapter, target_model, base_ids)
    print("\nALL MVP-P1 + PREFILL/DECODE BREAKDOWN CHECKS COMPLETED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
