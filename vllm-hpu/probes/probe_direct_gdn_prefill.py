#!/usr/bin/env python3
"""Card 0 Silicon Parity & Latency Benchmark: Direct C=128 Ping-Pong 44 MiB SRAM GDN Prefill
vs Stage 0 hpu_chunk_gated_delta_rule (compiled HPU graph) & exact FP32 recurrent reference!
"""
from __future__ import annotations

import math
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
from vllm_gaudi.ops.hpu_gdn_pytorch import hpu_chunk_gated_delta_rule  # noqa: E402


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item())


def exact_recurrent_ref(q, k, v, g, beta, init_state=None):
    """Exact FP32 token-by-token GDN recurrence on CPU."""
    T, Hk, D = q.shape
    HV = v.shape[1]
    rep = HV // Hk
    scale = D ** -0.5
    qf = q.float()
    kf = k.float()
    qf = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
    kf = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf.repeat_interleave(rep, dim=1) * scale
    kf = kf.repeat_interleave(rep, dim=1)
    vf = v.float()
    gf = g.float()
    bf = beta.float()
    st = torch.zeros((HV, D, D), dtype=torch.float32) if init_state is None else init_state.float().clone()
    outs = []
    for t in range(T):
        st = st * torch.exp(gf[t]).view(HV, 1, 1)
        proj = torch.einsum("hvk,hk->hv", st, kf[t])
        v_new = (vf[t] - proj) * bf[t].view(HV, 1)
        st = st + torch.einsum("hv,hk->hvk", v_new, kf[t])
        outs.append(torch.einsum("hvk,hk->hv", st, qf[t]))
    return torch.stack(outs, dim=0), st


def main() -> int:
    Hk, HV, D = 16, 32, 128
    q_scale = D ** -0.5
    torch.manual_seed(77)
    _ = torch.ones((16,), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    ext = load_direct_ext()
    rt = get_runtime()
    gdn = ext.DirectSramGdnPrefill(rt, str(REPO / "build" / "hpu"))

    print("[Prewarm] Prewarming 5 BF16 GDN MME descriptors...")
    t0 = time.perf_counter()
    gdn.prewarm_mme_shapes()
    print(f"[Prewarm] Done in {(time.perf_counter() - t0):.2f} s")

    # 1. Exact parity check (both zero-init and non-zero initial_state, T=256 and T=512!)
    print("\n--- Parity Check (T=256 zero-init & T=512 non-zero initial_state) ---")
    for T_chk, has_init in [(256, False), (512, True)]:
        q_c = (torch.randn(T_chk, Hk, D) * 0.5).to(torch.bfloat16)
        k_c = (torch.randn(T_chk, Hk, D) * 0.5).to(torch.bfloat16)
        v_c = (torch.randn(T_chk, HV, D) * 0.5).to(torch.bfloat16)
        g_c = (-torch.rand(T_chk, HV) * 0.15 - 0.01).to(torch.float32)
        b_c = (torch.sigmoid(torch.randn(T_chk, HV))).to(torch.float32)
        init_c = (torch.randn(HV, D, D) * 0.2).to(torch.float32) if has_init else torch.zeros(HV, D, D, dtype=torch.float32)

        q_h, k_h, v_h = q_c.to("hpu"), k_c.to("hpu"), v_c.to("hpu")
        g_h, b_h = g_c.to("hpu"), b_c.to("hpu")
        init_h = init_c.to("hpu")
        fin_h = torch.zeros_like(init_h)
        out_h = torch.zeros((T_chk, HV, D), dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        st = gdn.run(
            tensor_device_ptr(q_h), tensor_device_ptr(k_h), tensor_device_ptr(v_h),
            tensor_device_ptr(g_h), tensor_device_ptr(b_h),
            tensor_device_ptr(init_h), tensor_device_ptr(fin_h),
            tensor_device_ptr(out_h), T_chk, has_init, q_scale, Hk, HV,
        )
        out_d = out_h.cpu()
        fin_d = fin_h.cpu()

        ref_out, ref_st = exact_recurrent_ref(q_c, k_c, v_c, g_c, b_c, init_c if has_init else None)
        cs_out = cos_sim(out_d, ref_out)
        cs_st = cos_sim(fin_d, ref_st)
        print(f"  T={T_chk} has_init={int(has_init)}: out_cos={cs_out:.6f} final_state_cos={cs_st:.6f} (chunks={st.num_chunks} waves={st.num_waves} bld={st.build_us:.0f}us exec={st.exec_us:.0f}us)")
        assert cs_out > 0.999, f"GDN out parity failed: {cs_out}"
        assert cs_st > 0.999, f"GDN state parity failed: {cs_st}"

    # 2. Head-to-head latency benchmark vs Stage 0 hpu_chunk_gated_delta_rule (1L & 30L!)
    print("\n--- Latency Benchmark: Direct C128-PP SRAM GDN vs Stage 0 (1L & 30L) ---")
    for T in [1024, 2048, 4096, 8192]:
        q_h = (torch.randn(T, Hk, D) * 0.5).to(torch.bfloat16).to("hpu")
        k_h = (torch.randn(T, Hk, D) * 0.5).to(torch.bfloat16).to("hpu")
        v_h = (torch.randn(T, HV, D) * 0.5).to(torch.bfloat16).to("hpu")
        g_h = (-torch.rand(T, HV) * 0.15 - 0.01).to(torch.float32).to("hpu")
        b_h = torch.sigmoid(torch.randn(T, HV)).to(torch.float32).to("hpu")
        init_h = torch.zeros((HV, D, D), dtype=torch.float32).to("hpu")
        fin_h = torch.zeros_like(init_h)
        out_h = torch.zeros((T, HV, D), dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        # First call builds + caches plan in HBM; subsequent calls hit cache (0 us build!)
        st0 = gdn.run(
            tensor_device_ptr(q_h), tensor_device_ptr(k_h), tensor_device_ptr(v_h),
            tensor_device_ptr(g_h), tensor_device_ptr(b_h),
            tensor_device_ptr(init_h), tensor_device_ptr(fin_h),
            tensor_device_ptr(out_h), T, True, q_scale, Hk, HV,
        )
        for _ in range(3):
            gdn.run(
                tensor_device_ptr(q_h), tensor_device_ptr(k_h), tensor_device_ptr(v_h),
                tensor_device_ptr(g_h), tensor_device_ptr(b_h),
                tensor_device_ptr(init_h), tensor_device_ptr(fin_h),
                tensor_device_ptr(out_h), T, True, q_scale, Hk, HV,
            )
        iters = 10
        exe_tot = 0.0
        for _ in range(iters):
            st = gdn.run(
                tensor_device_ptr(q_h), tensor_device_ptr(k_h), tensor_device_ptr(v_h),
                tensor_device_ptr(g_h), tensor_device_ptr(b_h),
                tensor_device_ptr(init_h), tensor_device_ptr(fin_h),
                tensor_device_ptr(out_h), T, True, q_scale, Hk, HV,
            )
            exe_tot += st.total_us
        d_ms = (exe_tot / iters) / 1e3

        # Compare against Stage 0 hpu_chunk_gated_delta_rule (compiled HPU graph)
        q4 = q_h.unsqueeze(0)
        k4 = k_h.unsqueeze(0)
        v4 = v_h.unsqueeze(0)
        g3 = g_h.unsqueeze(0)
        b3 = b_h.unsqueeze(0)
        st4 = init_h.unsqueeze(0)
        for _ in range(3):
            s0_out, s0_st = hpu_chunk_gated_delta_rule(
                q4, k4, v4, g3, b3, initial_state=st4, output_final_state=True,
                use_qk_l2norm_in_kernel=True, chunk_size=128,
                prefill_num_seqs=1, prefill_seq_len=T,
            )
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            s0_out, s0_st = hpu_chunk_gated_delta_rule(
                q4, k4, v4, g3, b3, initial_state=st4, output_final_state=True,
                use_qk_l2norm_in_kernel=True, chunk_size=128,
                prefill_num_seqs=1, prefill_seq_len=T,
            )
        torch.hpu.synchronize()
        s0_ms = (time.perf_counter() - t0) * 1e3 / iters

        cs_s0 = cos_sim(out_h.cpu(), s0_out.squeeze(0).cpu())
        print(
            f"  T={T:4d}: Direct={d_ms:.3f}ms/L ({d_ms*30:.1f}ms/30L, 1st_bld={st0.build_us/1e3:.2f}ms, hit={int(st.cache_hit)}) "
            f"| Stage0={s0_ms:.3f}ms/L ({s0_ms*30:.1f}ms/30L) -> {s0_ms/d_ms:.2f}x speedup! (cos_vs_S0={cs_s0:.6f})"
        )
        assert cs_s0 > 0.999, f"Direct vs Stage0 mismatch at T={T}: {cs_s0}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
