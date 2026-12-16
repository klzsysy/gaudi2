#!/usr/bin/env python3
"""Card 0 Silicon Verification & Benchmark for Milestone M2.4:
DirectFp8Dense (quantize_weight_fp8, run_linear_fp8, run_shared_expert_fp8, run_hc_combine_and_mix).
Run strictly on idle Card 0: HABANA_VISIBLE_MODULES=7 PT_HPU_LAZY_MODE=0 python3 probe_direct_fp8_dense.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
for cand in [
    Path.home() / "vllm-hpu" / "vllm-gaudi-dev",
    Path.cwd(),
]:
    if (cand / "vllm_gaudi" / "ops" / "hpu_direct").is_dir():
        sys.path.insert(0, str(cand))
        REPO = cand
        break

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("HABANA_VISIBLE_MODULES", "7")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

from vllm_gaudi.ops.hpu_direct import (
    configure_scal_env,
    get_runtime,
    load_direct_ext,
    tensor_device_ptr,
)

configure_scal_env(force=True)

import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def ref_quantize_fp8_per_channel(w_bf16: torch.Tensor, fp8_max: float = 224.0):
    wf = w_bf16.float()
    amax = wf.abs().amax(dim=-1)
    scale = (amax + 1e-8) / fp8_max
    q = (wf / scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q, scale


def ref_hc_combine_and_mix(
    hyper_in: torch.Tensor,
    prev_out: torch.Tensor | None,
    prev_inj: torch.Tensor | None,
    hc_norm_w_p1: torch.Tensor,
    w_down: torch.Tensor,
    w_inject: torch.Tensor | None,
    w_up: torch.Tensor,
    eps: float = 1e-6,
):
    T = hyper_in.shape[0]
    h = hyper_in.float().view(T, 4, 2048).clone()
    if prev_out is not None:
        h = (h + prev_out.float().view(T, 1, 2048) * prev_inj.float().view(T, 4, 1)).to(
            torch.bfloat16
        ).float()
    hyper_updated = h.view(T, 8192).to(torch.bfloat16)

    # Grouped Gemma RMSNorm
    var = h.pow(2).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    xn = (h * rstd * hc_norm_w_p1.float().view(1, 4, 2048)).to(torch.bfloat16).view(T, 8192)

    down = F.silu(F.linear(xn.float(), w_down.float()) * 0.25)
    up = F.linear(down, w_up.float())
    gate = torch.sigmoid(up).view(T, 4, 2048)
    mixed = (gate * xn.float().view(T, 4, 2048)).mean(dim=1).to(torch.bfloat16)

    inj_out = None
    if w_inject is not None:
        inj_out = (2.0 * torch.sigmoid(F.linear(xn.float(), w_inject.float()) * 0.25)).to(
            torch.bfloat16
        )
    return hyper_updated, mixed, inj_out


def main() -> int:
    # Touch HPU before initializing DirectRuntime so PyTorch Synapse context is live.
    _ = torch.ones((16,), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    ext = load_direct_ext()
    rt = get_runtime()
    kernel_dir = str(REPO / "build" / "hpu")
    dense = ext.DirectFp8Dense(rt, kernel_dir)

    t0 = time.perf_counter()
    dense.prewarm_qwen4_prefill_shapes()
    print(f"[M2.4] prewarm_qwen4_prefill_shapes: {(time.perf_counter() - t0)*1000:.1f} ms")

    torch.manual_seed(42)

    # 1. Verify quantize_weight_fp8 parity & speed
    print("\n=== 1. quantize_weight_fp8 ===")
    for (N, K) in [(12288, 2048), (2048, 4096), (8192, 256), (320, 8192)]:
        w_cpu = (torch.randn(N, K, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        w_hpu = w_cpu.to("hpu")
        w_fp8_hpu = torch.empty(N, K, dtype=torch.float8_e4m3fn, device="hpu")
        w_sc_hpu = torch.empty(N, dtype=torch.float32, device="hpu")
        torch.hpu.synchronize()

        st = dense.quantize_weight_fp8(
            tensor_device_ptr(w_hpu),
            tensor_device_ptr(w_fp8_hpu),
            tensor_device_ptr(w_sc_hpu),
            N,
            K,
            224.0,
        )
        # Benchmark 5 iters
        execs = []
        for _ in range(5):
            st = dense.quantize_weight_fp8(
                tensor_device_ptr(w_hpu),
                tensor_device_ptr(w_fp8_hpu),
                tensor_device_ptr(w_sc_hpu),
                N,
                K,
                224.0,
            )
            execs.append(st.exec_us)
        ref_q, ref_sc = ref_quantize_fp8_per_channel(w_cpu, 224.0)
        got_deq = w_fp8_hpu.cpu().float() * w_sc_hpu.cpu().unsqueeze(-1)
        ref_deq = ref_q.float() * ref_sc.unsqueeze(-1)
        c_orig = cos_sim(got_deq, w_cpu)
        c_ref = cos_sim(got_deq, ref_deq)
        sc_err = float((w_sc_hpu.cpu() - ref_sc).abs().max().item())
        print(
            f"  [{N:5d}x{K:4d}] cos_vs_bf16={c_orig:.6f} cos_vs_ref={c_ref:.6f} "
            f"max_sc_err={sc_err:.2e} exec={min(execs):.1f} us"
        )
        assert c_orig > 0.9985 and c_ref > 0.9995, f"Quant parity failed: {c_orig}, {c_ref}"

    # 2. Verify run_linear_fp8 parity, speed & 50x stress
    print("\n=== 2. run_linear_fp8 ===")
    for (name, M, K, N, mult) in [
        ("in_proj_qkvz", 8192, 2048, 12288, 30),
        ("gdn_out_proj", 8192, 4096, 2048, 30),
        ("qsa_q_proj  ", 8192, 2048, 8192, 10),
        ("qsa_kv_proj ", 8192, 2048, 1024, 10),
        ("qsa_o_proj  ", 8192, 4096, 2048, 10),
        ("odd_n128    ", 256, 2048, 384, 1),
        ("lm_head_m1  ", 1, 2048, 248320, 1),
        ("lm_head_m8  ", 8, 2048, 248320, 1),
    ]:
        x_cpu = (torch.randn(M, K, dtype=torch.float32) * 0.5).to(torch.bfloat16)
        w_cpu = (torch.randn(N, K, dtype=torch.float32) * 0.05).to(torch.bfloat16)
        x_hpu = x_cpu.to("hpu")
        w_hpu = w_cpu.to("hpu")
        w_fp8 = torch.empty(N, K, dtype=torch.float8_e4m3fn, device="hpu")
        w_sc = torch.empty(N, dtype=torch.float32, device="hpu")
        out_hpu = torch.empty(M, N, dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        dense.quantize_weight_fp8(
            tensor_device_ptr(w_hpu), tensor_device_ptr(w_fp8), tensor_device_ptr(w_sc), N, K, 224.0
        )
        # Warmup + measure
        for _ in range(3):
            st = dense.run_linear_fp8(
                tensor_device_ptr(x_hpu),
                tensor_device_ptr(w_fp8),
                tensor_device_ptr(w_sc),
                tensor_device_ptr(out_hpu),
                M,
                K,
                N,
                1.0,
                224.0,
            )
        execs = []
        totals = []
        for _ in range(8):
            st = dense.run_linear_fp8(
                tensor_device_ptr(x_hpu),
                tensor_device_ptr(w_fp8),
                tensor_device_ptr(w_sc),
                tensor_device_ptr(out_hpu),
                M,
                K,
                N,
                1.0,
                224.0,
            )
            execs.append(st.exec_us)
            totals.append(st.total_us)
        ref = F.linear(x_cpu.float(), w_cpu.float()).to(torch.bfloat16)
        got = out_hpu.cpu()
        c = cos_sim(got, ref)
        med_exec = sorted(execs)[len(execs) // 2]
        med_tot = sorted(totals)[len(totals) // 2]
        print(
            f"  {name} [{M:4d},{K:4d}->{N:6d}] cos={c:.6f} "
            f"exec={med_exec:7.1f} us tot={med_tot:7.1f} us "
            f"({mult}x={med_exec*mult/1000:.2f} ms) waves={st.num_waves}"
        )
        assert c > 0.9985, f"Linear parity failed on {name}: cos={c}"

        if name.strip() in ("in_proj_qkvz", "lm_head_m1"):
            for it in range(50):
                dense.run_linear_fp8(
                    tensor_device_ptr(x_hpu),
                    tensor_device_ptr(w_fp8),
                    tensor_device_ptr(w_sc),
                    tensor_device_ptr(out_hpu),
                    M,
                    K,
                    N,
                    1.0,
                    224.0,
                )
            print(f"    -> 50x stress PASS on {name.strip()}!")

    # 3. Verify run_shared_expert_fp8 parity & speed
    print("\n=== 3. run_shared_expert_fp8 ===")
    H, I = 2048, 512
    w_gu_cpu = (torch.randn(2 * I, H, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_dn_cpu = (torch.randn(H, I, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    w_gu_hpu = w_gu_cpu.to("hpu")
    w_dn_hpu = w_dn_cpu.to("hpu")
    w_gu_fp8 = torch.empty(2 * I, H, dtype=torch.float8_e4m3fn, device="hpu")
    w_gu_sc = torch.empty(2 * I, dtype=torch.float32, device="hpu")
    w_dn_fp8 = torch.empty(H, I, dtype=torch.float8_e4m3fn, device="hpu")
    w_dn_sc = torch.empty(H, dtype=torch.float32, device="hpu")
    torch.hpu.synchronize()
    dense.quantize_weight_fp8(
        tensor_device_ptr(w_gu_hpu), tensor_device_ptr(w_gu_fp8), tensor_device_ptr(w_gu_sc), 2 * I, H, 224.0
    )
    dense.quantize_weight_fp8(
        tensor_device_ptr(w_dn_hpu), tensor_device_ptr(w_dn_fp8), tensor_device_ptr(w_dn_sc), H, I, 224.0
    )
    for M in (256, 1024, 2048, 4096, 8192):
        x_cpu = (torch.randn(M, H) * 0.5).to(torch.bfloat16)
        se_gate_cpu = (torch.randn(M, 1) * 0.7).to(torch.bfloat16)
        routed_cpu = (torch.randn(M, H) * 0.3).to(torch.bfloat16)
        x_hpu = x_cpu.to("hpu")
        se_gate_hpu = se_gate_cpu.to("hpu")
        routed_hpu = routed_cpu.to("hpu")
        out_hpu = torch.empty(M, H, dtype=torch.bfloat16, device="hpu")
        torch.hpu.synchronize()

        for _ in range(3):
            st = dense.run_shared_expert_fp8(
                tensor_device_ptr(x_hpu),
                tensor_device_ptr(w_gu_fp8),
                tensor_device_ptr(w_gu_sc),
                tensor_device_ptr(w_dn_fp8),
                tensor_device_ptr(w_dn_sc),
                tensor_device_ptr(se_gate_hpu),
                tensor_device_ptr(routed_hpu),
                tensor_device_ptr(out_hpu),
                M,
                H,
                I,
                224.0,
            )
        execs = []
        for _ in range(8):
            st = dense.run_shared_expert_fp8(
                tensor_device_ptr(x_hpu),
                tensor_device_ptr(w_gu_fp8),
                tensor_device_ptr(w_gu_sc),
                tensor_device_ptr(w_dn_fp8),
                tensor_device_ptr(w_dn_sc),
                tensor_device_ptr(se_gate_hpu),
                tensor_device_ptr(routed_hpu),
                tensor_device_ptr(out_hpu),
                M,
                H,
                I,
                224.0,
            )
            execs.append(st.exec_us)
        gu_ref = F.linear(x_cpu.float(), w_gu_cpu.float())
        g_ref, u_ref = gu_ref.chunk(2, dim=-1)
        dn_ref = F.linear(F.silu(g_ref) * u_ref, w_dn_cpu.float())
        ref = (routed_cpu.float() + torch.sigmoid(se_gate_cpu.float()) * dn_ref).to(torch.bfloat16)
        c = cos_sim(out_hpu.cpu(), ref)
        med = sorted(execs)[len(execs) // 2]
        print(f"  M={M:4d} cos={c:.6f} exec={med:7.1f} us (40L={med*40/1000:.2f} ms)")
        assert c > 0.9980, f"SharedExpert parity failed at M={M}: cos={c}"

    # 4. Verify run_hc_combine_and_mix parity & speed
    print("\n=== 4. run_hc_combine_and_mix ===")
    hc_nw_cpu = (1.0 + torch.randn(8192) * 0.1).to(torch.bfloat16)
    w_down_cpu = (torch.randn(256, 8192) * 0.03).to(torch.bfloat16)
    w_inj_cpu = (torch.randn(4, 8192) * 0.03).to(torch.bfloat16)
    w_di_cpu = torch.zeros(320, 8192, dtype=torch.bfloat16)
    w_di_cpu[:256] = w_down_cpu
    w_di_cpu[256:260] = w_inj_cpu
    w_up_cpu = (torch.randn(8192, 256) * 0.05).to(torch.bfloat16)

    hc_nw_hpu = hc_nw_cpu.to("hpu")
    w_di_hpu = w_di_cpu.to("hpu")
    w_up_hpu = w_up_cpu.to("hpu")
    w_di_fp8 = torch.empty(320, 8192, dtype=torch.float8_e4m3fn, device="hpu")
    w_di_sc = torch.empty(320, dtype=torch.float32, device="hpu")
    w_up_fp8 = torch.empty(8192, 256, dtype=torch.float8_e4m3fn, device="hpu")
    w_up_sc = torch.empty(8192, dtype=torch.float32, device="hpu")
    torch.hpu.synchronize()
    dense.quantize_weight_fp8(
        tensor_device_ptr(w_di_hpu), tensor_device_ptr(w_di_fp8), tensor_device_ptr(w_di_sc), 320, 8192, 224.0
    )
    dense.quantize_weight_fp8(
        tensor_device_ptr(w_up_hpu), tensor_device_ptr(w_up_fp8), tensor_device_ptr(w_up_sc), 8192, 256, 224.0
    )

    for (has_prev, use_combine) in [(False, True), (True, True), (True, False)]:
        for T in (256, 1024, 2048, 4096, 8192):
            if not (has_prev and use_combine) and T not in (256, 2048):
                continue
            hyper_cpu = (torch.randn(T, 8192) * 0.5).to(torch.bfloat16)
            prev_out_cpu = (torch.randn(T, 2048) * 0.3).to(torch.bfloat16)
            prev_inj_cpu = (torch.rand(T, 4) * 1.5).to(torch.bfloat16)

            hyper_hpu = hyper_cpu.to("hpu")
            prev_out_hpu = prev_out_cpu.to("hpu")
            prev_inj_hpu = prev_inj_cpu.to("hpu")
            mixed_hpu = torch.empty(T, 2048, dtype=torch.bfloat16, device="hpu")
            inj_hpu = torch.empty(T, 4, dtype=torch.bfloat16, device="hpu")
            torch.hpu.synchronize()

            st = dense.run_hc_combine_and_mix(
                tensor_device_ptr(hyper_hpu),
                tensor_device_ptr(prev_out_hpu),
                tensor_device_ptr(prev_inj_hpu),
                tensor_device_ptr(hc_nw_hpu),
                tensor_device_ptr(w_di_fp8),
                tensor_device_ptr(w_di_sc),
                tensor_device_ptr(w_up_fp8),
                tensor_device_ptr(w_up_sc),
                tensor_device_ptr(mixed_hpu),
                tensor_device_ptr(inj_hpu),
                T,
                has_prev,
                use_combine,
                1e-6,
                224.0,
            )
            ref_h, ref_m, ref_i = ref_hc_combine_and_mix(
                hyper_cpu,
                prev_out_cpu if has_prev else None,
                prev_inj_cpu if has_prev else None,
                hc_nw_cpu,
                w_down_cpu,
                w_inj_cpu if use_combine else None,
                w_up_cpu,
                1e-6,
            )
            c_h = cos_sim(hyper_hpu.cpu(), ref_h)
            c_m = cos_sim(mixed_hpu.cpu(), ref_m)
            c_i = cos_sim(inj_hpu.cpu(), ref_i) if use_combine else 1.0

            # Benchmark steady-state (no need to reset hyper_hpu, values stay bounded)
            execs = []
            if has_prev and use_combine:
                for _ in range(8):
                    st = dense.run_hc_combine_and_mix(
                        tensor_device_ptr(hyper_hpu),
                        tensor_device_ptr(prev_out_hpu),
                        tensor_device_ptr(prev_inj_hpu),
                        tensor_device_ptr(hc_nw_hpu),
                        tensor_device_ptr(w_di_fp8),
                        tensor_device_ptr(w_di_sc),
                        tensor_device_ptr(w_up_fp8),
                        tensor_device_ptr(w_up_sc),
                        tensor_device_ptr(mixed_hpu),
                        tensor_device_ptr(inj_hpu),
                        T,
                        has_prev,
                        use_combine,
                        1e-6,
                        224.0,
                    )
                    execs.append(st.exec_us)
                med = sorted(execs)[len(execs) // 2]
                extra = f"exec={med:7.1f} us (80x={med*80/1000:.2f} ms)"
            else:
                extra = f"exec={st.exec_us:7.1f} us"

            print(
                f"  T={T:4d} prev={int(has_prev)} comb={int(use_combine)} "
                f"cos_h={c_h:.6f} cos_m={c_m:.6f} cos_i={c_i:.6f} {extra}"
            )
            assert c_h > 0.9999 and c_m > 0.9980 and c_i > 0.9980, (
                f"HC parity failed: h={c_h}, m={c_m}, i={c_i}"
            )

    print("\nALL M2.4 DIRECT FP8 DENSE + HC CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
