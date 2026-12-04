#!/usr/bin/env python3
"""Measure Qwen3-VL-8B (BF16 & FP8) decode baseline and Gaudi2 M=1/4/8 hardware floor."""
import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels import FusedSDPA


def hpu_sync():
    torch.hpu.synchronize()


def bench_fn(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    hpu_sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    hpu_sync()
    return (time.perf_counter() - t0) / iters * 1000.0  # ms


def run_microbench(out):
    import comfy.text_encoders.hpu_qwen35_tpc as tpc

    dev = torch.device("hpu")
    dt = torch.bfloat16
    print(f"\n=== [1] Gaudi2 Qwen3-VL-8B Shape Microbenchmarks (TPC available={tpc.available}) ===")
    res = {}

    # --- BF16 GEMV: separate vs merged (rotated pools > 64 MB each) ---
    # 6 layers of BF16 QKV = 6 * (4096+1024+1024)*4096*2 = 302 MB
    # 4 layers of BF16 MLP = 4 * (12288+12288+12288)*4096*2 = 1208 MB
    bf16_res = {}
    for M in (1, 4, 8):
        x = torch.randn(M, 4096, device=dev, dtype=dt)
        # QKV pool: 6 layers
        q_ws = [torch.randn(4096, 4096, device=dev, dtype=dt) * 0.02 for _ in range(6)]
        k_ws = [torch.randn(1024, 4096, device=dev, dtype=dt) * 0.02 for _ in range(6)]
        v_ws = [torch.randn(1024, 4096, device=dev, dtype=dt) * 0.02 for _ in range(6)]
        qkv_ws = [torch.cat((q, k, v), dim=0).contiguous() for q, k, v in zip(q_ws, k_ws, v_ws)]
        o_ws = [torch.randn(4096, 4096, device=dev, dtype=dt) * 0.02 for _ in range(6)]

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def bf16_qkv_sep(inp, qs, ks, vs):
            acc = inp
            for qw, kw, vw in zip(qs, ks, vs):
                q = F.linear(acc, qw)
                k = F.linear(acc, kw)
                v = F.linear(acc, vw)
                acc = q + acc
            return acc, k, v

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def bf16_qkv_merged(inp, qkvs):
            acc = inp
            for w in qkvs:
                out_t = F.linear(acc, w)
                q, k, v = out_t.split((4096, 1024, 1024), dim=-1)
                acc = q + acc
            return acc, k, v

        t_sep = bench_fn(lambda: bf16_qkv_sep(x, q_ws, k_ws, v_ws), warmup=5, iters=30)
        t_mrg = bench_fn(lambda: bf16_qkv_merged(x, qkv_ws), warmup=5, iters=30)
        bytes_qkv = 6 * 6144 * 4096 * 2
        del q_ws, k_ws, v_ws, qkv_ws, o_ws
        gc.collect()

        # MLP pool: 4 layers
        g_ws = [torch.randn(12288, 4096, device=dev, dtype=dt) * 0.02 for _ in range(4)]
        u_ws = [torch.randn(12288, 4096, device=dev, dtype=dt) * 0.02 for _ in range(4)]
        gu_ws = [torch.cat((g, u), dim=0).contiguous() for g, u in zip(g_ws, u_ws)]
        d_ws = [torch.randn(4096, 12288, device=dev, dtype=dt) * 0.02 for _ in range(4)]

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def bf16_mlp_sep(inp, gs, us, ds):
            acc = inp
            for gw, uw, dw in zip(gs, us, ds):
                acc = acc + F.linear(F.silu(F.linear(acc, gw)) * F.linear(acc, uw), dw)
            return acc

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def bf16_mlp_merged(inp, gus, ds):
            acc = inp
            for guw, dw in zip(gus, ds):
                gu = F.linear(acc, guw)
                g, u = gu.chunk(2, dim=-1)
                acc = acc + F.linear(F.silu(g) * u, dw)
            return acc

        t_mlp_sep = bench_fn(lambda: bf16_mlp_sep(x, g_ws, u_ws, d_ws), warmup=5, iters=30)
        t_mlp_mrg = bench_fn(lambda: bf16_mlp_merged(x, gu_ws, d_ws), warmup=5, iters=30)
        bytes_mlp = 4 * 3 * 12288 * 4096 * 2
        del g_ws, u_ws, gu_ws, d_ws
        gc.collect()

        # lm_head BF16 [151936, 4096]
        lm_w = torch.randn(151936, 4096, device=dev, dtype=dt) * 0.02

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def bf16_lm(inp, w):
            return F.linear(inp, w)

        t_lm = bench_fn(lambda: bf16_lm(x, lm_w), warmup=5, iters=30)
        bytes_lm = 151936 * 4096 * 2
        del lm_w
        gc.collect()

        bf16_res[f"M{M}"] = {
            "qkv_sep_ms_6L": round(t_sep, 4),
            "qkv_sep_TBs": round(bytes_qkv / (t_sep * 1e9), 3),
            "qkv_mrg_ms_6L": round(t_mrg, 4),
            "qkv_mrg_TBs": round(bytes_qkv / (t_mrg * 1e9), 3),
            "mlp_sep_ms_4L": round(t_mlp_sep, 4),
            "mlp_sep_TBs": round(bytes_mlp / (t_mlp_sep * 1e9), 3),
            "mlp_mrg_ms_4L": round(t_mlp_mrg, 4),
            "mlp_mrg_TBs": round(bytes_mlp / (t_mlp_mrg * 1e9), 3),
            "lm_head_ms": round(t_lm, 4),
            "lm_head_TBs": round(bytes_lm / (t_lm * 1e9), 3),
        }
        print(f"  BF16 M={M}: QKV sep={t_sep:.3f}ms ({bytes_qkv/(t_sep*1e9):.2f} TB/s) mrg={t_mrg:.3f}ms ({bytes_qkv/(t_mrg*1e9):.2f} TB/s) | "
              f"MLP sep={t_mlp_sep:.3f}ms ({bytes_mlp/(t_mlp_sep*1e9):.2f} TB/s) mrg={t_mlp_mrg:.3f}ms ({bytes_mlp/(t_mlp_mrg*1e9):.2f} TB/s) | "
              f"lm_head={t_lm:.3f}ms ({bytes_lm/(t_lm*1e9):.2f} TB/s)")
    res["bf16"] = bf16_res

    # --- FP8 GEMV with shared TPC rmsnorm_quant + silu_mul_quant ---
    fp8_res = {}
    dummy_bf = torch.zeros((1, 1), device=dev, dtype=dt)
    for M in (1, 4, 8):
        x = torch.randn(M, 4096, device=dev, dtype=dt)
        nw = torch.ones(4096, device=dev, dtype=dt)
        # 6L FP8 QKV + O = 6 * 41.94M = 251.7 MB
        q_ws = [torch.randn(4096, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        k_ws = [torch.randn(1024, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        v_ws = [torch.randn(1024, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        o_ws = [torch.randn(4096, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        ws_s = [torch.tensor(0.002, device=dev, dtype=torch.float32) for _ in range(6)]

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def fp8_qkvo_shared(inp, nweight, qs, ks, vs, os_, ss):
            acc = inp
            for qw, kw, vw, ow, sc in zip(qs, ks, vs, os_, ss):
                _, _, qx, sx = tpc.rmsnorm_quant(acc, dummy_bf, nweight, 0, 0, 0, 1e-6)
                q = torch.ops.hpu.fp8_gemm_v2(qx, False, qw, True, None, dt, sx, sc, None, False)
                k = torch.ops.hpu.fp8_gemm_v2(qx, False, kw, True, None, dt, sx, sc, None, False)
                v = torch.ops.hpu.fp8_gemm_v2(qx, False, vw, True, None, dt, sx, sc, None, False)
                _, _, qo, so = tpc.rmsnorm_quant(q, dummy_bf, nweight, 0, 0, 0, 1e-6)
                o = torch.ops.hpu.fp8_gemm_v2(qo, False, ow, True, None, dt, so, sc, None, False)
                acc = acc + o
            return acc, k, v

        t_qkvo = bench_fn(lambda: fp8_qkvo_shared(x, nw, q_ws, k_ws, v_ws, o_ws, ws_s), warmup=5, iters=30)
        bytes_qkvo = 6 * (4096 + 1024 + 1024 + 4096) * 4096
        del q_ws, k_ws, v_ws, o_ws
        gc.collect()

        # 6L FP8 MLP = 6 * 3 * 12288 * 4096 = 906 MB
        g_ws = [torch.randn(12288, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        u_ws = [torch.randn(12288, 4096, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]
        d_ws = [torch.randn(4096, 12288, device=dev, dtype=dt).clamp(-200, 200).to(torch.float8_e4m3fn) for _ in range(6)]

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def fp8_mlp_tpc(inp, nweight, gs, us, ds, ss):
            acc = inp
            for gw, uw, dw, sc in zip(gs, us, ds, ss):
                _, _, qm, sm = tpc.rmsnorm_quant(acc, dummy_bf, nweight, 0, 0, 0, 1e-6)
                g = torch.ops.hpu.fp8_gemm_v2(qm, False, gw, True, None, dt, sm, sc, None, False)
                u = torch.ops.hpu.fp8_gemm_v2(qm, False, uw, True, None, dt, sm, sc, None, False)
                qd, sd = tpc.silu_mul_quant(g, u)
                d = torch.ops.hpu.fp8_gemm_v2(qd, False, dw, True, None, dt, sd, sc, None, False)
                acc = acc + d
            return acc

        t_mlp = bench_fn(lambda: fp8_mlp_tpc(x, nw, g_ws, u_ws, d_ws, ws_s), warmup=5, iters=30)
        bytes_mlp = 6 * 3 * 12288 * 4096
        del g_ws, u_ws, d_ws
        gc.collect()

        # Implied 36L FP8 linear floor + BF16 lm_head
        proj_36L_ms = (t_qkvo + t_mlp) * 6.0 + bf16_res[f"M{M}"]["lm_head_ms"]
        fp8_res[f"M{M}"] = {
            "qkvo_ms_6L": round(t_qkvo, 4),
            "qkvo_TBs": round(bytes_qkvo / (t_qkvo * 1e9), 3),
            "mlp_ms_6L": round(t_mlp, 4),
            "mlp_TBs": round(bytes_mlp / (t_mlp * 1e9), 3),
            "implied_36L_plus_bf16_lm_ms": round(proj_36L_ms, 4),
            "implied_max_tok_s": round(1000.0 * M / proj_36L_ms, 1),
        }
        print(f"  FP8  M={M}: QKVO(6L)={t_qkvo:.3f}ms ({bytes_qkvo/(t_qkvo*1e9):.2f} TB/s) | "
              f"MLP(6L)={t_mlp:.3f}ms ({bytes_mlp/(t_mlp*1e9):.2f} TB/s) | "
              f"36L+BF16_lm={proj_36L_ms:.3f}ms ({1000.0*M/proj_36L_ms:.1f} tok/s ceiling)")
    res["fp8"] = fp8_res

    # --- FusedSDPA decode cost across 36 layers for kv_cap = 2048, 4096, 6600 ---
    sdpa_res = {}
    for kv_cap in (2048, 4096, 6600):
        # 6 distinct KV caches = 6 * 2 * 8 * kv_cap * 128 * 2 bytes (> 48 MB for >=2048)
        ks = [torch.randn(1, 8, kv_cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        vs = [torch.randn(1, 8, kv_cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        q = torch.randn(1, 32, 1, 128, device=dev, dtype=dt) * 0.05
        length = torch.tensor([min(2500, kv_cap - 1)], device=dev, dtype=torch.int32)

        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def sdpa_6L(q_in, ks_in, vs_in, ln):
            visible = torch.arange(ks_in[0].shape[2], device=q_in.device).view(1, 1, 1, -1) < ln.view(-1, 1, 1, 1)
            mask = torch.zeros(visible.shape, device=q_in.device, dtype=q_in.dtype).masked_fill(~visible, float("-inf"))
            acc = q_in
            for k, v in zip(ks_in, vs_in):
                out = FusedSDPA.apply(acc, k, v, mask, 0.0, False, None, "fp32", False)
                acc = out
            return acc

        t_sdpa6 = bench_fn(lambda: sdpa_6L(q, ks, vs, length), warmup=5, iters=30)
        sdpa_res[f"cap{kv_cap}"] = {
            "ms_6L": round(t_sdpa6, 4),
            "implied_36L_ms": round(t_sdpa6 * 6.0, 4),
        }
        print(f"  FusedSDPA GQA decode (32Q/8KV/hd128) cap={kv_cap}: 6L={t_sdpa6:.3f}ms -> 36L={t_sdpa6*6:.3f}ms")
        del ks, vs
        gc.collect()
    res["fused_sdpa_decode"] = sdpa_res
    out["microbench"] = res


def run_model_baseline(model_name, wf_path, out):
    import comfy.sd
    import comfy.model_management as mm

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]

    model_path = str(Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/ComfyUI-Models/models"))) / "text_encoders" / model_name)
    print(f"\n=== [2] Baseline Model Run: {model_name} ===")

    t_load0 = time.perf_counter()
    clip = comfy.sd.load_clip(
        ckpt_paths=[model_path],
        clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
    )
    hpu_sync()
    t_load = time.perf_counter() - t_load0
    print(f"  load_clip: {t_load:.2f}s")

    tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=False, system_prompt=sys_prompt)
    key = next(iter(tokens))
    prompt_len = len(tokens[key][0])
    print(f"  tokenized prompt_len={prompt_len}")

    # Load model to HPU explicitly so load_models_gpu is timed separately
    t_gpu0 = time.perf_counter()
    clip.load_model()
    hpu_sync()
    t_gpu = time.perf_counter() - t_gpu0
    print(f"  load_model (to HPU): {t_gpu:.2f}s")

    # Inspect linear ops type
    qwen_mod = getattr(clip.cond_stage_model, clip.cond_stage_model.clip).transformer
    l0 = qwen_mod.model.layers[0]
    print(f"  layer0.q_proj: type={type(l0.self_attn.q_proj).__name__}, layout={getattr(l0.self_attn.q_proj, 'layout_type', None)}, "
          f"weight={type(l0.self_attn.q_proj.weight).__name__}, dtype={l0.self_attn.q_proj.weight.dtype}, "
          f"lm_head={type(qwen_mod.model.lm_head.weight).__name__} {qwen_mod.model.lm_head.weight.dtype}")

    # 1. Measure prefill (step 0) + 32 greedy tokens (short enough to be fast at 4 tok/s!)
    with torch.no_grad():
        tokens_only = [[t[0] for t in b] for b in tokens[key]]
        clip_mod = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16)

        # Prefill timing (2 runs: cold + warm)
        for run_tag in ("cold", "warm"):
            pkv = qwen_mod.init_kv_cache(1, prompt_len + 64, embeds_bf.device, torch.bfloat16)
            hpu_sync()
            tp0 = time.perf_counter()
            x, _, pkv = qwen_mod.model.forward(None, embeds=embeds_bf, attention_mask=None, past_key_values=pkv, embeds_info=embeds_info)
            lg0 = qwen_mod.logits(x)[:, -1]
            hpu_sync()
            tp = time.perf_counter() - tp0
            print(f"  prefill ({run_tag}, len={prompt_len}): {tp*1000:.1f} ms")
            if run_tag == "warm":
                prefill_warm_ms = tp * 1000.0
            del pkv, x, lg0

        # 32-token greedy generation baseline (collect token IDs + timing)
        hpu_sync()
        tg0 = time.perf_counter()
        greedy_ids = clip.generate(
            tokens, do_sample=False, max_length=32, temperature=1.0, top_k=20, top_p=0.95,
            min_p=0.0, repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262, mtp=True,
        )
        hpu_sync()
        tg = time.perf_counter() - tg0
        greedy_text = clip.decode(greedy_ids)
        decode_ms_est = max(1.0, tg * 1000.0 - prefill_warm_ms)
        tok_s = max(1, len(greedy_ids) - 1) / (decode_ms_est / 1000.0)
        print(f"  greedy 32 tok total={tg:.2f}s (est decode={tok_s:.2f} tok/s), ids[:10]={greedy_ids[:10]}")
        print(f"  greedy text: {greedy_text!r}")

    out.setdefault("models", {})[model_name] = {
        "load_clip_s": round(t_load, 3),
        "load_hpu_s": round(t_gpu, 3),
        "prompt_len": prompt_len,
        "prefill_warm_ms": round(prefill_warm_ms, 2),
        "greedy_32_total_s": round(tg, 3),
        "greedy_32_est_decode_tok_s": round(tok_s, 2),
        "greedy_32_ids": greedy_ids,
        "greedy_32_text": greedy_text,
    }
    del clip, qwen_mod
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--skip-models", action="store_true")
    args = ap.parse_args()

    out = {}
    run_microbench(out)
    if not args.skip_models:
        run_model_baseline("qwen3vl_8b_fp8_scaled.safetensors", args.wf, out)
        run_model_baseline("qwen3vl_8b_bf16.safetensors", args.wf, out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
