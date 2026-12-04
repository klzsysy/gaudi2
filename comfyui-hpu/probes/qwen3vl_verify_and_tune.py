#!/usr/bin/env python3
"""Verify Qwen3-VL TPC-C kernels numerically and benchmark + tune full Qwen3-VL-8B FP8 & BF16 decode."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401


def hpu_sync():
    torch.hpu.synchronize()


def bench_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    hpu_sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    hpu_sync()
    return (time.perf_counter() - t0) / iters * 1000.0


def verify_kernels(out):
    from comfy.text_encoders import hpu_qwen35_tpc as tpc
    from comfy.text_encoders import hpu_qwen3vl

    assert tpc.available, "TPC library not loaded!"
    dev = torch.device("hpu")
    dt = torch.bfloat16
    print("\n=== [1] Numerical Verification & Microbenchmark of 4 New Qwen3-VL TPC-C Kernels ===")
    kres = {}

    # 1. qwen3vl_qk_norm_rope (nh=32, nkvh=8, hd=128)
    g = torch.Generator().manual_seed(101)
    q_in = (torch.randn(1, 32 * 128, generator=g) * 0.5).to(dev, dtype=dt)
    k_in = (torch.randn(1, 8 * 128, generator=g) * 0.5).to(dev, dtype=dt)
    qn_w = (torch.randn(128, generator=g) * 0.1 + 1.0).to(dev, dtype=dt)
    kn_w = (torch.randn(128, generator=g) * 0.1 + 1.0).to(dev, dtype=dt)
    theta_num = torch.arange(0, 128, 2, dtype=torch.float32)
    inv_freq = 1.0 / (5000000.0 ** (theta_num / 128))
    freqs = torch.outer(torch.arange(4096, dtype=torch.float32), inv_freq)
    rot_tab = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dev).contiguous()
    pos_i32 = torch.tensor([2778], device=dev, dtype=torch.int32)

    xq_tpc, xk_tpc = tpc.qwen3vl_qk_norm_rope(q_in, k_in, qn_w, kn_w, rot_tab, pos_i32, 32, 8, 0, 1e-6)
    hpu_sync()

    # CPU FP64 reference
    def ref_qknr(x, w, nh, p_idx):
        xf = x.cpu().double().view(1, 1, nh, 128)
        wf = w.cpu().double()
        xn = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6) * wf
        c = freqs[p_idx].double().cos().view(1, 1, 1, 64)
        s = freqs[p_idx].double().sin().view(1, 1, 1, 64)
        x0, x1 = xn[..., :64], xn[..., 64:]
        r = torch.cat((x0 * c - x1 * s, x1 * c + x0 * s), dim=-1).transpose(1, 2)
        return r

    rq = ref_qknr(q_in, qn_w, 32, 2778)
    rk = ref_qknr(k_in, kn_w, 8, 2778)
    q_rrmse = ((xq_tpc.cpu().double() - rq).square().sum() / rq.square().sum()).sqrt().item()
    k_rrmse = ((xk_tpc.cpu().double() - rk).square().sum() / rk.square().sum()).sqrt().item()
    q_maxe = (xq_tpc.cpu().double() - rq).abs().max().item()
    k_maxe = (xk_tpc.cpu().double() - rk).abs().max().item()
    print(f"  qk_norm_rope: q_rrmse={q_rrmse:.3e} (max={q_maxe:.4f}), k_rrmse={k_rrmse:.3e} (max={k_maxe:.4f})")
    assert q_rrmse < 1e-2 and k_rrmse < 1e-2, f"qk_norm_rope error too high: {q_rrmse}, {k_rrmse}"

    # 2. qwen3vl_gqa_decode (both quant_out=0 BF16 and quant_out=1 FP8) across multiple kv_lens!
    gqa_checks = {}
    for kv_len in (1, 7, 17, 128, 1000, 2778):
        cap = max(kv_len + 64, 6600)
        q_t = (torch.randn(1, 32, 1, 128, generator=g) * 0.4).to(dev, dtype=dt)
        kc = torch.zeros(1, 8, cap, 128, device=dev, dtype=dt)
        vc = torch.zeros(1, 8, cap, 128, device=dev, dtype=dt)
        kc[:, :, :kv_len].copy_((torch.randn(1, 8, kv_len, 128, generator=g) * 0.4).to(dev, dtype=dt))
        vc[:, :, :kv_len].copy_((torch.randn(1, 8, kv_len, 128, generator=g) * 0.4).to(dev, dtype=dt))
        # Put garbage in tail to verify tail is NEVER read!
        kc[:, :, kv_len:] = 100.0
        vc[:, :, kv_len:] = 100.0
        pos_t = torch.tensor([kv_len - 1], device=dev, dtype=torch.int32)

        bf_out, _, _ = tpc.qwen3vl_gqa_decode(q_t, kc, vc, pos_t, 32, 8, splits=3, quant_out=0)
        _, q8_out, s_out = tpc.qwen3vl_gqa_decode(q_t, kc, vc, pos_t, 32, 8, splits=3, quant_out=1)
        hpu_sync()

        # CPU FP64 exact reference
        qf64 = q_t.cpu().double()
        kf64 = kc[:, :, :kv_len].cpu().double().repeat_interleave(4, dim=1)
        vf64 = vc[:, :, :kv_len].cpu().double().repeat_interleave(4, dim=1)
        sc = (qf64 @ kf64.transpose(-1, -2)) * (128.0 ** -0.5)
        pr = torch.softmax(sc, dim=-1)
        ref_o = (pr @ vf64).transpose(1, 2).reshape(1, 4096)

        bf_rrmse = ((bf_out.cpu().double() - ref_o).square().sum() / ref_o.square().sum()).sqrt().item()
        deq_fp8 = q8_out.cpu().float().double() * s_out.cpu().double()
        fp8_rrmse = ((deq_fp8 - ref_o).square().sum() / ref_o.square().sum()).sqrt().item()
        gqa_checks[f"len{kv_len}"] = {"bf16_rrmse": round(bf_rrmse, 6), "fp8_rrmse": round(fp8_rrmse, 6)}
        print(f"  gqa_decode (kv_len={kv_len:4d}, cap={cap}): bf16_rrmse={bf_rrmse:.3e}, fp8_rrmse={fp8_rrmse:.3e}")
        assert bf_rrmse < 1e-2, f"gqa_decode BF16 error too high at len={kv_len}: {bf_rrmse}"
        assert fp8_rrmse < 5e-2, f"gqa_decode FP8 error too high at len={kv_len}: {fp8_rrmse}"

    # Benchmark 36L TPC GQA decode vs FusedSDPA (6 rotated KV pools > 48 MB SRAM!)
    for kv_len in (512, 1024, 2778):
        cap = 6600
        ks = [torch.randn(1, 8, cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        vs = [torch.randn(1, 8, cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        q_t = torch.randn(1, 32, 1, 128, device=dev, dtype=dt) * 0.05
        pos_t = torch.tensor([kv_len - 1], device=dev, dtype=torch.int32)
        for splits in (3, 6):
            @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
            def run_gqa6(qi, ksi, vsi, pi, sp, qo):
                out_acc = qi
                for k, v in zip(ksi, vsi):
                    bf, q8, sc = tpc.qwen3vl_gqa_decode(out_acc, k, v, pi, 32, 8, splits=sp, quant_out=qo)
                return bf, q8, sc
            t_bf = bench_ms(lambda: run_gqa6(q_t, ks, vs, pos_t, splits, 0), warmup=5, iters=30)
            t_f8 = bench_ms(lambda: run_gqa6(q_t, ks, vs, pos_t, splits, 1), warmup=5, iters=30)
            print(f"  TPC GQA decode (kv_len={kv_len}, cap={cap}, splits={splits}): "
                  f"BF16 36L={t_bf*6:.3f}ms | FP8+quant 36L={t_f8*6:.3f}ms (vs FusedSDPA 1.674ms!)")
            kres[f"gqa_len{kv_len}_sp{splits}"] = {"bf16_36L_ms": round(t_bf * 6, 4), "fp8_36L_ms": round(t_f8 * 6, 4)}
        del ks, vs
        gc.collect()

    # 3. qwen3vl_sample_step verification
    top_vals = torch.tensor([[5.0, 4.5, 4.0, 3.0, 1.0, 0.5, -1.0, -2.0]], device=dev, dtype=torch.float32)
    top_idx = torch.tensor([[100, 200, 300, 400, 500, 600, 700, 800]], device=dev, dtype=torch.int32)
    pos_in = torch.tensor([42], device=dev, dtype=torch.int32)
    for u_val in (0.01, 0.45, 0.70, 0.99):
        ru = torch.tensor([[u_val]], device=dev, dtype=torch.float32)
        tok, npos = tpc.qwen3vl_sample_step(top_vals, top_idx, ru, pos_in, 1, 1.0, 0.95, 0.0)
        hpu_sync()
        # PyTorch reference
        lg = top_vals.cpu()
        pr = torch.softmax(lg, dim=-1)
        cum = pr.cumsum(-1)
        rem = cum >= 0.95
        rem = torch.cat((torch.zeros_like(rem[..., :1]), rem[..., :-1]), dim=-1)
        lg2 = lg.masked_fill(rem, float("-inf"))
        pr2 = torch.softmax(lg2, dim=-1)
        cdf = pr2.cumsum(-1)
        idx = int((cdf <= u_val).sum().clamp(max=7).item())
        exp_tok = int(top_idx[0, idx].item())
        assert int(tok.item()) == exp_tok and int(npos.item()) == 43, f"sample_step mismatch u={u_val}: got {tok.item()} vs {exp_tok}"
    print("  sample_step: 4/4 u-values EXACT match + pos increment verified!")
    kres["gqa_accuracy"] = gqa_checks
    out["kernels"] = kres


def bench_model(model_name, wf_path, baseline_path, out):
    import comfy.sd
    import comfy.model_management as mm
    from comfy.text_encoders import hpu_qwen3vl

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    base_data = json.loads(Path(baseline_path).read_text()) if Path(baseline_path).is_file() else {}
    base_m = base_data.get("models", {}).get(model_name, {})
    base_greedy_ids = base_m.get("greedy_32_ids")

    model_path = str(Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/ComfyUI-Models/models"))) / "text_encoders" / model_name)
    print(f"\n=== [2] Full Model Benchmark & Tuning: {model_name} ===")
    clip = comfy.sd.load_clip(ckpt_paths=[model_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=False, system_prompt=sys_prompt)
    key = next(iter(tokens))
    prompt_len = len(tokens[key][0])

    # Load model cleanly onto HPU (exact same setup as clip.generate()!)
    clip.cond_stage_model.reset_clip_options()
    clip.load_model(tokens)
    hpu_dev = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"layer": None})
    clip.cond_stage_model.set_clip_options({"execution_device": hpu_dev})
    clip_mod = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
    qwen = clip_mod.transformer
    tokens_only = [[t[0] for t in b] for b in tokens[key]]

    mres = {"prompt_len": prompt_len}

    with torch.no_grad():
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16)

        # 1. Prefill timing (cold + 3 warm)
        prefill_times = []
        for i in range(4):
            pkv = qwen.init_kv_cache(1, prompt_len + 64, embeds_bf.device, torch.bfloat16)
            hpu_sync()
            t0 = time.perf_counter()
            x, _, pkv = qwen.model.forward(None, embeds=embeds_bf, attention_mask=None, past_key_values=pkv, embeds_info=embeds_info)
            lg0 = qwen.logits(x)[:, -1]
            hpu_sync()
            prefill_times.append((time.perf_counter() - t0) * 1000.0)
            del pkv, x, lg0
        prefill_warm_ms = sorted(prefill_times[1:])[1]
        print(f"  Prefill (len={prompt_len}): cold={prefill_times[0]:.1f}ms, warm_med={prefill_warm_ms:.1f}ms")
        mres["prefill_cold_ms"] = round(prefill_times[0], 2)
        mres["prefill_warm_ms"] = round(prefill_warm_ms, 2)

        # 2. Sweep layers_per_stage & batch_steps on fixed 64-token greedy decode
        sweeps = []
        for lps, bsteps, use_tpc in (
            (3, 8, True),
            (4, 8, True),
            (6, 8, True),
            (9, 8, True),
            (12, 8, True),
            (6, 16, True),
            (6, 1, True),
            (6, 8, False),
        ):
            hpu_qwen3vl.reset_compile_caches()
            # Cold + 2 warm runs of 64 greedy tokens
            run_ms = []
            gen_ids = None
            for r in range(3):
                hpu_sync()
                t0 = time.perf_counter()
                gen_ids = hpu_qwen3vl.generate_hpu(
                    qwen, embeds=embeds_bf, do_sample=False, max_length=64,
                    temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                    repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                    embeds_info=embeds_info,
                    use_tpc=use_tpc, layers_per_stage=lps, batch_steps=bsteps, gqa_splits=3,
                )
                hpu_sync()
                run_ms.append((time.perf_counter() - t0) * 1000.0)
            warm_tot = min(run_ms[1], run_ms[2])
            dec_ms = max(1.0, warm_tot - prefill_warm_ms)
            n_dec = max(1, len(gen_ids) - 1)
            tok_s = n_dec / (dec_ms / 1000.0)
            ms_tok = dec_ms / n_dec
            match32 = (sum(a == b for a, b in zip(gen_ids[:32], base_greedy_ids[:32])) if base_greedy_ids else -1)
            print(f"  sweep lps={lps:2d} batch={bsteps:2d} tpc={int(use_tpc)}: "
                  f"cold={run_ms[0]/1000:.2f}s | warm={warm_tot:.1f}ms | decode={ms_tok:.2f}ms/tok ({tok_s:.1f} tok/s) | match32={match32}/32")
            sweeps.append({
                "lps": lps, "batch": bsteps, "tpc": use_tpc,
                "cold_s": round(run_ms[0] / 1000.0, 3),
                "warm_total_ms": round(warm_tot, 2),
                "decode_ms_per_tok": round(ms_tok, 3),
                "decode_tok_s": round(tok_s, 1),
                "match32": match32,
            })
        mres["sweeps"] = sweeps

        # 3. Best config full natural workflow #11 run (max_length=4096, user's exact sampling params!)
        best_tpc = max([s for s in sweeps if s["tpc"]], key=lambda s: s["decode_tok_s"])
        hpu_qwen3vl.reset_compile_caches()
        os.environ["COMFY_HPU_QWEN3VL_STAGE_LAYERS"] = str(best_tpc["lps"])
        os.environ["COMFY_HPU_QWEN3VL_BATCH_STEPS"] = str(best_tpc["batch"])

        nat_runs = []
        for r in range(3):
            hpu_sync()
            t0 = time.perf_counter()
            ids = clip.generate(
                tokens, do_sample=True, max_length=4096, temperature=1.0, top_k=20, top_p=0.95,
                min_p=0.0, repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262, mtp=True,
            )
            hpu_sync()
            dt_s = time.perf_counter() - t0
            dec_s = max(0.001, dt_s - prefill_warm_ms / 1000.0)
            tok_s = max(1, len(ids) - 1) / dec_s
            nat_runs.append({"run": r, "total_s": round(dt_s, 3), "n_tokens": len(ids), "decode_tok_s": round(tok_s, 1)})
            print(f"  Natural WF#11 run {r} (lps={best_tpc['lps']}, batch={best_tpc['batch']}): "
                  f"total={dt_s:.3f}s, tokens={len(ids)}, decode={tok_s:.1f} tok/s")
            if r == 1:
                print(f"  Sample output ({len(ids)} toks): {clip.decode(ids)[:350]!r}")
        mres["natural_wf11"] = nat_runs

        # 4. Dynamic KV capacity switch check (5 different prompt lengths -> 0 recompile)
        cap_times = []
        for extra_pad in (0, 37, 129, 513, 1024):
            e_var = F.pad(embeds_bf, (0, 0, 0, extra_pad)) if extra_pad > 0 else embeds_bf
            hpu_sync()
            t0 = time.perf_counter()
            _ = hpu_qwen3vl.generate_hpu(
                qwen, embeds=e_var, do_sample=False, max_length=16,
                temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=42,
            )
            hpu_sync()
            cap_times.append({"prompt_len": int(e_var.shape[1]), "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)})
        print(f"  Dynamic KV capacity switch (16 tok): {cap_times}")
        mres["dynamic_kv_switch"] = cap_times

    out.setdefault("models", {})[model_name] = mres
    del clip, qwen
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = {}
    verify_kernels(out)
    bench_model("qwen3vl_8b_fp8_scaled.safetensors", args.wf, args.baseline, out)
    bench_model("qwen3vl_8b_bf16.safetensors", args.wf, args.baseline, out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
