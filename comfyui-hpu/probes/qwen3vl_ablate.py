#!/usr/bin/env python3
"""Surgical per-kernel TPC ablation, lps/batch/splits tuning, and accuracy audit for Qwen3-VL-8B FP8 & BF16."""
import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import torch
import habana_frameworks.torch as htorch  # noqa: F401


def hpu_sync():
    torch.hpu.synchronize()


def reset_all():
    from comfy.text_encoders import hpu_qwen3vl
    hpu_qwen3vl.reset_compile_caches()
    torch._dynamo.reset()


def ablate_model(model_name, wf_path, baseline_path, out):
    import comfy.sd
    import comfy.model_management as mm
    from comfy.text_encoders import hpu_qwen3vl

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    base_data = json.loads(Path(baseline_path).read_text()) if Path(baseline_path).is_file() else {}
    base_m = base_data.get("models", {}).get(model_name, {})
    base_greedy_ids = base_m.get("greedy_32_ids")

    is_fp8 = "fp8" in model_name
    model_path = str(Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/ComfyUI-Models/models"))) / "text_encoders" / model_name)
    print(f"\n================ {model_name} ================")
    clip = comfy.sd.load_clip(ckpt_paths=[model_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=False, system_prompt=sys_prompt)
    key = next(iter(tokens))
    prompt_len = len(tokens[key][0])

    clip.cond_stage_model.reset_clip_options()
    clip.load_model(tokens)
    hpu_dev = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"layer": None})
    clip.cond_stage_model.set_clip_options({"execution_device": hpu_dev})
    clip_mod = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
    qwen = clip_mod.transformer
    tokens_only = [[t[0] for t in b] for b in tokens[key]]

    mres = {"prompt_len": prompt_len, "ablation_long": [], "ablation_short": [], "tune": [], "accuracy": {}}

    with torch.no_grad():
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16).contiguous()
        cfg = qwen.model.config

        # Measure clean prefill (with embeds_bf.clone() so embeds_bf is NEVER mutated!)
        prefill_ms = []
        for _ in range(4):
            pkv_tmp = [
                (
                    torch.zeros((1, cfg.num_key_value_heads, prompt_len + 64, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    torch.zeros((1, cfg.num_key_value_heads, prompt_len + 64, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    0,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
            hpu_sync()
            t0 = time.perf_counter()
            x, _, pkv_tmp = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_tmp, embeds_info=embeds_info)
            lg0 = qwen.logits(x)[:, -1]
            hpu_sync()
            prefill_ms.append((time.perf_counter() - t0) * 1000.0)
            del pkv_tmp, x, lg0
        prefill_warm = sorted(prefill_ms[1:])[1]
        print(f"  Prefill (len={prompt_len}): cold={prefill_ms[0]:.1f}ms, warm_med={prefill_warm:.1f}ms")
        mres["prefill_cold_ms"] = round(prefill_ms[0], 2)
        mres["prefill_warm_ms"] = round(prefill_warm, 2)

        # Allocate ONE real max_length=4096 KV cache (kv_cap = prompt_len + 4096 + 24 = 6898) and prefill it once!
        kv_cap_long = prompt_len + 4096 + 24
        pkv_long = [
            (
                torch.zeros((1, cfg.num_key_value_heads, kv_cap_long, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                torch.zeros((1, cfg.num_key_value_heads, kv_cap_long, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                0,
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        x, _, pkv_long = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_long, embeds_info=embeds_info)
        lg0 = qwen.logits(x)[:, -1]
        tok0 = int(lg0.argmax(-1)[0].item())
        pen_mask_init = torch.zeros((lg0.shape[-1],), dtype=torch.bool, device=hpu_dev)
        pen_mask_init.index_fill_(0, torch.tensor(tokens_only[0] + [tok0], device=hpu_dev, dtype=torch.long), 1)
        del x, lg0
        hpu_sync()

        def bench_runner(pkv_in, init_pos, label, kwargs, lps=6, bsteps=8, splits=3, n_batches=12):
            reset_all()
            runner = hpu_qwen3vl.build_decode_runner(
                qwen, embeds_bf, pkv_in, rope_offset=0,
                do_sample=True, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                pen_mask=pen_mask_init.clone(), init_pos=init_pos, init_token=tok0,
                layers_per_stage=lps, batch_steps=bsteps, gqa_splits=splits,
                **kwargs,
            )
            # Cold compile (1 batch)
            hpu_sync()
            t0 = time.perf_counter()
            runner["run_batch"](bsteps)
            hpu_sync()
            cold_s = time.perf_counter() - t0
            # Warmup 2 batches, resetting pos so we always measure around init_pos!
            for _ in range(2):
                runner["pos_i32"].fill_(init_pos)
                runner["run_batch"](bsteps)
            hpu_sync()
            # Measure n_batches
            t0 = time.perf_counter()
            for _ in range(n_batches):
                runner["pos_i32"].fill_(init_pos)
                runner["run_batch"](bsteps)
            hpu_sync()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            total_toks = n_batches * bsteps
            ms_tok = dt_ms / total_toks
            tok_s = 1000.0 / ms_tok
            rec = {
                "label": label, "lps": lps, "batch": bsteps, "splits": splits,
                "kv_cap": pkv_in[0][0].shape[2], "pos": init_pos,
                "cold_s": round(cold_s, 3), "ms_tok": round(ms_tok, 3), "tok_s": round(tok_s, 1),
            }
            print(f"  [{label:16s}] cap={rec['kv_cap']} pos={init_pos:4d} lps={lps:2d} b={bsteps:2d} sp={splits}: "
                  f"cold={cold_s:5.2f}s | {ms_tok:6.3f} ms/tok ({tok_s:5.1f} tok/s)")
            return rec

        base_off = dict(use_tpc=True, use_tpc_rms=False, use_tpc_silu=False, use_tpc_qk=False,
                        use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=False, use_tpc_sample=False)

        configs = [
            ("none", dict(use_tpc=False)),
            ("+qk", {**base_off, "use_tpc_qk": True}),
            ("+gqa_bf", {**base_off, "use_tpc_gqa": True}),
            ("+topk_samp", {**base_off, "use_tpc_topk": True, "use_tpc_sample": True}),
            ("qk+gqa_bf+ts", {**base_off, "use_tpc_qk": True, "use_tpc_gqa": True, "use_tpc_topk": True, "use_tpc_sample": True}),
            ("qk+ts(sdpa)", {**base_off, "use_tpc_qk": True, "use_tpc_topk": True, "use_tpc_sample": True}),
        ]
        if is_fp8:
            configs.extend([
                ("+gqa_fp8", {**base_off, "use_tpc_gqa": True, "use_tpc_gqa_quant": True}),
                ("+rms", {**base_off, "use_tpc_rms": True}),
                ("+silu", {**base_off, "use_tpc_silu": True}),
                ("qk+gqa_f8+ts", {**base_off, "use_tpc_qk": True, "use_tpc_gqa": True, "use_tpc_gqa_quant": True, "use_tpc_topk": True, "use_tpc_sample": True}),
                ("all_tpc", dict(use_tpc=True)),
            ])
        else:
            configs.append(("all_tpc", dict(use_tpc=True)))

        print(f"\n  --- Scenario A: Real WF#11 (prompt_len={prompt_len}, max_length=4096, kv_cap={kv_cap_long}) ---")
        for lbl, kw in configs:
            mres["ablation_long"].append(bench_runner(pkv_long, prompt_len, lbl, kw))

        # Scenario B: Shorter prompt (pos=256, max_length=4096, kv_cap=4376) — test top candidates vs SDPA!
        kv_cap_short = 256 + 4096 + 24
        pkv_short = [(k[:, :, :kv_cap_short].contiguous(), v[:, :, :kv_cap_short].contiguous(), 256) for k, v, _ in pkv_long]
        print(f"\n  --- Scenario B: Short prompt (pos=256, max_length=4096, kv_cap={kv_cap_short}) ---")
        short_cands = [c for c in configs if c[0] in ("none", "qk+ts(sdpa)", "qk+gqa_bf+ts", "qk+gqa_f8+ts")]
        for lbl, kw in short_cands:
            mres["ablation_short"].append(bench_runner(pkv_short, 256, lbl, kw))
        del pkv_short

        # Pick top 2 configs on Scenario A and sweep lps / batch / splits
        best_a = max(mres["ablation_long"], key=lambda r: r["tok_s"])
        best_kw = dict(configs)[best_a["label"]]
        print(f"\n  --- Scenario C: Hyperparameter Sweep on winner '{best_a['label']}' ({best_a['tok_s']} tok/s) ---")
        for lps in (3, 4, 6, 9, 12):
            mres["tune"].append(bench_runner(pkv_long, prompt_len, f"{best_a['label']}_lps{lps}", best_kw, lps=lps, bsteps=8, splits=3))
        best_lps = max(mres["tune"], key=lambda r: r["tok_s"])["lps"]
        for bsteps in (4, 8, 16):
            if bsteps == 8:
                continue
            mres["tune"].append(bench_runner(pkv_long, prompt_len, f"{best_a['label']}_b{bsteps}", best_kw, lps=best_lps, bsteps=bsteps, splits=3))
        if best_kw.get("use_tpc_gqa", False) or (best_kw.get("use_tpc", False) and "use_tpc_gqa" not in best_kw):
            for sp in (2, 4, 6):
                mres["tune"].append(bench_runner(pkv_long, prompt_len, f"{best_a['label']}_sp{sp}", best_kw, lps=best_lps, bsteps=8, splits=sp))

        # Accuracy check: full generate_hpu (greedy 32 tokens) on none vs winner vs qk+gqa_bf+ts
        print(f"\n  --- Scenario D: Greedy 32-token Accuracy Check vs Eager Baseline ---")
        acc_cands = [("none", dict(use_tpc=False)), (best_a["label"], best_kw)]
        if best_a["label"] != "qk+gqa_bf+ts":
            acc_cands.append(("qk+gqa_bf+ts", dict(configs)["qk+gqa_bf+ts"]))
        for lbl, kw in acc_cands:
            reset_all()
            ids = hpu_qwen3vl.generate_hpu(
                qwen, embeds=embeds_bf, do_sample=False, max_length=32,
                temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                embeds_info=embeds_info, layers_per_stage=best_lps, batch_steps=8, **kw,
            )
            hpu_sync()
            m32 = sum(a == b for a, b in zip(ids[:32], base_greedy_ids[:32])) if base_greedy_ids else -1
            first_diff = next((i for i, (a, b) in enumerate(zip(ids[:32], base_greedy_ids[:32])) if a != b), 32) if base_greedy_ids else -1
            print(f"  Accuracy [{lbl:16s}]: match32={m32}/32, first_diff={first_diff}, head8={ids[:8]}")
            mres["accuracy"][lbl] = {"match32": m32, "first_diff": first_diff, "ids": ids[:32]}

        del pkv_long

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
    ablate_model("qwen3vl_8b_fp8_scaled.safetensors", args.wf, args.baseline, out)
    ablate_model("qwen3vl_8b_bf16.safetensors", args.wf, args.baseline, out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved ablation results to {args.out}")


if __name__ == "__main__":
    main()
