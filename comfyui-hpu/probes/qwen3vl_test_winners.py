#!/usr/bin/env python3
"""Test combined winning TPC configs, FusedSDPA mask/valid_seq_len/bucketed-cap, and FP8 teacher-forced logit audit."""
import argparse
import gc
import inspect
import json
import os
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import torch
import habana_frameworks.torch as htorch  # noqa: F401
from habana_frameworks.torch.hpex.kernels import FusedSDPA


def hpu_sync():
    torch.hpu.synchronize()


def reset_all():
    from comfy.text_encoders import hpu_qwen3vl
    hpu_qwen3vl.reset_compile_caches()
    torch._dynamo.reset()


def probe_fused_sdpa_features():
    print("\n=== [0] FusedSDPA Feature & Bucketed-Cap Microbenchmark (36L accumulated) ===")
    print("  FusedSDPA.apply sig:", inspect.signature(FusedSDPA.forward))
    dev = torch.device("hpu")
    dt = torch.bfloat16

    for cap in (768, 2048, 3328, 6898):
        # 6 rotated KV pools (at cap=6898: 6*2*8*6898*128*2 = 170 MB >> 48 MB SRAM!)
        ks = [torch.randn(1, 8, cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        vs = [torch.randn(1, 8, cap, 128, device=dev, dtype=dt) * 0.05 for _ in range(6)]
        q = torch.randn(1, 32, 1, 128, device=dev, dtype=dt) * 0.05
        kv_len = torch.tensor([min(2778, cap - 16)], device=dev, dtype=torch.int32)

        # Case A: per-layer mask creation (current single_decode)
        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def fn_per_layer_mask(qi, ksi, vsi, ln):
            acc = qi
            for k, v in zip(ksi, vsi):
                vis = torch.arange(k.shape[2], device=qi.device).view(1, 1, 1, -1) < ln.view(-1, 1, 1, 1)
                m = torch.zeros(vis.shape, device=qi.device, dtype=qi.dtype).masked_fill(~vis, float("-inf"))
                acc = acc + FusedSDPA.apply(qi, k, v, m, 0.0, False, None, "fp32", False)
            return acc

        # Case B: shared mask computed ONCE per step
        @torch.compile(backend="hpu_backend", fullgraph=True, options={"force_static_compile": True})
        def fn_shared_mask(qi, ksi, vsi, ln, mode):
            vis = torch.arange(ksi[0].shape[2], device=qi.device).view(1, 1, 1, -1) < ln.view(-1, 1, 1, 1)
            m = torch.zeros(vis.shape, device=qi.device, dtype=qi.dtype).masked_fill(~vis, float("-inf"))
            acc = qi
            for k, v in zip(ksi, vsi):
                acc = acc + FusedSDPA.apply(qi, k, v, m, 0.0, False, None, mode, False)
            return acc

        def meas(f):
            for _ in range(5):
                f()
            hpu_sync()
            t0 = time.perf_counter()
            for _ in range(40):
                f()
            hpu_sync()
            return (time.perf_counter() - t0) / 40.0 * 1000.0 * 6.0  # scaled to 36L

        t_per = meas(lambda: fn_per_layer_mask(q, ks, vs, kv_len))
        t_sh_fp32 = meas(lambda: fn_shared_mask(q, ks, vs, kv_len, "fp32"))
        t_sh_fast = meas(lambda: fn_shared_mask(q, ks, vs, kv_len, "fast"))
        print(f"  cap={cap:4d} (kv_len={int(kv_len.item()):4d}): "
              f"per_layer_mask={t_per:.3f}ms | shared_mask(fp32)={t_sh_fp32:.3f}ms | shared_mask(fast)={t_sh_fast:.3f}ms")

        # Also test non-contiguous view slice [:3328] from cap=6898!
        if cap == 6898:
            ks_v = [k[:, :, :3328, :] for k in ks]
            vs_v = [v[:, :, :3328, :] for v in vs]
            t_view = meas(lambda: fn_shared_mask(q, ks_v, vs_v, kv_len, "fp32"))
            print(f"  view_slice cap=6898->[:3328]: shared_mask(fp32)={t_view:.3f}ms")

        del ks, vs
        gc.collect()
    torch._dynamo.reset()


def test_combined_and_audit(model_name, wf_path, baseline_path, out):
    import comfy.sd
    import comfy.model_management as mm
    from comfy.text_encoders import hpu_qwen3vl

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    base_data = json.loads(Path(baseline_path).read_text()) if Path(baseline_path).is_file() else {}
    base_greedy_ids = base_data.get("models", {}).get(model_name, {}).get("greedy_32_ids")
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
    cfg = qwen.model.config

    mres = {"combined": [], "logit_audit": {}}

    with torch.no_grad():
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16).contiguous()

        # Test cap = 6898 (full max_length=4096), cap = 3328 (grow-on-demand WF#11), cap = 768 (short prompt)
        for cap, init_pos in ((6898, prompt_len), (3328, prompt_len), (768, 256)):
            pkv = [
                (
                    torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    0,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
            e_in = embeds_bf[:, :init_pos].clone()
            x, _, pkv = qwen.model.forward(None, embeds=e_in, attention_mask=None, past_key_values=pkv, embeds_info=(embeds_info if init_pos == prompt_len else None))
            lg0 = qwen.logits(x)[:, -1]
            tok0 = int(lg0.argmax(-1)[0].item())
            pen_mask = torch.zeros((lg0.shape[-1],), dtype=torch.bool, device=hpu_dev)
            pen_mask.index_fill_(0, torch.tensor(tokens_only[0][:init_pos] + [tok0], device=hpu_dev, dtype=torch.long), 1)
            del x, lg0

            if is_fp8:
                cands = [
                    ("rms+qk+ts", dict(use_tpc=True, use_tpc_rms=True, use_tpc_silu=False, use_tpc_qk=True, use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=True, use_tpc_sample=True)),
                    ("rms+qk+silu+ts", dict(use_tpc=True, use_tpc_rms=True, use_tpc_silu=True, use_tpc_qk=True, use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=True, use_tpc_sample=True)),
                ]
            else:
                cands = [
                    ("qk+ts", dict(use_tpc=True, use_tpc_rms=False, use_tpc_silu=False, use_tpc_qk=True, use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=True, use_tpc_sample=True)),
                ]

            for lbl, kw in cands:
                for lps, bsteps in ((6, 8), (9, 8), (9, 16)):
                    if cap != 3328 and (lps, bsteps) != (6, 8) and (lps, bsteps) != (9, 8):
                        continue
                    reset_all()
                    runner = hpu_qwen3vl.build_decode_runner(
                        qwen, embeds_bf, pkv, rope_offset=0,
                        do_sample=True, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                        repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                        pen_mask=pen_mask.clone(), init_pos=init_pos, init_token=tok0,
                        layers_per_stage=lps, batch_steps=bsteps, **kw,
                    )
                    hpu_sync()
                    t0 = time.perf_counter()
                    runner["run_batch"](bsteps)
                    hpu_sync()
                    cold_s = time.perf_counter() - t0
                    for _ in range(2):
                        runner["pos_i32"].fill_(init_pos)
                        runner["run_batch"](bsteps)
                    hpu_sync()
                    t0 = time.perf_counter()
                    for _ in range(12):
                        runner["pos_i32"].fill_(init_pos)
                        runner["run_batch"](bsteps)
                    hpu_sync()
                    ms_tok = (time.perf_counter() - t0) * 1000.0 / (12 * bsteps)
                    tok_s = 1000.0 / ms_tok
                    rec = {"label": lbl, "cap": cap, "pos": init_pos, "lps": lps, "batch": bsteps,
                           "cold_s": round(cold_s, 3), "ms_tok": round(ms_tok, 3), "tok_s": round(tok_s, 1)}
                    print(f"  [{lbl:14s}] cap={cap:4d} pos={init_pos:4d} lps={lps:2d} b={bsteps:2d}: "
                          f"cold={cold_s:5.2f}s | {ms_tok:6.3f} ms/tok ({tok_s:5.1f} tok/s)")
                    mres["combined"].append(rec)
            del pkv
            gc.collect()

        # Teacher-forced 32-token logit audit on FP8 (and BF16) vs eager BaseGenerate step-by-step!
        if base_greedy_ids:
            print(f"\n  --- Teacher-Forced 32-Token Logit Audit ({model_name}) ---")
            cap_aud = prompt_len + 48
            # 1) Eager reference on current code (prefill + 31 eager decode steps on fixed base_greedy_ids)
            pkv_e = qwen.init_kv_cache(1, cap_aud, hpu_dev, torch.bfloat16)
            x, _, pkv_e = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_e, embeds_info=embeds_info)
            eager_logits = [qwen.logits(x)[:, -1].float().cpu()]
            del x
            for step in range(31):
                t_in = torch.tensor([[base_greedy_ids[step]]], device=hpu_dev, dtype=torch.long)
                x, _, pkv_e = qwen.model.forward(t_in, attention_mask=None, past_key_values=pkv_e)
                eager_logits.append(qwen.logits(x)[:, -1].float().cpu())
                del x
            del pkv_e

            # 2) Compiled runner step-by-step on SAME fixed base_greedy_ids!
            pkv_c = [
                (
                    torch.zeros((1, cfg.num_key_value_heads, cap_aud, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    torch.zeros((1, cfg.num_key_value_heads, cap_aud, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    0,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
            x, _, pkv_c = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_c, embeds_info=embeds_info)
            comp_logits = [qwen.logits(x)[:, -1].float().cpu()]
            del x

            reset_all()
            win_kw = (dict(use_tpc=True, use_tpc_rms=True, use_tpc_silu=False, use_tpc_qk=True,
                           use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=True, use_tpc_sample=True)
                      if is_fp8 else
                      dict(use_tpc=True, use_tpc_rms=False, use_tpc_silu=False, use_tpc_qk=True,
                           use_tpc_gqa=False, use_tpc_gqa_quant=False, use_tpc_topk=True, use_tpc_sample=True))
            # Run compiled stages + final norm + lm_head directly to collect exact logits
            runner = hpu_qwen3vl.build_decode_runner(
                qwen, embeds_bf, pkv_c, rope_offset=0,
                do_sample=False, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=0.0, seed=42,
                pen_mask=None, init_pos=prompt_len, init_token=base_greedy_ids[0],
                layers_per_stage=6, batch_steps=1, **win_kw,
            )
            # Also check actual compiled greedy vs eager greedy on CURRENT code (same prefill)
            eager_greedy = [int(lg.argmax(-1).item()) for lg in eager_logits]
            print(f"  Current eager teacher-forced argmax vs pre-edit baseline_ids: "
                  f"top1_match={sum(a==b for a,b in zip(eager_greedy, base_greedy_ids[:32]))}/32")
            # Check step 12 top-2 margin in eager!
            lg12 = eager_logits[12][0]
            top5v, top5i = lg12.topk(5)
            print(f"  Step 12 eager top5: ids={top5i.tolist()}, vals={[round(v, 4) for v in top5v.tolist()]}, "
                  f"margin={float(top5v[0]-top5v[1]):.4f}, baseline_id={base_greedy_ids[12]}")

            # Now run compiled generate_hpu greedy and compare vs eager generate (current llama.py)
            ids_comp = hpu_qwen3vl.generate_hpu(
                qwen, embeds=embeds_bf, do_sample=False, max_length=32,
                temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                embeds_info=embeds_info, layers_per_stage=6, batch_steps=8, **win_kw,
            )
            # Compare against eager BaseGenerate.generate (bypassing hpu_qwen3vl via env var!)
            os.environ["COMFY_HPU_DISABLE_QWEN3VL_DECODE"] = "1"
            ids_eager_cur = qwen.generate(
                embeds=embeds_bf.clone(), do_sample=False, max_length=32,
                temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                embeds_info=embeds_info,
            )
            os.environ.pop("COMFY_HPU_DISABLE_QWEN3VL_DECODE", None)
            m_vs_cur_eager = sum(a == b for a, b in zip(ids_comp[:32], ids_eager_cur[:32]))
            m_cur_vs_old = sum(a == b for a, b in zip(ids_eager_cur[:32], base_greedy_ids[:32]))
            print(f"  Compiled vs CURRENT eager: {m_vs_cur_eager}/32 | CURRENT eager vs OLD eager: {m_cur_vs_old}/32")
            print(f"  comp[:16]     = {ids_comp[:16]}")
            print(f"  cur_eager[:16]= {ids_eager_cur[:16]}")
            print(f"  old_eager[:16]= {base_greedy_ids[:16]}")
            mres["logit_audit"] = {
                "compiled_vs_current_eager_32": m_vs_cur_eager,
                "current_eager_vs_old_eager_32": m_cur_vs_old,
                "step12_margin": round(float(top5v[0] - top5v[1]), 4),
                "step12_top5_ids": top5i.tolist(),
                "step12_baseline_id": int(base_greedy_ids[12]),
            }
            del pkv_c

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
    probe_fused_sdpa_features()
    test_combined_and_audit("qwen3vl_8b_fp8_scaled.safetensors", args.wf, args.baseline, out)
    test_combined_and_audit("qwen3vl_8b_bf16.safetensors", args.wf, args.baseline, out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved winners & audit results to {args.out}")


if __name__ == "__main__":
    main()
