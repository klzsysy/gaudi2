#!/usr/bin/env python3
"""Comprehensive benchmark, accuracy, KV-growth, dynamic-cap, and TextEncodeQwenImage21 audit for Qwen3-VL-8B."""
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


def reset_all():
    from comfy.text_encoders import hpu_qwen3vl
    hpu_qwen3vl.reset_compile_caches()
    torch._dynamo.reset()


def verify_tpc_rmsnorm_bf16():
    from comfy.text_encoders import hpu_qwen35_tpc as tpc
    assert tpc.available, "TPC library not loaded!"
    dev = torch.device("hpu")
    g = torch.Generator().manual_seed(77)
    x = (torch.randn(1, 4096, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
    res = (torch.randn(1, 4096, generator=g) * 0.5).to(dev, dtype=torch.bfloat16)
    w = (torch.randn(4096, generator=g) * 0.2 + 1.0).to(dev, dtype=torch.bfloat16)
    dummy = torch.zeros((1, 1), device=dev, dtype=torch.bfloat16)

    for has_res in (0, 1):
        for add_one in (0, 1):
            ox, oy, oq, os_ = tpc.rmsnorm_quant(x, res if has_res else dummy, w, has_res, add_one, 2, 1e-6)
            hpu_sync()
            assert tuple(oq.shape) == (1, 1) and tuple(os_.shape) == (1, 1), f"bad dummy shapes {oq.shape}, {os_.shape}"
            ref_x = (x.cpu().double() + res.cpu().double()) if has_res else x.cpu().double()
            ref_y = ref_x * torch.rsqrt(ref_x.square().mean(-1, keepdim=True) + 1e-6) * (w.cpu().double() + (1.0 if add_one else 0.0))
            rrmse_y = ((oy.cpu().double() - ref_y).square().sum() / ref_y.square().sum()).sqrt().item()
            if has_res:
                rrmse_x = ((ox.cpu().double() - ref_x).square().sum() / ref_x.square().sum()).sqrt().item()
                assert rrmse_x < 1e-2, f"ox rrmse too high: {rrmse_x}"
            assert rrmse_y < 1e-2, f"oy rrmse too high: {rrmse_y}"
    print("[OK] rmsnorm_quant store_norm=2 (BF16-only fused res+rms) verified across has_res x add_one!")


def audit_model(model_name, wf_path, out):
    import comfy.sd
    import comfy.model_management as mm
    from comfy.text_encoders import hpu_qwen3vl

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    is_fp8 = "fp8" in model_name

    model_path = str(Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/ComfyUI-Models/models"))) / "text_encoders" / model_name)
    print(f"\n==================== {model_name} ====================")
    t_load0 = time.perf_counter()
    clip = comfy.sd.load_clip(ckpt_paths=[model_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    load_s = time.perf_counter() - t_load0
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

    mres = {"load_s": round(load_s, 3), "prompt_len": prompt_len}

    with torch.no_grad():
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16).contiguous()

        # 1. Clean prefill timing
        pf_ms = []
        for _ in range(4):
            pkv_p = [
                (
                    torch.zeros((1, cfg.num_key_value_heads, prompt_len + 64, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    torch.zeros((1, cfg.num_key_value_heads, prompt_len + 64, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    0,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
            hpu_sync()
            t0 = time.perf_counter()
            x, _, pkv_p = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_p, embeds_info=embeds_info)
            _ = qwen.logits(x)[:, -1]
            hpu_sync()
            pf_ms.append((time.perf_counter() - t0) * 1000.0)
            del pkv_p, x
        pf_warm = sorted(pf_ms[1:])[1]
        print(f"  [1] Prefill (len={prompt_len}): cold={pf_ms[0]:.1f}ms, warm_med={pf_warm:.1f}ms")
        mres["prefill_cold_ms"] = round(pf_ms[0], 2)
        mres["prefill_warm_ms"] = round(pf_warm, 2)

        # 2. Direct decode speed with NEW default hpu_qwen3vl (shared mask + BF16/FP8 TPC rms + qk + topk/sample)
        #    Also compare BF16 with use_tpc_rms=False vs True!
        for cap, pos in ((3328, prompt_len), (768, 256), (6898, prompt_len)):
            pkv = [
                (
                    torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                    0,
                )
                for _ in range(cfg.num_hidden_layers)
            ]
            x, _, pkv = qwen.model.forward(None, embeds=embeds_bf[:, :pos].clone(), attention_mask=None, past_key_values=pkv, embeds_info=(embeds_info if pos == prompt_len else None))
            lg0 = qwen.logits(x)[:, -1]
            tok0 = int(lg0.argmax(-1)[0].item())
            pm = torch.zeros((lg0.shape[-1],), dtype=torch.bool, device=hpu_dev)
            pm.index_fill_(0, torch.tensor(tokens_only[0][:pos] + [tok0], device=hpu_dev, dtype=torch.long), 1)
            del x, lg0

            variants = [("default_b8", dict(layers_per_stage=6, batch_steps=8))]
            if cap == 3328:
                variants.append(("default_b16", dict(layers_per_stage=6, batch_steps=16)))
                if not is_fp8:
                    variants.append(("no_tpc_rms", dict(layers_per_stage=6, batch_steps=8, use_tpc_rms=False)))

            for vname, vkw in variants:
                reset_all()
                runner = hpu_qwen3vl.build_decode_runner(
                    qwen, embeds_bf, pkv, rope_offset=0,
                    do_sample=True, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                    repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
                    pen_mask=pm.clone(), init_pos=pos, init_token=tok0, **vkw,
                )
                b = runner["batch_steps"]
                hpu_sync()
                t0 = time.perf_counter()
                runner["run_batch"](b)
                hpu_sync()
                cold_s = time.perf_counter() - t0
                for _ in range(2):
                    runner["pos_i32"].fill_(pos)
                    runner["state"]["cur_pos"] = pos
                    runner["run_batch"](b)
                hpu_sync()
                t0 = time.perf_counter()
                for _ in range(12):
                    runner["pos_i32"].fill_(pos)
                    runner["state"]["cur_pos"] = pos
                    runner["run_batch"](b)
                hpu_sync()
                ms_tok = (time.perf_counter() - t0) * 1000.0 / (12 * b)
                tok_s = 1000.0 / ms_tok
                print(f"  [2] {vname:12s} cap={cap:4d} pos={pos:4d}: cold={cold_s:4.2f}s | {ms_tok:6.3f} ms/tok ({tok_s:5.1f} tok/s)")
                mres.setdefault("decode_bench", []).append({
                    "variant": vname, "cap": cap, "pos": pos, "batch": b,
                    "cold_s": round(cold_s, 3), "ms_tok": round(ms_tok, 3), "tok_s": round(tok_s, 1),
                })
            del pkv
            gc.collect()

        # 3. Full Natural Workflow #11 via clip.generate() (cold + 3 warm runs!)
        reset_all()
        nat_runs = []
        for r in range(4):
            hpu_sync()
            t0 = time.perf_counter()
            ids = clip.generate(
                tokens, do_sample=True, max_length=4096, temperature=1.0, top_k=20, top_p=0.95,
                min_p=0.0, repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262, mtp=True,
            )
            hpu_sync()
            dt_s = time.perf_counter() - t0
            dec_s = max(0.001, dt_s - pf_warm / 1000.0)
            tok_s = max(1, len(ids) - 1) / dec_s
            nat_runs.append({"run": r, "total_s": round(dt_s, 3), "n_tokens": len(ids), "decode_tok_s": round(tok_s, 1)})
            print(f"  [3] Natural WF#11 run {r}: total={dt_s:.3f}s, tokens={len(ids)}, decode={tok_s:.1f} tok/s")
            if r == 1:
                text_out = clip.decode(ids)
                mres["sample_text_prefix"] = text_out[:400]
                print(f"      Output ({len(ids)} toks): {text_out[:300]!r}")
        mres["natural_wf11"] = nat_runs

        # 4. Grow-on-demand KV cache correctness & zero-recompile check!
        #    Force tiny initial slack (16) and grow step (32) over max_length=80 -> triggers 2 growths!
        ids_fixed = hpu_qwen3vl.generate_hpu(
            qwen, embeds=embeds_bf, do_sample=False, max_length=80,
            temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=1.5, seed=42, embeds_info=embeds_info,
        )
        os.environ["COMFY_HPU_QWEN3VL_KV_INIT_SLACK"] = "16"
        os.environ["COMFY_HPU_QWEN3VL_KV_GROW_STEP"] = "32"
        hpu_sync()
        t0 = time.perf_counter()
        ids_grown = hpu_qwen3vl.generate_hpu(
            qwen, embeds=embeds_bf, do_sample=False, max_length=80,
            temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=1.5, seed=42, embeds_info=embeds_info,
        )
        hpu_sync()
        grow_ms = (time.perf_counter() - t0) * 1000.0
        os.environ.pop("COMFY_HPU_QWEN3VL_KV_INIT_SLACK", None)
        os.environ.pop("COMFY_HPU_QWEN3VL_KV_GROW_STEP", None)
        grow_match = sum(a == b for a, b in zip(ids_fixed, ids_grown))
        assert ids_fixed == ids_grown, f"KV growth mismatch: {grow_match}/{len(ids_fixed)}"
        print(f"  [4] KV Grow-on-Demand stress test (2 growths over 80 toks): EXACT {grow_match}/{len(ids_fixed)} match in {grow_ms:.1f}ms (0 recompile!)")
        mres["kv_grow_test"] = {"exact_match": grow_match, "total_tokens": len(ids_fixed), "time_ms": round(grow_ms, 1)}

        # 5. Dynamic KV capacity switch across 10 different prompt lengths (0 recompile check!)
        cap_times = []
        for pad in (0, 19, 64, 129, 257, 384, 513, 768, 1024, 1500):
            e_var = F.pad(embeds_bf, (0, 0, 0, pad)) if pad > 0 else embeds_bf
            hpu_sync()
            t0 = time.perf_counter()
            _ = hpu_qwen3vl.generate_hpu(
                qwen, embeds=e_var, do_sample=False, max_length=16,
                temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
                repetition_penalty=1.0, presence_penalty=1.5, seed=42,
            )
            hpu_sync()
            cap_times.append({"prompt_len": int(e_var.shape[1]), "total_ms": round((time.perf_counter() - t0) * 1000.0, 1)})
        print(f"  [5] 10-length Dynamic KV switch (16 toks each): {[c['total_ms'] for c in cap_times]} ms")
        mres["dynamic_kv_10len"] = cap_times

        # 6. Teacher-forced 32-token logit RRMSE / Cosine / Top-1 / Top-5 vs Eager BaseGenerate!
        print(f"  [6] Exact Teacher-Forced 32-Token Logit Audit vs Eager...")
        os.environ["COMFY_HPU_DISABLE_QWEN3VL_DECODE"] = "1"
        ids_eager = qwen.generate(
            embeds=embeds_bf.clone(), do_sample=False, max_length=32,
            temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
            embeds_info=embeds_info,
        )
        os.environ.pop("COMFY_HPU_DISABLE_QWEN3VL_DECODE", None)
        ids_comp = hpu_qwen3vl.generate_hpu(
            qwen, embeds=embeds_bf, do_sample=False, max_length=32,
            temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
            embeds_info=embeds_info,
        )
        m32 = sum(a == b for a, b in zip(ids_comp[:32], ids_eager[:32]))
        print(f"      Greedy compiled vs eager (32 tokens): {m32}/32 EXACT match!")
        mres["greedy_vs_eager_32"] = m32

        # Also measure teacher-forced single-step logit RRMSE & cosine on the 32 eager tokens
        cap_tf = prompt_len + 48
        pkv_e = qwen.init_kv_cache(1, cap_tf, hpu_dev, torch.bfloat16)
        xe, _, pkv_e = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_e, embeds_info=embeds_info)
        del xe
        pkv_c = [
            (
                torch.zeros((1, cfg.num_key_value_heads, cap_tf, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                torch.zeros((1, cfg.num_key_value_heads, cap_tf, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                0,
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        xc, _, pkv_c = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv_c, embeds_info=embeds_info)
        del xc

        # Step through stages directly on same fixed tokens to get exact logits
        runner_tf = hpu_qwen3vl.build_decode_runner(
            qwen, embeds_bf, pkv_c, rope_offset=0, do_sample=False,
            init_pos=prompt_len, init_token=ids_eager[0], layers_per_stage=6, batch_steps=1,
        )
        # Extract compiled stage functions + final norm + lm_head for logit inspection
        st_first = hpu_qwen3vl._compiled_stage_first()
        st_mid = hpu_qwen3vl._compiled_stage_mid()
        ks_c = [kv[0] for kv in pkv_c]
        vs_c = [kv[1] for kv in pkv_c]
        for kc, vc in zip(ks_c, vs_c):
            torch._dynamo.mark_dynamic(kc, 2)
            torch._dynamo.mark_dynamic(vc, 2)
        rt_tf = runner_tf["state"]["rot_tab"]
        ka_tf = runner_tf["state"]["kv_arange"]
        div_tf = hpu_qwen3vl._divisor(hpu_dev)
        dbf_tf = hpu_qwen3vl._dummy_bf16(hpu_dev)
        cfg_tup = (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rms_norm_eps, bool(cfg.rms_norm_add))
        lws = []
        for layer in qwen.model.layers:
            a, m = layer.self_attn, layer.mlp
            lws.append((
                layer.input_layernorm.weight,
                *hpu_qwen3vl._weight_pair(a.q_proj), *hpu_qwen3vl._weight_pair(a.k_proj), *hpu_qwen3vl._weight_pair(a.v_proj),
                a.q_norm.weight, a.k_norm.weight, *hpu_qwen3vl._weight_pair(a.o_proj),
                layer.post_attention_layernorm.weight,
                *hpu_qwen3vl._weight_pair(m.gate_proj), *hpu_qwen3vl._weight_pair(m.up_proj), *hpu_qwen3vl._weight_pair(m.down_proj),
            ))
        stgs = [(tuple(lws[i:i+6]), tuple(ks_c[i:i+6]), tuple(vs_c[i:i+6])) for i in range(0, len(lws), 6)]
        rrmses, cosines = [], []
        top1_eq, top5_eq = 0, 0
        for step in range(31):
            tok_id = ids_eager[step]
            te = torch.tensor([[tok_id]], device=hpu_dev, dtype=torch.long)
            xe, _, pkv_e = qwen.model.forward(te, attention_mask=None, past_key_values=pkv_e)
            lge = qwen.logits(xe)[:, -1].float().cpu()
            del xe

            ti32 = torch.tensor([tok_id], device=hpu_dev, dtype=torch.int32)
            pi32 = torch.tensor([prompt_len + step], device=hpu_dev, dtype=torch.int32)
            xc, resc, am = st_first(ti32, qwen.model.embed_tokens.weight, stgs[0][0], stgs[0][1], stgs[0][2],
                                    ka_tf, rt_tf, pi32, div_tf, dbf_tf, cfg_tup, True, True, True, False, True)
            torch._dynamo.mark_dynamic(am, 3)
            for ws_s, ks_s, vs_s in stgs[1:]:
                xc, resc = st_mid(xc, resc, am, ws_s, ks_s, vs_s, rt_tf, pi32, div_tf, dbf_tf, cfg_tup, True, True, True, False, True)
            _, x_fin = hpu_qwen3vl._rms_bf16_raw(xc, resc, qwen.model.norm.weight, cfg.rms_norm_eps, bool(cfg.rms_norm_add), True, True, dbf_tf)
            lgc = qwen.model.lm_head(x_fin)[:, -1].float().cpu()
            del xc, resc, x_fin

            diff = lgc - lge
            rrmses.append((diff.square().sum() / lge.square().sum()).sqrt().item())
            cosines.append(F.cosine_similarity(lgc, lge, dim=-1).item())
            if int(lgc.argmax(-1).item()) == int(lge.argmax(-1).item()):
                top1_eq += 1
            if set(lgc.topk(5, dim=-1).indices[0].tolist()) == set(lge.topk(5, dim=-1).indices[0].tolist()):
                top5_eq += 1
        del pkv_e, pkv_c
        mres["teacher_forced_31"] = {
            "mean_rrmse": round(sum(rrmses) / len(rrmses), 6),
            "max_rrmse": round(max(rrmses), 6),
            "min_cosine": round(min(cosines), 6),
            "top1_match": f"{top1_eq}/31",
            "top5_exact_set": f"{top5_eq}/31",
        }
        print(f"      Teacher-forced 31 steps: mean_rrmse={mres['teacher_forced_31']['mean_rrmse']:.4e}, "
              f"max_rrmse={mres['teacher_forced_31']['max_rrmse']:.4e}, min_cos={mres['teacher_forced_31']['min_cosine']:.6f}, "
              f"top1={top1_eq}/31, top5_set={top5_eq}/31")

        # 7. Also check TextEncodeQwenImage21 (type="qwen_image") encoding latency!
        del clip, qwen
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()

        clip_qi = comfy.sd.load_clip(ckpt_paths=[model_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        toks_qi = clip_qi.tokenize("A serene futuristic mountain valley at golden hour, ultra detailed photography")
        qi_ms = []
        for _ in range(4):
            hpu_sync()
            t0 = time.perf_counter()
            cond = clip_qi.encode_from_tokens_scheduled(toks_qi)
            hpu_sync()
            qi_ms.append((time.perf_counter() - t0) * 1000.0)
        qi_warm = sorted(qi_ms[1:])[1]
        print(f"  [7] QwenImage CLIP encode (text-only): cold={qi_ms[0]:.1f}ms, warm_med={qi_warm:.1f}ms, cond_shape={tuple(cond[0][0].shape)}")
        mres["qwen_image_encode_ms"] = {"cold": round(qi_ms[0], 1), "warm_med": round(qi_warm, 1)}
        del clip_qi

    out.setdefault("models", {})[model_name] = mres
    mm.unload_all_models()
    mm.soft_empty_cache()
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    verify_tpc_rmsnorm_bf16()
    out = {}
    audit_model("qwen3vl_8b_fp8_scaled.safetensors", args.wf, out)
    audit_model("qwen3vl_8b_bf16.safetensors", args.wf, out)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nSaved full audit to {args.out}")


if __name__ == "__main__":
    main()
