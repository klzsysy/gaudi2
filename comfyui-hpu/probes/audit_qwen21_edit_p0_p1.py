#!/usr/bin/env python3
"""End-to-end Gaudi2 HPU speed, quality, and dynamic-shape audit for Qwen-Image 2.1 edit P0+P1 optimizations.

Measures (cold + warm):
  1. TextEncodeQwenImage21 (qwen3vl_8b_bf16 & qwen3vl_8b_fp8_scaled) baseline vs P0 at res=0, res=1024, T2I.
  2. Qwen3.5 9B PE i2i Vision encoding baseline vs P0 at 1760x1760.
  3. Qwen-Image 2.1 DiT (BF16 and FP8) Step-0 prefix fill + steps 1..7 + full 8-step RGB quality (PSNR/MAE)
     on both the logo edit prompt (Snipaste_2026-11-28_20-20-29.jpg) and a natural photographic edit (IMG_1999.jpg),
     plus 2MP T2I regression check, A/A determinism, and 10 varying prompt lengths (0 recompile_limit warnings).
"""
import argparse
import gc
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))

import folder_paths
import comfy.model_management
import comfy.sd
import comfy.sample
import comfy.samplers
import comfy.utils
import node_helpers
from comfy_extras import nodes_qwen
from comfy.ldm.modules import hpu_attention
from comfy.ldm.qwen_image21 import hpu as qwen_hpu
from comfy.text_encoders import hpu_qwen35_tpc as tpc


def hpu_sync():
    torch.hpu.synchronize()


def free_hpu():
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache(True)
    hpu_attention.release_inflight()
    gc.collect()
    hpu_sync()


def load_image_tensor(path: str) -> torch.Tensor:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def save_rgb(t: torch.Tensor, path: str):
    arr = (t[0].clamp(0, 1).cpu().float().numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def rgb_metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    a_u8 = (a[0].clamp(0, 1).cpu().float().numpy() * 255.0)
    b_u8 = (b[0].clamp(0, 1).cpu().float().numpy() * 255.0)
    diff = np.abs(a_u8 - b_u8)
    mse = float(np.mean((a_u8 - b_u8) ** 2))
    psnr = float("inf") if mse == 0.0 else float(10.0 * math.log10((255.0 ** 2) / mse))
    return {
        "psnr_db": round(psnr, 3) if math.isfinite(psnr) else "inf",
        "mae_u8": round(float(np.mean(diff)), 4),
        "max_abs_u8": round(float(np.max(diff)), 3),
    }


def cond_cos(c1, c2) -> float:
    t1 = c1[0][0].cpu().float().flatten()
    t2 = c2[0][0].cpu().float().flatten()
    return float(F.cosine_similarity(t1, t2, dim=0).item())


def run_text_encode(clip, vae, prompt, neg_prompt, img, resolution, p0_enabled: bool):
    if p0_enabled:
        os.environ.pop("COMFY_HPU_DISABLE_VISION_BF16", None)
        os.environ.pop("COMFY_HPU_DISABLE_QWEN3VL_BF16", None)
    else:
        os.environ["COMFY_HPU_DISABLE_VISION_BF16"] = "1"
        os.environ["COMFY_HPU_DISABLE_QWEN3VL_BF16"] = "1"

    tr = clip.cond_stage_model.qwen3vl_8b.transformer
    orig_cache = getattr(tr, "vision_embed_cache", None)
    vis_calls = 0
    orig_vis = tr.visual.forward

    def counted_vis(*a, **kw):
        nonlocal vis_calls
        vis_calls += 1
        return orig_vis(*a, **kw)

    tr.visual.forward = counted_vis
    if not p0_enabled:
        # Temporarily hide vision_embed_cache to measure true pre-P0 baseline
        import contextlib
        tr.vision_embed_cache = lambda: contextlib.nullcontext()
    try:
        imgs = {"image_1": img} if img is not None else {}
        hpu_sync()
        t0 = time.perf_counter()
        out = nodes_qwen.TextEncodeQwenImage21.execute(
            clip, prompt, neg_prompt, vae=vae, resolution=resolution, images=imgs
        )
        hpu_sync()
        dt = time.perf_counter() - t0
    finally:
        tr.visual.forward = orig_vis
        if not p0_enabled and orig_cache is not None:
            del tr.vision_embed_cache
    pos, neg, latent = out.result
    return dt, vis_calls, pos, neg, latent


def offload_cond(cond):
    out = []
    for t, meta in cond:
        m = dict(meta)
        if "reference_latents" in m:
            m["reference_latents"] = [r.cpu() for r in m["reference_latents"]]
        if "pooled_output" in m and torch.is_tensor(m["pooled_output"]):
            m["pooled_output"] = m["pooled_output"].cpu()
        out.append([t.cpu(), m])
    return out


def sample_dit(model, vae, pos, neg, latent_shape, seed=42, steps=8, p1_enabled=True, save_path=None):
    m = model.clone()
    opts = m.model_options.setdefault("transformer_options", {})
    if not p1_enabled:
        opts["hpu_bf16_rmw"] = False
        opts["hpu_fp8_rmw"] = False

    orig_seg = qwen_hpu.prefix_segment_attention
    orig_pfa = qwen_hpu.prefix_fill_attn_fp8
    if not p1_enabled:
        qwen_hpu.prefix_segment_attention = lambda *a, **kw: None
        qwen_hpu.prefix_fill_attn_fp8 = lambda *a, **kw: None

    # Measure per-step wall times via callback
    step_times = []
    t_step = [None]
    orig_fwd = m.model.diffusion_model._forward

    def timed_fwd(*a, **kw):
        hpu_sync()
        ts = time.perf_counter()
        res = orig_fwd(*a, **kw)
        hpu_sync()
        step_times.append(time.perf_counter() - ts)
        return res

    m.model.diffusion_model._forward = timed_fwd
    try:
        latent = torch.zeros(latent_shape, dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent, seed, None)
        comfy.model_management.load_models_gpu([m])
        hpu_sync()
        t0 = time.perf_counter()
        samples = comfy.sample.sample(
            m,
            noise,
            steps,
            1.0,  # cfg=1.0
            "euler",
            "simple",
            pos,
            neg,
            latent,
            denoise=1.0,
            disable_noise=False,
            start_step=None,
            last_step=None,
            force_full_denoise=True,
            noise_mask=None,
            sigmas=None,
            callback=None,
            disable_pbar=True,
            seed=seed,
        )
        hpu_sync()
        total_s = time.perf_counter() - t0
    finally:
        m.model.diffusion_model._forward = orig_fwd
        qwen_hpu.prefix_segment_attention = orig_seg
        qwen_hpu.prefix_fill_attn_fp8 = orig_pfa

    img = None
    if vae is not None:
        img = vae.decode(samples)
        if save_path:
            save_rgb(img, save_path)
    return {
        "total_s": round(total_s, 4),
        "step0_s": round(step_times[0], 4) if step_times else None,
        "steps_1_7_avg_s": round(float(np.mean(step_times[1:])), 4) if len(step_times) > 1 else None,
        "steps_s": [round(s, 4) for s in step_times],
    }, img, samples.cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/tmp/p0p1_e2e_audit.json")
    args_cli = parser.parse_args()

    assert tpc.available, "Gaudi2 TPC library not available; set GC_KERNEL_PATH!"

    # Load exact last user prompt if available
    last_prompt_path = Path("/tmp/last_edit_prompt.json")
    edit_prompt = (
        "将图中的文字改为蓝白色现代科技感设计，保持主体图形布局与极简风格，线条锐利清晰，白色背景纯净无杂点。"
    )
    if last_prompt_path.is_file():
        lp = json.loads(last_prompt_path.read_text())
        # Try to extract text from prompt graph
        for node in lp.values():
            if isinstance(node, dict) and node.get("class_type") == "TextEncodeQwenImage21":
                inp = node.get("inputs", {})
                if isinstance(inp.get("prompt"), str) and inp["prompt"]:
                    edit_prompt = inp["prompt"]
    # Also try to grab exact expanded prompt from history if stored
    hist_path = Path("/tmp/comfy_history_20261128.json")
    if hist_path.is_file():
        hdata = json.loads(hist_path.read_text())
        rec = hdata.get("f5b2bc13-53e7-491c-b363-82ae74198384", {})
        outs = rec.get("outputs", {})
        for nid, ov in outs.items():
            if isinstance(ov, dict) and "text" in ov and ov["text"]:
                t = ov["text"][0] if isinstance(ov["text"], list) else ov["text"]
                if isinstance(t, str) and len(t) > 100:
                    edit_prompt = t
                    break

    logo_path = os.path.expanduser("~/ComfyUI-Gaudi/input/Snipaste_2026-11-28_20-20-29.jpg")
    if not os.path.isfile(logo_path):
        logo_path = os.path.expanduser("~/ComfyUI/input/Snipaste_2026-11-28_20-20-29.jpg")
    photo_path = os.path.expanduser("~/ComfyUI/input/IMG_1999.jpg")

    img_logo = load_image_tensor(logo_path)
    img_photo = load_image_tensor(photo_path) if os.path.isfile(photo_path) else None
    t2i_prompt = (
        "A cinematic architectural photograph of a sunlit modern concrete museum gallery in Kyoto, "
        "soft morning light casting crisp geometric shadows across pale travertine floors, 35mm film grain, ultra detailed."
    )
    photo_edit_prompt = (
        "Keep the subject and composition unchanged, shift the lighting to warm golden hour sunset with gentle rim light and soft film contrast."
    )

    report = {
        "tpc_available": tpc.available,
        "logo_shape": list(img_logo.shape),
        "photo_shape": list(img_photo.shape) if img_photo is not None else None,
        "edit_prompt_chars": len(edit_prompt),
        "p0_text_encode": {},
        "p0_pe_i2i_vision": {},
        "p1_dit": {},
        "dynamic_prefix_lens": {},
    }

    with torch.inference_mode():
        # --- PART A: TextEncodeQwenImage21 (qwen3vl_8b_bf16) ---
        print("=== PART A: TextEncodeQwenImage21 (qwen3vl_8b_bf16) ===", flush=True)
        vae_path = folder_paths.get_full_path("vae", "qwen_image_2.1_vae_bf16.safetensors")
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
        clip_bf16_path = folder_paths.get_full_path("text_encoders", "qwen3vl_8b_bf16.safetensors")
        clip = comfy.sd.load_clip(
            ckpt_paths=[clip_bf16_path],
            clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
            model_options={},
        )

        saved_conds = {}
        for case_name, img_t, prm, res in [
            ("edit_logo_res0", img_logo, edit_prompt, 0),
            ("edit_logo_res1024", img_logo, edit_prompt, 1024),
            ("t2i_no_img", None, t2i_prompt, 1024),
        ] + ([("edit_photo_res1024", img_photo, photo_edit_prompt, 1024)] if img_photo is not None else []):
            # Baseline (P0 off): 1 cold + 2 warm
            base_times = []
            for it in range(3):
                dt, vc_b, pos_b, neg_b, _ = run_text_encode(clip, vae, prm, "", img_t, res, p0_enabled=False)
                base_times.append(round(dt, 4))
            # P0 on: 1 cold + 3 warm
            opt_times = []
            for it in range(4):
                dt, vc_o, pos_o, neg_o, _ = run_text_encode(clip, vae, prm, "", img_t, res, p0_enabled=True)
                opt_times.append(round(dt, 4))

            cos_pos = cond_cos(pos_o, pos_b)
            cos_neg = cond_cos(neg_o, neg_b)
            base_warm = float(np.median(base_times[1:]))
            opt_warm = float(np.median(opt_times[1:]))
            report["p0_text_encode"][case_name] = {
                "baseline_times_s": base_times,
                "p0_times_s": opt_times,
                "baseline_warm_s": round(base_warm, 4),
                "p0_warm_s": round(opt_warm, 4),
                "speedup": round(base_warm / opt_warm, 3),
                "vis_calls_base": vc_b,
                "vis_calls_p0": vc_o,
                "pos_cos": round(cos_pos, 6),
                "neg_cos": round(cos_neg, 6),
            }
            print(
                f"  {case_name}: base={base_warm:.3f}s (vis={vc_b}) -> p0={opt_warm:.3f}s (vis={vc_o}) "
                f"({base_warm/opt_warm:.2f}x) | pos_cos={cos_pos:.5f} neg_cos={cos_neg:.5f}",
                flush=True,
            )
            saved_conds[case_name] = {
                "base": (offload_cond(pos_b), offload_cond(neg_b)),
                "p0": (offload_cond(pos_o), offload_cond(neg_o)),
            }

        del clip
        free_hpu()

        # Quick check qwen3vl_8b_fp8_scaled works cleanly with P0
        fp8_clip_path = folder_paths.get_full_path("text_encoders", "qwen3vl_8b_fp8_scaled.safetensors")
        if fp8_clip_path:
            print("=== PART A2: qwen3vl_8b_fp8_scaled check ===", flush=True)
            clip_fp8 = comfy.sd.load_clip(
                ckpt_paths=[fp8_clip_path],
                clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
                model_options={},
            )
            dt_b, vc_b, pos_b, neg_b, _ = run_text_encode(clip_fp8, vae, edit_prompt, "", img_logo, 1024, p0_enabled=False)
            dt_b2, _, pos_b, neg_b, _ = run_text_encode(clip_fp8, vae, edit_prompt, "", img_logo, 1024, p0_enabled=False)
            dt_o, vc_o, pos_o, neg_o, _ = run_text_encode(clip_fp8, vae, edit_prompt, "", img_logo, 1024, p0_enabled=True)
            dt_o2, _, pos_o, neg_o, _ = run_text_encode(clip_fp8, vae, edit_prompt, "", img_logo, 1024, p0_enabled=True)
            c_p = cond_cos(pos_o, pos_b)
            c_n = cond_cos(neg_o, neg_b)
            report["p0_text_encode"]["qwen3vl_8b_fp8_scaled_res1024"] = {
                "baseline_warm_s": round(dt_b2, 4),
                "p0_warm_s": round(dt_o2, 4),
                "speedup": round(dt_b2 / dt_o2, 3),
                "vis_calls_base": vc_b,
                "vis_calls_p0": vc_o,
                "pos_cos": round(c_p, 6),
                "neg_cos": round(c_n, 6),
            }
            print(
                f"  qwen3vl_8b_fp8_scaled (res=1024): base={dt_b2:.3f}s -> p0={dt_o2:.3f}s ({dt_b2/dt_o2:.2f}x) | pos_cos={c_p:.5f} neg_cos={c_n:.5f}",
                flush=True,
            )
            del clip_fp8
            free_hpu()

        # --- PART A3: Qwen3.5 9B PE i2i Vision timing ---
        pe_path = folder_paths.get_full_path("text_encoders", "qwen3.5_9b_qwen_image_2.1_pe_i2i_mtp.fp8_from_int8_fp32.safetensors")
        if pe_path:
            print("=== PART A3: Qwen3.5 9B PE i2i Vision ===", flush=True)
            pe_clip = comfy.sd.load_clip(ckpt_paths=[pe_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE, model_options={})
            comfy.model_management.load_models_gpu([pe_clip.patcher])
            pe_tr = next(iter(pe_clip.cond_stage_model.children())).transformer
            dev = pe_clip.patcher.load_device
            embed_in = {"type": "image", "data": img_logo}

            os.environ["COMFY_HPU_DISABLE_VISION_BF16"] = "1"
            hpu_sync()
            _ = pe_tr.preprocess_embed(embed_in, dev)
            hpu_sync()
            t0 = time.perf_counter()
            v_ref, _ = pe_tr.preprocess_embed(embed_in, dev)
            hpu_sync()
            t_base = time.perf_counter() - t0

            os.environ.pop("COMFY_HPU_DISABLE_VISION_BF16", None)
            hpu_sync()
            _ = pe_tr.preprocess_embed(embed_in, dev)
            hpu_sync()
            t0 = time.perf_counter()
            v_opt, _ = pe_tr.preprocess_embed(embed_in, dev)
            hpu_sync()
            t_opt = time.perf_counter() - t0

            cos_v = float(F.cosine_similarity(v_opt.cpu().float().flatten(), v_ref.cpu().float().flatten(), dim=0).item())
            report["p0_pe_i2i_vision"] = {
                "baseline_s": round(t_base, 4),
                "p0_s": round(t_opt, 4),
                "speedup": round(t_base / t_opt, 3),
                "cos": round(cos_v, 6),
            }
            print(f"  PE i2i Vision (1760x1760): base={t_base:.3f}s -> p0={t_opt:.3f}s ({t_base/t_opt:.2f}x) | cos={cos_v:.5f}", flush=True)
            del pe_clip
            free_hpu()

        # --- PART B: QwenImage21 DiT (BF16 and FP8) ---
        os.environ.pop("COMFY_HPU_DISABLE_VISION_BF16", None)
        os.environ.pop("COMFY_HPU_DISABLE_QWEN3VL_BF16", None)

        dit_models = [
            ("bf16", "qwen_image_2.1_turbo_bf16.safetensors"),
            ("fp8", "qwen_image_2.1_turbo_fp8.safetensors"),
        ]
        for dit_tag, dit_file in dit_models:
            dit_path = folder_paths.get_full_path("diffusion_models", dit_file)
            if not dit_path:
                continue
            print(f"=== PART B ({dit_tag.upper()} DiT): {dit_file} ===", flush=True)
            model = comfy.sd.load_diffusion_model(dit_path)
            report["p1_dit"][dit_tag] = {}

            cases = [
                ("edit_logo_res0", [1, 64, 64, 64]),
                ("edit_logo_res1024", [1, 64, 64, 64]),
                ("t2i_2mp", [1, 64, 90, 90]),  # 1440x1440 (~2.07MP)
            ]
            if "edit_photo_res1024" in saved_conds:
                cases.append(("edit_photo_res1024", [1, 64, 64, 64]))

            for cname, lshape in cases:
                cond_key = "t2i_no_img" if cname == "t2i_2mp" else cname
                pos_b, neg_b = saved_conds[cond_key]["base"]
                pos_o, neg_o = saved_conds[cond_key]["p0"]

                # 1. Baseline (P0=off conds, P1=off DiT): 1 cold + 2 warm
                b_cold, img_b, _ = sample_dit(model, vae, pos_b, neg_b, lshape, seed=42, steps=8, p1_enabled=False, save_path=f"/tmp/p0p1_{dit_tag}_{cname}_base.png")
                b_w1, _, _ = sample_dit(model, None, pos_b, neg_b, lshape, seed=42, steps=8, p1_enabled=False)
                b_w2, _, _ = sample_dit(model, None, pos_b, neg_b, lshape, seed=42, steps=8, p1_enabled=False)

                # 2. P1-only isolation (P0=off conds, P1=on DiT) -> isolates P1 exact RGB quality!
                p1_only, img_p1, _ = sample_dit(model, vae, pos_b, neg_b, lshape, seed=42, steps=8, p1_enabled=True, save_path=f"/tmp/p0p1_{dit_tag}_{cname}_p1only.png")

                # 3. Full P0+P1 (P0=on conds, P1=on DiT): 1 cold + 3 warm + A/A determinism check
                o_cold, img_o1, _ = sample_dit(model, vae, pos_o, neg_o, lshape, seed=42, steps=8, p1_enabled=True, save_path=f"/tmp/p0p1_{dit_tag}_{cname}_p0p1.png")
                o_w1, img_o2, _ = sample_dit(model, vae, pos_o, neg_o, lshape, seed=42, steps=8, p1_enabled=True)
                o_w2, _, _ = sample_dit(model, None, pos_o, neg_o, lshape, seed=42, steps=8, p1_enabled=True)
                o_w3, _, _ = sample_dit(model, None, pos_o, neg_o, lshape, seed=42, steps=8, p1_enabled=True)

                m_p1_vs_base = rgb_metrics(img_p1, img_b)
                m_p0p1_vs_base = rgb_metrics(img_o1, img_b)
                m_aa = rgb_metrics(img_o1, img_o2)

                b_warm_tot = float(np.median([b_w1["total_s"], b_w2["total_s"]]))
                o_warm_tot = float(np.median([o_w1["total_s"], o_w2["total_s"], o_w3["total_s"]]))
                b_warm_s0 = float(np.median([b_w1["step0_s"], b_w2["step0_s"]]))
                o_warm_s0 = float(np.median([o_w1["step0_s"], o_w2["step0_s"], o_w3["step0_s"]]))

                report["p1_dit"][dit_tag][cname] = {
                    "base_cold_s": b_cold["total_s"],
                    "base_warm_s": round(b_warm_tot, 4),
                    "base_warm_step0_s": round(b_warm_s0, 4),
                    "p0p1_cold_s": o_cold["total_s"],
                    "p0p1_warm_s": round(o_warm_tot, 4),
                    "p0p1_warm_step0_s": round(o_warm_s0, 4),
                    "p0p1_warm_steps_1_7_avg_s": o_w2["steps_1_7_avg_s"],
                    "step0_speedup": round(b_warm_s0 / o_warm_s0, 3),
                    "total_speedup": round(b_warm_tot / o_warm_tot, 3),
                    "rgb_p1_only_vs_base": m_p1_vs_base,
                    "rgb_p0p1_vs_base": m_p0p1_vs_base,
                    "rgb_aa_determinism": m_aa,
                }
                print(
                    f"  {dit_tag}/{cname}: base={b_warm_tot:.3f}s (step0={b_warm_s0:.3f}s) -> "
                    f"p0+p1={o_warm_tot:.3f}s (step0={o_warm_s0:.3f}s, {b_warm_s0/o_warm_s0:.2f}x step0) | "
                    f"P1-only PSNR={m_p1_vs_base['psnr_db']}dB | P0+P1 PSNR={m_p0p1_vs_base['psnr_db']}dB | A/A MAE={m_aa['mae_u8']}",
                    flush=True,
                )

            # Dynamic prefix_len test (10 distinct prompt lengths -> check 0 recompile_limit warnings!)
            print(f"  Running 10-prompt dynamic prefix_len check on {dit_tag}...", flush=True)
            pos_o, neg_o = saved_conds["edit_logo_res1024"]["p0"]
            base_ctx = pos_o[0][0]
            base_meta = pos_o[0][1]
            warnings_seen = []

            class WarnCapture(logging.Handler):
                def emit(self, record):
                    msg = record.getMessage()
                    if "recompile_limit" in msg or "batch_as_strided" in msg:
                        warnings_seen.append(msg)

            h = WarnCapture()
            logging.getLogger().addHandler(h)
            dyn_step0 = []
            try:
                for k in range(10):
                    # Vary text length by +k tokens (keeping slots valid)
                    pad_t = torch.zeros((1, k + 1, base_ctx.shape[-1]), dtype=base_ctx.dtype)
                    ctx_k = torch.cat([base_ctx, pad_t], dim=1)
                    pos_k = [[ctx_k, base_meta]]
                    res_k, _, _ = sample_dit(model, None, pos_k, neg_o, [1, 64, 64, 64], seed=42 + k, steps=2, p1_enabled=True)
                    dyn_step0.append(res_k["step0_s"])
            finally:
                logging.getLogger().removeHandler(h)
            report["dynamic_prefix_lens"][dit_tag] = {
                "step0_times_10_prompts_s": dyn_step0,
                "recompile_or_strided_warnings": len(warnings_seen),
            }
            print(f"  {dit_tag} 10 varying prefix_lens: step0={dyn_step0} | warnings={len(warnings_seen)}", flush=True)

            del model
            free_hpu()

    Path(args_cli.out).write_text(json.dumps(report, indent=2))
    print(f"Saved report to {args_cli.out}", flush=True)


if __name__ == "__main__":
    main()
