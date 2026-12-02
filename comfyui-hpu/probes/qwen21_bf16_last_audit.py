"""End-to-end timing breakdown, hardware utilization (calibrated BMON + MME/TPC/EDMA timeline),
and bottleneck audit for the last Qwen-Image 2.1 Turbo BF16 workflow on <COMFYUI_HOST>:8189.

Target run:
  prompt_id : b777798c-497a-418b-9413-18841a0220d6 (Qwen_image_2.1_00170.png, 37.709 s)
  UNET      : qwen_image_2.1_turbo_bf16.safetensors (14.23 GB BF16, 32L dim=4096)
  PE        : qwen3.5_9b_qwen_image_2.1_pe_t2i.bf16_from_int8.safetensors (18.82 GB BF16, no MTP)
  CLIP      : qwen3vl_8b_bf16.safetensors (17.53 GB BF16)
  VAE       : qwen_image_2.1_vae_bf16.safetensors (0.68 GB BF16)
  Resolution: 1088x1920 (2MP, H=120, W=68, Q=8160), 8-step euler, CFG=1.2, thinking=False

Phases:
  e2e     : Load all 4 models, run 1 cold + 3 warm unhooked full workflows + prefill/decode split
            + standalone DiT pos/neg + PE reload simulation, save snapshots.pt & profiler configs.
  native  : Low-perturbation Synapse NativeProfile (BMON + timeline) for one stage tag:
            pe_decode | pe_prefill | clip_pos | clip_neg | dit_pos | dit_neg | vae_decode.
  analyze : Parse all native traces + e2e report into unified timing, utilization & bottleneck JSON.
"""
import argparse
import collections
import gc
import json
import os
import re
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

MODELS_ROOT = Path(os.path.expanduser("~/ComfyUI-Models/models"))
BMON_TEMPLATE = Path(
    os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json")
)
NATIVE_TAGS = ("pe_decode", "pe_prefill", "clip_pos", "clip_neg", "dit_pos", "dit_neg", "vae_decode")


def setup_comfy():
    comfy_root = Path(os.path.expanduser("~/ComfyUI-Gaudi"))
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from comfy.cli_args import args as comfy_args
    comfy_args.disable_dynamic_vram = True
    comfy_args.disable_pinned_memory = True
    comfy_args.disable_async_offload = True
    comfy_args.disable_xformers = True
    comfy_args.use_pytorch_cross_attention = True
    torch.set_num_threads(32)
    return torch


class StageTelemetry:
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.stage = "idle"
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def set_stage(self, name: str):
        self.stage = name

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _loop(self):
        query = "power.draw,temperature.aip,utilization.aip,clocks.current.soc,memory.used"
        while not self._stop.is_set():
            t0 = time.perf_counter()
            st = self.stage
            try:
                proc = subprocess.run(
                    ["hl-smi", f"--query-aip={query}", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=2.0,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    self.samples.append({
                        "t": round(t0, 3),
                        "stage": st,
                        "power_w": float(parts[0]),
                        "temp_c": float(parts[1]),
                        "aip_pct": float(parts[2]),
                        "clock_mhz": float(parts[3]),
                        "mem_mib": float(parts[4]),
                    })
            except Exception:
                pass
            rem = self.interval - (time.perf_counter() - t0)
            if rem > 0:
                self._stop.wait(rem)

    def summarize_by_stage(self):
        groups = collections.defaultdict(list)
        for s in self.samples:
            groups[s["stage"]].append(s)
        out = {}
        for st, arr in groups.items():
            out[st] = {
                "samples": len(arr),
                "power_mean_w": round(statistics.mean(x["power_w"] for x in arr), 1),
                "power_max_w": round(max(x["power_w"] for x in arr), 1),
                "aip_mean_pct": round(statistics.mean(x["aip_pct"] for x in arr), 1),
                "aip_max_pct": round(max(x["aip_pct"] for x in arr), 1),
                "temp_max_c": round(max(x["temp_c"] for x in arr), 1),
                "clock_min_mhz": round(min(x["clock_mhz"] for x in arr), 1),
                "mem_max_mib": round(max(x["mem_mib"] for x in arr), 1),
            }
        return out


def cpu_time_now():
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def write_profiler_configs(out_dir: Path):
    tmpl = json.loads(BMON_TEMPLATE.read_text())
    for tag in NATIVE_TAGS:
        tdir = out_dir / f"native-{tag}"
        tdir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(json.dumps(tmpl))
        cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
        cfg["GeneralSettings"]["values"]["session"]["value"] = f"qwen21-bf16-last-{tag}"
        (tdir / "profiler.json").write_text(json.dumps(cfg, indent=2))


def save_png_like_comfy(img_tensor, out_path: Path):
    import numpy as np
    from PIL import Image
    arr = (255.0 * img_tensor[0].detach().cpu().numpy()).clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(out_path, compress_level=4)


def compare_png_rgb(path_a: Path, path_b: Path):
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    diff = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    psnr = 999.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return {
        "shape_a": list(a.shape),
        "shape_b": list(b.shape),
        "mae_255": round(float(diff.mean()), 4),
        "max_abs_255": round(float(diff.max()), 4),
        "psnr_db": round(psnr, 2),
    }


def phase_e2e(out_dir: Path):
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sample
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    from comfy.text_encoders import hpu_qwen35_tpc, qwen35
    from comfy.ldm.modules import hpu_attention

    assert hpu_qwen35_tpc.available, f"TPC library not loaded! GC_KERNEL_PATH={os.environ.get('GC_KERNEL_PATH')}"
    print(f"TPC library loaded: available={hpu_qwen35_tpc.available}, GC_KERNEL_PATH={os.environ.get('GC_KERNEL_PATH')}", flush=True)

    wf = json.loads((out_dir / "workflow-api.json").read_text())
    src_hist = json.loads((out_dir / "source-history.json").read_text())
    src_pid, src_rec = next(iter(src_hist.items()))
    ref_caption = src_rec["outputs"]["459:472"]["text"][0]
    ref_img_name = src_rec["outputs"]["461"]["images"][0]["filename"]
    ref_img_path = Path(os.path.expanduser("~/ComfyUI-Gaudi/output")) / ref_img_name

    unet_name = wf["459:451"]["inputs"]["unet_name"]
    clip_name = wf["459:453"]["inputs"]["clip_name"]
    vae_name = wf["459:454"]["inputs"]["vae_name"]
    pe_name = wf["459:473"]["inputs"]["clip_name"]

    unet_path = str(MODELS_ROOT / "diffusion_models" / unet_name)
    clip_path = str(MODELS_ROOT / "text_encoders" / clip_name)
    vae_path = str(MODELS_ROOT / "vae" / vae_name)
    pe_path = str(MODELS_ROOT / "text_encoders" / pe_name)

    pe_inp = wf["459:471"]["inputs"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    neg_prompt = wf["459:452"]["inputs"]["negative_prompt"]
    sigmas_list = [float(s.strip()) for s in wf["459:484"]["inputs"]["sigmas"].split(",")]
    cfg_val = float(wf["459:489"]["inputs"]["cfg"])
    noise_seed = int(wf["459:488"]["inputs"]["noise_seed"])
    cache_cfg = {
        "device": wf["459:490"]["inputs"]["device"],
        "dtype": wf["459:490"]["inputs"]["dtype"],
    }
    width, height = 1088, 1920
    H, W = height // 16, width // 16

    write_profiler_configs(out_dir)

    load_times = {}
    print("=== Loading all 4 BF16 models ===", flush=True)
    with torch.inference_mode():
        t0 = time.perf_counter()
        model = comfy.sd.load_diffusion_model(unet_path, model_options={})
        model = model.clone()
        model.model_options.setdefault("transformer_options", {})["qwen_image21_cache"] = cache_cfg
        load_times["unet_disk_cpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        comfy.model_management.load_models_gpu([model])
        torch.hpu.synchronize()
        load_times["unet_to_hpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        clip = comfy.sd.load_clip([clip_path], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        load_times["clip_disk_cpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        clip.load_model()
        torch.hpu.synchronize()
        load_times["clip_to_hpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(vae_path))
        load_times["vae_disk_cpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        pe_clip = comfy.sd.load_clip([pe_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
        load_times["pe_disk_cpu_s"] = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        pe_clip.load_model()
        torch.hpu.synchronize()
        load_times["pe_to_hpu_s"] = round(time.perf_counter() - t0, 4)

        print("Load times:", json.dumps(load_times, indent=2), flush=True)
        mem_after_load = torch.hpu.memory_stats()

        pe_target = next(m for m in pe_clip.cond_stage_model.modules() if isinstance(m, qwen35.Qwen35))
        print(f"PE model: type={pe_target.model_type}, mtp={pe_target.mtp}, layers={pe_target.num_layers}", flush=True)

        runs = []
        last_caption = None
        last_pos_cond = None
        last_neg_cond = None
        last_latent = None
        last_png = None
        last_ids = None
        pe_input_len = 0

        for idx in range(4):
            kind = "cold" if idx == 0 else f"warm_{idx}"
            tel = StageTelemetry(0.2) if idx == 3 else None
            if tel is not None:
                tel.start()

            gc.collect()
            torch.hpu.synchronize()
            t_run0 = time.perf_counter()
            c_run0 = cpu_time_now()

            # Stage 1: PE TextGenerate
            if tel: tel.set_stage("pe")
            c0 = cpu_time_now()
            t0 = time.perf_counter()
            pe_tokens = pe_clip.tokenize(
                pe_inp["prompt"],
                system_prompt=sys_prompt,
                min_length=1,
                thinking=bool(pe_inp["thinking"]),
            )
            pe_input_len = len(next(iter(pe_tokens.values()))[0])
            mtp_arg = pe_inp["mtp"]
            mtp_val = True if mtp_arg == "auto" else (False if mtp_arg == "off" else mtp_arg)
            ids = pe_clip.generate(
                pe_tokens,
                do_sample=(pe_inp["sampling_mode"] == "on"),
                max_length=int(pe_inp["max_length"]),
                temperature=float(pe_inp["sampling_mode.temperature"]),
                top_k=int(pe_inp["sampling_mode.top_k"]),
                top_p=float(pe_inp["sampling_mode.top_p"]),
                min_p=float(pe_inp["sampling_mode.min_p"]),
                repetition_penalty=float(pe_inp["sampling_mode.repetition_penalty"]),
                presence_penalty=float(pe_inp["sampling_mode.presence_penalty"]),
                seed=int(pe_inp["sampling_mode.seed"]),
                mtp=mtp_val,
            )
            caption = pe_clip.decode(ids)
            torch.hpu.synchronize()
            pe_s = time.perf_counter() - t0
            pe_cpu_s = cpu_time_now() - c0

            # Stage 2: CLIP TextEncodeQwenImage21 (pos + neg)
            if tel: tel.set_stage("clip")
            c0 = cpu_time_now()
            t0 = time.perf_counter()
            pos_toks = clip.tokenize(caption, images=[], keep_vision=True, prevent_empty_text=True)
            pos_cond = clip.encode_from_tokens_scheduled(pos_toks)
            torch.hpu.synchronize()
            clip_pos_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            neg_toks = clip.tokenize(neg_prompt, images=[], keep_vision=True, prevent_empty_text=True)
            neg_cond = clip.encode_from_tokens_scheduled(neg_toks)
            torch.hpu.synchronize()
            clip_neg_s = time.perf_counter() - t1
            clip_s = clip_pos_s + clip_neg_s
            clip_cpu_s = cpu_time_now() - c0

            # Stage 3: DiT SamplerCustomAdvanced (8 steps euler CFG=1.2)
            if tel: tel.set_stage("dit")
            c0 = cpu_time_now()
            t0 = time.perf_counter()
            latent_image = torch.zeros([1, 64, H, W], dtype=torch.float32)
            noise = comfy.sample.prepare_noise(latent_image, noise_seed, None)
            guider = comfy.samplers.CFGGuider(model)
            guider.set_conds(pos_cond, neg_cond)
            guider.set_cfg(cfg_val)
            sampler = comfy.samplers.sampler_object("euler")
            sigmas = torch.tensor(sigmas_list, dtype=torch.float32)
            step_times = []
            t_prev = [time.perf_counter()]

            def cb(step, x0, x, total_steps):
                torch.hpu.synchronize()
                now = time.perf_counter()
                step_times.append(round(now - t_prev[0], 4))
                t_prev[0] = now

            samples = guider.sample(
                noise, latent_image, sampler, sigmas,
                denoise_mask=None, callback=cb, disable_pbar=True, seed=noise_seed,
            )
            torch.hpu.synchronize()
            dit_s = time.perf_counter() - t0
            dit_cpu_s = cpu_time_now() - c0

            # Stage 4: VAE Decode
            if tel: tel.set_stage("vae")
            c0 = cpu_time_now()
            t0 = time.perf_counter()
            img = vae.decode(samples)
            torch.hpu.synchronize()
            vae_s = time.perf_counter() - t0
            vae_cpu_s = cpu_time_now() - c0

            # Stage 5: SaveImageAdvanced (8-bit PNG)
            if tel: tel.set_stage("png_save")
            c0 = cpu_time_now()
            t0 = time.perf_counter()
            out_png = out_dir / f"repro_{kind}.png"
            save_png_like_comfy(img, out_png)
            png_s = time.perf_counter() - t0
            png_cpu_s = cpu_time_now() - c0

            total_s = time.perf_counter() - t_run0
            total_cpu_s = cpu_time_now() - c_run0
            if tel:
                tel.set_stage("idle")
                tel.stop()

            rec = {
                "run": idx,
                "kind": kind,
                "total_s": round(total_s, 4),
                "pe_s": round(pe_s, 4),
                "pe_in_tokens": pe_input_len,
                "pe_out_tokens": len(ids),
                "pe_tok_s": round(len(ids) / pe_s, 2),
                "clip_s": round(clip_s, 4),
                "clip_pos_s": round(clip_pos_s, 4),
                "clip_neg_s": round(clip_neg_s, 4),
                "pos_cond_len": int(pos_cond[0][0].shape[1]),
                "neg_cond_len": int(neg_cond[0][0].shape[1]),
                "dit_s": round(dit_s, 4),
                "dit_step_times_s": step_times,
                "vae_s": round(vae_s, 4),
                "png_s": round(png_s, 4),
                "cpu_cores_equiv": {
                    "pe": round(pe_cpu_s / max(1e-6, pe_s), 2),
                    "clip": round(clip_cpu_s / max(1e-6, clip_s), 2),
                    "dit": round(dit_cpu_s / max(1e-6, dit_s), 2),
                    "vae": round(vae_cpu_s / max(1e-6, vae_s), 2),
                    "png": round(png_cpu_s / max(1e-6, png_s), 2),
                    "total": round(total_cpu_s / max(1e-6, total_s), 2),
                },
                "caption_exact_match": (caption == ref_caption),
            }
            if tel is not None:
                rec["telemetry_by_stage"] = tel.summarize_by_stage()
            runs.append(rec)
            print(f"[{kind}] total={total_s:.3f}s | PE={pe_s:.3f}s ({len(ids)} tok, {len(ids)/pe_s:.1f} tok/s) | "
                  f"CLIP={clip_s:.3f}s ({clip_pos_s:.3f}+{clip_neg_s:.3f}, len={rec['pos_cond_len']}/{rec['neg_cond_len']}) | "
                  f"DiT={dit_s:.3f}s {step_times} | VAE={vae_s:.3f}s | PNG={png_s:.3f}s | cap_match={rec['caption_exact_match']}", flush=True)

            last_caption = caption
            last_pos_cond = [[pos_cond[0][0].detach().cpu().clone(), dict(pos_cond[0][1])]]
            last_neg_cond = [[neg_cond[0][0].detach().cpu().clone(), dict(neg_cond[0][1])]]
            last_latent = samples.detach().cpu().clone()
            last_png = out_png
            last_ids = list(ids)

        img_cmp = compare_png_rgb(last_png, ref_img_path) if ref_img_path.exists() else {}
        print("Image comparison vs server output:", img_cmp, flush=True)

        # Extra warm run: clean PE prefill vs decode split (only 1 sync right after prefill!)
        print("\n=== Measuring PE prefill vs decode split (warm) ===", flush=True)
        orig_gen_fwd = pe_target._generation_forward
        pe_split = {}

        def hooked_gen_fwd(embeds, past_key_values):
            inner = orig_gen_fwd(embeds, past_key_values)
            called = [0]

            def wrapped(*a, **kw):
                c = called[0]
                called[0] = c + 1
                if c == 0:
                    torch.hpu.synchronize()
                    tp0 = time.perf_counter()
                    res = inner(*a, **kw)
                    torch.hpu.synchronize()
                    pe_split["prefill_s"] = round(time.perf_counter() - tp0, 4)
                    pe_split["decode_t0"] = time.perf_counter()
                    return res
                return inner(*a, **kw)
            return wrapped

        pe_target._generation_forward = hooked_gen_fwd
        try:
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            toks_s = pe_clip.tokenize(pe_inp["prompt"], system_prompt=sys_prompt, min_length=1, thinking=bool(pe_inp["thinking"]))
            t_tok = time.perf_counter() - t0
            ids_s = pe_clip.generate(
                toks_s, do_sample=True, max_length=int(pe_inp["max_length"]),
                temperature=float(pe_inp["sampling_mode.temperature"]),
                top_k=int(pe_inp["sampling_mode.top_k"]),
                top_p=float(pe_inp["sampling_mode.top_p"]),
                min_p=float(pe_inp["sampling_mode.min_p"]),
                repetition_penalty=float(pe_inp["sampling_mode.repetition_penalty"]),
                presence_penalty=float(pe_inp["sampling_mode.presence_penalty"]),
                seed=int(pe_inp["sampling_mode.seed"]), mtp=mtp_val,
            )
            torch.hpu.synchronize()
            t_dec_end = time.perf_counter()
            _ = pe_clip.decode(ids_s)
            t_all = time.perf_counter() - t0
        finally:
            pe_target._generation_forward = orig_gen_fwd

        decode_s = t_dec_end - pe_split["decode_t0"]
        n_decode = max(1, len(ids_s) - 1)
        pe_split_summary = {
            "input_tokens": pe_input_len,
            "output_tokens": len(ids_s),
            "tokenize_s": round(t_tok, 4),
            "prefill_s": pe_split["prefill_s"],
            "decode_s": round(decode_s, 4),
            "decode_steps": n_decode,
            "decode_ms_per_tok": round(decode_s * 1000.0 / n_decode, 3),
            "decode_tok_s": round(n_decode / decode_s, 2),
            "total_s": round(t_all, 4),
            "other_s": round(t_all - t_tok - pe_split["prefill_s"] - decode_s, 4),
            "can_compile_generation": True,
        }
        print("PE split:", json.dumps(pe_split_summary, indent=2), flush=True)

        # Standalone DiT cached-prefix & prefix-build breakdown
        print("\n=== Measuring standalone DiT prefix-build vs cached-prefix pos/neg ===", flush=True)
        dm = model.model.diffusion_model
        dm.current_patcher = model
        t_opts = {"qwen_image21_cache": cache_cfg}
        x_h = torch.randn((1, 64, H, W), device="hpu", dtype=torch.bfloat16)
        ts_h = torch.tensor([0.89508], device="hpu", dtype=torch.bfloat16)
        pos_ctx = last_pos_cond[0][0].to(device="hpu", dtype=torch.bfloat16)
        neg_ctx = last_neg_cond[0][0].to(device="hpu", dtype=torch.bfloat16)
        dit_standalone = {}
        dit_snaps = {}
        for tag, ctx_h in (("pos", pos_ctx), ("neg", neg_ctx)):
            dm.reset_prefix_cache(True)
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
            torch.hpu.synchronize()
            fill_ms = (time.perf_counter() - t0) * 1000.0
            ts = []
            for _ in range(3):
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            rt = hpu_attention._bf16_expmax_runtime() if hpu_attention._bf16_expmax_runtime.cache_info().currsize else None
            dit_standalone[tag] = {
                "text_len": int(ctx_h.shape[1]),
                "Q": H * W,
                "KV": H * W + int(ctx_h.shape[1]),
                "prefix_fill_ms": round(fill_ms, 2),
                "cached_samples_ms": [round(v, 2) for v in ts],
                "cached_median_ms": round(statistics.median(ts), 2),
                "cache_device": str(dm.prefix_cache.store_device) if dm.prefix_cache is not None else "none",
                "rmw_bf16_blocks": int(rt.last_num_blocks) if rt else 0,
                "rmw_bf16_ws_bytes": int(rt.last_workspace) if rt else 0,
            }
            dit_snaps[tag] = {
                "x": x_h.detach().cpu(),
                "timestep": ts_h.detach().cpu(),
                "context": ctx_h.detach().cpu(),
            }
            print(f"  DiT {tag}: fill={fill_ms:.1f}ms, cached={dit_standalone[tag]['cached_median_ms']:.2f}ms "
                  f"(KV={dit_standalone[tag]['KV']}, cache={dit_standalone[tag]['cache_device']})", flush=True)
        dm.reset_prefix_cache(False)
        dm.current_patcher = None

        mem_peak = torch.hpu.memory_stats()

        # Simulate workflow-switch PE reload (exactly what happened in b777798c after switching from i2i fp8 PE!)
        print("\n=== Simulating workflow-switch PE reload (disk -> CPU -> HPU + 1st run) ===", flush=True)
        del pe_clip, pe_target
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.hpu.synchronize()

        t_sw0 = time.perf_counter()
        pe_clip2 = comfy.sd.load_clip([pe_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
        t_sw_disk = time.perf_counter() - t_sw0

        t_hpu0 = time.perf_counter()
        pe_clip2.load_model()
        torch.hpu.synchronize()
        t_sw_hpu = time.perf_counter() - t_hpu0

        t_gen0 = time.perf_counter()
        pe_tokens2 = pe_clip2.tokenize(
            pe_inp["prompt"], system_prompt=sys_prompt, min_length=1, thinking=bool(pe_inp["thinking"])
        )
        ids2 = pe_clip2.generate(
            pe_tokens2, do_sample=True, max_length=int(pe_inp["max_length"]),
            temperature=float(pe_inp["sampling_mode.temperature"]),
            top_k=int(pe_inp["sampling_mode.top_k"]),
            top_p=float(pe_inp["sampling_mode.top_p"]),
            min_p=float(pe_inp["sampling_mode.min_p"]),
            repetition_penalty=float(pe_inp["sampling_mode.repetition_penalty"]),
            presence_penalty=float(pe_inp["sampling_mode.presence_penalty"]),
            seed=int(pe_inp["sampling_mode.seed"]), mtp=mtp_val,
        )
        _ = pe_clip2.decode(ids2)
        torch.hpu.synchronize()
        t_sw_gen1 = time.perf_counter() - t_gen0

        t_gen20 = time.perf_counter()
        ids3 = pe_clip2.generate(
            pe_tokens2, do_sample=True, max_length=int(pe_inp["max_length"]),
            temperature=float(pe_inp["sampling_mode.temperature"]),
            top_k=int(pe_inp["sampling_mode.top_k"]),
            top_p=float(pe_inp["sampling_mode.top_p"]),
            min_p=float(pe_inp["sampling_mode.min_p"]),
            repetition_penalty=float(pe_inp["sampling_mode.repetition_penalty"]),
            presence_penalty=float(pe_inp["sampling_mode.presence_penalty"]),
            seed=int(pe_inp["sampling_mode.seed"]), mtp=mtp_val,
        )
        torch.hpu.synchronize()
        t_sw_gen2 = time.perf_counter() - t_gen20

        pe_reload_sim = {
            "pe_load_clip_disk_cpu_s": round(t_sw_disk, 4),
            "pe_load_to_hpu_s": round(t_sw_hpu, 4),
            "pe_total_reload_s": round(t_sw_disk + t_sw_hpu, 4),
            "pe_first_gen_after_reload_s": round(t_sw_gen1, 4),
            "pe_second_gen_after_reload_s": round(t_sw_gen2, 4),
            "pe_first_gen_compile_delta_s": round(t_sw_gen1 - t_sw_gen2, 4),
            "pe_reload_plus_gen1_s": round(t_sw_disk + t_sw_hpu + t_sw_gen1, 4),
            "out_tokens": len(ids2),
        }
        print("PE reload simulation:", json.dumps(pe_reload_sim, indent=2), flush=True)

        # Save snapshots for Phase B native profiling
        torch.save({
            "pe_prompt": pe_inp["prompt"],
            "pe_sys_prompt": sys_prompt,
            "pe_inp": pe_inp,
            "pe_input_len": pe_input_len,
            "pe_output_len": len(last_ids),
            "pe_caption": last_caption,
            "neg_prompt": neg_prompt,
            "pos_cond": last_pos_cond,
            "neg_cond": last_neg_cond,
            "dit_pos": dit_snaps["pos"],
            "dit_neg": dit_snaps["neg"],
            "vae_latent": last_latent,
            "paths": {
                "unet": unet_path,
                "clip": clip_path,
                "vae": vae_path,
                "pe": pe_path,
            },
            "cache_cfg": cache_cfg,
            "Q": H * W,
        }, out_dir / "snapshots.pt")

    warm = [r for r in runs if r["run"] >= 1]
    warm_med = {
        "total_s": round(statistics.median(r["total_s"] for r in warm), 4),
        "pe_s": round(statistics.median(r["pe_s"] for r in warm), 4),
        "clip_s": round(statistics.median(r["clip_s"] for r in warm), 4),
        "clip_pos_s": round(statistics.median(r["clip_pos_s"] for r in warm), 4),
        "clip_neg_s": round(statistics.median(r["clip_neg_s"] for r in warm), 4),
        "dit_s": round(statistics.median(r["dit_s"] for r in warm), 4),
        "vae_s": round(statistics.median(r["vae_s"] for r in warm), 4),
        "png_s": round(statistics.median(r["png_s"] for r in warm), 4),
    }

    report = {
        "source_prompt_id": src_pid,
        "source_image": ref_img_name,
        "models": {
            "unet": unet_name,
            "clip": clip_name,
            "vae": vae_name,
            "pe": pe_name,
        },
        "resolution": {"width": width, "height": height, "H": H, "W": W, "Q": H * W},
        "load_times": load_times,
        "runs": runs,
        "warm_median": warm_med,
        "pe_split": pe_split_summary,
        "dit_standalone": dit_standalone,
        "pe_reload_sim": pe_reload_sim,
        "image_compare_vs_8189": img_cmp,
        "memory_gib": {
            "after_load_InUse": round(mem_after_load["InUse"] / 1024**3, 3),
            "peak_InUse": round(mem_peak["InUse"] / 1024**3, 3),
            "peak_MaxInUse": round(mem_peak["MaxInUse"] / 1024**3, 3),
        },
    }
    (out_dir / "e2e-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nWrote e2e-report.json", flush=True)


def phase_native(out_dir: Path, tag: str):
    sys.path.insert(0, str(Path(__file__).parent))
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    from comfy.text_encoders import hpu_qwen35_tpc, llama, qwen35
    from moss_native_profile import NativeProfile

    assert hpu_qwen35_tpc.available, f"TPC library not loaded! GC_KERNEL_PATH={os.environ.get('GC_KERNEL_PATH')}"

    snaps = torch.load(out_dir / "snapshots.pt", map_location="cpu", weights_only=False)
    tag_dir = out_dir / f"native-{tag}"
    tag_dir.mkdir(parents=True, exist_ok=True)
    paths = snaps["paths"]

    meta = {"tag": tag}
    plain_samples = []
    prof_s = 0.0

    with torch.inference_mode():
        if tag == "pe_decode":
            pe_clip = comfy.sd.load_clip([paths["pe"]], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
            pe_inp = snaps["pe_inp"]
            pe_tokens = pe_clip.tokenize(
                snaps["pe_prompt"], system_prompt=snaps["pe_sys_prompt"],
                min_length=1, thinking=bool(pe_inp["thinking"]),
            )
            pe_clip.load_model(pe_tokens)
            target = next(m for m in pe_clip.cond_stage_model.modules() if isinstance(m, qwen35.Qwen35))
            start_step = 48  # aligned to readback_size=4
            win_steps = 32
            stop_step = start_step + win_steps + 12

            orig_gen_fwd = target._generation_forward
            orig_sample = llama.BaseGenerate.sample_token
            state = {"mode": "warm", "step": 0, "t0": 0.0, "dur": 0.0, "active": None}

            def hooked_gen_fwd(embeds, past_key_values):
                inner = orig_gen_fwd(embeds, past_key_values)

                def wrapped(*a, **kw):
                    s = state["step"]
                    state["step"] = s + 1
                    if state["mode"] in ("plain", "prof") and s == start_step:
                        torch.hpu.synchronize()
                        if state["mode"] == "prof":
                            state["active"] = NativeProfile(tag_dir)
                            state["active"].__enter__()
                        state["t0"] = time.perf_counter()
                    elif state["mode"] in ("plain", "prof") and s == start_step + win_steps:
                        torch.hpu.synchronize()
                        state["dur"] = time.perf_counter() - state["t0"]
                        if state["active"] is not None:
                            state["active"].__exit__(None, None, None)
                            state["active"] = None
                    return inner(*a, **kw)
                return wrapped

            def hooked_sample(self_g, *a, **kw):
                res = orig_sample(self_g, *a, **kw)
                if state["step"] >= stop_step:
                    res = torch.full_like(res, self_g.model.config.stop_tokens[0])
                return res

            target._generation_forward = hooked_gen_fwd
            llama.BaseGenerate.sample_token = hooked_sample
            try:
                def run_one(mode_name):
                    state["mode"] = mode_name
                    state["step"] = 0
                    state["dur"] = 0.0
                    state["active"] = None
                    pe_clip.generate(
                        pe_tokens, do_sample=True, max_length=int(pe_inp["max_length"]),
                        temperature=float(pe_inp["sampling_mode.temperature"]),
                        top_k=int(pe_inp["sampling_mode.top_k"]),
                        top_p=float(pe_inp["sampling_mode.top_p"]),
                        min_p=float(pe_inp["sampling_mode.min_p"]),
                        repetition_penalty=float(pe_inp["sampling_mode.repetition_penalty"]),
                        presence_penalty=float(pe_inp["sampling_mode.presence_penalty"]),
                        seed=int(pe_inp["sampling_mode.seed"]), mtp=False,
                    )
                    torch.hpu.synchronize()
                    return state["dur"]

                # Warmup (compiles decode graph)
                run_one("warm")
                gc.collect()
                gc.disable()
                try:
                    for _ in range(2):
                        plain_samples.append(run_one("plain"))
                    prof_s = run_one("prof")
                finally:
                    gc.enable()
            finally:
                target._generation_forward = orig_gen_fwd
                llama.BaseGenerate.sample_token = orig_sample

            meta.update({
                "window_tokens": win_steps,
                "start_step": start_step,
                "pe_input_len": int(snaps["pe_input_len"]),
            })

        elif tag == "pe_prefill":
            pe_clip = comfy.sd.load_clip([paths["pe"]], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
            pe_inp = snaps["pe_inp"]
            pe_tokens = pe_clip.tokenize(
                snaps["pe_prompt"], system_prompt=snaps["pe_sys_prompt"],
                min_length=1, thinking=bool(pe_inp["thinking"]),
            )
            pe_clip.load_model(pe_tokens)
            cm = pe_clip.cond_stage_model
            cm_inner = getattr(cm, cm.clip)
            dev = torch.device("hpu")
            tokens_list = next(iter(pe_tokens.values()))
            tokens_only = [[t[0] for t in b] for b in tokens_list]
            embeds, _, _, embeds_info = cm_inner.process_tokens(tokens_only, dev)
            position_ids = comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids(
                embeds_info, embeds.shape[1], dev
            )
            target = cm_inner.transformer
            embeds_bf = embeds.to(device=dev, dtype=torch.bfloat16)
            if embeds_bf.ndim == 2:
                embeds_bf = embeds_bf.unsqueeze(0)
            seq_len = int(embeds_bf.shape[1])
            max_cache_len = seq_len + int(pe_inp["max_length"])

            def do_prefill():
                pkv = target.init_kv_cache(1, max_cache_len, dev, torch.bfloat16)
                x, _, _ = target.model.forward(
                    None, embeds=embeds_bf, attention_mask=None, past_key_values=pkv,
                    position_ids=position_ids, embeds_info=embeds_info,
                )
                _ = target.logits(x)[:, -1]
                del pkv, x

            for _ in range(2):
                do_prefill()
                torch.hpu.synchronize()
            gc.collect()
            gc.disable()
            try:
                for _ in range(3):
                    torch.hpu.synchronize()
                    t0 = time.perf_counter()
                    do_prefill()
                    torch.hpu.synchronize()
                    plain_samples.append(time.perf_counter() - t0)
                torch.hpu.synchronize()
                with NativeProfile(tag_dir):
                    t0 = time.perf_counter()
                    do_prefill()
                    torch.hpu.synchronize()
                    prof_s = time.perf_counter() - t0
            finally:
                gc.enable()
            meta.update({"seq_len": seq_len})

        elif tag in ("clip_pos", "clip_neg"):
            clip = comfy.sd.load_clip([paths["clip"]], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
            text = snaps["pe_caption"] if tag == "clip_pos" else snaps["neg_prompt"]
            toks = clip.tokenize(text, images=[], keep_vision=True, prevent_empty_text=True)
            raw_seq_len = len(next(iter(toks.values()))[0])
            clip.load_model(toks)
            for _ in range(2):
                out = clip.encode_from_tokens_scheduled(toks)
                torch.hpu.synchronize()
            out_len = int(out[0][0].shape[1])
            gc.collect()
            gc.disable()
            try:
                for _ in range(3):
                    torch.hpu.synchronize()
                    t0 = time.perf_counter()
                    _ = clip.encode_from_tokens_scheduled(toks)
                    torch.hpu.synchronize()
                    plain_samples.append(time.perf_counter() - t0)
                torch.hpu.synchronize()
                with NativeProfile(tag_dir):
                    t0 = time.perf_counter()
                    _ = clip.encode_from_tokens_scheduled(toks)
                    torch.hpu.synchronize()
                    prof_s = time.perf_counter() - t0
            finally:
                gc.enable()
            meta.update({"raw_seq_len": raw_seq_len, "out_cond_len": out_len})

        elif tag in ("dit_pos", "dit_neg"):
            cond_key = "dit_pos" if tag == "dit_pos" else "dit_neg"
            snap = snaps[cond_key]
            model = comfy.sd.load_diffusion_model(paths["unet"], model_options={})
            model = model.clone()
            model.model_options.setdefault("transformer_options", {})["qwen_image21_cache"] = snaps["cache_cfg"]
            comfy.model_management.load_models_gpu([model])
            dm = model.model.diffusion_model
            dm.current_patcher = model
            dm.reset_prefix_cache(True)
            t_opts = {"qwen_image21_cache": snaps["cache_cfg"]}
            x_h = snap["x"].to("hpu")
            ts_h = snap["timestep"].to("hpu")
            ctx_h = snap["context"].to("hpu")
            for _ in range(3):
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
            gc.collect()
            gc.disable()
            try:
                for _ in range(3):
                    torch.hpu.synchronize()
                    t0 = time.perf_counter()
                    _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                    torch.hpu.synchronize()
                    plain_samples.append(time.perf_counter() - t0)
                torch.hpu.synchronize()
                with NativeProfile(tag_dir):
                    t0 = time.perf_counter()
                    _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                    torch.hpu.synchronize()
                    prof_s = time.perf_counter() - t0
            finally:
                gc.enable()
            meta.update({
                "Q": int(snaps["Q"]),
                "text_len": int(ctx_h.shape[1]),
                "KV": int(snaps["Q"]) + int(ctx_h.shape[1]),
            })

        elif tag == "vae_decode":
            vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(paths["vae"]))
            lat = snaps["vae_latent"]
            for _ in range(2):
                _ = vae.decode(lat)
                torch.hpu.synchronize()
            gc.collect()
            gc.disable()
            try:
                for _ in range(3):
                    torch.hpu.synchronize()
                    t0 = time.perf_counter()
                    _ = vae.decode(lat)
                    torch.hpu.synchronize()
                    plain_samples.append(time.perf_counter() - t0)
                torch.hpu.synchronize()
                with NativeProfile(tag_dir):
                    t0 = time.perf_counter()
                    _ = vae.decode(lat)
                    torch.hpu.synchronize()
                    prof_s = time.perf_counter() - t0
            finally:
                gc.enable()
            meta.update({"latent_shape": list(lat.shape)})

    plain_med = statistics.median(plain_samples)
    win = {
        **meta,
        "plain_samples_s": [round(t, 6) for t in plain_samples],
        "plain_median_s": round(plain_med, 6),
        "profiled_seconds": round(prof_s, 6),
        "profiler_slowdown_pct": round((prof_s / plain_med - 1.0) * 100.0, 3),
    }
    (tag_dir / "window.json").write_text(json.dumps(win, indent=2))
    print(f"[native-{tag}] DONE:", win, flush=True)


def interval_union(intervals):
    if not intervals:
        return []
    merged = []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def interval_dur(intervals):
    return sum(e - s for s, e in intervals)


def interval_intersection(a, b):
    res = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            res.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return res


_QK_RE = re.compile(r"(^|/)qk\d+")
_AV_RE = re.compile(r"(^|/)av\d+")


def classify_op(engine: str, name: str):
    n = name.lower()
    parts = name.split("/")
    if engine == "MME":
        if _QK_RE.search(n) or "_qk" in n:
            return "mme_attn_qk", "MME:attn_qk"
        if _AV_RE.search(n) or "_pv" in n or "_av" in n:
            return "mme_attn_av", "MME:attn_av"
        if "linear" in n or "addmm" in n:
            return "mme_linear", f"MME:{parts[1] if len(parts)>=2 else parts[0]}"
        if "sdpa" in n or "batch_gemm" in n or "bgemm" in n or "bmm" in n:
            return "mme_bmm_sdpa", f"MME:{parts[1] if len(parts)>=2 else parts[0]}"
        if "conv" in n:
            return "mme_conv", f"MME:{parts[1] if len(parts)>=2 else parts[0]}"
        if "gemm" in n or "mm" in n or "matmul" in n:
            return "mme_linear", f"MME:{parts[1] if len(parts)>=2 else parts[0]}"
        return "mme_other", f"MME:{parts[1] if len(parts)>=2 else parts[0]}"
    if engine == "TPC":
        op = parts[1] if len(parts) >= 3 else (parts[0] if parts else name)
        if op.startswith("qwen_expmax_"):
            return "tpc_expmax", "TPC:qwen_expmax"
        if "softmax" in n or "expmax" in n:
            return "tpc_softmax", f"TPC:{op}"
        if "rotary" in n or "rope" in n:
            return "tpc_rope", f"TPC:{op}"
        if "rms_norm" in n or "layer_norm" in n or "group_norm" in n or "adaln" in n or "rsqrt" in n:
            return "tpc_norm", f"TPC:{op}"
        if "silu" in n or "swiglu" in n or "gelu" in n:
            return "tpc_act", f"TPC:{op}"
        if "transpose" in n or "concat" in n or "slice" in n or "copy" in n or "cast" in n or "pad" in n or "gather" in n or "scatter" in n or "index" in n:
            return "tpc_layout_cast", f"TPC:{op}"
        if "fusedtpcnode" in n or "cg_" in n or "cluster" in n:
            base = re.sub(r"_bundle_\d+.*", "", op)
            return "tpc_fused", f"TPC:{base}"
        return "tpc_other", f"TPC:{op}"
    if engine == "EDMA":
        op = parts[1] if len(parts) >= 3 else parts[0]
        if "memcpy" in op.lower():
            op = "memcpy"
        return "edma", f"EDMA:{op}"
    return f"{engine.lower()}_other", f"{engine}:{parts[0]}"


def stage_flops(tag: str, win: dict):
    """Exact BF16 MME FLOPs (2 FLOPs per FMA) for compute-bound stages."""
    if tag in ("dit_pos", "dit_neg"):
        Q = int(win["Q"])
        KV = int(win["KV"])
        # 32 layers, dim=4096, 32 heads x 128, SwiGLU 4096->12288x2->4096
        lin = 32 * 2.0 * Q * (4 * 4096 * 4096 + 3 * 4096 * 12288)
        attn = 32 * 32 * 4.0 * Q * KV * 128
        return {"linear_tflops": lin / 1e12, "attn_tflops": attn / 1e12, "total_tflops": (lin + attn) / 1e12}
    if tag in ("clip_pos", "clip_neg"):
        # Qwen3-VL 8B text encoder: 36 layers, hidden=4096, inter=12288, Q=32*128=4096, KV=8*128=1024
        S = int(win["raw_seq_len"])
        lin_per_layer = (4096 * 4096) + 2 * (4096 * 1024) + (4096 * 4096) + 3 * (4096 * 12288)
        lin = 36 * 2.0 * S * lin_per_layer
        # causal self-attention: ~0.5 * 4 * S^2 * 4096 per layer (triangular)
        attn = 36 * 2.0 * S * S * 4096
        return {"linear_tflops": lin / 1e12, "attn_tflops": attn / 1e12, "total_tflops": (lin + attn) / 1e12}
    if tag == "pe_prefill":
        # Qwen3.5 9B: 24 GDN layers + 8 Full-Attn layers + lm_head (last token only)
        # GDN layer linears: in_proj_qkv(4096->8192) + in_proj_z(4096->4096) + in_proj_ab(4096->64) + out_proj(4096->4096) + MLP 3*(4096*12288)
        # Attn layer linears: q_proj(4096->8192 [q+gate]) + k(4096->1024) + v(4096->1024) + o(4096->4096) + MLP 3*(4096*12288)
        S = int(win["seq_len"])
        gdn_lin = 4096 * (8192 + 4096 + 64 + 4096) + 3 * 4096 * 12288
        attn_lin = 4096 * (8192 + 1024 + 1024 + 4096) + 3 * 4096 * 12288
        lin = 2.0 * S * (24 * gdn_lin + 8 * attn_lin) + 2.0 * 4096 * 248320
        # 8 full causal attention layers (16 heads x 256 = 4096): 8 * 2 * S^2 * 4096
        attn = 8 * 2.0 * S * S * 4096
        return {"linear_tflops": lin / 1e12, "attn_tflops": attn / 1e12, "total_tflops": (lin + attn) / 1e12}
    if tag == "pe_decode":
        # 1 token: 24 GDN + 8 Attn + lm_head
        N = int(win["window_tokens"])
        gdn_lin = 4096 * (8192 + 4096 + 64 + 4096) + 3 * 4096 * 12288
        attn_lin = 4096 * (8192 + 1024 + 1024 + 4096) + 3 * 4096 * 12288
        lm_head = 4096 * 248320
        per_tok = 2.0 * (24 * gdn_lin + 8 * attn_lin + lm_head)
        # Plus KV attn for 8 layers at avg pos ~pe_input_len + 64: 8 * 4 * pos * 4096
        pos = int(win["pe_input_len"]) + int(win["start_step"]) + N / 2.0
        attn_tok = 8 * 4.0 * pos * 4096
        total = N * (per_tok + attn_tok)
        return {
            "linear_tflops": (N * per_tok) / 1e12,
            "attn_tflops": (N * attn_tok) / 1e12,
            "total_tflops": total / 1e12,
            "active_weight_gb_per_tok": round((24 * gdn_lin + 8 * attn_lin + lm_head) * 2 / 1e9, 3),
        }
    return None


def analyze_tag(tag_dir: Path, tag: str):
    win = json.loads((tag_dir / "window.json").read_text())
    cfg = json.loads((tag_dir / "profiler.json").read_text())
    hw = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    factor = ((bmon["capture_window"]["value"] + 1) / (bmon["bandwidth_window"]["value"] + 1)) * 128.0

    ports = collections.defaultdict(lambda: {"bytes": 0.0, "samples": 0})
    engines = {}
    starts = collections.defaultdict(list)
    engine_ivs = collections.defaultdict(list)
    cat_ivs = collections.defaultdict(list)
    op_ivs = collections.defaultdict(list)
    op_counts = collections.Counter()
    recipes = []

    for line in (tag_dir / "native-events.jsonl").open():
        ev = json.loads(line)
        cat = ev.get("category", "")
        ph = ev.get("ph", "")
        if cat == "BMON" and "counter_values" in ev:
            p = ports[ev["name"]]
            p["samples"] += 1
            p["bytes"] += ev["counter_values"][2] * factor
            continue
        if ph == "M" and ev.get("name") == "process_name":
            first = ev.get("metadata_name", "").split(" ")[0].lstrip("*")
            if first in ("MME", "TPC", "EDMA", "PDMA"):
                engines[ev["pid"]] = first
            continue
        if cat == "Recipe Start":
            recipes.append([ev["ts"], ev["ts"] + ev["dur"]])
            continue
        pid = ev["pid"]
        if pid not in engines or ph not in ("B", "E"):
            continue
        name = ev["name"]
        eng = engines[pid]
        if name.startswith("TPC_SPU_START"):
            continue
        if eng == "MME" and (name == "START_EVENT" or name.startswith("MMEH_WB")):
            ekey = ("__EAGER_MME__", pid, ev["tid"], ev["id"])
            if ph == "B" and name == "START_EVENT":
                starts[ekey].append(ev["ts"])
            elif ph == "E" and name.startswith("MMEH_WB") and starts[ekey]:
                s = starts[ekey].pop()
                e = ev["ts"]
                if e >= s:
                    engine_ivs["MME"].append([s, e])
                    cat_ivs["mme_eager"].append([s, e])
                    op_ivs["MME:eager_gemm"].append([s, e])
                    op_counts["MME:eager_gemm"] += 1
            continue
        if name == "START_EVENT" or name.startswith("MMEH_WB"):
            continue
        key = (pid, ev["tid"], name, ev["id"])
        if ph == "B":
            starts[key].append(ev["ts"])
        elif starts[key]:
            s = starts[key].pop()
            e = ev["ts"]
            if e < s:
                continue
            engine_ivs[eng].append([s, e])
            kcat, op_key = classify_op(eng, name)
            cat_ivs[kcat].append([s, e])
            op_ivs[op_key].append([s, e])
            op_counts[op_key] += 1

    read_b = sum(v["bytes"] for k, v in ports.items() if "Read" in k)
    write_b = sum(v["bytes"] for k, v in ports.items() if "Write" in k)
    total_b = read_b + write_b
    plain_s = win["plain_median_s"]
    eff_tbps = total_b / plain_s / 1e12

    mme_u = interval_union(engine_ivs["MME"])
    tpc_u = interval_union(engine_ivs["TPC"])
    edma_u = interval_union(engine_ivs["EDMA"])
    compute_u = interval_union(mme_u + tpc_u + edma_u)
    span_us = (compute_u[-1][1] - compute_u[0][0]) if compute_u else 0.0
    mme_us = interval_dur(mme_u)
    tpc_us = interval_dur(tpc_u)
    edma_us = interval_dur(edma_u)
    ov_us = interval_dur(interval_intersection(mme_u, tpc_u))
    covered_us = interval_dur(compute_u)
    gap_us = span_us - covered_us

    # Check truncation: compare span_ms vs plain_median_s * 1000
    full_capture = (span_us / 1000.0) >= (plain_s * 1000.0 * 0.90)

    cats = {}
    for kcat, ivs in sorted(cat_ivs.items()):
        u = interval_union(ivs)
        u_ms = interval_dur(u) / 1000.0
        ov_ms = interval_dur(interval_intersection(u, mme_u)) / 1000.0 if not kcat.startswith("mme_") else u_ms
        cats[kcat] = {
            "events": len(ivs),
            "union_ms": round(u_ms, 2),
            "excl_mme_ms": round(u_ms - ov_ms, 2) if not kcat.startswith("mme_") else round(u_ms, 2),
        }

    top_ops = []
    for op_key, ivs in op_ivs.items():
        u = interval_union(ivs)
        u_ms = interval_dur(u) / 1000.0
        is_mme = op_key.startswith("MME:")
        ov_ms = interval_dur(interval_intersection(u, mme_u)) / 1000.0 if not is_mme else u_ms
        top_ops.append({
            "op": op_key,
            "events": op_counts[op_key],
            "union_ms": round(u_ms, 2),
            "excl_mme_ms": round(u_ms - ov_ms, 2) if not is_mme else round(u_ms, 2),
        })
    top_ops_union = sorted(top_ops, key=lambda x: x["union_ms"], reverse=True)[:25]
    top_non_mme_exposed = sorted(
        [x for x in top_ops if not x["op"].startswith("MME:")],
        key=lambda x: x["excl_mme_ms"], reverse=True,
    )[:20]

    fl = stage_flops(tag, win)
    flops_info = None
    if fl is not None:
        achieved_tf = fl["total_tflops"] / plain_s
        flops_info = {
            **{k: round(v, 3) for k, v in fl.items()},
            "achieved_tflops": round(achieved_tf, 2),
            "mme_bf16_util_pct": round(100.0 * achieved_tf / 432.0, 2),
            "linear_mme_lb_ms": round(fl["linear_tflops"] / 432.0 * 1000.0, 2),
            "attn_mme_lb_ms": round(fl["attn_tflops"] / 432.0 * 1000.0, 2),
            "total_mme_lb_ms": round(fl["total_tflops"] / 432.0 * 1000.0, 2),
            "arithmetic_intensity_flop_per_byte": round((fl["total_tflops"] * 1e12) / max(1.0, total_b), 2),
        }
        # If linear MME was isolated cleanly, compute achieved TFLOPS during linear MME active time!
        if "mme_linear" in cats and cats["mme_linear"]["union_ms"] > 0:
            lin_ms = cats["mme_linear"]["union_ms"]
            flops_info["mme_linear_active_tflops"] = round(fl["linear_tflops"] / (lin_ms / 1000.0), 2)
            flops_info["mme_linear_active_pct_432"] = round(100.0 * fl["linear_tflops"] / (lin_ms / 1000.0) / 432.0, 2)
        attn_mme_ms = cats.get("mme_attn_qk", {}).get("union_ms", 0.0) + cats.get("mme_attn_av", {}).get("union_ms", 0.0)
        if attn_mme_ms > 0 and fl["attn_tflops"] > 0:
            # Union of qk + av to avoid double-counting any overlap
            qk_av_u = interval_union(cat_ivs.get("mme_attn_qk", []) + cat_ivs.get("mme_attn_av", []))
            qk_av_ms = interval_dur(qk_av_u) / 1000.0
            flops_info["mme_attn_union_ms"] = round(qk_av_ms, 2)
            flops_info["mme_attn_active_tflops"] = round(fl["attn_tflops"] / (qk_av_ms / 1000.0), 2)
            flops_info["mme_attn_active_pct_432"] = round(100.0 * fl["attn_tflops"] / (qk_av_ms / 1000.0) / 432.0, 2)

    bmon_out = {
        "read_gb": round(read_b / 1e9, 2),
        "write_gb": round(write_b / 1e9, 2),
        "total_gb": round(total_b / 1e9, 2),
        "eff_tbps": round(eff_tbps, 3),
        "hbm_peak_pct_245": round(100.0 * eff_tbps / 2.45, 2),
        "ports": len(ports),
    }
    if tag == "pe_decode":
        n_tok = int(win["window_tokens"])
        bmon_out["gb_per_tok"] = round(total_b / n_tok / 1e9, 3)
        bmon_out["read_gb_per_tok"] = round(read_b / n_tok / 1e9, 3)
        bmon_out["write_gb_per_tok"] = round(write_b / n_tok / 1e9, 3)
        bmon_out["plain_ms_per_tok"] = round(plain_s * 1000.0 / n_tok, 3)

    return {
        "window": win,
        "full_capture": full_capture,
        "bmon": bmon_out,
        "flops_and_mme_util": flops_info,
        "timeline_ms": {
            "span_ms": round(span_us / 1000.0, 2),
            "covered_ms": round(covered_us / 1000.0, 2),
            "covered_pct": round(100.0 * covered_us / max(1.0, span_us), 2),
            "mme_active_ms": round(mme_us / 1000.0, 2),
            "mme_active_pct": round(100.0 * mme_us / max(1.0, span_us), 2),
            "tpc_active_ms": round(tpc_us / 1000.0, 2),
            "tpc_active_pct": round(100.0 * tpc_us / max(1.0, span_us), 2),
            "edma_active_ms": round(edma_us / 1000.0, 2),
            "mme_tpc_overlap_ms": round(ov_us / 1000.0, 2),
            "mme_only_ms": round((mme_us - ov_us) / 1000.0, 2),
            "tpc_only_ms": round((tpc_us - ov_us) / 1000.0, 2),
            "gap_ms": round(gap_us / 1000.0, 2),
            "gap_pct": round(100.0 * gap_us / max(1.0, span_us), 2),
            "recipes": len(recipes),
        },
        "categories": cats,
        "top_ops_union": top_ops_union,
        "top_non_mme_exposed": top_non_mme_exposed,
    }


def phase_analyze(out_dir: Path):
    native = {}
    for tag in NATIVE_TAGS:
        tdir = out_dir / f"native-{tag}"
        if (tdir / "window.json").exists() and (tdir / "native-events.jsonl").exists():
            native[tag] = analyze_tag(tdir, tag)

    e2e = json.loads((out_dir / "e2e-report.json").read_text()) if (out_dir / "e2e-report.json").exists() else {}
    summary = {"e2e": e2e, "native": native}
    (out_dir / "full-audit-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("=== NATIVE STAGE SUMMARY ===")
    for tag, info in native.items():
        w = info["window"]
        b = info["bmon"]
        tl = info["timeline_ms"]
        fl = info["flops_and_mme_util"] or {}
        print(
            f"{tag:10s} | plain={w['plain_median_s']*1000:7.1f}ms slow={w['profiler_slowdown_pct']:+5.2f}% "
            f"full={str(info['full_capture']):5s} | HBM={b['total_gb']:6.1f}GB ({b['read_gb']:.1f}R/{b['write_gb']:.1f}W) "
            f"{b['eff_tbps']:.3f}TB/s ({b['hbm_peak_pct_245']:5.1f}%) | "
            f"MME_act={tl['mme_active_pct']:5.1f}% TPC_only={tl['tpc_only_ms']:6.1f}ms gap={tl['gap_ms']:5.1f}ms ({tl['gap_pct']:4.1f}%) "
            f"rec={tl['recipes']:4d} | MME_FLOP={fl.get('mme_bf16_util_pct', '-')}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=["e2e", "native", "analyze"], required=True)
    ap.add_argument("--tag", choices=list(NATIVE_TAGS), default="dit_pos")
    args = ap.parse_args()
    if args.phase == "e2e":
        phase_e2e(args.out_dir)
    elif args.phase == "native":
        phase_native(args.out_dir, args.tag)
    elif args.phase == "analyze":
        phase_analyze(args.out_dir)


if __name__ == "__main__":
    main()
