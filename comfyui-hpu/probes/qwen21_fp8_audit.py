"""Hardware utilization and multi-resolution bottleneck audit for Qwen-Image 2.1 FP8 on Gaudi2.

Workload (apples-to-apples with BF16 audit b127aa19 + FP8 model components):
  - UNET: qwen_image_2.1_turbo_fp8.safetensors (FP8 E4M3 Linear, 32 layers, dim=4096, 32 heads x 128, mlp_ratio=3)
  - CLIP: qwen3vl_8b_fp8_scaled.safetensors (TextEncodeQwenImage21)
  - VAE : qwen_image_2.1_vae_bf16.safetensors
  - Sampler: SamplerCustomAdvanced (euler, CFG=1.2, 8-step ManualSigmas, QwenImage21Cache device=auto dtype=default)
  - Resolutions (9:16, ResolutionSelector multiple=8, latent stride 16):
      * 1MP: 1024x1024 (H=64, W=64, Q=4096)
      * 2MP: 1088x1920 (H=120, W=68, Q=8160)
      * 3MP: 1328x2368 (H=148, W=83, Q=12284)
      * 4MP: 1536x2720 (H=170, W=96, Q=16320)
      * 5MP: 1712x3056 (H=191, W=107, Q=20437)

Phases:
  prep    : Reuse exact b127aa19 prompt/caption + FP8 UNET/CLIP paths + build BMON profiler configs.
  encode  : Encode pos/neg conditioning once via qwen3vl_8b_fp8_scaled and save conds.pt.
  plain   : Unprofiled 8-step DiT + standalone cached-prefix pos/neg + exact BF16-SDPA ref + layer captures.
  native  : Low-perturbation Synapse NativeProfile (calibrated BMON + MME/TPC/EDMA timeline) on a cached-prefix forward.
  analyze : Parse native events & plain report into a unified multi-resolution bottleneck report.
"""
import argparse
import collections
import gc
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path


BF16_WORKLOAD = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-opt-2026-11-23/workload.json"))
BMON_TEMPLATE = Path(
    os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json")
)
MODELS_ROOT = Path(os.path.expanduser("~/ComfyUI-Models/models"))

SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]

RESOLUTIONS = {
    "1mp": {"megapixels": 1.0, "width": 1024, "height": 1024, "W": 64, "H": 64, "Q": 4096},
    "2mp": {"megapixels": 2.0, "width": 1088, "height": 1920, "W": 68, "H": 120, "Q": 8160},
    "3mp": {"megapixels": 3.0, "width": 1328, "height": 2368, "W": 83, "H": 148, "Q": 12284},
    "4mp": {"megapixels": 4.0, "width": 1536, "height": 2720, "W": 96, "H": 170, "Q": 16320},
    "5mp": {"megapixels": 5.0, "width": 1712, "height": 3056, "W": 107, "H": 191, "Q": 20437},
}


def phase_prep(out_dir: Path, source_workload: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    src = json.loads(source_workload.read_text())
    unet_name = "qwen_image_2.1_turbo_fp8.safetensors"
    clip_name = "qwen3vl_8b_fp8_scaled.safetensors"
    vae_name = "qwen_image_2.1_vae_bf16.safetensors"
    workload = {
        "prompt_id": src.get("prompt_id", "b127aa19"),
        "unet_name": unet_name,
        "unet_path": str(MODELS_ROOT / "diffusion_models" / unet_name),
        "clip_name": clip_name,
        "clip_path": str(MODELS_ROOT / "text_encoders" / clip_name),
        "vae_name": vae_name,
        "vae_path": str(MODELS_ROOT / "vae" / vae_name),
        "cfg": float(src.get("cfg", 1.2)),
        "seed": int(src.get("seed", 1032012301710324)),
        "sampler_name": str(src.get("sampler_name", "euler")),
        "sigmas": list(src.get("sigmas", SIGMAS)),
        "cache_cfg": dict(src.get("cache_cfg", {"device": "auto", "dtype": "default"})),
        "resolutions": RESOLUTIONS,
        "pos_caption": src["pos_caption"],
        "neg_prompt": src["neg_prompt"],
    }
    (out_dir / "workload.json").write_text(json.dumps(workload, ensure_ascii=False, indent=2))
    tmpl = json.loads(BMON_TEMPLATE.read_text())
    for tag in ("2mp_pos", "2mp_neg", "3mp_pos", "4mp_pos", "4mp_neg"):
        tdir = out_dir / f"native-{tag}"
        tdir.mkdir(parents=True, exist_ok=True)
        cfg_j = json.loads(json.dumps(tmpl))
        cfg_j["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
        cfg_j["GeneralSettings"]["values"]["session"]["value"] = f"qwen21-fp8-{tag}"
        (tdir / "profiler.json").write_text(json.dumps(cfg_j, indent=2))
    print("Prepared FP8 workload.json:", {k: v for k, v in workload.items() if k not in ("pos_caption", "neg_prompt")})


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
    return torch


def sample_hl_smi(stop_event: threading.Event, samples: list, interval: float = 0.2):
    query = "power.draw,temperature.aip,utilization.aip,clocks.current.soc,memory.used"
    while not stop_event.is_set():
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                ["hl-smi", f"--query-aip={query}", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=2.0,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                samples.append({
                    "t": round(time.perf_counter(), 3),
                    "power_w": float(parts[0]),
                    "temp_c": float(parts[1]),
                    "util_pct": float(parts[2]),
                    "clock_mhz": float(parts[3]),
                    "mem_used_mib": float(parts[4]),
                })
        except Exception:
            pass
        rem = interval - (time.perf_counter() - t0)
        if rem > 0:
            stop_event.wait(rem)


def summarize_telemetry(samples):
    if not samples:
        return {}
    return {
        "samples": len(samples),
        "power_mean_w": round(statistics.mean(s["power_w"] for s in samples), 2),
        "power_max_w": round(max(s["power_w"] for s in samples), 2),
        "temp_mean_c": round(statistics.mean(s["temp_c"] for s in samples), 1),
        "temp_max_c": round(max(s["temp_c"] for s in samples), 1),
        "aip_util_mean_pct": round(statistics.mean(s["util_pct"] for s in samples), 2),
        "aip_util_max_pct": round(max(s["util_pct"] for s in samples), 2),
        "clock_min_mhz": round(min(s["clock_mhz"] for s in samples), 1),
        "clock_max_mhz": round(max(s["clock_mhz"] for s in samples), 1),
        "mem_used_max_mib": round(max(s["mem_used_mib"] for s in samples), 1),
    }


def phase_encode(out_dir: Path):
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sd

    workload = json.loads((out_dir / "workload.json").read_text())
    print("Loading FP8 CLIP:", workload["clip_path"], flush=True)
    with torch.inference_mode():
        clip = comfy.sd.load_clip([workload["clip_path"]], clip_type=comfy.sd.CLIPType.QWEN_IMAGE)
        pos = clip.encode_from_tokens_scheduled(
            clip.tokenize(workload["pos_caption"], images=[], keep_vision=True, prevent_empty_text=True)
        )
        neg = clip.encode_from_tokens_scheduled(
            clip.tokenize(workload["neg_prompt"], images=[], keep_vision=True, prevent_empty_text=True)
        )
        pos_cpu = [[pos[0][0].detach().cpu().clone(), dict(pos[0][1])]]
        neg_cpu = [[neg[0][0].detach().cpu().clone(), dict(neg[0][1])]]
        print(f"Encoded pos={tuple(pos_cpu[0][0].shape)} neg={tuple(neg_cpu[0][0].shape)}", flush=True)
        torch.save({"pos": pos_cpu, "neg": neg_cpu}, out_dir / "conds.pt")
        del clip
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        torch.hpu.synchronize()
    print("Saved conds.pt", flush=True)


def run_8step_sampling(torch, model, pos_cond, neg_cond, H, W, cfg, seed, sigmas_list):
    import comfy.sample
    import comfy.samplers
    latent_image = torch.zeros([1, 64, H, W], dtype=torch.float32)
    noise = comfy.sample.prepare_noise(latent_image, seed, None)
    guider = comfy.samplers.CFGGuider(model)
    guider.set_conds(pos_cond, neg_cond)
    guider.set_cfg(cfg)
    sampler = comfy.samplers.sampler_object("euler")
    sigmas = torch.tensor(sigmas_list, dtype=torch.float32)

    step_times = []
    t_prev = [time.perf_counter()]

    def cb(step, x0, x, total_steps):
        torch.hpu.synchronize()
        now = time.perf_counter()
        step_times.append(round(now - t_prev[0], 4))
        t_prev[0] = now

    torch.hpu.synchronize()
    t0 = time.perf_counter()
    t_prev[0] = t0
    samples = guider.sample(noise, latent_image, sampler, sigmas, denoise_mask=None, callback=cb, disable_pbar=True, seed=seed)
    torch.hpu.synchronize()
    total_s = time.perf_counter() - t0
    return samples, round(total_s, 4), step_times


def bench_fn(torch, fn, warmup=2, iters=6):
    for _ in range(warmup):
        fn()
    torch.hpu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(ts), 3)


def _tensor_diff(a, b):
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    diff = af - bf
    rrmse = float(diff.norm() / bf.norm().clamp_min(1e-12))
    cos = float(torch.nn.functional.cosine_similarity(af.flatten(), bf.flatten(), dim=0))
    return {
        "rrmse_pct": round(rrmse * 100.0, 4),
        "cos_sim": round(cos, 6),
        "max_abs": round(float(diff.abs().max()), 5),
        "finite": bool(torch.isfinite(af).all()),
    }


def phase_plain(out_dir: Path, res_keys: list[str], compare_baseline: Path | None = None, capture_sdpa_ref: bool = False):
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sd
    from comfy.ldm.modules import hpu_attention
    from comfy.ldm.qwen_image21 import model as q21_mod

    globals()["torch"] = torch
    workload = json.loads((out_dir / "workload.json").read_text())
    conds = torch.load(out_dir / "conds.pt", map_location="cpu", weights_only=False)
    pos_cond, neg_cond = conds["pos"], conds["neg"]
    pos_text_len = int(pos_cond[0][0].shape[1])
    neg_text_len = int(neg_cond[0][0].shape[1])
    print(f"Loaded conds: pos_text_len={pos_text_len}, neg_text_len={neg_text_len}", flush=True)

    print("Loading FP8 UNET:", workload["unet_path"], flush=True)
    t_load0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    model = model.clone()
    model.model_options.setdefault("transformer_options", {})["qwen_image21_cache"] = workload["cache_cfg"]
    comfy.model_management.load_models_gpu([model])
    torch.hpu.synchronize()
    load_s = time.perf_counter() - t_load0
    dm = model.model.diffusion_model
    print(
        f"Loaded UNET in {load_s:.2f}s: layers={len(dm.transformer_blocks)}, dim={dm.inner_dim}, "
        f"dtype={dm.dtype}, hpu_fp8_attention={dm.hpu_fp8_attention}",
        flush=True,
    )

    report = {
        "model_info": {
            "load_seconds": round(load_s, 4),
            "num_layers": len(dm.transformer_blocks),
            "inner_dim": int(dm.inner_dim),
            "dtype": str(dm.dtype),
            "hpu_fp8_attention": bool(dm.hpu_fp8_attention),
            "pos_text_len": pos_text_len,
            "neg_text_len": neg_text_len,
        },
        "resolutions": {},
    }

    with torch.inference_mode():
        for rkey in res_keys:
            rcfg = RESOLUTIONS[rkey]
            H, W, Q = rcfg["H"], rcfg["W"], rcfg["Q"]
            print(f"\n================ {rkey.upper()} ({rcfg['width']}x{rcfg['height']}, H={H}, W={W}, Q={Q}) ================", flush=True)

            base_snaps = None
            if compare_baseline is not None and (compare_baseline / f"snapshots_{rkey}.pt").is_file():
                base_snaps = torch.load(compare_baseline / f"snapshots_{rkey}.pt", map_location="cpu", weights_only=False)

            runs = []
            last_samples = None
            tel = []
            stop_ev = threading.Event()
            t_thread = None
            for idx in range(3):
                if idx == 1:
                    stop_ev.clear()
                    t_thread = threading.Thread(target=sample_hl_smi, args=(stop_ev, tel, 0.2), daemon=True)
                    t_thread.start()
                samples, total_s, step_times = run_8step_sampling(
                    torch, model, pos_cond, neg_cond, H, W, workload["cfg"], workload["seed"], workload["sigmas"]
                )
                runs.append({"run": idx, "kind": "cold" if idx == 0 else f"warm_{idx}", "total_s": total_s, "step_times_s": step_times})
                print(f"  [{rkey}] run {idx} ({runs[-1]['kind']}): {total_s:.4f}s steps={step_times}", flush=True)
                last_samples = samples.detach().cpu().clone()
            if t_thread is not None:
                stop_ev.set()
                t_thread.join(timeout=2.0)

            warm_s = [r["total_s"] for r in runs if r["run"] >= 1]
            dm.current_patcher = model
            t_opts = {"qwen_image21_cache": workload["cache_cfg"]}
            if base_snaps is not None:
                x_h = base_snaps["pos"]["x"].to("hpu")
                ts_h = base_snaps["pos"]["timestep"].to("hpu")
            else:
                g_det = torch.Generator().manual_seed(20261126)
                x_h = torch.randn((1, 64, H, W), generator=g_det, dtype=torch.bfloat16).to("hpu")
                ts_h = torch.tensor([0.89508], device="hpu", dtype=torch.bfloat16)
            pos_ctx = pos_cond[0][0].to(device="hpu", dtype=torch.bfloat16)
            neg_ctx = neg_cond[0][0].to(device="hpu", dtype=torch.bfloat16)

            cache_dev = "none"
            standalone = {}
            accuracy = {}
            if base_snaps is not None and "baseline_latent" in base_snaps:
                accuracy["latent_8step_vs_baseline"] = _tensor_diff(last_samples, base_snaps["baseline_latent"])
                print(f"  [{rkey}] 8-step latent vs baseline:", accuracy["latent_8step_vs_baseline"], flush=True)

            snapshots = {"H": H, "W": W, "Q": Q, "baseline_latent": last_samples}
            for tag, ctx_h in (("neg", neg_ctx), ("pos", pos_ctx)):
                dm.reset_prefix_cache(True)
                x_cur = base_snaps[tag]["x"].to("hpu") if base_snaps is not None else x_h
                ts_cur = base_snaps[tag]["timestep"].to("hpu") if base_snaps is not None else ts_h
                _ = dm._forward(x_cur, ts_cur, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                cache_dev = str(dm.prefix_cache.store_device) if dm.prefix_cache is not None else "none"
                ts = []
                for _ in range(3):
                    torch.hpu.synchronize()
                    t0 = time.perf_counter()
                    out = dm._forward(x_cur, ts_cur, ctx_h, transformer_options=t_opts)
                    torch.hpu.synchronize()
                    ts.append(time.perf_counter() - t0)
                med_ms = statistics.median(ts) * 1000.0
                standalone[tag] = {
                    "samples_ms": [round(v * 1000.0, 2) for v in ts],
                    "median_ms": round(med_ms, 2),
                    "kv_len": Q + int(ctx_h.shape[1]),
                }
                print(
                    f"  [{rkey}] standalone cached-prefix {tag} (KV={Q + int(ctx_h.shape[1])}, cache={cache_dev}): {med_ms:.2f} ms",
                    flush=True,
                )
                if base_snaps is not None and tag in base_snaps:
                    accuracy[f"full32_{tag}_vs_baseline"] = _tensor_diff(out, base_snaps[tag]["ref_out"])
                    print(f"  [{rkey}] full 32L {tag} vs baseline:", accuracy[f"full32_{tag}_vs_baseline"], flush=True)
                    if "sdpa_ref_out" in base_snaps[tag]:
                        accuracy[f"full32_{tag}_vs_sdpa"] = _tensor_diff(out, base_snaps[tag]["sdpa_ref_out"])
                        print(f"  [{rkey}] full 32L {tag} vs BF16-SDPA:", accuracy[f"full32_{tag}_vs_sdpa"], flush=True)

                sdpa_out_cpu = None
                if capture_sdpa_ref and rkey == "2mp":
                    dm.reset_prefix_cache(True)
                    opts_sdpa = {"qwen_image21_cache": workload["cache_cfg"], "hpu_fast_attention": False, "hpu_bf16_rmw": False}
                    _ = dm._forward(x_cur, ts_cur, ctx_h, transformer_options=opts_sdpa)
                    sdpa_out = dm._forward(x_cur, ts_cur, ctx_h, transformer_options=opts_sdpa)
                    torch.hpu.synchronize()
                    sdpa_out_cpu = sdpa_out.detach().cpu()
                    accuracy[f"full32_{tag}_vs_sdpa"] = _tensor_diff(out, sdpa_out_cpu)
                    print(f"  [{rkey}] full 32L {tag} vs BF16-SDPA:", accuracy[f"full32_{tag}_vs_sdpa"], flush=True)

                snapshots[tag] = {
                    "x": x_cur.detach().cpu(),
                    "timestep": ts_cur.detach().cpu(),
                    "context": ctx_h.detach().cpu(),
                    "ref_out": out.detach().cpu(),
                }
                if sdpa_out_cpu is not None:
                    snapshots[tag]["sdpa_ref_out"] = sdpa_out_cpu

            # Capture real layer inputs (layers 0, 15, 31) for pos cached-prefix
            captured_layers = {}
            orig_fwd_prefix = q21_mod.QwenImage21TransformerBlock._forward_with_prefix

            def capture_wrapper(blk_self, x_in, mod_in, pe_in, pk_in, pv_in, opts_in, pending_in):
                bi = opts_in.get("block_index", -1)
                if bi in (0, 15, 31) and bi not in captured_layers:
                    captured_layers[bi] = {
                        "x": x_in.detach().cpu().clone(),
                        "mod": tuple(
                            (m[0].detach().cpu().clone(), m[1].detach().cpu().clone()) if isinstance(m, tuple) else m.detach().cpu().clone()
                            for m in mod_in
                        ),
                        "pe": pe_in.detach().cpu().clone(),
                        "pk": pk_in.detach().cpu().clone(),
                        "pv": pv_in.detach().cpu().clone(),
                    }
                out_b = orig_fwd_prefix(blk_self, x_in, mod_in, pe_in, pk_in, pv_in, opts_in, pending_in)
                if bi in (0, 15, 31) and "ref_out" not in captured_layers[bi]:
                    captured_layers[bi]["ref_out"] = out_b.detach().cpu().clone()
                return out_b

            dm.reset_prefix_cache(True)
            _ = dm._forward(x_h, ts_h, pos_ctx, transformer_options=t_opts)
            torch.hpu.synchronize()
            q21_mod.QwenImage21TransformerBlock._forward_with_prefix = capture_wrapper
            try:
                _ = dm._forward(x_h, ts_h, pos_ctx, transformer_options=t_opts)
                torch.hpu.synchronize()
            finally:
                q21_mod.QwenImage21TransformerBlock._forward_with_prefix = orig_fwd_prefix

            snapshots["pos_layers"] = captured_layers
            if rkey != "5mp":
                torch.save(snapshots, out_dir / f"snapshots_{rkey}.pt")

            # Single-block bench on Layer 15 pos real inputs
            c15 = captured_layers[15]
            blk15 = dm.transformer_blocks[15]
            lx = c15["x"].to("hpu")
            lmod = tuple(
                (m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu")
                for m in c15["mod"]
            )
            lpe = c15["pe"].to("hpu")
            lpk = c15["pk"].to("hpu")
            lpv = c15["pv"].to("hpu")
            lopts = {"block_index": 15, "hpu_fast_attention": True}
            pending_tmp = []
            subops = {
                "full_block_ms": bench_fn(torch, lambda: blk15._forward_with_prefix(lx, lmod, lpe, lpk, lpv, lopts, pending_tmp), warmup=2, iters=6),
            }
            subops["full_block_x32_ms"] = round(subops["full_block_ms"] * 32, 1)
            print(f"  [{rkey}] subops (L15 pos):", json.dumps(subops, indent=2), flush=True)

            mem = torch.hpu.memory_stats()
            report["resolutions"][rkey] = {
                "shape": rcfg,
                "prefix_cache_device": cache_dev,
                "runs_8step": runs,
                "warm_median_s": round(statistics.median(warm_s), 4),
                "standalone_cached_prefix": standalone,
                "accuracy": accuracy,
                "block_l15_subops": subops,
                "memory_stats_gib": {
                    "InUse": round(mem["InUse"] / 1024**3, 3),
                    "MaxInUse": round(mem["MaxInUse"] / 1024**3, 3),
                },
                "telemetry": summarize_telemetry(tel),
            }
            dm.reset_prefix_cache(False)
            dm.current_patcher = None
            del lx, lmod, lpe, lpk, lpv, x_h, ts_h, pos_ctx, neg_ctx, snapshots, captured_layers, base_snaps
            hpu_attention.release_inflight()
            gc.collect()
            torch.hpu.synchronize()

    (out_dir / "plain-report.json").write_text(json.dumps(report, indent=2))
    print("\nWrote plain-report.json", flush=True)


def phase_native(out_dir: Path, tag: str):
    sys.path.insert(0, str(Path(__file__).parent))
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sd
    from moss_native_profile import NativeProfile

    rkey, cond_tag = tag.split("_")
    workload = json.loads((out_dir / "workload.json").read_text())
    snaps = torch.load(out_dir / f"snapshots_{rkey}.pt", map_location="cpu", weights_only=False)
    snap = snaps[cond_tag]
    tag_dir = out_dir / f"native-{tag}"
    tag_dir.mkdir(parents=True, exist_ok=True)

    print(f"[native-{tag}] Loading FP8 UNET...", flush=True)
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    model = model.clone()
    model.model_options.setdefault("transformer_options", {})["qwen_image21_cache"] = workload["cache_cfg"]
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model
    dm.current_patcher = model
    dm.reset_prefix_cache(True)
    t_opts = {"qwen_image21_cache": workload["cache_cfg"]}

    with torch.inference_mode():
        x_h = snap["x"].to("hpu")
        ts_h = snap["timestep"].to("hpu")
        ctx_h = snap["context"].to("hpu")
        for _ in range(3):
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
            torch.hpu.synchronize()

        gc.collect()
        gc.disable()
        try:
            plain_times = []
            for _ in range(3):
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                plain_times.append(time.perf_counter() - t0)

            torch.hpu.synchronize()
            with NativeProfile(tag_dir):
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                prof_s = time.perf_counter() - t0
        finally:
            gc.enable()

    plain_med = statistics.median(plain_times)
    win = {
        "tag": tag,
        "Q": int(snaps["Q"]),
        "KV": int(snaps["Q"] + ctx_h.shape[1]),
        "plain_samples_s": [round(t, 6) for t in plain_times],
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


def classify_kernel(engine: str, name: str) -> str:
    n = name.lower()
    if engine == "MME":
        if ("sdpa" in n or "bmm" in n or "bgemm" in n or "batch_gemm" in n or "rmw" in n
                or "_qk" in n or "_pv" in n or "/qk" in n or "/av" in n
                or n.startswith("qk") or n.startswith("av")):
            return "mme_attn"
        return "mme_gemm"
    if engine == "TPC":
        if "softmax" in n or "expmax" in n:
            return "tpc_softmax"
        if "rotary" in n or "rope" in n or "qkv_prep" in n:
            return "tpc_rope_prep"
        if "rms_norm" in n or "layer_norm" in n or "adaln" in n:
            return "tpc_norm"
        if "silu" in n or "swiglu" in n:
            return "tpc_swiglu"
        if "hnd" in n:
            return "tpc_hnd"
        if "addcmul" in n or "fma" in n or "/add/" in n:
            return "tpc_residual"
        if "transpose" in n or "concat" in n or "slice" in n or "copy" in n or "cast" in n or "pad" in n:
            return "tpc_layout_cast"
        if "fused" in n or "cg_" in n or "cluster" in n:
            return "tpc_fused_cluster"
        return "tpc_other"
    if engine == "EDMA":
        return "edma"
    return f"{engine.lower()}_other"


def analyze_native_tag(tag_dir: Path, fp8_pv: bool = False):
    win = json.loads((tag_dir / "window.json").read_text())
    cfg = json.loads((tag_dir / "profiler.json").read_text())
    hw = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    capture_cycles = bmon["capture_window"]["value"] + 1
    bw_cycles = bmon["bandwidth_window"]["value"] + 1
    factor = (capture_cycles / bw_cycles) * 128.0

    ports = collections.defaultdict(lambda: {"bytes": 0.0, "samples": 0})
    engines = {}
    starts = collections.defaultdict(list)
    engine_intervals = collections.defaultdict(list)
    cat_intervals = collections.defaultdict(list)
    op_intervals = collections.defaultdict(list)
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
            mname = ev.get("metadata_name", "")
            first = mname.split(" ")[0].lstrip("*")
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
        if name == "START_EVENT" or name.startswith(("MMEH_WB1_MON_TS_", "TPC_SPU_START")):
            continue
        key = (pid, ev["tid"], name, ev["id"])
        if ph == "B":
            starts[key].append(ev["ts"])
        elif starts[key]:
            s = starts[key].pop()
            e = ev["ts"]
            if e < s:
                continue
            eng = engines[pid]
            engine_intervals[eng].append([s, e])
            kcat = classify_kernel(eng, name)
            cat_intervals[kcat].append([s, e])
            parts = name.split("/")
            op_key = f"{eng}:{parts[1]}" if len(parts) >= 3 else f"{eng}:{name}"
            op_intervals[op_key].append([s, e])
            op_counts[op_key] += 1

    read_bytes = sum(v["bytes"] for k, v in ports.items() if "Read" in k)
    write_bytes = sum(v["bytes"] for k, v in ports.items() if "Write" in k)
    total_bytes = read_bytes + write_bytes
    plain_s = win["plain_median_s"]
    eff_tbps = total_bytes / plain_s / 1e12

    mme_u = interval_union(engine_intervals["MME"])
    tpc_u = interval_union(engine_intervals["TPC"])
    edma_u = interval_union(engine_intervals["EDMA"])
    compute_u = interval_union(mme_u + tpc_u + edma_u)
    span_us = (compute_u[-1][1] - compute_u[0][0]) if compute_u else 0.0
    mme_us = interval_dur(mme_u)
    tpc_us = interval_dur(tpc_u)
    edma_us = interval_dur(edma_u)
    ov_us = interval_dur(interval_intersection(mme_u, tpc_u))
    mme_only_us = mme_us - ov_us
    tpc_only_us = tpc_us - ov_us
    gap_us = span_us - interval_dur(compute_u)

    Q = int(win["Q"])
    KV = int(win["KV"])
    linear_flops = 32 * 2.0 * Q * (4 * 4096 * 4096 + 3 * 4096 * 12288)
    qk_flops = 32 * 32 * 2.0 * Q * KV * 128
    pv_flops = qk_flops
    bf16_peak = 432.0e12
    fp8_peak = 865.0e12
    linear_lb_ms = (linear_flops / fp8_peak) * 1000.0
    qk_lb_ms = (qk_flops / bf16_peak) * 1000.0
    pv_lb_ms = (pv_flops / (fp8_peak if fp8_pv else bf16_peak)) * 1000.0
    total_lb_ms = linear_lb_ms + qk_lb_ms + pv_lb_ms
    mme_weighted_util_pct = 100.0 * (total_lb_ms / (plain_s * 1000.0))

    cats = {}
    for kcat, ivs in sorted(cat_intervals.items()):
        u = interval_union(ivs)
        u_ms = interval_dur(u) / 1000.0
        ov_ms = interval_dur(interval_intersection(u, mme_u)) / 1000.0 if not kcat.startswith("mme_") else u_ms
        cats[kcat] = {
            "events": len(ivs),
            "union_ms": round(u_ms, 2),
            "excl_mme_ms": round(u_ms - ov_ms, 2) if not kcat.startswith("mme_") else round(u_ms, 2),
        }

    top_ops = []
    for op_key, ivs in op_intervals.items():
        u = interval_union(ivs)
        u_ms = interval_dur(u) / 1000.0
        is_tpc = op_key.startswith("TPC:")
        ov_ms = interval_dur(interval_intersection(u, mme_u)) / 1000.0 if is_tpc else 0.0
        top_ops.append({
            "op": op_key,
            "events": op_counts[op_key],
            "union_ms": round(u_ms, 2),
            "excl_mme_ms": round(u_ms - ov_ms, 2) if is_tpc else round(u_ms, 2),
        })
    top_ops.sort(key=lambda x: x["union_ms"], reverse=True)

    return {
        "window": win,
        "bmon": {
            "read_gb": round(read_bytes / 1e9, 2),
            "write_gb": round(write_bytes / 1e9, 2),
            "total_gb": round(total_bytes / 1e9, 2),
            "eff_tbps": round(eff_tbps, 3),
            "hbm_peak_pct": round(100.0 * eff_tbps / 2.45, 2),
            "ports": len(ports),
        },
        "flops_and_mme_util": {
            "linear_tflops_work": round(linear_flops / 1e12, 2),
            "qk_tflops_work": round(qk_flops / 1e12, 2),
            "pv_tflops_work": round(pv_flops / 1e12, 2),
            "fp8_pv_mode": fp8_pv,
            "linear_mme_lb_ms": round(linear_lb_ms, 2),
            "qk_mme_lb_ms": round(qk_lb_ms, 2),
            "pv_mme_lb_ms": round(pv_lb_ms, 2),
            "total_mme_lb_ms": round(total_lb_ms, 2),
            "mme_weighted_util_pct": round(mme_weighted_util_pct, 2),
        },
        "timeline_ms": {
            "span_ms": round(span_us / 1000.0, 2),
            "mme_active_ms": round(mme_us / 1000.0, 2),
            "mme_active_pct": round(100.0 * mme_us / span_us, 2) if span_us else 0.0,
            "tpc_active_ms": round(tpc_us / 1000.0, 2),
            "tpc_active_pct": round(100.0 * tpc_us / span_us, 2) if span_us else 0.0,
            "edma_active_ms": round(edma_us / 1000.0, 2),
            "mme_tpc_overlap_ms": round(ov_us / 1000.0, 2),
            "mme_only_ms": round(mme_only_us / 1000.0, 2),
            "tpc_only_ms": round(tpc_only_us / 1000.0, 2),
            "gap_ms": round(gap_us / 1000.0, 2),
            "recipes": len(recipes),
        },
        "categories": cats,
        "top_ops": top_ops[:30],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=["prep", "encode", "plain", "native", "analyze"], required=True)
    ap.add_argument("--source-workload", type=Path, default=BF16_WORKLOAD)
    ap.add_argument("--res", default="2mp,3mp,4mp")
    ap.add_argument("--compare-baseline", type=Path, default=None)
    ap.add_argument("--capture-sdpa-ref", action="store_true")
    ap.add_argument("--tag", default="2mp_pos")
    ap.add_argument("--fp8-pv", action="store_true")
    args = ap.parse_args()

    if args.phase == "prep":
        phase_prep(args.out_dir, args.source_workload)
    elif args.phase == "encode":
        phase_encode(args.out_dir)
    elif args.phase == "plain":
        phase_plain(
            args.out_dir,
            [r.strip() for r in args.res.split(",") if r.strip()],
            compare_baseline=args.compare_baseline,
            capture_sdpa_ref=args.capture_sdpa_ref,
        )
    elif args.phase == "native":
        phase_native(args.out_dir, args.tag)
    elif args.phase == "analyze":
        res = {}
        for tag in ("2mp_pos", "2mp_neg", "3mp_pos", "4mp_pos", "4mp_neg"):
            td = args.out_dir / f"native-{tag}"
            if (td / "window.json").exists():
                res[tag] = analyze_native_tag(td, fp8_pv=args.fp8_pv)
        (args.out_dir / "native-summary.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
