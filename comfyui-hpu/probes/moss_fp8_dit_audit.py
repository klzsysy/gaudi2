"""Hardware utilization and bottleneck audit for MOSS FP8 DiT workflow on Gaudi2.

Measures the exact server workflow (3bb4d305-6fa7-4e89-b0fc-7e670e7e68dd):
  - Moody-Moss-Mix-V5.5_00001__clean-fp8.safetensors
  - 1088x1936 (H=121, W=68, 8228 image tokens), 15 steps, CFG=3.0, er_sde/simple
  - Exact positive expanded caption and negative prompt from server history

Phases:
  prep    : Fetch workload from running ComfyUI 8189 and verify empty queue.
  plain   : Unprofiled full 15-step DiT timing + hl-smi telemetry + standalone pos/neg + block microbench.
  native  : Low-perturbation Synapse NativeProfile (calibrated BMON AXI completion beats + MME/TPC/EDMA timeline).
  analyze : Parse native-events.jsonl and plain timings into complete utilization & bottleneck JSON.
"""
import argparse
import collections
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path


HISTORY_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8189")
DEFAULT_PROMPT_ID = "410f579a-d7c0-43ba-9681-8dace57890cf"
BMON_TEMPLATE = Path(
    os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json")
)
MODELS_ROOT = Path(os.path.expanduser("~/ComfyUI-Models/models"))


def phase_prep(out_dir: Path, prompt_id: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{HISTORY_URL}/queue", timeout=10) as r:
        queue = json.load(r)
    assert not queue.get("queue_running") and not queue.get("queue_pending"), f"Queue not empty: {queue}"
    with urllib.request.urlopen(f"{HISTORY_URL}/history/{prompt_id}", timeout=10) as r:
        hist = json.load(r)[prompt_id]
    graph = hist["prompt"][2]
    outs = hist["outputs"]
    pos_caption = outs["18:13"]["text"][0]
    neg_prompt = graph["18:5"]["inputs"]["text"]
    ksampler = graph["18:7"]["inputs"]
    unet_name = graph["18:1"]["inputs"]["unet_name"]
    clip_name = graph["18:2"]["inputs"]["clip_name"]
    vae_name = graph["18:3"]["inputs"]["vae_name"]
    img_meta = outs["26"]["images"][0]["metadata"]
    workload = {
        "prompt_id": prompt_id,
        "unet_name": unet_name,
        "unet_path": str(MODELS_ROOT / "diffusion_models" / unet_name),
        "clip_name": clip_name,
        "clip_path": str(MODELS_ROOT / "text_encoders" / clip_name),
        "vae_name": vae_name,
        "width": int(img_meta["width"]),
        "height": int(img_meta["height"]),
        "steps": int(ksampler["steps"]),
        "cfg": float(ksampler["cfg"]),
        "sampler_name": str(ksampler["sampler_name"]),
        "scheduler": str(ksampler["scheduler"]),
        "denoise": float(ksampler["denoise"]),
        "seed": int(ksampler["seed"]),
        "pos_caption": pos_caption,
        "neg_prompt": neg_prompt,
    }
    (out_dir / "workload.json").write_text(json.dumps(workload, ensure_ascii=False, indent=2))
    # Also prepare calibrated BMON profiler.json for native-pos and native-neg
    tmpl = json.loads(BMON_TEMPLATE.read_text())
    for tag in ("pos", "neg"):
        tdir = out_dir / f"native-{tag}"
        tdir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(json.dumps(tmpl))
        cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
        cfg["GeneralSettings"]["values"]["session"]["value"] = f"moss-fp8-{tag}"
        (tdir / "profiler.json").write_text(json.dumps(cfg, indent=2))
    print("Saved workload.json and native-{pos,neg}/profiler.json:", {k: v for k, v in workload.items() if k not in ("pos_caption", "neg_prompt")})
    print(f"pos_caption chars={len(pos_caption)}, neg_prompt chars={len(neg_prompt)}")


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


def phase_plain(out_dir: Path):
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    from comfy.ldm.moss_image import model as moss_mod

    workload = json.loads((out_dir / "workload.json").read_text())
    width, height = workload["width"], workload["height"]
    H, W = height // 16, width // 16
    img_tokens = H * W

    # 1. Encode positive caption and negative prompt with exact CLIP model
    print("Loading CLIP:", workload["clip_path"], flush=True)
    with torch.inference_mode():
        clip = comfy.sd.load_clip([workload["clip_path"]], clip_type=comfy.sd.CLIPType.MOSS_IMAGE)
        pos_tokens = clip.tokenize(workload["pos_caption"])
        neg_tokens = clip.tokenize(workload["neg_prompt"])
        cond_pos = clip.encode_from_tokens_scheduled(pos_tokens)
        cond_neg = clip.encode_from_tokens_scheduled(neg_tokens)
        cond_pos = [[cond_pos[0][0].detach().cpu().clone(), cond_pos[0][1]]]
        cond_neg = [[cond_neg[0][0].detach().cpu().clone(), cond_neg[0][1]]]
        pos_cross = cond_pos[0][0]
        neg_cross = cond_neg[0][0]
        pos_text_len = int(pos_cross.shape[1])
        neg_text_len = int(neg_cross.shape[1])
        print(f"Encoded text: pos_text_len={pos_text_len}, neg_text_len={neg_text_len}, img_tokens={img_tokens}", flush=True)
        print(f"Total seq lens: N_pos={img_tokens + pos_text_len}, N_neg={img_tokens + neg_text_len}", flush=True)
        # Move conds to CPU and unload CLIP to measure clean DiT memory/runtime
        del clip
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.hpu.synchronize()

    # 2. Load MOSS FP8 diffusion model
    print("Loading UNET:", workload["unet_path"], flush=True)
    t_load0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    torch.hpu.synchronize()
    load_s = time.perf_counter() - t_load0
    dm = model.model.diffusion_model
    model_info = {
        "load_seconds": round(load_s, 4),
        "num_layers": len(dm.layers),
        "dim": dm.layers[0].norm1.weight.shape[0],
        "ffn_dim": dm.layers[0].proj["ffn_down"].in_features,
        "num_heads": dm.layers[0].num_heads,
        "fused_qkv": bool(dm.layers[0].fused_qkv),
        "hpu_fp8": bool(dm.layers[0].hpu_fp8),
        "hpu_fp8_attention": bool(dm.hpu_fp8_attention),
        "dtype": str(dm.dtype),
        "img_H": H,
        "img_W": W,
        "img_tokens": img_tokens,
        "pos_text_len": pos_text_len,
        "neg_text_len": neg_text_len,
        "N_pos": img_tokens + pos_text_len,
        "N_neg": img_tokens + neg_text_len,
        "padded_N_pos": ((img_tokens + pos_text_len + 1535) // 1536) * 1536 if (img_tokens + pos_text_len) >= 8192 else (img_tokens + pos_text_len),
        "padded_N_neg": ((img_tokens + neg_text_len + 1535) // 1536) * 1536 if (img_tokens + neg_text_len) >= 8192 else (img_tokens + neg_text_len),
    }
    print("Model info:", json.dumps(model_info, indent=2), flush=True)

    # Instrument _forward lightly to inspect active path & capture step-8 pos/neg snapshots
    orig_forward = moss_mod.MOSSImage._forward
    state = {
        "capture": False,
        "call_idx": 0,
        "observed": [],
        "snapshots": {},
        "block_snap": None,
    }

    def wrapped_forward(self, x, timestep, context, transformer_options={}, **kwargs):
        state["call_idx"] += 1
        idx = state["call_idx"]
        tlen = int(context.shape[1])
        if pos_text_len != neg_text_len:
            tag = "pos" if tlen == pos_text_len else ("neg" if tlen == neg_text_len else f"len{tlen}")
        else:
            tag = "pos" if (idx % 2 == 1) else "neg"
        if state["capture"] and idx <= 2:
            pr = kwargs.get("prepared_rope")
            pc = kwargs.get("prepared_context")
            state["observed"].append({
                "call_idx": idx,
                "tag": tag,
                "x_shape": list(x.shape),
                "x_dtype": str(x.dtype),
                "context_shape": list(context.shape),
                "has_prepared_context": pc is not None,
                "has_prepared_rope": pr is not None,
                "prepared_rope_blockwise": bool(pr.get("blockwise", False)) if isinstance(pr, dict) else False,
                "transformer_options_keys": sorted(transformer_options.keys()),
            })
        if state["capture"] and idx in (15, 16) and tag not in state["snapshots"]:
            pr = kwargs.get("prepared_rope")
            pc = kwargs.get("prepared_context")
            snap = {
                "x": x.detach().cpu().clone(),
                "timestep": timestep.detach().cpu().clone(),
                "context": context.detach().cpu().clone(),
                "prepared_context": pc.detach().cpu().clone() if pc is not None else None,
                "prepared_rope": {
                    "pe": pr["pe"].detach().cpu().clone(),
                    "pe_cs": pr["pe_cs"].detach().cpu().clone() if pr.get("pe_cs") is not None else None,
                    "shape": pr["shape"],
                    "text_len": pr["text_len"],
                    "blockwise": pr["blockwise"],
                    "rope_options": pr["rope_options"],
                } if pr is not None else None,
            }
            state["snapshots"][tag] = snap
        return orig_forward(self, x, timestep, context, transformer_options=transformer_options, **kwargs)

    moss_mod.MOSSImage._forward = wrapped_forward

    latent = torch.zeros([1, 128, H, W], device=comfy.model_management.intermediate_device())
    noise = comfy.sample.prepare_noise(latent, workload["seed"], None)

    runs = []
    telemetry = []
    with torch.inference_mode():
        for run_idx, label in enumerate(("cold", "warm-0", "warm-1")):
            state["call_idx"] = 0
            state["capture"] = (label == "warm-0")
            step_times = []
            last_t = [None]

            def cb(step, x0, x, total_steps):
                now = time.perf_counter()
                if last_t[0] is not None:
                    step_times.append(now - last_t[0])
                last_t[0] = now

            stop_ev = threading.Event()
            th = None
            if label == "warm-1":
                th = threading.Thread(target=sample_hl_smi, args=(stop_ev, telemetry, 0.2), daemon=True)
                th.start()

            gc.collect()
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            last_t[0] = t0
            _ = comfy.sample.sample(
                model, noise, workload["steps"], workload["cfg"],
                workload["sampler_name"], workload["scheduler"],
                cond_pos, cond_neg, latent, denoise=workload["denoise"],
                disable_noise=False, callback=cb, disable_pbar=True, seed=workload["seed"],
            )
            torch.hpu.synchronize()
            dt = time.perf_counter() - t0
            if th is not None:
                stop_ev.set()
                th.join(timeout=2.0)

            rec = {
                "label": label,
                "total_seconds": round(dt, 4),
                "s_per_step": round(dt / workload["steps"], 4),
                "forward_calls": state["call_idx"],
                "step_times_s": [round(s, 4) for s in step_times],
                "steady_step_median_s": round(statistics.median(step_times[1:]), 4) if len(step_times) > 1 else None,
            }
            runs.append(rec)
            print("KSAMPLER RUN:", rec, flush=True)

    # Restore original forward
    moss_mod.MOSSImage._forward = orig_forward

    # Save snapshots for native phase
    torch.save(state["snapshots"], out_dir / "snapshots.pt")
    print("Saved snapshots for:", list(state["snapshots"].keys()), flush=True)

    # 3. Standalone synchronized warm forward timings (5 repeats each)
    standalone = {}
    with torch.inference_mode():
        for tag in ("pos", "neg"):
            snap = state["snapshots"][tag]
            x_h = snap["x"].to("hpu")
            ts_h = snap["timestep"].to("hpu")
            ctx_h = snap["context"].to("hpu")
            pc_h = snap["prepared_context"].to("hpu") if snap["prepared_context"] is not None else None
            pr_h = None
            if snap["prepared_rope"] is not None:
                pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"))
                if pr_h.get("pe_cs") is not None:
                    pr_h["pe_cs"] = pr_h["pe_cs"].to("hpu")

            # 1 warmup
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h)
            torch.hpu.synchronize()
            times = []
            for _ in range(5):
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h)
                torch.hpu.synchronize()
                times.append(time.perf_counter() - t0)
            standalone[tag] = {
                "samples_s": [round(t, 6) for t in times],
                "median_s": round(statistics.median(times), 6),
                "median_ms": round(statistics.median(times) * 1000.0, 3),
                "min_ms": round(min(times) * 1000.0, 3),
                "max_ms": round(max(times) * 1000.0, 3),
            }
            print(f"STANDALONE {tag}:", standalone[tag], flush=True)

    # 4. Single-block micro-timing & Dynamo graph-break inspection on real pos inputs
    block_bench = {}
    with torch.inference_mode():
        snap = state["snapshots"]["pos"]
        x_lat = snap["x"].to("hpu")
        ts_h = snap["timestep"].to("hpu")
        pc_h = snap["prepared_context"].to("hpu")
        pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"))
        if pr_h.get("pe_cs") is not None:
            pr_h["pe_cs"] = pr_h["pe_cs"].to("hpu")
        pe = pr_h["pe"]
        vec = dm.time_embedding(moss_mod.timestep_embedding(ts_h, 256).to(x_lat.dtype))
        mod = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        x_seq = torch.cat([dm.video_embedder(x_lat.flatten(2).transpose(1, 2)), pc_h], dim=1)
        t_opts = {"fp8_attention": True, "_moss_hpu_blockwise_rope": pr_h["blockwise"], "block_index": 0, "total_blocks": 42, "block_type": "single"}
        if pr_h.get("pe_cs") is not None:
            t_opts["_moss_hpu_pe_cs"] = pr_h["pe_cs"]
        elif pr_h["blockwise"] and hasattr(moss_mod.hpu, "pack_blockwise_pe_cs"):
            t_opts["_moss_hpu_pe_cs"] = moss_mod.hpu.pack_blockwise_pe_cs(pe)
        blk0 = dm.layers[0]

        # Measure full compiled block (fresh copy of x_seq each iter since residual is inplace)
        x_base = x_seq.clone()
        _ = blk0(x_base.clone(), mod, pe, t_opts)
        torch.hpu.synchronize()
        blk_times = []
        for _ in range(10):
            xc = x_base.clone()
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            _ = blk0(xc, mod, pe, t_opts)
            torch.hpu.synchronize()
            blk_times.append(time.perf_counter() - t0)

        # Measure attention-only compiled vs FFN-only compiled + sub-component microbench
        def bench_fn(fn, iters=10):
            _ = fn()
            torch.hpu.synchronize()
            ts = []
            for _ in range(iters):
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                _ = fn()
                torch.hpu.synchronize()
                ts.append(time.perf_counter() - t0)
            return round(statistics.median(ts) * 1000.0, 4)

        # Measure optimized split stages (pre_attn, rmw_attn, post_attn_ffn) if present
        split_stages = {}
        attn_sum = None
        if hasattr(moss_mod.Block, "_forward_hpu_pre_attn") and "_moss_hpu_pe_cs" in t_opts:
            from comfy.ldm.modules import hpu_attention as hpu_attn_mod
            pe_cs = t_opts["_moss_hpu_pe_cs"]
            pre_fn = moss_mod._compiled_block_pre_attn()
            post_fn = moss_mod._compiled_block_post_attn_ffn()
            use_expmax = (
                hasattr(hpu_attn_mod, "rmw_fp8_expmax_supported")
                and hpu_attn_mod.rmw_fp8_expmax_supported(int(x_base.shape[1]))
            )
            if use_expmax:
                aligned = 2
                qh, kh, vh, out_scales = pre_fn(blk0, x_base, mod, pe_cs, aligned)
                attn_out, attn_sum = hpu_attn_mod.rmw_fp8_expmax_attention_prepared(qh, kh, vh, int(x_base.shape[1]))
                pre_ms = bench_fn(lambda: pre_fn(blk0, x_base, mod, pe_cs, aligned))
                rmw_ms = bench_fn(lambda: hpu_attn_mod.rmw_fp8_expmax_attention_prepared(qh, kh, vh, int(x_base.shape[1])))
                post_ms = bench_fn(lambda: post_fn(blk0, x_base.clone(), attn_out, out_scales, mod, attn_sum))
            else:
                aligned = 1 if (int(x_base.shape[1]) % 128) == 0 else 0
                qh, kh, vh, out_scales = pre_fn(blk0, x_base, mod, pe_cs, aligned)
                attn_out = hpu_attn_mod.rmw_fp8_attention_prepared(qh, kh, vh)
                pre_ms = bench_fn(lambda: pre_fn(blk0, x_base, mod, pe_cs, aligned))
                rmw_ms = bench_fn(lambda: hpu_attn_mod.rmw_fp8_attention_prepared(qh, kh, vh))
                post_ms = bench_fn(lambda: post_fn(blk0, x_base.clone(), attn_out, out_scales, mod))
            split_stages = {
                "mode": "expmax" if use_expmax else "softmax",
                "pre_attn_ms": round(pre_ms, 3),
                "pre_attn_x42_ms": round(pre_ms * 42, 2),
                "rmw_attn_ms": round(rmw_ms, 3),
                "rmw_attn_x42_ms": round(rmw_ms * 42, 2),
                "post_attn_ffn_ms": round(post_ms, 3),
                "post_attn_ffn_x42_ms": round(post_ms * 42, 2),
                "sum_stages_ms": round(pre_ms + rmw_ms + post_ms, 3),
                "sum_stages_x42_ms": round((pre_ms + rmw_ms + post_ms) * 42, 2),
            }

        # Measure legacy/isolated sub-components
        attn_mod_ms = 0.0
        ffn_mod_ms = 0.0
        ffn_fn = torch.compile(
            lambda b, xx, mm: b._forward_ffn_modulated(xx, mm),
            backend="hpu_backend", dynamic=None, options={"force_static_compile": True},
        )
        ffn_mod_ms = bench_fn(lambda: ffn_fn(blk0, x_base, mod))

        # Component micro-benchmarks on exact pos shape (compiled individually to measure true op TFLOPS)
        y_mod = moss_mod.modulate(x_base, blk0.norm1, mod, 0, None)
        qkv_out = blk0.proj["qkv"](y_mod)
        q_raw, k_raw, v_raw = qkv_out.chunk(3, dim=-1)
        ffn_up_out = blk0.proj["ffn_up_gate"](y_mod)
        hidden_half, gate_half = ffn_up_out.chunk(2, dim=-1)
        situ_out = moss_mod.situ(hidden_half, gate_half)

        c_qkv = torch.compile(lambda xx: blk0.proj["qkv"](xx), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_o = torch.compile(lambda xx: blk0.proj["o"](xx), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_up = torch.compile(lambda xx: blk0.proj["ffn_up_gate"](xx), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_down = torch.compile(lambda xx: blk0.proj["ffn_down"](xx), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_situ = torch.compile(lambda h, g: moss_mod.situ(h, g), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_situ_down = torch.compile(lambda ug: moss_mod.comfy.ops.linear_input_act(blk0.proj["ffn_down"], ug, "situ"), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_norm_rope = torch.compile(
            lambda qq, kk, pp: moss_mod.hpu.rms_rope_split_half(
                qq.view(1, -1, 24, 128), kk.view(1, -1, 24, 128), pp,
                blk0.q_norm.weight, blk0.k_norm.weight, blk0.q_norm.eps, blockwise=pr_h["blockwise"],
            ),
            backend="hpu_backend", dynamic=None, options={"force_static_compile": True},
        )
        # Single-head attention sub-parts (QK padded bmm vs softmax_fp8 vs FP8 AV)
        q1 = q_raw[0, :, :128].contiguous()
        k1 = k_raw[0, :, :128].contiguous()
        v1 = v_raw[0, :, :128].contiguous()
        N_cur = q1.shape[0]
        pad_len = ((N_cur + 1535) // 1536) * 1536
        q1_b = torch.nn.functional.pad(q1, (0, 0, 0, pad_len - N_cur)).reshape(-1, 1536, 128).contiguous()
        k1_t = k1.transpose(-1, -2).contiguous()
        scores1 = torch.bmm(q1_b, k1_t.unsqueeze(0).expand(q1_b.shape[0], -1, -1)).flatten(0, 1)
        probs1 = torch.ops.hpu.softmax_fp8.Scalar_scales(scores1, -1, 1.0, 128.0)
        v1_scale = v1.abs().amax().float().clamp_min(1e-12) / 240.0
        v1_fp8 = torch.ops.hpu.cast_to_fp8_v2(v1, v1_scale.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        p1_scale = torch.full((), 1.0 / 128.0, device="hpu", dtype=torch.float32)

        c_qk1 = torch.compile(lambda qb, kt: torch.bmm(qb, kt.unsqueeze(0).expand(qb.shape[0], -1, -1)).flatten(0, 1), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_sm1 = torch.compile(lambda sc: torch.ops.hpu.softmax_fp8.Scalar_scales(sc, -1, 1.0, 128.0), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_av1 = torch.compile(lambda prb, vf, ps, vs: torch.ops.hpu.fp8_gemm_v2(prb, False, vf, False, None, torch.bfloat16, ps, vs, None, False), backend="hpu_backend", dynamic=None, options={"force_static_compile": True})

        qkv_ms = bench_fn(lambda: c_qkv(y_mod))
        o_ms = bench_fn(lambda: c_o(y_mod))
        up_ms = bench_fn(lambda: c_up(y_mod))
        down_ms = bench_fn(lambda: c_down(situ_out))
        situ_ms = bench_fn(lambda: c_situ(hidden_half, gate_half))
        situ_down_ms = bench_fn(lambda: c_situ_down(ffn_up_out))
        norm_rope_ms = bench_fn(lambda: c_norm_rope(q_raw, k_raw, pe))
        attn_core_ms = split_stages.get("rmw_attn_ms", 0.0)
        qk1_ms = bench_fn(lambda: c_qk1(q1_b, k1_t), iters=20)
        sm1_ms = bench_fn(lambda: c_sm1(scores1), iters=20)
        av1_ms = bench_fn(lambda: c_av1(probs1, v1_fp8, p1_scale, v1_scale), iters=20)

        # Inspect Dynamo graph breaks on active compiled block functions
        explain_summary = {}
        try:
            if hasattr(moss_mod.Block, "_forward_hpu_pre_attn") and "_moss_hpu_pe_cs" in t_opts:
                exp_pre = torch._dynamo.explain(moss_mod.Block._forward_hpu_pre_attn)(blk0, x_base, mod, t_opts["_moss_hpu_pe_cs"], aligned)
                if attn_sum is not None:
                    exp_post = torch._dynamo.explain(moss_mod.Block._forward_hpu_post_attn_ffn)(blk0, x_base.clone(), attn_out, out_scales, mod, attn_sum)
                else:
                    exp_post = torch._dynamo.explain(moss_mod.Block._forward_hpu_post_attn_ffn)(blk0, x_base.clone(), attn_out, out_scales, mod)
                explain_summary = {
                    "pre_attn": {
                        "graph_count": int(exp_pre.graph_count),
                        "graph_break_count": int(exp_pre.graph_break_count),
                        "break_reasons": [str(r) for r in exp_pre.break_reasons],
                    },
                    "post_attn_ffn": {
                        "graph_count": int(exp_post.graph_count),
                        "graph_break_count": int(exp_post.graph_break_count),
                        "break_reasons": [str(r) for r in exp_post.break_reasons],
                    },
                }
            else:
                explanation = torch._dynamo.explain(moss_mod.Block._forward_fused)(blk0, x_base.clone(), mod, pe, t_opts)
                explain_summary = {
                    "graph_count": int(explanation.graph_count),
                    "graph_break_count": int(explanation.graph_break_count),
                    "break_reasons": [str(r) for r in explanation.break_reasons],
                }
        except Exception as exc:
            explain_summary = {"error": repr(exc)}

        N_p = int(x_base.shape[1])
        block_bench = {
            "N_pos": N_p,
            "padded_N_pos": pad_len,
            "full_block_ms": round(statistics.median(blk_times) * 1000.0, 3),
            "full_block_x42_ms": round(statistics.median(blk_times) * 42 * 1000.0, 3),
            "split_stages": split_stages,
            "attn_mod_ms": round(attn_mod_ms, 3),
            "attn_mod_x42_ms": round(attn_mod_ms * 42, 3),
            "ffn_mod_ms": round(ffn_mod_ms, 3),
            "ffn_mod_x42_ms": round(ffn_mod_ms * 42, 3),
            "isolated_ops_ms": {
                "fp8_qkv_ms": qkv_ms,
                "fp8_qkv_TFLOPS": round((2 * N_p * 3072 * 9216) / (qkv_ms * 1e-3) / 1e12, 1),
                "fp8_o_ms": o_ms,
                "fp8_o_TFLOPS": round((2 * N_p * 3072 * 3072) / (o_ms * 1e-3) / 1e12, 1),
                "fp8_ffn_up_gate_ms": up_ms,
                "fp8_ffn_up_gate_TFLOPS": round((2 * N_p * 3072 * 16384) / (up_ms * 1e-3) / 1e12, 1),
                "fp8_ffn_down_ms": down_ms,
                "fp8_ffn_down_TFLOPS": round((2 * N_p * 8192 * 3072) / (down_ms * 1e-3) / 1e12, 1),
                "situ_plus_down_ms": situ_down_ms,
                "situ_plus_down_x42_ms": round(situ_down_ms * 42, 2),
                "situ_ms": situ_ms,
                "situ_x42_ms": round(situ_ms * 42, 2),
                "qk_norm_rope_ms": norm_rope_ms,
                "qk_norm_rope_x42_ms": round(norm_rope_ms * 42, 2),
                "attn_core_24h_ms": attn_core_ms,
                "attn_core_24h_x42_ms": round(attn_core_ms * 42, 2),
                "head1_qk_bmm_ms": qk1_ms,
                "head1_qk_bmm_x24_ms": round(qk1_ms * 24, 3),
                "head1_qk_bmm_TFLOPS": round((2 * pad_len * N_p * 128) / (qk1_ms * 1e-3) / 1e12, 1),
                "head1_softmax_fp8_ms": sm1_ms,
                "head1_softmax_fp8_x24_ms": round(sm1_ms * 24, 3),
                "head1_av_fp8_ms": av1_ms,
                "head1_av_fp8_x24_ms": round(av1_ms * 24, 3),
                "head1_av_fp8_TFLOPS": round((2 * pad_len * N_p * 128) / (av1_ms * 1e-3) / 1e12, 1),
            },
            "dynamo_explain": explain_summary,
        }
        print("BLOCK BENCH:", json.dumps(block_bench, indent=2), flush=True)

    mem = torch.hpu.memory_stats()
    tel_summary = {}
    if telemetry:
        pw = [s["power_w"] for s in telemetry]
        tp = [s["temp_c"] for s in telemetry]
        ut = [s["util_pct"] for s in telemetry]
        ck = [s["clock_mhz"] for s in telemetry]
        mm = [s["mem_used_mib"] for s in telemetry]
        tel_summary = {
            "samples": len(telemetry),
            "power_mean_w": round(statistics.mean(pw), 2),
            "power_median_w": round(statistics.median(pw), 2),
            "power_max_w": round(max(pw), 2),
            "temp_mean_c": round(statistics.mean(tp), 1),
            "temp_max_c": round(max(tp), 1),
            "aip_util_mean_pct": round(statistics.mean(ut), 2),
            "aip_util_max_pct": round(max(ut), 2),
            "clock_min_mhz": round(min(ck), 1),
            "clock_max_mhz": round(max(ck), 1),
            "mem_used_max_mib": round(max(mm), 1),
            "raw": telemetry,
        }

    plain_report = {
        "model_info": model_info,
        "observed_forwards": state["observed"],
        "ksampler_runs": runs,
        "standalone_forwards": standalone,
        "block_bench": block_bench,
        "memory_stats_gib": {
            "InUse": round(mem["InUse"] / 1024**3, 3),
            "MaxInUse": round(mem["MaxInUse"] / 1024**3, 3),
            "Limit": round(mem["Limit"] / 1024**3, 3),
        },
        "telemetry": tel_summary,
    }
    (out_dir / "plain-report.json").write_text(json.dumps(plain_report, indent=2))
    print("Wrote plain-report.json", flush=True)


def phase_native(out_dir: Path, tag: str):
    # Must be invoked with HABANA_PROFILE=1 and HABANA_PROF_CONFIG pointing to tag profiler.json
    sys.path.insert(0, str(Path(__file__).parent))
    torch = setup_comfy()
    import comfy.model_management
    import comfy.sd
    from moss_native_profile import NativeProfile

    workload = json.loads((out_dir / "workload.json").read_text())
    snapshots = torch.load(out_dir / "snapshots.pt", map_location="cpu", weights_only=False)
    snap = snapshots[tag]
    tag_dir = out_dir / f"native-{tag}"
    tag_dir.mkdir(parents=True, exist_ok=True)

    print(f"[native-{tag}] Loading UNET...", flush=True)
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model

    with torch.inference_mode():
        x_h = snap["x"].to("hpu")
        ts_h = snap["timestep"].to("hpu")
        ctx_h = snap["context"].to("hpu")
        pc_h = snap["prepared_context"].to("hpu") if snap["prepared_context"] is not None else None
        pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu")) if snap["prepared_rope"] is not None else None
        if pr_h is not None and pr_h.get("pe_cs") is not None:
            pr_h["pe_cs"] = pr_h["pe_cs"].to("hpu")

        # Warmup 2 runs to fully compile and settle caches
        for _ in range(2):
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h)
            torch.hpu.synchronize()

        gc.collect()
        gc.disable()
        try:
            # 3 unprofiled plain runs in same process
            plain_times = []
            for _ in range(3):
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h)
                torch.hpu.synchronize()
                plain_times.append(time.perf_counter() - t0)

            # 1 low-perturbation NativeProfile run
            torch.hpu.synchronize()
            with NativeProfile(tag_dir):
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h)
                torch.hpu.synchronize()
                prof_s = time.perf_counter() - t0
        finally:
            gc.enable()

    plain_med = statistics.median(plain_times)
    win = {
        "tag": tag,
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
        if s < e:
            res.append([s, e])
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return res


def classify_kernel(engine: str, raw_name: str) -> str:
    low = raw_name.lower()
    if engine == "MME":
        if "fp8" in low or "hf8" in low:
            # Distinguish FP8 AV vs FP8 Linear via name cues if present
            if "batch" in low or "bmm" in low:
                return "mme_fp8_bmm"
            return "mme_fp8_gemm"
        if "batch_gemm" in low or "bgemm" in low or "bmm" in low:
            return "mme_bf16_bmm_qk"
        if "gemm" in low:
            return "mme_bf16_gemm"
        if "transpose" in low or "memcpy" in low or "dma" in low:
            return "mme_transpose_copy"
        return "mme_other"
    if engine == "TPC":
        if "moss_situ_quant" in low:
            return "tpc_moss_situ_quant"
        if "moss_qkv_prep" in low:
            return "tpc_moss_qkv_prep"
        if "moss_res_adaln_quant" in low:
            return "tpc_moss_res_adaln_quant"
        if "moss_adaln_quant" in low:
            return "tpc_moss_adaln_quant"
        if "moss_hnd_scale_sum_quant" in low:
            return "tpc_moss_hnd_scale_sum_quant"
        if "moss_hnd_scale_quant" in low:
            return "tpc_moss_hnd_scale_quant"
        if "moss_expmax" in low:
            return "tpc_moss_expmax_fp8"
        if "softmax" in low:
            return "tpc_softmax_fp8"
        if "rotary" in low or "rope" in low:
            return "tpc_rope"
        if "rms_norm" in low or "rmsnorm" in low:
            return "tpc_rmsnorm"
        if "cast" in low and ("f8" in low or "fp8" in low or "hf8" in low):
            return "tpc_fp8_cast"
        if "amax" in low or "reduce_max" in low or "abs" in low:
            return "tpc_amax_scale"
        if "tanh" in low or "sigmoid" in low or "situ" in low:
            return "tpc_situ"
        if "addcmul" in low or "fma" in low or "add_" in low or "/add/" in low:
            return "tpc_residual_eltwise"
        if "pad" in low or "slice" in low or "concat" in low or "copy" in low or "transpose" in low or "cast" in low:
            return "tpc_layout_cast"
        if "fused" in low or "cg_" in low or "cluster" in low:
            return "tpc_fused_cluster"
        return "tpc_other"
    if engine == "EDMA":
        return "edma"
    return f"{engine.lower()}_other"


def analyze_native_tag(tag_dir: Path, plain_s_override: float, N: int, padded_N: int):
    win = json.loads((tag_dir / "window.json").read_text())
    cfg = json.loads((tag_dir / "profiler.json").read_text())
    hw = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    capture_cycles = bmon["capture_window"]["value"] + 1
    bw_cycles = bmon["bandwidth_window"]["value"] + 1
    factor = (capture_cycles / bw_cycles) * 128.0

    ports = collections.defaultdict(lambda: {"bytes": 0.0, "samples": 0, "rounding_env": 0.0})
    engines = {}
    starts = collections.defaultdict(list)
    engine_intervals = collections.defaultdict(list)
    cat_intervals = collections.defaultdict(list)
    op_intervals = collections.defaultdict(list)
    op_sum_us = collections.Counter()
    op_counts = collections.Counter()
    op_samples = {}
    recipes = []
    unmatched_ends = 0
    hw_markers = 0

    for line in (tag_dir / "native-events.jsonl").open():
        ev = json.loads(line)
        cat = ev.get("category", "")
        ph = ev.get("ph", "")
        if cat == "BMON" and "counter_values" in ev:
            p = ports[ev["name"]]
            p["samples"] += 1
            p["bytes"] += ev["counter_values"][2] * factor
            if ev["counter_values"][1] > 0:
                p["rounding_env"] += factor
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
            hw_markers += 1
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
            # Extract clean op name: usually "<graph>/<op_name>/<node_id>" or full name
            parts = name.split("/")
            op_key = f"{eng}:{parts[1]}" if len(parts) >= 3 else f"{eng}:{name}"
            op_intervals[op_key].append([s, e])
            op_sum_us[op_key] += (e - s)
            op_counts[op_key] += 1
            if op_key not in op_samples:
                op_samples[op_key] = name
        else:
            unmatched_ends += 1

    # BMON HBM summary
    read_bytes = sum(v["bytes"] for k, v in ports.items() if "Read" in k)
    write_bytes = sum(v["bytes"] for k, v in ports.items() if "Write" in k)
    total_bytes = read_bytes + write_bytes
    read_env = sum(v["rounding_env"] for k, v in ports.items() if "Read" in k)
    write_env = sum(v["rounding_env"] for k, v in ports.items() if "Write" in k)

    plain_s = plain_s_override if plain_s_override else win["plain_median_s"]
    eff_tbps = total_bytes / plain_s / 1e12
    eff_tbps_hi = (total_bytes + read_env + write_env) / plain_s / 1e12

    # Engine interval unions & exact overlap decomposition
    mme_u = interval_union(engine_intervals["MME"])
    tpc_u = interval_union(engine_intervals["TPC"])
    edma_u = interval_union(engine_intervals["EDMA"])
    compute_u = interval_union(mme_u + tpc_u + edma_u)
    span_us = (compute_u[-1][1] - compute_u[0][0]) if compute_u else 0.0
    compute_covered_us = interval_dur(compute_u)
    mme_tpc_ov = interval_intersection(mme_u, tpc_u)
    mme_us = interval_dur(mme_u)
    tpc_us = interval_dur(tpc_u)
    edma_us = interval_dur(edma_u)
    ov_us = interval_dur(mme_tpc_ov)
    mme_or_tpc_u = interval_union(mme_u + tpc_u)
    mme_only_us = mme_us - ov_us
    tpc_only_us = tpc_us - ov_us
    edma_only_us = compute_covered_us - interval_dur(mme_or_tpc_u)
    gap_us = span_us - compute_covered_us

    # Recipe stats
    recipe_u = interval_union(recipes)
    recipe_cov_us = interval_dur(recipe_u)
    inter_recipe_gap_us = span_us - recipe_cov_us

    # Per-category union AND exclusive-of-MME (for TPC categories)
    cat_breakdown = {}
    for kcat, ivs in sorted(cat_intervals.items()):
        u = interval_union(ivs)
        u_us = interval_dur(u)
        ov_mme_us = interval_dur(interval_intersection(u, mme_u)) if not kcat.startswith("mme_") else u_us
        cat_breakdown[kcat] = {
            "events": len(ivs),
            "union_ms": round(u_us / 1000.0, 3),
            "pct_span": round(100.0 * u_us / max(1.0, span_us), 2),
            "exclusive_of_mme_ms": round((u_us - ov_mme_us) / 1000.0, 3) if not kcat.startswith("mme_") else 0.0,
            "overlap_with_mme_ms": round(ov_mme_us / 1000.0, 3) if not kcat.startswith("mme_") else round(u_us / 1000.0, 3),
        }

    # Detailed op list sorted by union_ms descending
    op_rows = []
    for op_key, ivs in op_intervals.items():
        u = interval_union(ivs)
        u_us = interval_dur(u)
        is_mme = op_key.startswith("MME:")
        ov_mme = u_us if is_mme else interval_dur(interval_intersection(u, mme_u))
        op_rows.append({
            "op": op_key,
            "sample": op_samples.get(op_key, ""),
            "count": op_counts[op_key],
            "union_ms": round(u_us / 1000.0, 3),
            "exclusive_of_mme_ms": round((u_us - ov_mme) / 1000.0, 3) if not is_mme else 0.0,
            "summed_ms": round(op_sum_us[op_key] / 1000.0, 3),
        })
    op_rows.sort(key=lambda r: r["union_ms"], reverse=True)

    # Disjoint priority breakdown (MME subcategories -> TPC exclusive -> EDMA exclusive -> Gap)
    # Build sweep-line exact disjoint categories across MME + TPC + EDMA
    sweep = []
    for eng in ("MME", "TPC", "EDMA"):
        for s, e in interval_union(engine_intervals[eng]):
            sweep.append((s, eng, 1))
            sweep.append((e, eng, -1))
    sweep.sort()
    active_set = collections.Counter()
    disjoint_eng_us = collections.Counter()
    if sweep:
        prev = sweep[0][0]
        for ts, eng, delta in sweep:
            if ts > prev:
                lbl = "+".join(sorted(k for k, v in active_set.items() if v > 0)) or "IDLE_GAP"
                disjoint_eng_us[lbl] += (ts - prev)
            active_set[eng] += delta
            prev = ts

    # Theoretical FLOPs for 42 layers of MOSSImage (d=3072, ffn=8192, heads=24, head_dim=128)
    L, d, ffn, H_heads = 42, 3072, 8192, 24
    # Linear per layer: qkv (d->3d), o (d->d), ffn_up_gate (d->2*ffn), ffn_down (ffn->d) => 4d^2 + 3*d*ffn
    flops_linear_42 = L * 2 * N * (4 * d * d + 3 * d * ffn)
    # Plus video_embedder (128->3072 on 8228) and final_linear_video (3072->128 on 8228)
    flops_io_linear = 2 * 8228 * (128 * d + d * 128)
    flops_fp8_linear_total = flops_linear_42 + flops_io_linear
    # Attention logical FLOPs: QK = 2 * N^2 * d per layer, AV = 2 * N^2 * d per layer
    flops_qk_logical = L * 2 * N * N * d
    flops_av_logical = L * 2 * N * N * d
    # Actual executed attention FLOPs with 1536-row query padding (padded_N >= N)
    flops_qk_actual = L * 2 * padded_N * N * d
    flops_av_actual = L * 2 * padded_N * N * d

    flops_fp8_logical = flops_fp8_linear_total + flops_av_logical
    flops_fp8_actual = flops_fp8_linear_total + flops_av_actual
    flops_total_logical = flops_fp8_logical + flops_qk_logical
    flops_total_actual = flops_fp8_actual + flops_qk_actual

    # Gaudi2 dense tensor peaks (per BOTTLENECKS.md / Intel Gaudi2 spec):
    # BF16 = 432 TFLOPS, FP8 = 865 TFLOPS, HBM = 2.45 TB/s (practical copy ~2.15 TB/s)
    PEAK_BF16_FLOPS = 432e12
    PEAK_FP8_FLOPS = 865e12
    PEAK_HBM_BPS = 2.45e12

    # Minimum compute time (roofline MME arithmetic lower bound)
    mme_lower_logical_ms = (flops_fp8_logical / PEAK_FP8_FLOPS + flops_qk_logical / PEAK_BF16_FLOPS) * 1000.0
    mme_lower_actual_ms = (flops_fp8_actual / PEAK_FP8_FLOPS + flops_qk_actual / PEAK_BF16_FLOPS) * 1000.0
    mme_lower_all_fp8_ms = (flops_total_logical / PEAK_FP8_FLOPS) * 1000.0

    # Weighted MME utilization = (time at peak) / actual_time
    mme_util_logical_pct = 100.0 * (mme_lower_logical_ms / 1000.0) / plain_s
    mme_util_actual_pct = 100.0 * (mme_lower_actual_ms / 1000.0) / plain_s

    # Analytical DRAM byte accounting per forward (for comparison with BMON!)
    weight_bytes_42 = L * (4 * d * d + 3 * d * ffn) * 1  # FP8 = 1 byte/param (~4.756 GB)
    # BF16 QK scores written + read per forward: L * H_heads * padded_N * N * 2 bytes * 2 (W+R)
    scores_dram_write_bytes = L * H_heads * padded_N * N * 2
    scores_dram_rw_bytes = scores_dram_write_bytes * 2
    # FP8 probs if written+read (1 byte * 2) vs SRAM resident (0)
    probs_logical_rw_bytes = L * H_heads * padded_N * N * 1 * 2
    # Minimum unavoidable HBM traffic if attention scores+probs stay on-chip (SRAM) & activations stay mostly fused:
    # Weights (4.76 GB) + QKV/O/FFN activations (~10 GB) ~ 15-25 GB!
    hbm_lower_measured_ms = (total_bytes / PEAK_HBM_BPS) * 1000.0

    return {
        "N": N,
        "padded_N": padded_N,
        "padding_overhead_pct": round(100.0 * (padded_N - N) / N, 2),
        "timing": {
            "plain_standalone_ms": round(plain_s * 1000.0, 3),
            "plain_in_prof_proc_ms": round(win["plain_median_s"] * 1000.0, 3),
            "profiled_ms": round(win["profiled_seconds"] * 1000.0, 3),
            "profiler_slowdown_pct": win["profiler_slowdown_pct"],
            "device_span_ms": round(span_us / 1000.0, 3),
        },
        "hbm_bmon": {
            "ports_seen": len(ports),
            "read_GB": round(read_bytes / 1e9, 3),
            "write_GB": round(write_bytes / 1e9, 3),
            "total_GB": round(total_bytes / 1e9, 3),
            "rounding_envelope_GB": round((read_env + write_env) / 1e9, 3),
            "effective_TBps": round(eff_tbps, 4),
            "effective_TBps_upper_env": round(eff_tbps_hi, 4),
            "hbm_util_pct_245": round(100.0 * eff_tbps / 2.45, 2),
            "hbm_util_pct_215_practical": round(100.0 * eff_tbps / 2.15, 2),
            "hbm_time_lower_bound_ms_245": round(hbm_lower_measured_ms, 3),
        },
        "analytical_bytes_GB": {
            "fp8_weights_read_GB": round(weight_bytes_42 / 1e9, 3),
            "bf16_qk_scores_write_GB": round(scores_dram_write_bytes / 1e9, 3),
            "bf16_qk_scores_rw_GB": round(scores_dram_rw_bytes / 1e9, 3),
            "bf16_qk_scores_pct_of_measured_hbm": round(100.0 * scores_dram_rw_bytes / max(1.0, total_bytes), 2),
            "fp8_probs_if_dram_rw_GB": round(probs_logical_rw_bytes / 1e9, 3),
            "remaining_non_score_hbm_GB": round((total_bytes - scores_dram_rw_bytes) / 1e9, 3),
        },
        "compute_roofline": {
            "fp8_linear_TFLOP": round(flops_fp8_linear_total / 1e12, 3),
            "bf16_qk_logical_TFLOP": round(flops_qk_logical / 1e12, 3),
            "bf16_qk_actual_TFLOP": round(flops_qk_actual / 1e12, 3),
            "fp8_av_logical_TFLOP": round(flops_av_logical / 1e12, 3),
            "fp8_av_actual_TFLOP": round(flops_av_actual / 1e12, 3),
            "total_logical_TFLOP": round(flops_total_logical / 1e12, 3),
            "total_actual_TFLOP": round(flops_total_actual / 1e12, 3),
            "achieved_total_TFLOPS_logical": round(flops_total_logical / plain_s / 1e12, 2),
            "achieved_total_TFLOPS_actual": round(flops_total_actual / plain_s / 1e12, 2),
            "mme_lower_bound_logical_ms": round(mme_lower_logical_ms, 3),
            "mme_lower_bound_actual_ms": round(mme_lower_actual_ms, 3),
            "mme_lower_bound_if_all_fp8_ms": round(mme_lower_all_fp8_ms, 3),
            "mme_weighted_util_logical_pct": round(mme_util_logical_pct, 2),
            "mme_weighted_util_actual_pct": round(mme_util_actual_pct, 2),
            "arithmetic_intensity_actual_flop_per_byte": round(flops_total_actual / max(1.0, total_bytes), 1),
            "ridge_point_fp8_flop_per_byte": round(PEAK_FP8_FLOPS / PEAK_HBM_BPS, 1),
            "ridge_point_bf16_flop_per_byte": round(PEAK_BF16_FLOPS / PEAK_HBM_BPS, 1),
        },
        "engines_timeline": {
            "span_ms": round(span_us / 1000.0, 3),
            "compute_covered_ms": round(compute_covered_us / 1000.0, 3),
            "compute_covered_pct": round(100.0 * compute_covered_us / max(1.0, span_us), 2),
            "uncovered_gap_ms": round(gap_us / 1000.0, 3),
            "uncovered_gap_pct": round(100.0 * gap_us / max(1.0, span_us), 2),
            "mme_union_ms": round(mme_us / 1000.0, 3),
            "mme_active_pct": round(100.0 * mme_us / max(1.0, span_us), 2),
            "tpc_union_ms": round(tpc_us / 1000.0, 3),
            "tpc_active_pct": round(100.0 * tpc_us / max(1.0, span_us), 2),
            "edma_union_ms": round(edma_us / 1000.0, 3),
            "edma_active_pct": round(100.0 * edma_us / max(1.0, span_us), 2),
            "mme_tpc_overlap_ms": round(ov_us / 1000.0, 3),
            "mme_only_ms": round(mme_only_us / 1000.0, 3),
            "tpc_only_ms": round(tpc_only_us / 1000.0, 3),
            "edma_only_ms": round(edma_only_us / 1000.0, 3),
            "disjoint_ms": {k: round(v / 1000.0, 3) for k, v in sorted(disjoint_eng_us.items(), key=lambda x: -x[1])},
            "recipe_count": len(recipes),
            "recipe_covered_ms": round(recipe_cov_us / 1000.0, 3),
            "inter_recipe_gap_ms": round(inter_recipe_gap_us / 1000.0, 3),
            "unmatched_ends": unmatched_ends,
            "unmatched_starts": sum(len(v) for v in starts.values()),
            "excluded_hw_markers": hw_markers,
        },
        "categories": cat_breakdown,
        "top_ops": op_rows[:45],
    }


def phase_analyze(out_dir: Path):
    plain = json.loads((out_dir / "plain-report.json").read_text())
    mi = plain["model_info"]
    pos = analyze_native_tag(
        out_dir / "native-pos",
        plain["standalone_forwards"]["pos"]["median_s"],
        mi["N_pos"], mi["padded_N_pos"],
    )
    neg = analyze_native_tag(
        out_dir / "native-neg",
        plain["standalone_forwards"]["neg"]["median_s"],
        mi["N_neg"], mi["padded_N_neg"],
    )

    # Full 15-step DiT rollup (15 pos + 15 neg)
    warm_run = next(r for r in plain["ksampler_runs"] if r["label"] == "warm-1")
    dit_15_s = warm_run["total_seconds"]
    fwd30_sum_s = 15 * (plain["standalone_forwards"]["pos"]["median_s"] + plain["standalone_forwards"]["neg"]["median_s"])
    sampler_overhead_s = dit_15_s - fwd30_sum_s

    total_hbm_15_TB = 15 * (pos["hbm_bmon"]["total_GB"] + neg["hbm_bmon"]["total_GB"]) / 1000.0
    scores_hbm_15_TB = 15 * (pos["analytical_bytes_GB"]["bf16_qk_scores_rw_GB"] + neg["analytical_bytes_GB"]["bf16_qk_scores_rw_GB"]) / 1000.0
    total_flops_logical_15_PF = 15 * (pos["compute_roofline"]["total_logical_TFLOP"] + neg["compute_roofline"]["total_logical_TFLOP"]) / 1000.0
    mme_lower_15_s = 15 * (pos["compute_roofline"]["mme_lower_bound_logical_ms"] + neg["compute_roofline"]["mme_lower_bound_logical_ms"]) / 1000.0
    mme_lower_all_fp8_15_s = 15 * (pos["compute_roofline"]["mme_lower_bound_if_all_fp8_ms"] + neg["compute_roofline"]["mme_lower_bound_if_all_fp8_ms"]) / 1000.0

    rollup_15 = {
        "dit_warm_15_steps_s": round(dit_15_s, 4),
        "dit_s_per_step": round(dit_15_s / 15.0, 4),
        "fwd30_standalone_sum_s": round(fwd30_sum_s, 4),
        "cfg_sampler_prep_overhead_s": round(sampler_overhead_s, 4),
        "total_hbm_15_steps_TB": round(total_hbm_15_TB, 3),
        "bf16_qk_scores_15_steps_TB": round(scores_hbm_15_TB, 3),
        "sustained_hbm_TBps_15_steps": round(total_hbm_15_TB / dit_15_s, 4),
        "sustained_hbm_util_pct_245": round(100.0 * (total_hbm_15_TB / dit_15_s) / 2.45, 2),
        "total_logical_PFLOP_15_steps": round(total_flops_logical_15_PF, 3),
        "mme_lower_bound_15_steps_s": round(mme_lower_15_s, 3),
        "mme_lower_bound_all_fp8_15_steps_s": round(mme_lower_all_fp8_15_s, 3),
        "mme_weighted_util_15_steps_pct": round(100.0 * mme_lower_15_s / dit_15_s, 2),
        "mme_all_fp8_util_15_steps_pct": round(100.0 * mme_lower_all_fp8_15_s / dit_15_s, 2),
    }

    summary = {
        "model_info": mi,
        "observed_forwards": plain["observed_forwards"],
        "ksampler_runs": plain["ksampler_runs"],
        "memory_stats_gib": plain["memory_stats_gib"],
        "telemetry": {k: v for k, v in plain["telemetry"].items() if k != "raw"},
        "block_bench": plain["block_bench"],
        "rollup_15_steps": rollup_15,
        "forward_pos": pos,
        "forward_neg": neg,
    }
    (out_dir / "audit-summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("prep", "plain", "native", "analyze"))
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--prompt-id", default=DEFAULT_PROMPT_ID)
    parser.add_argument("--tag", default="pos", choices=("pos", "neg"))
    args = parser.parse_args()
    if args.phase == "prep":
        phase_prep(args.out_dir, args.prompt_id)
    elif args.phase == "plain":
        phase_plain(args.out_dir)
    elif args.phase == "native":
        phase_native(args.out_dir, args.tag)
    elif args.phase == "analyze":
        phase_analyze(args.out_dir)


if __name__ == "__main__":
    main()
