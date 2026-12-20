"""Audit harness for Krea2 FP8 DiT (redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI) on Gaudi2.

Supports Phase 0 (baseline), Phase 1 (per-row FP8 promotion + uint8 LUT rescale),
Phase 2 (cached preprocess_text/RoPE + modular static compile + native 4:1 GQA),
and strict_fp_mm fallback mode.

Run one mode per process to keep TorchDynamo caches and memory stats clean.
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
from pathlib import Path

import numpy as np
from PIL import Image


DEFAULT_WORKFLOW = Path(__file__).resolve().parent.parent / "workflows" / "krea2-redmix30-last-api.json"
DEFAULT_BMON_TEMPLATE = Path(
    os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json")
)
DEFAULT_MODELS_ROOT = Path(os.path.expanduser("~/ComfyUI-Models/models"))
DEFAULT_COND_CACHE = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/performance-krea2-2026-12-20/cond_real.pt"))
DEFAULT_COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI-Gaudi"))

RES_MAP = {
    "1mp": (768, 1368),
    "2mp": (1224, 1632),
    "2mp_916": (1088, 1928),
    "3mp": (1328, 2368),
    "4mp": (1536, 2728),
}

# Verified exact refined prompt output from workflow 45b8c4c6 node 64 (txtlen=804).
DEFAULT_PROMPT_TEXT = (
    "近景湿苔软绿、散落白色落花虚化，中景清晰呈现安睡的成年绝色女性小龙女，21岁仙女脸，窄鹅蛋脸线条流畅柔和，"
    "自然下颌骨，骨相精致绝美，黑杏长眼轻阖，神态安宁清冷，唇形薄而端正饱满，肤色白皙无瑕柔润通透如细瓷，"
    "面中饱满平整，立体含蓄，眉眼轮廓干净舒展，妆面极淡几乎伪素颜，唇色浅淡清润，面部保留写实极细肤理与细微绒毛，"
    "眼睫、唇纹清晰可见，肤质保留自然纹理；身形挺拔柔长，胸腰线条舒展柔和，优雅斜卧于粗麻绳绳索之上，重心稳定潇洒，"
    "单手曲起垫在头下，另一手自然轻放腹前，四肢舒展松弛，脊线顺直，头身约1:7.5，以服装剪裁、肩腰比例和睡姿显出体积，"
    "足位完整可辨；发量丰厚浓密乌黑有光泽，精致古风半披发型，部分规整盘束，大量长发自然垂落散开，发丝蓬松有空气感，"
    "风拂过几缕碎发轻扬；身穿雪白宋风交领绢衫两襟相合，外搭窄缘长衣与浅月青织绢长裙，裙幅宽大松垂，外覆透光双层绡尾层层叠叠仙气飘飘，"
    "灰白软履半掩于裙裾之下，朴素长木剑鞘斜靠绳索旁，古剑长鞘仅保留旧木色，无夸张珠宝；服装配色为雪白、浅月青与银白，"
    "长裙月青极浅，白衣在古墓洞口冷暖交界处层层发亮，剑鞘保留木色，通过清透相邻色、柔和明度层次与空气间隙衣褶表现飘逸，"
    "衣襟与里层保持织料肌理及边饰尺度，根据各层面料厚度与垂度呈现体积，睡姿受力位置衣褶自然弯折，轻纱随姿态舒展；"
    "背景为古墓洞口外远山与水杉由近至远逐级退开，四周点缀盛放白色山花，雨止洞口侧风轻轻拂动，发丝与外层轻纱缓缓扬起，"
    "内层厚衣垂坠稳重，山花花瓣随风轻微浮动，远山薄雾缓缓抬升，风或气流作用区分为轻薄边缘快速偏移与内层衣料稍迟回落，"
    "凝住安睡面部姿态，环境粒子仅保留自然局部动势；电影级布光，洞口柔白柔光漫洒笼罩面部与身躯，湿苔冷调反光补暗部，"
    "白衣轻纱保有丰富中间层次，面部为画面柔和高光中心，宽软主光塑造柔和轮廓，低强度补光保留颧骨眼窝明暗起伏，"
    "窄边光勾出发丝纱衣边缘，若空气使体积光可见则束心靠近脸侧，光脊在面部附近柔化，服装主色、材质点睛色与背景色保持清晰层级，"
    "背景饱和度随距离递减；强烈景深，前景湿苔落花自然光学散焦，中景人物人脸、手部、衣料、绳索清晰锐利，"
    "远处远山水杉薄雾随空气透视逐层减弱反差，实景电影摄影呈现细微均匀胶片颗粒、柔和高光滚降与完整暗部层次，肤色自然，"
    "纱绡绢布木剑鞘湿石保留细腻纹理，真人写实胶片摄影风格。"
)


def apply_mode_env(mode: str):
    if mode == "baseline":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "1"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "1"
    elif mode == "phase1":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "0"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "0"
        os.environ["COMFY_HPU_KREA2_PHASE1_ONLY"] = "1"
    elif mode == "phase2":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "0"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "0"
        os.environ["COMFY_HPU_KREA2_DISABLE_RMW_ATTN"] = "1"
        os.environ["COMFY_HPU_KREA2_DISABLE_TPC_KERNELS"] = "1"
        os.environ.pop("COMFY_HPU_KREA2_PHASE1_ONLY", None)
    elif mode == "phase3":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "0"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "0"
        os.environ["COMFY_HPU_KREA2_DISABLE_RMW_ATTN"] = "0"
        os.environ["COMFY_HPU_KREA2_DISABLE_TPC_KERNELS"] = "1"
        os.environ.pop("COMFY_HPU_KREA2_PHASE1_ONLY", None)
    elif mode == "phase4":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "0"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "0"
        os.environ["COMFY_HPU_KREA2_DISABLE_RMW_ATTN"] = "0"
        os.environ["COMFY_HPU_KREA2_DISABLE_TPC_KERNELS"] = "0"
        os.environ.pop("COMFY_HPU_KREA2_PHASE1_ONLY", None)
    elif mode == "strict_fp_mm":
        os.environ["COMFY_HPU_DISABLE_KREA2_OPT"] = "0"
        os.environ["COMFY_HPU_KREA2_STRICT_FP_MM"] = "1"
        os.environ.setdefault("COMFY_HPU_KREA2_DISABLE_RMW_ATTN", "0")
        os.environ["COMFY_HPU_KREA2_DISABLE_TPC_KERNELS"] = "1"
        os.environ.pop("COMFY_HPU_KREA2_PHASE1_ONLY", None)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def setup_comfy(comfy_root: Path):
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
                line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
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


def summarize_telemetry(samples: list) -> dict:
    if not samples:
        return {}
    pw = [s["power_w"] for s in samples]
    tp = [s["temp_c"] for s in samples]
    ut = [s["util_pct"] for s in samples]
    ck = [s["clock_mhz"] for s in samples]
    mm = [s["mem_used_mib"] for s in samples]
    return {
        "samples": len(samples),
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
    }


def load_or_encode_cond(torch, clip_path: Path, cache_path: Path, prompt_text: str):
    import comfy.model_management
    import comfy.sd

    if cache_path.is_file():
        data = torch.load(cache_path, map_location="cpu", weights_only=False)
        if data.get("prompt_text") == prompt_text:
            print(f"[cond] Loaded cached cond from {cache_path}, shape={tuple(data['pos'][0][0].shape)}", flush=True)
            return data["pos"], data["neg"], data.get("encode_s", 0.0)

    print(f"[cond] Encoding prompt with {clip_path}...", flush=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        clip = comfy.sd.load_clip([str(clip_path)], clip_type=comfy.sd.CLIPType.KREA2)
        tokens = clip.tokenize(prompt_text)
        pos = clip.encode_from_tokens_scheduled(tokens)
        pos_cpu = [[pos[0][0].detach().cpu().clone(), dict(pos[0][1])]]
        neg_cpu = [[torch.zeros_like(pos_cpu[0][0]), dict(pos_cpu[0][1])]]
        encode_s = time.perf_counter() - t0
        del clip
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.hpu.synchronize()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"prompt_text": prompt_text, "pos": pos_cpu, "neg": neg_cpu, "encode_s": encode_s}, cache_path)
    print(f"[cond] Saved {cache_path}, shape={tuple(pos_cpu[0][0].shape)}, time={encode_s:.3f}s", flush=True)
    return pos_cpu, neg_cpu, encode_s


def image_metrics(cand_path: Path, ref_path: Path) -> dict:
    a = np.asarray(Image.open(cand_path).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(ref_path).convert("RGB"), dtype=np.float64)
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    diff = a - b
    mae = float(np.abs(diff).mean())
    mse = float(np.square(diff).mean())
    rmse = math.sqrt(mse)
    max_abs = float(np.abs(diff).max())
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.sum(a * b) / denom) if denom > 0 else 1.0
    return {
        "ref_image": str(ref_path),
        "cand_image": str(cand_path),
        "mae_0_255": round(mae, 4),
        "rmse_0_255": round(rmse, 4),
        "max_abs_0_255": round(max_abs, 2),
        "psnr_db": round(psnr, 3) if math.isfinite(psnr) else "inf",
        "cosine": round(cos, 6),
    }


def krea2_roofline(L: int, img_tokens: int, step_s: float, av_fp8: bool = False) -> dict:
    # 28 SingleStreamBlocks: d=6144, mlp=16384, heads=48, kvheads=12, head_dim=128
    layers, d, mlp = 28, 6144, 16384
    linear_flops = layers * 2 * L * (3.5 * d * d + 3.0 * d * mlp)
    qk_flops = layers * 2 * L * L * d
    av_flops = layers * 2 * L * L * d
    total_flops = linear_flops + qk_flops + av_flops
    peak_fp8 = 865e12
    peak_bf16 = 432e12
    mme_lower_s = (
        linear_flops / peak_fp8
        + qk_flops / peak_bf16
        + av_flops / (peak_fp8 if av_fp8 else peak_bf16)
    )
    weight_bytes = layers * (3.5 * d * d + 3.0 * d * mlp)  # FP8 = 1 B/param
    return {
        "L": L,
        "img_tokens": img_tokens,
        "linear_TFLOP": round(linear_flops / 1e12, 3),
        "qk_TFLOP": round(qk_flops / 1e12, 3),
        "av_TFLOP": round(av_flops / 1e12, 3),
        "total_TFLOP": round(total_flops / 1e12, 3),
        "linear_pct_flops": round(100.0 * linear_flops / total_flops, 2),
        "weight_bytes_GB": round(weight_bytes / 1e9, 3),
        "achieved_TFLOPS": round((total_flops / step_s) / 1e12, 2) if step_s > 0 else 0.0,
        "mme_lower_bound_ms": round(mme_lower_s * 1000.0, 3),
        "mme_weighted_util_pct": round(100.0 * mme_lower_s / step_s, 2) if step_s > 0 else 0.0,
    }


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


def analyze_native_events(tag_dir: Path, plain_s: float, L: int, img_tokens: int) -> dict:
    prof_path = tag_dir / "profiler.json"
    factor = 0.0
    if prof_path.is_file():
        cfg = json.loads(prof_path.read_text())
        hw = next((p for p in cfg.get("Plugins", []) if p["name"] == "HwTrace"), None)
        if hw is not None:
            bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
            factor = ((bmon["capture_window"]["value"] + 1) / (bmon["bandwidth_window"]["value"] + 1)) * 128.0

    ports = collections.defaultdict(lambda: {"bytes": 0.0, "samples": 0, "rounding_env": 0.0})
    engines = {}
    starts = collections.defaultdict(list)
    engine_intervals = collections.defaultdict(list)
    op_intervals = collections.defaultdict(list)
    recipes = []

    for line in (tag_dir / "native-events.jsonl").open():
        ev = json.loads(line)
        cat = ev.get("category", "")
        ph = ev.get("ph", "")
        if cat == "BMON" and "counter_values" in ev and factor > 0:
            p = ports[ev["name"]]
            p["samples"] += 1
            cv = ev["counter_values"]
            if cv[2] is not None:
                p["bytes"] += cv[2] * factor
            if cv[1] is not None and cv[1] > 0:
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
            parts = name.split("/")
            op_key = f"{eng}:{parts[1]}" if len(parts) >= 3 else f"{eng}:{name}"
            op_intervals[op_key].append([s, e])

    mme_u = interval_union(engine_intervals["MME"])
    tpc_u = interval_union(engine_intervals["TPC"])
    edma_u = interval_union(engine_intervals["EDMA"])
    compute_u = interval_union(mme_u + tpc_u + edma_u)
    span_us = (compute_u[-1][1] - compute_u[0][0]) if compute_u else 0.0
    mme_us = interval_dur(mme_u)
    tpc_us = interval_dur(tpc_u)
    edma_us = interval_dur(edma_u)
    ov_us = interval_dur(interval_intersection(mme_u, tpc_u))
    cov_us = interval_dur(compute_u)

    read_bytes = sum(v["bytes"] for k, v in ports.items() if "Read" in k)
    write_bytes = sum(v["bytes"] for k, v in ports.items() if "Write" in k)
    total_bytes = read_bytes + write_bytes
    eff_tbps = total_bytes / plain_s / 1e12 if plain_s > 0 else 0.0
    full_capture = plain_s < 1.30 if ports else True

    top_ops = []
    for k, ivs in op_intervals.items():
        u = interval_union(ivs)
        u_us = interval_dur(u)
        is_mme = k.startswith("MME:")
        ov = u_us if is_mme else interval_dur(interval_intersection(u, mme_u))
        top_ops.append({
            "op": k,
            "count": len(ivs),
            "union_ms": round(u_us / 1000.0, 3),
            "exclusive_of_mme_ms": round((u_us - ov) / 1000.0, 3) if not is_mme else 0.0,
        })
    top_ops.sort(key=lambda r: r["union_ms"], reverse=True)

    return {
        "device_span_ms": round(span_us / 1000.0, 3),
        "compute_covered_pct": round(100.0 * cov_us / max(1.0, span_us), 2),
        "mme_union_ms": round(mme_us / 1000.0, 3),
        "mme_active_pct": round(100.0 * mme_us / max(1.0, span_us), 2),
        "tpc_union_ms": round(tpc_us / 1000.0, 3),
        "tpc_exclusive_ms": round((tpc_us - ov_us) / 1000.0, 3),
        "tpc_exclusive_pct": round(100.0 * (tpc_us - ov_us) / max(1.0, span_us), 2),
        "mme_tpc_overlap_ms": round(ov_us / 1000.0, 3),
        "edma_union_ms": round(edma_us / 1000.0, 3),
        "gap_ms": round((span_us - cov_us) / 1000.0, 3),
        "recipe_count": len(recipes),
        "hbm_bmon": {
            "ports_seen": len(ports),
            "full_capture": full_capture,
            "read_GB": round(read_bytes / 1e9, 3),
            "write_GB": round(write_bytes / 1e9, 3),
            "total_GB": round(total_bytes / 1e9, 3),
            "effective_TBps": round(eff_tbps, 4),
            "hbm_util_pct_245": round(100.0 * eff_tbps / 2.45, 2),
            "hbm_util_pct_215": round(100.0 * eff_tbps / 2.15, 2),
        },
        "top_ops": top_ops[:30],
    }


def save_decoded_image(torch, vae_path: Path, latent: "torch.Tensor", out_path: Path) -> float:
    import comfy.model_management
    import comfy.sd
    import comfy.utils

    t0 = time.perf_counter()
    with torch.inference_mode():
        if latent.ndim == 4:
            latent = latent.unsqueeze(2)
        sd, metadata = comfy.utils.load_torch_file(str(vae_path), return_metadata=True)
        vae = comfy.sd.VAE(sd=sd, metadata=metadata)
        pixels = vae.decode(latent)
        if pixels.ndim == 5:
            pixels = pixels.reshape(-1, pixels.shape[-3], pixels.shape[-2], pixels.shape[-1])
        print(f"[vae] latent={tuple(latent.shape)} pixels={tuple(pixels.shape)}", flush=True)
        img_np = np.clip((pixels[0].detach().cpu().float().numpy() * 255.0), 0.0, 255.0).round().astype(np.uint8)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img_np).save(out_path)
        del vae, pixels
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
        gc.collect()
        torch.hpu.synchronize()
    return time.perf_counter() - t0


def prepare_profiler_env(tag_dir: Path, use_bmon: bool):
    tag_dir.mkdir(parents=True, exist_ok=True)
    if use_bmon:
        tmpl = json.loads(DEFAULT_BMON_TEMPLATE.read_text())
        cfg = json.loads(json.dumps(tmpl))
        cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tag_dir / "hw")
        cfg["GeneralSettings"]["values"]["session"]["value"] = "krea2-fp8-bmon"
        prof_json = tag_dir / "profiler.json"
        prof_json.write_text(json.dumps(cfg, indent=2))
        os.environ["HABANA_PROF_CONFIG"] = str(prof_json)
        os.environ["HABANA_PROFILE"] = "1"
    else:
        os.environ["HABANA_PROFILE"] = "profile_api_light"
        os.environ.pop("HABANA_PROF_CONFIG", None)


def run_bmon_capture(torch, dm, snap: dict, tag_dir: Path, use_bmon: bool, L: int, img_tokens: int, plain_s: float) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from moss_native_profile import NativeProfile

    tag_dir.mkdir(parents=True, exist_ok=True)
    if os.environ.get("HABANA_PROFILE") not in ("1", "profile_api_light"):
        return {"skipped": "Set HABANA_PROFILE=1 (for --bmon) or HABANA_PROFILE=profile_api_light (for --profile)"}

    with torch.inference_mode():
        x_h = snap["x"].to("hpu")
        ts_h = snap["timestep"].to("hpu")
        ctx_h = snap["context"].to("hpu")
        kw = {}
        if snap.get("prepared_context") is not None:
            kw["prepared_context"] = snap["prepared_context"].to("hpu")
        if snap.get("prepared_rope") is not None:
            kw["prepared_rope"] = {
                k: (v.to("hpu") if torch.is_tensor(v) else v)
                for k, v in snap["prepared_rope"].items()
            }
        for _ in range(2):
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, **kw)
            torch.hpu.synchronize()
        gc.collect()
        gc.disable()
        try:
            torch.hpu.synchronize()
            with NativeProfile(tag_dir):
                t0 = time.perf_counter()
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, **kw)
                torch.hpu.synchronize()
                prof_s = time.perf_counter() - t0
        finally:
            gc.enable()
    summary = analyze_native_events(tag_dir, plain_s, L, img_tokens)
    summary["profiled_ms"] = round(prof_s * 1000.0, 3)
    summary["profiler_slowdown_pct"] = round((prof_s / plain_s - 1.0) * 100.0, 2) if plain_s > 0 else 0.0
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("baseline", "phase1", "phase2", "phase3", "phase4", "strict_fp_mm"))
    parser.add_argument("--res", default="1mp", choices=tuple(RES_MAP.keys()))
    parser.add_argument("--unet", default="krea2/redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI.safetensors")
    parser.add_argument("--clip", default="qwen3vl_4b_fp8_scaled.safetensors")
    parser.add_argument("--vae", default="qwen_image_vae.safetensors")
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--comfy-root", type=Path, default=DEFAULT_COMFY_ROOT)
    parser.add_argument("--cond-cache", type=Path, default=DEFAULT_COND_CACHE)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=885409751504024)
    parser.add_argument("--cold-runs", type=int, default=1)
    parser.add_argument("--warm-runs", type=int, default=3)
    parser.add_argument("--save-image", type=Path, default=None)
    parser.add_argument("--ref-image", type=Path, default=None)
    parser.add_argument("--save-step0", type=Path, default=None)
    parser.add_argument("--ref-step0", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--bmon", action="store_true")
    parser.add_argument("--load-bench", action="store_true")
    parser.add_argument("--prompt-len-test", action="store_true")
    args = parser.parse_args()

    apply_mode_env(args.mode)
    tag_dir = (args.out_dir or Path("/tmp/krea2_audit")) / f"{args.mode}-{args.res}-{'bmon' if args.bmon else 'prof'}"
    if args.bmon:
        prepare_profiler_env(tag_dir, use_bmon=True)
    elif args.profile:
        prepare_profiler_env(tag_dir, use_bmon=False)

    torch = setup_comfy(args.comfy_root)
    import comfy.model_management
    import comfy.sample
    import comfy.sd
    from comfy.ldm.krea2 import model as krea2_mod

    width, height = RES_MAP[args.res]
    lh, lw = height // 8, width // 8
    img_tokens = ((lh + 1) // 2) * ((lw + 1) // 2)

    unet_path = args.models_root / "diffusion_models" / args.unet
    clip_path = args.models_root / "text_encoders" / args.clip
    vae_path = args.models_root / "vae" / args.vae

    pos_cond, neg_cond, encode_s = load_or_encode_cond(torch, clip_path, args.cond_cache, DEFAULT_PROMPT_TEXT)
    txtlen = int(pos_cond[0][0].shape[1])
    L = img_tokens + txtlen

    print(f"[audit] mode={args.mode} res={args.res} ({width}x{height}) img_tokens={img_tokens} txtlen={txtlen} L={L}", flush=True)
    t_load0 = time.perf_counter()
    model = comfy.sd.load_diffusion_model(str(unet_path), model_options={})
    t_cpu_load = time.perf_counter() - t_load0
    t_gpu0 = time.perf_counter()
    comfy.model_management.load_models_gpu([model])
    torch.hpu.synchronize()
    t_gpu_load = time.perf_counter() - t_gpu0
    load_s = t_cpu_load + t_gpu_load
    dm = model.model.diffusion_model

    layout_counts = collections.Counter()
    fp_mm_counts = collections.Counter()
    for m in dm.modules():
        lt = getattr(m, "layout_type", None)
        if lt is not None:
            layout_counts[lt] += 1
            fp_mm_counts[f"{lt}:fp_mm={bool(getattr(m, '_full_precision_mm', False))}"] += 1

    print(f"[load] cpu={t_cpu_load:.3f}s hpu={t_gpu_load:.3f}s total={load_s:.3f}s layouts={dict(fp_mm_counts)}", flush=True)

    # Lightly capture exact step-0 output (call_idx==1) and mid-step snapshot (call_idx==4) for replay.
    orig_fwd = krea2_mod.SingleStreamDiT._forward
    snap_state = {"capture": False, "call_idx": 0, "snap": None, "step0_out": None, "observed": []}

    def wrapped_fwd(self, x, timesteps, context, *fargs, **fkwargs):
        snap_state["call_idx"] += 1
        cap_s0 = snap_state["capture"] and snap_state["call_idx"] == 1 and snap_state["step0_out"] is None
        if snap_state["capture"] and snap_state["call_idx"] == 4:
            pr = fkwargs.get("prepared_rope")
            pc = fkwargs.get("prepared_context")
            snap_state["snap"] = {
                "x": x.detach().cpu().clone(),
                "timestep": timesteps.detach().cpu().clone(),
                "context": context.detach().cpu().clone(),
                "prepared_context": pc.detach().cpu().clone() if pc is not None else None,
                "prepared_rope": {
                    k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                    for k, v in pr.items()
                } if isinstance(pr, dict) else None,
            }
            snap_state["observed"].append({
                "x_shape": list(x.shape),
                "context_shape": list(context.shape),
                "has_prepared_context": pc is not None,
                "has_prepared_rope": pr is not None,
            })
        out = orig_fwd(self, x, timesteps, context, *fargs, **fkwargs)
        if cap_s0:
            snap_state["step0_out"] = out.detach().cpu().float().clone()
        return out

    krea2_mod.SingleStreamDiT._forward = wrapped_fwd

    latent = torch.zeros([1, 16, lh, lw], device=comfy.model_management.intermediate_device())
    latent = comfy.sample.fix_empty_latent_channels(model, latent)
    noise = comfy.sample.prepare_noise(latent, args.seed, None)

    stop_ev = threading.Event()
    tel_samples = []
    tel_thread = threading.Thread(target=sample_hl_smi, args=(stop_ev, tel_samples, 0.2), daemon=True)
    tel_thread.start()

    runs = []
    last_samples = None
    try:
        with torch.inference_mode():
            labels = [f"cold-{i}" for i in range(args.cold_runs)] + [f"warm-{i}" for i in range(args.warm_runs)]
            for idx, lbl in enumerate(labels):
                snap_state["call_idx"] = 0
                snap_state["capture"] = (idx == 0 and snap_state["snap"] is None)
                torch.hpu.synchronize()
                t0 = time.perf_counter()
                samples = comfy.sample.sample(
                    model, noise, args.steps, 1.0, "euler", "simple",
                    pos_cond, neg_cond, latent,
                    denoise=1.0, disable_noise=False, start_step=None, last_step=None,
                    force_full_denoise=False, noise_mask=None, callback=None,
                    disable_pbar=True, seed=args.seed,
                )
                torch.hpu.synchronize()
                dt = time.perf_counter() - t0
                nan_count = int(torch.isnan(samples.float()).sum().item())
                inf_count = int(torch.isinf(samples.float()).sum().item())
                runs.append({
                    "label": lbl,
                    "total_s": round(dt, 4),
                    "s_per_step": round(dt / args.steps, 4),
                    "nan_count": nan_count,
                    "inf_count": inf_count,
                })
                last_samples = samples.detach().cpu().clone()
                print(f"[sample] {lbl}: {dt:.4f}s ({dt/args.steps:.4f}s/it) nan={nan_count} inf={inf_count}", flush=True)
    finally:
        stop_ev.set()
        tel_thread.join(timeout=2.0)

    krea2_mod.SingleStreamDiT._forward = orig_fwd

    warm_times = [r["total_s"] for r in runs if r["label"].startswith("warm-")]
    warm_med_s = statistics.median(warm_times) if warm_times else runs[-1]["total_s"]
    step_med_s = warm_med_s / args.steps

    step0_cmp = None
    step0_out = snap_state["step0_out"]
    if step0_out is not None:
        if args.save_step0 is not None:
            args.save_step0.parent.mkdir(parents=True, exist_ok=True)
            torch.save(step0_out, args.save_step0)
            print(f"[step0] Saved {args.save_step0} shape={tuple(step0_out.shape)}", flush=True)
        if args.ref_step0 is not None and args.ref_step0.is_file():
            ref_step = torch.load(args.ref_step0, map_location="cpu", weights_only=True).float()
            diff = step0_out - ref_step
            ref_norm = float(ref_step.norm().item())
            rrmse_pct = (float(diff.norm().item()) / ref_norm * 100.0) if ref_norm > 0 else 0.0
            cos_val = float(torch.nn.functional.cosine_similarity(step0_out.flatten(), ref_step.flatten(), dim=0).item())
            step0_cmp = {
                "ref_step0": str(args.ref_step0),
                "rrmse_pct": round(rrmse_pct, 4),
                "cosine": round(cos_val, 6),
                "max_abs": round(float(diff.abs().max().item()), 6),
                "nan_count": int(torch.isnan(step0_out).sum().item()),
            }
            print(f"[step0_cmp] {step0_cmp}", flush=True)

    standalone_info = {}
    if snap_state["snap"] is not None:
        with torch.inference_mode():
            snap = snap_state["snap"]
            x_h = snap["x"].to("hpu")
            ts_h = snap["timestep"].to("hpu")
            ctx_h = snap["context"].to("hpu")
            kw = {}
            if snap.get("prepared_context") is not None:
                kw["prepared_context"] = snap["prepared_context"].to("hpu")
            if snap.get("prepared_rope") is not None:
                kw["prepared_rope"] = {
                    k: (v.to("hpu") if torch.is_tensor(v) else v)
                    for k, v in snap["prepared_rope"].items()
                }
            # 1 warmup + 3 timed single-step calls
            _ = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, **kw)
            torch.hpu.synchronize()
            st_times = []
            for _ in range(3):
                t0 = time.perf_counter()
                out_step = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, **kw)
                torch.hpu.synchronize()
                st_times.append(time.perf_counter() - t0)
            st_med_s = statistics.median(st_times)
            out_step_cpu = out_step.detach().cpu().float()
            standalone_info = {
                "samples_ms": [round(t * 1000.0, 2) for t in st_times],
                "median_ms": round(st_med_s * 1000.0, 2),
                "nan_count": int(torch.isnan(out_step_cpu).sum().item()),
                "step0_metrics": step0_cmp,
                "roofline": krea2_roofline(L, img_tokens, st_med_s, av_fp8=(args.mode in ("phase3", "phase4"))),
            }
            print(f"[standalone] median={st_med_s*1000:.2f}ms TFLOPS={standalone_info['roofline']['achieved_TFLOPS']}", flush=True)

    prompt_len_report = None
    if args.prompt_len_test and snap_state["snap"] is not None:
        snap = snap_state["snap"]
        pl_results = []
        with torch.inference_mode():
            for test_len in (128, 384, 512, 804):
                c_cpu = snap["context"]
                if c_cpu.shape[1] >= test_len:
                    c_var = c_cpu[:, :test_len].contiguous()
                else:
                    rep = (test_len + c_cpu.shape[1] - 1) // c_cpu.shape[1]
                    c_var = c_cpu.repeat(1, rep, 1)[:, :test_len].contiguous()
                c_h = c_var.to("hpu")
                x_h = snap["x"].to("hpu")
                ts_h = snap["timestep"].to("hpu")
                kw = {}
                if hasattr(dm, "preprocess_text") and args.mode in ("phase2", "phase3", "phase4", "strict_fp_mm"):
                    pc, pr = dm.preprocess_text(c_h, lh, lw, {})
                    kw["prepared_context"] = pc
                    kw["prepared_rope"] = pr
                t0 = time.perf_counter()
                out_v = dm._forward(x_h, ts_h, c_h, transformer_options={}, **kw)
                torch.hpu.synchronize()
                dt_v = time.perf_counter() - t0
                pl_results.append({
                    "txtlen": test_len,
                    "L": img_tokens + test_len,
                    "ms": round(dt_v * 1000.0, 2),
                    "finite": bool(torch.isfinite(out_v.float()).all().item()),
                })
        prompt_len_report = pl_results
        print(f"[prompt_len_test] {pl_results}", flush=True)

    hw_profile = None
    if (args.profile or args.bmon) and snap_state["snap"] is not None:
        plain_s = (standalone_info.get("median_ms", step_med_s * 1000.0)) / 1000.0
        hw_profile = run_bmon_capture(torch, dm, snap_state["snap"], tag_dir, args.bmon, L, img_tokens, plain_s)
        print(f"[hw_profile] span={hw_profile.get('device_span_ms')}ms mme={hw_profile.get('mme_active_pct')}% bmon={hw_profile.get('hbm_bmon')}", flush=True)

    mem = torch.hpu.memory_stats()
    mem_gib = {
        "InUse": round(mem["InUse"] / 1024**3, 3),
        "MaxInUse": round(mem["MaxInUse"] / 1024**3, 3),
        "Limit": round(mem["Limit"] / 1024**3, 3),
    }

    # Clean DiT teardown before VAE decode so VRAM stays clean.
    # Note: comfy.sample.sample() already runs inner_model.process_latent_out().
    del dm, model, noise, latent
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    torch._dynamo.reset()
    gc.collect()
    torch.hpu.synchronize()

    vae_s = None
    img_cmp = None
    if args.save_image is not None and last_samples is not None:
        vae_s = round(save_decoded_image(torch, vae_path, last_samples, args.save_image), 4)
        print(f"[vae] Saved {args.save_image} in {vae_s:.3f}s", flush=True)
        if args.ref_image is not None and args.ref_image.is_file():
            img_cmp = image_metrics(args.save_image, args.ref_image)
            print(f"[image_cmp] {img_cmp}", flush=True)

    report = {
        "mode": args.mode,
        "res": args.res,
        "width": width,
        "height": height,
        "unet": args.unet,
        "img_tokens": img_tokens,
        "txtlen": txtlen,
        "L": L,
        "steps": args.steps,
        "seed": args.seed,
        "encode_s": round(encode_s, 4),
        "load": {
            "cpu_s": round(t_cpu_load, 4),
            "hpu_s": round(t_gpu_load, 4),
            "total_s": round(load_s, 4),
        },
        "layouts": dict(fp_mm_counts),
        "observed_forwards": snap_state["observed"],
        "ksampler_runs": runs,
        "warm_median_s": round(warm_med_s, 4),
        "warm_s_per_step": round(step_med_s, 4),
        "roofline_from_ksampler": krea2_roofline(L, img_tokens, step_med_s, av_fp8=(args.mode in ("phase3", "phase4"))),
        "standalone": standalone_info,
        "prompt_len_test": prompt_len_report,
        "hw_profile": hw_profile,
        "memory_gib": mem_gib,
        "telemetry": summarize_telemetry(tel_samples),
        "vae_decode_s": vae_s,
        "saved_image": str(args.save_image) if args.save_image else None,
        "image_metrics": img_cmp,
    }
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"[report] Wrote {args.out_json}", flush=True)
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
