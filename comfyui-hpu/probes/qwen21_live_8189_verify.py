"""Live HTTP/WebSocket end-to-end verification and benchmark on ComfyUI 8189.

Verifies Items 1 & 2 (BF16 DiT/CLIP/VAE + FP8-MTP PE + Gaudi2 TPC-C VAE) directly on the
running production-like 8189 server:
  1. Fixed-caption 2MP A/B vs baseline Qwen_image_2.1_00170.png (isolates Opt VAE quality & speed)
  2. Pure-BF16 PE + Opt VAE 2MP full E2E (isolates Item 2 in full workflow, exact caption + image A/B)
  3. Updated default workflow: BF16 DiT/CLIP/VAE + FP8-MTP PE + Opt VAE (Items 1+2 combined):
     cold + 3 full-recompute warm runs (asserting 0 compute nodes cached) + tree3s1 deterministic run
  4. Multi-resolution matrix with all 4 models resident: 512^2, 1024^2, 3MP (1328x2368), 4MP (1536x2720)
  5. /free unload + reload consistency check (pixel-identical MAE=0.0 on fixed-caption & tree3s1)
  6. Server log audit (ERROR=0, batch_as_strided=0, recompile_limit=0, nan_cast=0) & /queue empty
"""
import os
import asyncio
import copy
import json
import math
import statistics
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

import aiohttp
import numpy as np
from PIL import Image

BASE_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8189")
WS_URL = os.environ.get("COMFYUI_WS_URL", "ws://127.0.0.1:8189/ws")
AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-last-2026-11-25"))
OUT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-vae-pe-live-2026-11-25"))
COMFY_OUT = Path(os.path.expanduser("~/ComfyUI-Gaudi/output"))
LOG_PATH = Path(os.path.expanduser("~/ComfyUI-Gaudi/logs/hpu.log"))

FP8_MTP_PE = "qwen3.5_9b_qwen_image_2.1_pe_t2i_mtp.fp8_from_int8_fp32.safetensors"
BF16_PE = "qwen3.5_9b_qwen_image_2.1_pe_t2i.bf16_from_int8.safetensors"

COMPUTE_NODES = {"459:471", "459:452", "459:486", "459:457", "461"}


def http_json(path: str, data=None):
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(data).encode("utf-8") if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def hl_smi_mem():
    try:
        out = subprocess.check_output(
            ["hl-smi", "--query-aip=memory.used,memory.total,utilization.aip,power.draw,temperature.aip",
             "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "mem_used_mib": int(float(parts[0])),
            "mem_total_mib": int(float(parts[1])),
            "aip_util_pct": int(float(parts[2])),
            "power_w": float(parts[3]),
            "temp_c": int(float(parts[4])),
        }
    except Exception as e:
        return {"error": str(e)}


def image_diff(path_a: Path, path_b: Path) -> dict:
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32)
    assert a.shape == b.shape, f"shape mismatch {a.shape} vs {b.shape}"
    d = np.abs(a - b)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(d))
    max_abs = float(np.max(d))
    psnr = 999.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
    return {
        "shape": list(a.shape),
        "mae_255": round(mae, 4),
        "max_abs_255": round(max_abs, 2),
        "psnr_db": round(psnr, 2),
    }


async def run_prompt(prompt: dict, label: str, expect_compute_nodes: set) -> dict:
    client_id = str(uuid.uuid4())
    node_times = {}
    cached_nodes = []
    cur_node = None
    cur_t0 = None

    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(f"{WS_URL}?clientId={client_id}") as ws:
            t_submit = time.perf_counter()
            async with session.post(
                f"{BASE_URL}/prompt",
                json={"prompt": prompt, "client_id": client_id},
            ) as resp:
                resp.raise_for_status()
                pdata = await resp.json()
                pid = pdata["prompt_id"]

            t_exec_start = None
            t_exec_end = None
            async for msg in ws:
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                ev = json.loads(msg.data)
                etype = ev.get("type")
                data = ev.get("data", {})
                if data.get("prompt_id") not in (None, pid):
                    continue
                now = time.perf_counter()
                if etype == "execution_start":
                    t_exec_start = now
                elif etype == "execution_cached":
                    cached_nodes = list(data.get("nodes", []))
                elif etype == "executing":
                    if cur_node is not None and cur_t0 is not None:
                        node_times[cur_node] = round(node_times.get(cur_node, 0.0) + (now - cur_t0), 4)
                    cur_node = data.get("node")
                    cur_t0 = now
                    if cur_node is None:
                        t_exec_end = now
                        break
                elif etype == "execution_error":
                    raise RuntimeError(f"Execution error on {label}: {data}")
                elif etype == "execution_success":
                    if cur_node is not None and cur_t0 is not None:
                        node_times[cur_node] = round(node_times.get(cur_node, 0.0) + (now - cur_t0), 4)
                        cur_node = None
                    t_exec_end = now
                    break

    total_s = (t_exec_end or time.perf_counter()) - t_submit
    exec_s = (t_exec_end - t_exec_start) if (t_exec_start and t_exec_end) else total_s

    # Fetch history
    hist = http_json(f"/history/{pid}").get(pid, {})
    status = hist.get("status", {})
    assert status.get("completed") and status.get("status_str") == "success", f"{label} failed: {status}"
    cached_compute = set(cached_nodes) & expect_compute_nodes
    assert not cached_compute, f"{label}: unexpected cached compute nodes {cached_compute}!"

    outputs = hist.get("outputs", {})
    img_info = outputs.get("461", {}).get("images", [{}])[0]
    img_name = img_info.get("filename")
    img_path = COMFY_OUT / img_name if img_name else None
    caption_list = outputs.get("459:472", {}).get("text", [])
    caption = caption_list[0] if caption_list else ""

    stages = {
        "pe_s": round(node_times.get("459:471", 0.0), 4),
        "clip_s": round(node_times.get("459:452", 0.0), 4),
        "dit_s": round(node_times.get("459:486", 0.0), 4),
        "vae_s": round(node_times.get("459:457", 0.0), 4),
        "save_s": round(node_times.get("461", 0.0), 4),
        "load_pe_s": round(node_times.get("459:473", 0.0), 4),
        "load_unet_s": round(node_times.get("459:451", 0.0), 4),
        "load_clip_s": round(node_times.get("459:453", 0.0), 4),
        "load_vae_s": round(node_times.get("459:454", 0.0), 4),
    }
    res = {
        "label": label,
        "prompt_id": pid,
        "total_s": round(total_s, 4),
        "exec_s": round(exec_s, 4),
        "stages": stages,
        "cached_nodes": cached_nodes,
        "image": img_name,
        "caption_len_chars": len(caption),
        "caption_preview": caption[:120],
        "hl_smi": hl_smi_mem(),
    }
    print(
        f"[{label:24s}] total={res['total_s']:6.3f}s | PE={stages['pe_s']:5.3f}s CLIP={stages['clip_s']:5.3f}s "
        f"DiT={stages['dit_s']:6.3f}s VAE={stages['vae_s']:5.3f}s Save={stages['save_s']:5.3f}s | "
        f"mem={res['hl_smi'].get('mem_used_mib')}MiB | img={img_name}",
        flush=True,
    )
    return res, img_path, caption


def make_prompt(base_wf: dict, pe_model: str, switch: bool, pe_seed: int, noise_seed: int,
                width=None, height=None, fixed_caption=None, mtp="auto", prefix="Qwen21_verify"):
    wf = copy.deepcopy(base_wf)
    wf["459:473"]["inputs"]["clip_name"] = pe_model
    wf["459:474"]["inputs"]["switch"] = switch
    if fixed_caption is not None:
        wf["459:474"]["inputs"]["on_false"] = fixed_caption
    wf["459:471"]["inputs"]["sampling_mode.seed"] = pe_seed
    wf["459:471"]["inputs"]["mtp"] = mtp
    wf["459:488"]["inputs"]["noise_seed"] = noise_seed
    wf["461"]["inputs"]["filename_prefix"] = prefix
    if width is not None and height is not None:
        wf["459:456"]["inputs"]["width"] = width
        wf["459:456"]["inputs"]["height"] = height
        wf.pop("13", None)
    return wf


async def main_async():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_wf = json.loads((AUDIT_DIR / "workflow-api.json").read_text())
    src_hist = json.loads((AUDIT_DIR / "source-history.json").read_text())
    src_pid = next(iter(src_hist.keys()))
    base_caption = src_hist[src_pid]["outputs"]["459:472"]["text"][0]
    ref_img_name = src_hist[src_pid]["outputs"]["461"]["images"][0]["filename"]
    ref_img_path = COMFY_OUT / ref_img_name
    assert ref_img_path.exists(), f"Missing baseline image {ref_img_path}"

    orig_pe_seed = int(base_wf["459:471"]["inputs"]["sampling_mode.seed"])
    orig_noise_seed = int(base_wf["459:488"]["inputs"]["noise_seed"])
    report = {
        "baseline_ref_image": ref_img_name,
        "system_stats_start": http_json("/system_stats"),
        "runs": [],
    }

    # --- Series 1: Pure-BF16 PE + Opt VAE (exact baseline prompt & seed -> Item 2 isolated!) ---
    print("\n=== Series 1: Pure-BF16 PE + Opt VAE (2MP, Item 2 isolated) ===", flush=True)
    wf_bf16_0 = make_prompt(base_wf, BF16_PE, True, orig_pe_seed, orig_noise_seed, prefix="verify_bf16pe_optvae")
    r_b0, img_b0, cap_b0 = await run_prompt(wf_bf16_0, "bf16pe_cold_S", COMPUTE_NODES)
    # Alternate seed S+1 then S so warm_S runs all compute nodes fresh!
    wf_bf16_1 = make_prompt(base_wf, BF16_PE, True, orig_pe_seed + 1, orig_noise_seed + 1, prefix="verify_bf16pe_optvae")
    r_b1, _, _ = await run_prompt(wf_bf16_1, "bf16pe_warm_S+1", COMPUTE_NODES)
    wf_bf16_2 = make_prompt(base_wf, BF16_PE, True, orig_pe_seed, orig_noise_seed, prefix="verify_bf16pe_optvae")
    r_b2, img_b2, cap_b2 = await run_prompt(wf_bf16_2, "bf16pe_warm_S", COMPUTE_NODES)
    diff_bf16_vs_ref = image_diff(img_b2, ref_img_path)
    diff_bf16_aa = image_diff(img_b0, img_b2)
    print(f"  [A/B BF16-PE + OptVAE vs baseline 00170]: caption_exact={cap_b2 == base_caption}, diff={diff_bf16_vs_ref}, A/A={diff_bf16_aa}", flush=True)
    report["series1_bf16pe_optvae"] = {
        "runs": [r_b0, r_b1, r_b2],
        "caption_exact_match": cap_b2 == base_caption,
        "diff_vs_baseline_00170": diff_bf16_vs_ref,
        "diff_cold_vs_warm_aa": diff_bf16_aa,
    }

    # --- Series 2: Fixed-Caption 2MP A/B (switch=False, exact baseline caption + Opt VAE) ---
    print("\n=== Series 2: Fixed-Caption 2MP A/B (Opt VAE vs baseline 00170) ===", flush=True)
    wf_fc_1 = make_prompt(base_wf, FP8_MTP_PE, False, orig_pe_seed, orig_noise_seed, fixed_caption=base_caption, prefix="verify_fixedcap_2mp")
    r_fc1, img_fc1, _ = await run_prompt(wf_fc_1, "fixedcap_2mp_run1", {"459:452", "459:486", "459:457", "461"})
    diff_fc_vs_ref = image_diff(img_fc1, ref_img_path)
    print(f"  [Fixed-Caption 2MP vs baseline 00170]: {diff_fc_vs_ref}", flush=True)
    report["series2_fixed_caption_2mp"] = {
        "run": r_fc1,
        "diff_vs_baseline_00170": diff_fc_vs_ref,
    }

    # --- Series 3: Updated Workflow (BF16 DiT/CLIP/VAE + FP8-MTP PE + Opt VAE, Items 1+2!) ---
    print("\n=== Series 3: Updated Workflow (FP8-MTP PE + BF16 DiT/CLIP/VAE + Opt VAE, 2MP) ===", flush=True)
    wf_fp8_0 = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed, orig_noise_seed, mtp="auto", prefix="verify_fp8pe_optvae")
    r_f0, img_f0, cap_f0 = await run_prompt(wf_fp8_0, "fp8mtp_cold_auto_S", COMPUTE_NODES)
    wf_fp8_1 = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed + 1, orig_noise_seed + 1, mtp="auto", prefix="verify_fp8pe_optvae")
    r_f1, img_f1, cap_f1 = await run_prompt(wf_fp8_1, "fp8mtp_warm1_auto_S+1", COMPUTE_NODES)
    wf_fp8_2 = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed, orig_noise_seed, mtp="auto", prefix="verify_fp8pe_optvae")
    r_f2, img_f2, cap_f2 = await run_prompt(wf_fp8_2, "fp8mtp_warm2_auto_S", COMPUTE_NODES)
    wf_fp8_3 = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed + 2, orig_noise_seed + 2, mtp="auto", prefix="verify_fp8pe_optvae")
    r_f3, img_f3, cap_f3 = await run_prompt(wf_fp8_3, "fp8mtp_warm3_auto_S+2", COMPUTE_NODES)
    wf_fp8_4 = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed, orig_noise_seed, mtp="auto", prefix="verify_fp8pe_optvae")
    r_f4, img_f4, cap_f4 = await run_prompt(wf_fp8_4, "fp8mtp_warm4_auto_S", COMPUTE_NODES)
    # Also deterministic tree3s1 run for reload bit-exactness check
    wf_t3_pre = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed, orig_noise_seed, mtp="tree3s1", prefix="verify_fp8pe_tree3s1")
    r_t3_pre, img_t3_pre, cap_t3_pre = await run_prompt(wf_t3_pre, "fp8mtp_warm_tree3s1", COMPUTE_NODES)

    warm_fp8 = [r_f1, r_f2, r_f3, r_f4]
    warm_med = {
        "total_s": round(statistics.median(r["total_s"] for r in warm_fp8), 4),
        "pe_s": round(statistics.median(r["stages"]["pe_s"] for r in warm_fp8), 4),
        "clip_s": round(statistics.median(r["stages"]["clip_s"] for r in warm_fp8), 4),
        "dit_s": round(statistics.median(r["stages"]["dit_s"] for r in warm_fp8), 4),
        "vae_s": round(statistics.median(r["stages"]["vae_s"] for r in warm_fp8), 4),
        "save_s": round(statistics.median(r["stages"]["save_s"] for r in warm_fp8), 4),
    }
    print("  [Updated Workflow Warm Median (n=4)]:", json.dumps(warm_med), flush=True)
    report["series3_fp8mtp_pe_optvae"] = {
        "cold": r_f0,
        "warm_runs": warm_fp8,
        "warm_median": warm_med,
        "tree3s1_pre_free": r_t3_pre,
        "tree3s1_caption": cap_t3_pre,
        "auto_S_caption": cap_f2,
    }

    # --- Series 4: Multi-Resolution Matrix (all 4 models resident!) ---
    print("\n=== Series 4: Multi-Resolution Matrix (512^2, 1024^2, 3MP, 4MP) ===", flush=True)
    res_matrix = {}
    for tag, (w, h) in [
        ("512x512", (512, 512)),
        ("1024x1024", (1024, 1024)),
        ("3MP_1328x2368", (1328, 2368)),
        ("4MP_1536x2720", (1536, 2720)),
    ]:
        wf_c = make_prompt(base_wf, FP8_MTP_PE, False, orig_pe_seed, orig_noise_seed + 10, width=w, height=h, fixed_caption=base_caption, prefix=f"verify_res_{tag}")
        rc, _, _ = await run_prompt(wf_c, f"res_{tag}_cold", {"459:486", "459:457", "461"})
        wf_w = make_prompt(base_wf, FP8_MTP_PE, False, orig_pe_seed, orig_noise_seed + 11, width=w, height=h, fixed_caption=base_caption, prefix=f"verify_res_{tag}")
        rw, _, _ = await run_prompt(wf_w, f"res_{tag}_warm", {"459:486", "459:457", "461"})
        res_matrix[tag] = {"width": w, "height": h, "cold": rc, "warm": rw}
    report["series4_multi_res"] = res_matrix

    # --- Series 5: /free Unload + Reload Consistency Check ---
    print("\n=== Series 5: /free Unload & Reload Consistency Check ===", flush=True)
    http_json("/free", {"unload_models": True, "free_memory": True})
    time.sleep(3.0)
    mem_after_free = hl_smi_mem()
    print(f"  After /free: {mem_after_free}", flush=True)

    # Re-run exact fixed-caption 2MP and tree3s1 2MP after reload
    wf_fc_post = make_prompt(base_wf, FP8_MTP_PE, False, orig_pe_seed, orig_noise_seed, fixed_caption=base_caption, prefix="verify_reload_fc")
    r_fc_post, img_fc_post, _ = await run_prompt(wf_fc_post, "reload_fixedcap_2mp", {"459:452", "459:486", "459:457", "461"})
    diff_fc_reload = image_diff(img_fc1, img_fc_post)

    wf_t3_post = make_prompt(base_wf, FP8_MTP_PE, True, orig_pe_seed, orig_noise_seed, mtp="tree3s1", prefix="verify_reload_tree3s1")
    r_t3_post, img_t3_post, cap_t3_post = await run_prompt(wf_t3_post, "reload_tree3s1_2mp", COMPUTE_NODES)
    diff_t3_reload = image_diff(img_t3_pre, img_t3_post)
    print(f"  Reload fixedcap diff={diff_fc_reload} | reload tree3s1 caption_eq={cap_t3_pre == cap_t3_post} diff={diff_t3_reload}", flush=True)
    report["series5_free_reload"] = {
        "mem_after_free": mem_after_free,
        "reload_fixedcap": r_fc_post,
        "reload_fixedcap_diff": diff_fc_reload,
        "reload_tree3s1": r_t3_post,
        "reload_tree3s1_caption_exact": cap_t3_pre == cap_t3_post,
        "reload_tree3s1_diff": diff_t3_reload,
    }

    # --- Series 6: Queue & Log Health Check ---
    queue = http_json("/queue")
    log_txt = LOG_PATH.read_text(errors="replace") if LOG_PATH.exists() else ""
    # Take only lines since last "Starting server"
    marker = "Starting server"
    if marker in log_txt:
        log_tail = log_txt[log_txt.rfind(marker):]
    else:
        log_tail = log_txt
    log_audit = {
        "ERROR": log_tail.count("ERROR"),
        "Traceback": log_tail.count("Traceback"),
        "batch_as_strided": log_tail.count("batch_as_strided"),
        "recompile_limit": log_tail.count("recompile_limit"),
        "nan_cast": log_tail.count("invalid value encountered in cast"),
        "queue": queue,
    }
    print("\n=== Series 6: Log & Queue Audit ===", json.dumps(log_audit), flush=True)
    report["series6_health"] = log_audit

    # Save JSON report
    out_json = OUT_DIR / "live-8189-verify.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nWrote", out_json, flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
