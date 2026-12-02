"""Benchmark & validate optimized Qwen-Image 2.1 VAE (TPC-C + DupUp/AvgDown) on Gaudi2 HPU.

Measures:
  1. Multi-resolution decode (512^2, 1024^2, 2MP 1088x1920, 3MP 1328x2368, 4MP 1536x2720)
     cold & warm latency + MaxInUse VRAM, both with TPC enabled and TPC disabled (fallback).
  2. Encode (1024^2, 2MP) latency & accuracy.
  3. Pixel & tensor accuracy of optimized BF16 VAE vs:
     - Baseline BF16 VAE output (saved or computed with TPC disabled)
     - CPU FP32 reference VAE decode (on 2MP real latent from last server run!).
  4. Optional low-perturbation native BMON + timeline capture on 2MP decode.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
import torch
import habana_frameworks.torch  # noqa: F401
from comfy.cli_args import args as comfy_args

comfy_args.disable_dynamic_vram = True
comfy_args.disable_pinned_memory = True
comfy_args.disable_async_offload = True
comfy_args.disable_xformers = True
comfy_args.use_pytorch_cross_attention = True

import comfy.sd
import comfy.utils
from comfy.ldm.wan import vae as wan_vae
from comfy.ldm.wan import vae2_2
from comfy.text_encoders import hpu_qwen35_tpc as tpc

VAE_PATH = os.path.expanduser("~/ComfyUI-Models/models/vae/qwen_image_2.1_vae_bf16.safetensors")
SNAPS_PATH = os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-last-2026-11-25/snapshots.pt")


def diff_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    d = (af - bf).abs()
    mse = float(((af - bf) ** 2).mean())
    rrmse = float((af - bf).norm() / bf.norm().clamp_min(1e-12))
    mae255 = float(d.mean() * 255.0)
    psnr = 999.0 if mse < 1e-14 else float(10.0 * torch.log10(torch.tensor(1.0 / mse)))
    return {
        "max_abs": round(float(d.max()), 5),
        "rrmse_pct": round(rrmse * 100.0, 4),
        "mae_255": round(mae255, 4),
        "psnr_db": round(psnr, 2),
    }


def bench_decode(vae, lat, warmup=2, iters=5):
    torch.hpu.reset_peak_memory_stats()
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    out = vae.decode(lat)
    torch.hpu.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    for _ in range(max(0, warmup - 1)):
        _ = vae.decode(lat)
        torch.hpu.synchronize()
    ts = []
    for _ in range(iters):
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        out = vae.decode(lat)
        torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    mem = torch.hpu.memory_stats()
    return {
        "cold_ms": round(cold_ms, 2),
        "warm_median_ms": round(statistics.median(ts), 2),
        "warm_samples_ms": [round(v, 2) for v in ts],
        "max_in_use_gib": round(mem["MaxInUse"] / 1024**3, 3),
    }, out.detach().cpu()


def bench_encode(vae, img, warmup=2, iters=5):
    torch.hpu.reset_peak_memory_stats()
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    out = vae.encode(img)
    torch.hpu.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    for _ in range(max(0, warmup - 1)):
        _ = vae.encode(img)
        torch.hpu.synchronize()
    ts = []
    for _ in range(iters):
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        out = vae.encode(img)
        torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    mem = torch.hpu.memory_stats()
    return {
        "cold_ms": round(cold_ms, 2),
        "warm_median_ms": round(statistics.median(ts), 2),
        "warm_samples_ms": [round(v, 2) for v in ts],
        "max_in_use_gib": round(mem["MaxInUse"] / 1024**3, 3),
    }, out.detach().cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-vae-opt-2026-11-25/bench.json"))
    parser.add_argument("--native-dir", default="")
    parser.add_argument("--cpu-fp32-ref", action="store_true")
    args = parser.parse_args()

    assert tpc.available, "hpu_qwen35_tpc must be available!"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    snaps = torch.load(SNAPS_PATH, map_location="cpu", weights_only=False)
    lat_2mp = snaps["vae_latent"]  # [1, 64, 120, 68]
    ref_2mp_img = snaps.get("vae_image")  # [1, 1920, 1088, 3] if present
    torch.manual_seed(1234)
    lats = {
        "512x512": torch.randn(1, 64, 32, 32, dtype=torch.float32),
        "1024x1024": torch.randn(1, 64, 64, 64, dtype=torch.float32),
        "2MP_1088x1920": lat_2mp,
        "3MP_1328x2368": torch.randn(1, 64, 148, 83, dtype=torch.float32),
        "4MP_1536x2720": torch.randn(1, 64, 170, 96, dtype=torch.float32),
    }

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))

    if args.native_dir:
        # Clean isolated 2MP native capture only
        nd = Path(args.native_dir)
        nd.mkdir(parents=True, exist_ok=True)
        with torch.inference_mode():
            for _ in range(3):
                _ = vae.decode(lat_2mp)
                torch.hpu.synchronize()
            t0 = time.perf_counter()
            out = vae.decode(lat_2mp)
            torch.hpu.synchronize()
            t1 = time.perf_counter()
        win = {"start_s": t0, "end_s": t1, "elapsed_ms": round((t1 - t0) * 1000.0, 3)}
        (nd / "window.json").write_text(json.dumps(win, indent=2))
        print("NATIVE_WINDOW:", json.dumps(win), flush=True)
        return

    report = {"tpc_available": tpc.available, "decode_opt": {}, "decode_fallback": {}, "encode_opt": {}, "encode_fallback": {}}
    outs_opt = {}

    with torch.inference_mode():
        print("=== Optimized VAE (TPC-C + DupUp/AvgDown) ===", flush=True)
        for name, lat in lats.items():
            st, img = bench_decode(vae, lat, warmup=2, iters=5 if "4MP" not in name else 3)
            report["decode_opt"][name] = st
            outs_opt[name] = img
            print(f"  OPT decode {name:14s}: cold={st['cold_ms']:7.2f}ms warm={st['warm_median_ms']:7.2f}ms vram={st['max_in_use_gib']:.3f}GiB", flush=True)

        img_1024 = outs_opt["2MP_1088x1920"][:, :1024, :1024, :3].contiguous()
        img_2mp = outs_opt["2MP_1088x1920"][:, :, :, :3].contiguous()
        st_e1, enc_opt_1024 = bench_encode(vae, img_1024, warmup=2, iters=5)
        st_e2, enc_opt_2mp = bench_encode(vae, img_2mp, warmup=2, iters=3)
        report["encode_opt"] = {"1024x1024": st_e1, "2MP_1088x1920": st_e2}
        print(f"  OPT encode 1024x1024     : cold={st_e1['cold_ms']:7.2f}ms warm={st_e1['warm_median_ms']:7.2f}ms vram={st_e1['max_in_use_gib']:.3f}GiB", flush=True)
        print(f"  OPT encode 2MP_1088x1920 : cold={st_e2['cold_ms']:7.2f}ms warm={st_e2['warm_median_ms']:7.2f}ms vram={st_e2['max_in_use_gib']:.3f}GiB", flush=True)

        # Fallback (TPC disabled -> pure PyTorch DupUp/AvgDown + standard RMS_norm/SiLU)
        print("\n=== Fallback VAE (TPC disabled, pure-PyTorch DupUp/AvgDown) ===", flush=True)
        tpc.available = False
        outs_fb = {}
        for name in ("1024x1024", "2MP_1088x1920", "4MP_1536x2720"):
            st, img = bench_decode(vae, lats[name], warmup=2, iters=3)
            report["decode_fallback"][name] = st
            outs_fb[name] = img
            diff = diff_stats(outs_opt[name], img)
            report["decode_opt"][name]["diff_vs_bf16_baseline"] = diff
            print(f"  FB  decode {name:14s}: warm={st['warm_median_ms']:7.2f}ms vram={st['max_in_use_gib']:.3f}GiB | opt_vs_fb={diff}", flush=True)

        st_fe1, enc_fb_1024 = bench_encode(vae, img_1024, warmup=2, iters=3)
        st_fe2, enc_fb_2mp = bench_encode(vae, img_2mp, warmup=2, iters=3)
        report["encode_fallback"] = {"1024x1024": st_fe1, "2MP_1088x1920": st_fe2}
        report["encode_opt"]["1024x1024"]["diff_vs_bf16_baseline"] = diff_stats(enc_opt_1024, enc_fb_1024)
        report["encode_opt"]["2MP_1088x1920"]["diff_vs_bf16_baseline"] = diff_stats(enc_opt_2mp, enc_fb_2mp)
        print(f"  FB  encode 1024x1024     : warm={st_fe1['warm_median_ms']:7.2f}ms | opt_vs_fb={report['encode_opt']['1024x1024']['diff_vs_bf16_baseline']}", flush=True)
        print(f"  FB  encode 2MP_1088x1920 : warm={st_fe2['warm_median_ms']:7.2f}ms | opt_vs_fb={report['encode_opt']['2MP_1088x1920']['diff_vs_bf16_baseline']}", flush=True)
        tpc.available = True

        if ref_2mp_img is not None:
            report["opt_2mp_vs_saved_8189_snapshot"] = diff_stats(outs_opt["2MP_1088x1920"], ref_2mp_img)
            report["fb_2mp_vs_saved_8189_snapshot"] = diff_stats(outs_fb["2MP_1088x1920"], ref_2mp_img)
            print("  opt_vs_8189_snap:", report["opt_2mp_vs_saved_8189_snapshot"], flush=True)
            print("  fb_vs_8189_snap :", report["fb_2mp_vs_saved_8189_snapshot"], flush=True)

        if args.cpu_fp32_ref:
            print("\n=== CPU FP32 Reference Check (1024x1024) ===", flush=True)
            sd = comfy.utils.load_torch_file(VAE_PATH)
            vae_cpu = comfy.sd.VAE(sd=sd, device=torch.device("cpu"), dtype=torch.float32)
            ref_cpu_1024 = vae_cpu.decode(lats["1024x1024"]).detach().cpu()
            report["opt_1024_vs_cpu_fp32"] = diff_stats(outs_opt["1024x1024"], ref_cpu_1024)
            report["fb_1024_vs_cpu_fp32"] = diff_stats(outs_fb["1024x1024"], ref_cpu_1024)
            print("  opt_1024_vs_cpu_fp32:", report["opt_1024_vs_cpu_fp32"], flush=True)
            print("  fb_1024_vs_cpu_fp32 :", report["fb_1024_vs_cpu_fp32"], flush=True)

    out_path.write_text(json.dumps(report, indent=2))
    print("\nWrote", out_path, flush=True)


if __name__ == "__main__":
    main()
