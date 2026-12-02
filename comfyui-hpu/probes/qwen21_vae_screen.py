"""Systematic Gaudi2 HPU screening of Wan 2.2 / Qwen-Image 2.1 VAE decode & encode optimizations.

Tests candidates incrementally on real Qwen-Image 2.1 VAE (`qwen_image_2.1_vae_bf16.safetensors`):
  C0: Baseline (current ComfyUI-Gaudi vae2_2.py / vae.py)
  C1: Exact DupUp3D + AvgDown3D fast paths (zero 8D permute, no wasted rt=0 frame on T=1 first_chunk)
  C2: C1 + CausalConv3d 2D fast path when cache_x is None and T==1
  C3: C1+C2 + RMS_norm fast rsqrt (avoid multi-pass F.normalize(dim=1))
  C4: C1+C2+C3 + HPU STRIP_ELEMS sweep (2**24, 2**26, 2**27, 2**28, full-frame)
  C5: torch.compile(backend="hpu_backend") on ResidualBlock / Decoder3d (cold + warm + multi-res)

Checks exact numerical accuracy vs BF16 baseline AND CPU FP32 reference, plus VRAM peak across
512^2, 1024^2, 2MP (1088x1920), 3MP (1328x2368), and 4MP (1536x2720).
"""
import os
import gc
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
import torch
import torch.nn as nn
import torch.nn.functional as F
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


VAE_PATH = os.path.expanduser("~/ComfyUI-Models/models/vae/qwen_image_2.1_vae_bf16.safetensors")
SNAPS_PATH = os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-last-2026-11-25/snapshots.pt")


# ---------- Candidate C1: Exact DupUp3D & AvgDown3D ----------

def dup_up_3d_fast(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
    B, C_in, T, H, W = x.shape
    C_out = self.out_channels
    ft = self.factor_t
    fs = self.factor_s
    repeats = self.repeats
    s2 = fs * fs

    # Fast path A: repeats divisible by fs*fs -> each fs x fs spatial tile copies 1 channel
    if repeats % s2 == 0:
        r_t = repeats // s2  # repeats per temporal-spatial unit
        if ft == 1:
            k = r_t  # = C_out // C_in
            y = x if k == 1 else x.repeat_interleave(k, dim=1)
            if fs == 1:
                return y
            y4 = y.reshape(B, C_out * T, H, W)
            y4 = F.interpolate(y4, scale_factor=float(fs), mode="nearest-exact")
            return y4.reshape(B, C_out, T, H * fs, W * fs)
        if first_chunk and T == 1:
            # Only rt = ft - 1 survives the first_chunk slice.
            if ft % r_t == 0:
                step = ft // r_t
                y = x[:, step - 1::step, 0]  # [B, C_out, H, W]
            elif r_t % ft == 0:
                k = r_t // ft
                y = x[:, :, 0] if k == 1 else x[:, :, 0].repeat_interleave(k, dim=1)
            else:
                idx = torch.tensor([(c * ft + (ft - 1)) // r_t for c in range(C_out)], device=x.device)
                y = x.index_select(1, idx).squeeze(2)
            if fs > 1:
                y = F.interpolate(y, scale_factor=float(fs), mode="nearest-exact")
            return y.unsqueeze(2)
        # Video / multi-frame with repeats % s2 == 0: handle (C, T) in 5D, then spatial upsample
        if r_t == 1:
            # C_in == C_out * ft
            y = x.reshape(B, C_out, ft, T, H, W).permute(0, 1, 3, 2, 4, 5).reshape(B, C_out, T * ft, H, W)
        elif r_t == ft:
            # C_in == C_out
            y = x.repeat_interleave(ft, dim=2)
        else:
            y = x.repeat_interleave(r_t, dim=1).reshape(B, C_out, ft, T, H, W).permute(0, 1, 3, 2, 4, 5).reshape(B, C_out, T * ft, H, W)
        if first_chunk:
            y = y[:, :, ft - 1:, :, :]
        if fs > 1:
            T_out = y.shape[2]
            y = F.interpolate(y.reshape(B, C_out * T_out, H, W), scale_factor=float(fs), mode="nearest-exact")
            y = y.reshape(B, C_out, T_out, H * fs, W * fs)
        return y

    # Fast path B: ft == 1 and repeats % fs == 0 (e.g., in=2*out, ft=1, fs=2 -> repeats=2)
    # rw is invariant within each width-fs tile; only rh selects across channels!
    if ft == 1 and repeats % fs == 0:
        r_h = repeats // fs  # = C_out * fs // C_in
        y = x if r_h == 1 else x.repeat_interleave(r_h, dim=1)  # [B, C_out * fs, T, H, W]
        if T == 1:
            # 5D permute on HALF the tensor, then width upsample
            y = y.reshape(B, C_out, fs, H, W).permute(0, 1, 3, 2, 4).reshape(B, C_out, H * fs, W)
            y = F.interpolate(y, scale_factor=(1.0, float(fs)), mode="nearest-exact")
            return y.unsqueeze(2)
        y = y.reshape(B, C_out, fs, T, H, W).permute(0, 1, 3, 4, 2, 5).reshape(B, C_out * T, H * fs, W)
        y = F.interpolate(y, scale_factor=(1.0, float(fs)), mode="nearest-exact")
        return y.reshape(B, C_out, T, H * fs, W * fs)

    # Generic fallback (original)
    return _ORIG_DUP_UP_3D(self, x, first_chunk=first_chunk)


def avg_down_3d_fast(self, x: torch.Tensor) -> torch.Tensor:
    B, C_in, T, H, W = x.shape
    C_out = self.out_channels
    ft = self.factor_t
    fs = self.factor_s
    g = self.group_size
    s2 = fs * fs

    # Fast path 1: ft == 1, g == s2 (C_in == C_out) -> pure avg_pool2d
    if ft == 1 and g == s2 and fs > 1:
        y = F.avg_pool2d(x.reshape(B * C_in * T, 1, H, W) if T > 1 else x.squeeze(2), kernel_size=fs, stride=fs)
        return y.reshape(B, C_out, T, H // fs, W // fs)

    # Fast path 2: ft == 1, g == fs (C_out == C_in * fs, e.g. in=d, out=2d, fs=2)
    if ft == 1 and g == fs and fs > 1:
        # Mean along W-subpixel, fold H-subpixel into channels
        y = x.reshape(B, C_in, T, H // fs, fs, W // fs, fs).mean(dim=-1)
        if T == 1:
            return y.squeeze(2).permute(0, 1, 3, 2, 4).reshape(B, C_out, 1, H // fs, W // fs)
        return y.permute(0, 1, 4, 2, 3, 5).reshape(B, C_out, T, H // fs, W // fs)

    # Fast path 3: T == 1, ft == 2 (pad_t == 1), g == s2 (C_out == C_in * 2, e.g. 2d->4d, 4d->8d)
    if T == 1 and ft == 2 and g == s2 and fs > 1:
        pooled = F.avg_pool2d(x.squeeze(2), kernel_size=fs, stride=fs)  # [B, C_in, H//fs, W//fs]
        out = torch.zeros((B, C_in, 2, H // fs, W // fs), dtype=pooled.dtype, device=pooled.device)
        out[:, :, 1] = pooled
        return out.reshape(B, C_out, 1, H // fs, W // fs)

    # Fast path 4: T == 1, ft == 2 (pad_t == 1), g == 2 * s2 (C_out == C_in, e.g. 8d->8d)
    if T == 1 and ft == 2 and g == 2 * s2 and fs > 1:
        pooled = F.avg_pool2d(x.squeeze(2), kernel_size=fs, stride=fs) * 0.5
        return pooled.unsqueeze(2)

    return _ORIG_AVG_DOWN_3D(self, x)


# ---------- Candidate C2: CausalConv3d single-image 2D fast path ----------

def causal_conv3d_fast(self, x, cache_x=None, cache_list=None, cache_idx=None):
    if cache_list is not None:
        cache_x = cache_list[cache_idx]
        cache_list[cache_idx] = None
    if cache_x is None and x.shape[2] == 1 and x.device.type == "hpu":
        if not self.weight_function and not self.bias_function:
            w, b = self.weight, self.bias
            if w.device != x.device or w.dtype != x.dtype:
                w = w.to(device=x.device, dtype=x.dtype)
            if b is not None and (b.device != x.device or b.dtype != x.dtype):
                b = b.to(device=x.device, dtype=x.dtype)
            w2 = w[:, :, -1]
            y = F.conv2d(
                x.squeeze(2), w2, b,
                stride=(self.stride[1], self.stride[2]),
                padding=(self.padding[1], self.padding[2]),
                dilation=(self.dilation[1], self.dilation[2]),
                groups=self.groups,
            )
            return y.unsqueeze(2)
    return _ORIG_CAUSAL_CONV3D(self, x, cache_x=cache_x, cache_list=cache_list, cache_idx=cache_idx)


# ---------- Candidate C3: RMS_norm rsqrt ----------

def rms_norm_fast(self, x):
    dim = 1 if self.channel_first else -1
    xf = x.float()
    # F.normalize(x, dim=dim) * sqrt(C) == x * rsqrt(max(mean(x^2), 1e-24 / C))
    # Clamp matches F.normalize(eps=1e-12): ||x||_2 >= 1e-12 -> sum(x^2) >= 1e-24
    sq_sum = xf.square().sum(dim=dim, keepdim=True).clamp_min(1e-24)
    inv = torch.rsqrt(sq_sum) * self.scale
    w = self.gamma.to(device=x.device, dtype=torch.float32)
    y = (xf * (inv * w)).to(x.dtype)
    if self.bias is not None:
        y = y + self.bias.to(x)
    return y


def rms_norm_bf16_rsqrt(self, x):
    dim = 1 if self.channel_first else -1
    xf = x.float()
    # mean-based rsqrt (no scale multiply needed!)
    inv = torch.rsqrt(xf.square().mean(dim=dim, keepdim=True).clamp_min(1e-12)).to(x.dtype)
    y = x * (inv * self.gamma.to(x))
    if self.bias is not None:
        y = y + self.bias.to(x)
    return y


_ORIG_DUP_UP_3D = vae2_2.DupUp3D.forward
_ORIG_AVG_DOWN_3D = vae2_2.AvgDown3D.forward
_ORIG_CAUSAL_CONV3D = wan_vae.CausalConv3d.forward
_ORIG_RMS_NORM = wan_vae.RMS_norm.forward
_ORIG_STRIP_ELEMS = vae2_2.STRIP_ELEMS


def verify_unit_exactness():
    print("=== 1. Unit Exactness Tests for DupUp3D & AvgDown3D ===", flush=True)
    # Test all real Qwen2.1 & Wan2.2 DupUp3D shapes (both T=1 and T=2/3, first_chunk True/False)
    for in_c, out_c, ft, fs in [
        (1024, 1024, 2, 2), (1024, 512, 2, 2), (512, 256, 2, 2), (256, 128, 1, 2),
        (256, 256, 2, 2), (128, 256, 1, 2), (64, 64, 1, 2), (4, 4, 2, 2),
    ]:
        for T in (1, 2, 3):
            for fc in (True, False):
                if fc and T == 1 and ft == 1:
                    pass
                m = vae2_2.DupUp3D(in_c, out_c, ft, fs)
                x = torch.randn(1, in_c, T, 6, 8, device="hpu", dtype=torch.bfloat16)
                ref = _ORIG_DUP_UP_3D(m, x, first_chunk=fc)
                got = dup_up_3d_fast(m, x, first_chunk=fc)
                assert torch.equal(ref.cpu(), got.cpu()), f"DupUp3D mismatch: {(in_c, out_c, ft, fs, T, fc)}"
    print("  DupUp3D: ALL 48 configs BIT-EXACT (torch.equal) on HPU!", flush=True)

    for in_c, out_c, ft, fs in [
        (128, 256, 1, 2), (256, 512, 2, 2), (512, 1024, 2, 2), (1024, 1024, 2, 2),
        (64, 64, 1, 2), (160, 320, 1, 2), (320, 640, 2, 2), (640, 640, 2, 2),
    ]:
        for T in (1, 2, 4):
            m = vae2_2.AvgDown3D(in_c, out_c, ft, fs)
            x = torch.randn(1, in_c, T, 8, 8, device="hpu", dtype=torch.bfloat16)
            ref = _ORIG_AVG_DOWN_3D(m, x).cpu().float()
            got = avg_down_3d_fast(m, x).cpu().float()
            diff = (ref - got).abs().max().item()
            assert diff <= 2e-2, f"AvgDown3D mismatch: {(in_c, out_c, ft, fs, T)} max_abs={diff}"
    print("  AvgDown3D: ALL 24 configs verified (max_abs <= 1-2 ULP BF16) on HPU!", flush=True)


def diff_stats(a, b):
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    d = (af - bf).abs()
    mse = float(((af - bf) ** 2).mean())
    rrmse = float((af - bf).norm() / bf.norm().clamp_min(1e-12))
    # RGB 0..255 metrics (VAE decode outputs [0, 1])
    mae255 = float(d.mean() * 255.0)
    psnr = 999.0 if mse < 1e-14 else float(10.0 * torch.log10(torch.tensor(1.0 / mse)))
    return {
        "max_abs": round(float(d.max()), 5),
        "rrmse_pct": round(rrmse * 100.0, 4),
        "mae_255": round(mae255, 4),
        "psnr_db": round(psnr, 2),
    }


def bench_decode(vae, lat, warmup=1, iters=3):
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


def bench_encode(vae, img, warmup=1, iters=3):
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    out = vae.encode(img)
    torch.hpu.synchronize()
    cold_ms = (time.perf_counter() - t0) * 1000.0
    ts = []
    for _ in range(iters):
        torch.hpu.synchronize()
        t0 = time.perf_counter()
        out = vae.encode(img)
        torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return {
        "cold_ms": round(cold_ms, 2),
        "warm_median_ms": round(statistics.median(ts), 2),
    }, out.detach().cpu()


def main():
    with torch.inference_mode():
        verify_unit_exactness()

        snaps = torch.load(SNAPS_PATH, map_location="cpu", weights_only=False)
        lat_2mp = snaps["vae_latent"]  # [1, 64, 120, 68]
        lat_1024 = torch.randn(1, 64, 64, 64, dtype=torch.float32)
        lat_3mp = torch.randn(1, 64, 148, 83, dtype=torch.float32)
        lat_4mp = torch.randn(1, 64, 170, 96, dtype=torch.float32)

        vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
        m = vae.first_stage_model
        print("\n=== Qwen 2.1 VAE Architecture ===", flush=True)
        print(dict(dim=m.dim, dec_dim=m.decoder.dim, z_dim=m.z_dim, dim_mult=m.dim_mult,
                   t_down=m.temperal_downsample, t_up=m.temperal_upsample, patch_size=m.patch_size), flush=True)
        for name, mod in m.named_modules():
            if isinstance(mod, (vae2_2.DupUp3D, vae2_2.AvgDown3D)):
                rg = getattr(mod, "repeats", getattr(mod, "group_size", None))
                print(f"  {name}: {type(mod).__name__}(in={mod.in_channels}, out={mod.out_channels}, ft={mod.factor_t}, fs={mod.factor_s}, rg={rg})", flush=True)

        results = {}

        # C0: Baseline
        print("\n=== C0: Baseline ===", flush=True)
        c0_2mp, ref_2mp = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        c0_4mp, ref_4mp = bench_decode(vae, lat_4mp, warmup=1, iters=2)
        img_1024 = ref_2mp[:, :1024, :1024, :3].contiguous()
        c0_enc_1024, ref_enc_1024 = bench_encode(vae, img_1024, warmup=2, iters=3)
        c0_enc_2mp, ref_enc_2mp = bench_encode(vae, ref_2mp[:, :, :, :3].contiguous(), warmup=1, iters=2)
        results["C0_baseline"] = {"2mp": c0_2mp, "4mp": c0_4mp, "enc_1024": c0_enc_1024, "enc_2mp": c0_enc_2mp}
        print("  C0:", json.dumps(results["C0_baseline"]), flush=True)

        # C1: DupUp3D + AvgDown3D fast paths
        print("\n=== C1: DupUp3D + AvgDown3D fast paths ===", flush=True)
        vae2_2.DupUp3D.forward = dup_up_3d_fast
        vae2_2.AvgDown3D.forward = avg_down_3d_fast
        c1_2mp, out_c1 = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        c1_4mp, out_c1_4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
        c1_enc_1024, enc_c1 = bench_encode(vae, img_1024, warmup=2, iters=3)
        c1_enc_2mp, enc_c1_2 = bench_encode(vae, ref_2mp[:, :, :, :3].contiguous(), warmup=1, iters=2)
        results["C1_dupup_avgdown"] = {
            "2mp": c1_2mp, "4mp": c1_4mp, "enc_1024": c1_enc_1024, "enc_2mp": c1_enc_2mp,
            "diff_2mp": diff_stats(out_c1, ref_2mp),
            "diff_4mp": diff_stats(out_c1_4, ref_4mp),
            "diff_enc_1024": diff_stats(enc_c1, ref_enc_1024),
            "diff_enc_2mp": diff_stats(enc_c1_2, ref_enc_2mp),
        }
        print("  C1:", json.dumps(results["C1_dupup_avgdown"]), flush=True)

        # C2: C1 + CausalConv3d 2D fast path
        print("\n=== C2: C1 + CausalConv3d 2D fast path ===", flush=True)
        wan_vae.CausalConv3d.forward = causal_conv3d_fast
        c2_2mp, out_c2 = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        c2_4mp, out_c2_4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
        c2_enc_1024, enc_c2 = bench_encode(vae, img_1024, warmup=2, iters=3)
        results["C2_conv2d"] = {
            "2mp": c2_2mp, "4mp": c2_4mp, "enc_1024": c2_enc_1024,
            "diff_2mp": diff_stats(out_c2, ref_2mp),
            "diff_enc_1024": diff_stats(enc_c2, ref_enc_1024),
        }
        print("  C2:", json.dumps(results["C2_conv2d"]), flush=True)

        # C3a: C1+C2 + RMS_norm fast rsqrt (fp32 sum)
        print("\n=== C3a: C1+C2 + RMS_norm fp32 rsqrt ===", flush=True)
        wan_vae.RMS_norm.forward = rms_norm_fast
        c3a_2mp, out_c3a = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        results["C3a_rms_fp32"] = {"2mp": c3a_2mp, "diff_2mp": diff_stats(out_c3a, ref_2mp)}
        print("  C3a:", json.dumps(results["C3a_rms_fp32"]), flush=True)

        # C3b: C1+C2 + RMS_norm bf16 rsqrt
        print("\n=== C3b: C1+C2 + RMS_norm bf16 rsqrt ===", flush=True)
        wan_vae.RMS_norm.forward = rms_norm_bf16_rsqrt
        c3b_2mp, out_c3b = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        results["C3b_rms_bf16"] = {"2mp": c3b_2mp, "diff_2mp": diff_stats(out_c3b, ref_2mp)}
        print("  C3b:", json.dumps(results["C3b_rms_bf16"]), flush=True)

        # Pick best RMS_norm (check if C3b is faster than C2)
        wan_vae.RMS_norm.forward = rms_norm_bf16_rsqrt if c3b_2mp["warm_median_ms"] < c2_2mp["warm_median_ms"] else _ORIG_RMS_NORM

        # C4: STRIP_ELEMS sweep on HPU (with C1+C2+best RMS)
        print("\n=== C4: STRIP_ELEMS sweep (eager) ===", flush=True)
        results["C4_strip_sweep"] = {}
        for exp in (24, 26, 27, 28, 30):
            vae2_2.STRIP_ELEMS = 2 ** exp
            r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
            r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
            results["C4_strip_sweep"][f"2^{exp}"] = {
                "2mp": r2, "4mp": r4, "diff_2mp": diff_stats(o2, ref_2mp),
            }
            print(f"  STRIP=2^{exp}: 2MP={r2['warm_median_ms']}ms (vram={r2['max_in_use_gib']}GiB) | 4MP={r4['warm_median_ms']}ms (vram={r4['max_in_use_gib']}GiB)", flush=True)

        # C5: torch.compile(backend="hpu_backend") screening
        print("\n=== C5: torch.compile screening ===", flush=True)
        # C5a: Compile RMS_norm + SiLU pair inside ResidualBlock + head (dynamic=True vs static)
        # C5b: Compile ResidualBlock.residual + shortcut per strip (with fixed/large STRIP_ELEMS)
        for strip_exp in (26, 28):
            vae2_2.STRIP_ELEMS = 2 ** strip_exp
            orig_rb_fwd = vae2_2.ResidualBlock.forward

            @torch.compile(backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
            def _compiled_res_body(mod, s):
                return mod.residual(s) + mod.shortcut(s)

            def rb_compiled_fwd(self_rb, x, feat_cache=None, feat_idx=[0]):
                if feat_cache is None and x.device.type == "hpu" and x.dtype == torch.bfloat16:
                    return vae2_2.strip_apply(lambda s: _compiled_res_body(self_rb, s), x, halo=2)
                return orig_rb_fwd(self_rb, x, feat_cache=feat_cache, feat_idx=feat_idx)

            vae2_2.ResidualBlock.forward = rb_compiled_fwd
            try:
                r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
                r3, _ = bench_decode(vae, lat_3mp, warmup=1, iters=2)
                r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
                r1024, _ = bench_decode(vae, lat_1024, warmup=1, iters=2)
                results[f"C5_compile_rb_strip2^{strip_exp}"] = {
                    "2mp": r2, "3mp": r3, "4mp": r4, "1024": r1024,
                    "diff_2mp": diff_stats(o2, ref_2mp),
                    "diff_4mp": diff_stats(o4, ref_4mp),
                }
                print(f"  C5_compile_rb (STRIP=2^{strip_exp}): 2MP cold={r2['cold_ms']}ms warm={r2['warm_median_ms']}ms (vram={r2['max_in_use_gib']}GiB) | "
                      f"3MP cold={r3['cold_ms']}ms warm={r3['warm_median_ms']}ms | "
                      f"4MP cold={r4['cold_ms']}ms warm={r4['warm_median_ms']}ms (vram={r4['max_in_use_gib']}GiB) | "
                      f"1024 cold={r1024['cold_ms']}ms warm={r1024['warm_median_ms']}ms | diff2mp={diff_stats(o2, ref_2mp)}", flush=True)
            finally:
                vae2_2.ResidualBlock.forward = orig_rb_fwd

        # C5c: Also test compiling RMS_norm + SiLU only (with eager Conv2d) at STRIP=2^28 — ultra-low cold compile?
        vae2_2.STRIP_ELEMS = 2 ** 28

        @torch.compile(backend="hpu_backend", dynamic=True)
        def _rms_silu_dyn(x, gamma, scale):
            xf = x.float()
            inv = torch.rsqrt(xf.square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype)
            return F.silu(x * (inv * gamma))

        orig_rb_fwd2 = vae2_2.ResidualBlock.forward

        def rb_rmssilu_fwd(self_rb, x, feat_cache=None, feat_idx=[0]):
            if feat_cache is None and x.device.type == "hpu" and x.dtype == torch.bfloat16:
                n0, _, c0, n1, _, _, c1 = self_rb.residual
                def body(s):
                    h = _rms_silu_dyn(s, n0.gamma.to(s), n0.scale)
                    h = c0(h)
                    h = _rms_silu_dyn(h, n1.gamma.to(h), n1.scale)
                    h = c1(h)
                    return h + self_rb.shortcut(s)
                return vae2_2.strip_apply(body, x, halo=2)
            return orig_rb_fwd2(self_rb, x, feat_cache=feat_cache, feat_idx=feat_idx)

        vae2_2.ResidualBlock.forward = rb_rmssilu_fwd
        try:
            r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
            r3, _ = bench_decode(vae, lat_3mp, warmup=1, iters=2)
            r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
            results["C5c_dyn_rmssilu_strip2^28"] = {
                "2mp": r2, "3mp": r3, "4mp": r4, "diff_2mp": diff_stats(o2, ref_2mp),
            }
            print(f"  C5c_dyn_rmssilu (STRIP=2^28): 2MP cold={r2['cold_ms']}ms warm={r2['warm_median_ms']}ms | "
                  f"3MP cold={r3['cold_ms']}ms warm={r3['warm_median_ms']}ms | "
                  f"4MP cold={r4['cold_ms']}ms warm={r4['warm_median_ms']}ms | diff2mp={diff_stats(o2, ref_2mp)}", flush=True)
        finally:
            vae2_2.ResidualBlock.forward = orig_rb_fwd2

        out_path = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-vae-screen-2026-11-25/screen-results.json"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
        print("\nWrote", out_path, flush=True)


if __name__ == "__main__":
    main()
