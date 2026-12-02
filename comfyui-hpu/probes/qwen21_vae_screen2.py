"""Clean second-round Gaudi2 HPU screening on top of bit-exact C1 (DupUp3D + AvgDown3D).

1. Native BMON + timeline capture of C1 (630 ms) to see exact remaining breakdown.
2. Screen clean candidates on top of C1 (NO broken C2 conv2d):
   - S1: RMS_norm rsqrt (fp32 / bf16) & compiled RMS_norm+SiLU
   - S2: STRIP_ELEMS sweep (2^24 .. 2^30) on clean C1
   - S3: DupUp3D fast Stage-3 (576->288, ft=1, fs=2) alternatives
   - S4: torch.compile(backend="hpu_backend") on ResidualBlock / RMS+SiLU / Up_ResidualBlock
"""
import os
import collections
import gc
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
sys.path.insert(0, os.path.expanduser("~/gaudi2/comfyui-hpu/probes"))
import torch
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
OUT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-vae-screen2-2026-11-25"))

_ORIG_DUP_UP_3D = vae2_2.DupUp3D.forward
_ORIG_AVG_DOWN_3D = vae2_2.AvgDown3D.forward
_ORIG_RMS_NORM = wan_vae.RMS_norm.forward
_ORIG_RB_FWD = vae2_2.ResidualBlock.forward


def dup_up_3d_fast(self, x: torch.Tensor, first_chunk=False) -> torch.Tensor:
    B, C_in, T, H, W = x.shape
    C_out = self.out_channels
    ft = self.factor_t
    fs = self.factor_s
    repeats = self.repeats
    s2 = fs * fs

    if repeats % s2 == 0:
        r_t = repeats // s2
        if ft == 1:
            k = r_t
            y = x if k == 1 else x.repeat_interleave(k, dim=1)
            if fs == 1:
                return y
            y4 = y.reshape(B, C_out * T, H, W)
            y4 = F.interpolate(y4, scale_factor=float(fs), mode="nearest-exact")
            return y4.reshape(B, C_out, T, H * fs, W * fs)
        if first_chunk and T == 1:
            if ft % r_t == 0:
                step = ft // r_t
                y = x[:, step - 1::step, 0]
            elif r_t % ft == 0:
                k = r_t // ft
                y = x[:, :, 0] if k == 1 else x[:, :, 0].repeat_interleave(k, dim=1)
            else:
                idx = torch.tensor([(c * ft + (ft - 1)) // r_t for c in range(C_out)], device=x.device)
                y = x.index_select(1, idx).squeeze(2)
            if fs > 1:
                y = F.interpolate(y, scale_factor=float(fs), mode="nearest-exact")
            return y.unsqueeze(2)
        if r_t == 1:
            y = x.reshape(B, C_out, ft, T, H, W).permute(0, 1, 3, 2, 4, 5).reshape(B, C_out, T * ft, H, W)
        elif r_t == ft:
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

    if ft == 1 and repeats % fs == 0:
        r_h = repeats // fs
        y = x if r_h == 1 else x.repeat_interleave(r_h, dim=1)
        if T == 1:
            y = y.reshape(B, C_out, fs, H, W).permute(0, 1, 3, 2, 4).reshape(B, C_out, H * fs, W)
            y = F.interpolate(y, scale_factor=(1.0, float(fs)), mode="nearest-exact")
            return y.unsqueeze(2)
        y = y.reshape(B, C_out, fs, T, H, W).permute(0, 1, 3, 4, 2, 5).reshape(B, C_out * T, H * fs, W)
        y = F.interpolate(y, scale_factor=(1.0, float(fs)), mode="nearest-exact")
        return y.reshape(B, C_out, T, H * fs, W * fs)

    return _ORIG_DUP_UP_3D(self, x, first_chunk=first_chunk)


def avg_down_3d_fast(self, x: torch.Tensor) -> torch.Tensor:
    B, C_in, T, H, W = x.shape
    C_out = self.out_channels
    ft = self.factor_t
    fs = self.factor_s
    g = self.group_size
    s2 = fs * fs

    if ft == 1 and g == s2 and fs > 1:
        y = F.avg_pool2d(x.reshape(B * C_in * T, 1, H, W) if T > 1 else x.squeeze(2), kernel_size=fs, stride=fs)
        return y.reshape(B, C_out, T, H // fs, W // fs)
    if ft == 1 and g == fs and fs > 1:
        y = x.reshape(B, C_in, T, H // fs, fs, W // fs, fs).mean(dim=-1)
        if T == 1:
            return y.squeeze(2).permute(0, 1, 3, 2, 4).reshape(B, C_out, 1, H // fs, W // fs)
        return y.permute(0, 1, 4, 2, 3, 5).reshape(B, C_out, T, H // fs, W // fs)
    if T == 1 and ft == 2 and g == s2 and fs > 1:
        pooled = F.avg_pool2d(x.squeeze(2), kernel_size=fs, stride=fs)
        out = torch.zeros((B, C_in, 2, H // fs, W // fs), dtype=pooled.dtype, device=pooled.device)
        out[:, :, 1] = pooled
        return out.reshape(B, C_out, 1, H // fs, W // fs)
    if T == 1 and ft == 2 and g == 2 * s2 and fs > 1:
        pooled = F.avg_pool2d(x.squeeze(2), kernel_size=fs, stride=fs) * 0.5
        return pooled.unsqueeze(2)
    return _ORIG_AVG_DOWN_3D(self, x)


def rms_norm_fp32_rsqrt(self, x):
    dim = 1 if self.channel_first else -1
    xf = x.float()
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
    inv = torch.rsqrt(xf.square().mean(dim=dim, keepdim=True).clamp_min(1e-12)).to(x.dtype)
    y = x * (inv * self.gamma.to(x))
    if self.bias is not None:
        y = y + self.bias.to(x)
    return y


def diff_stats(a, b):
    af = a.detach().cpu().float()
    bf = b.detach().cpu().float()
    d = (af - bf).abs()
    mse = float(((af - bf) ** 2).mean())
    rrmse = float((af - bf).norm() / bf.norm().clamp_min(1e-12))
    mae255 = float(d.mean() * 255.0)
    psnr = 999.0 if mse < 1e-14 else float(10.0 * torch.log10(torch.tensor(1.0 / mse)))
    return {"max_abs": round(float(d.max()), 5), "rrmse_pct": round(rrmse * 100.0, 4), "mae_255": round(mae255, 4), "psnr_db": round(psnr, 2)}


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
        "max_in_use_gib": round(mem["MaxInUse"] / 1024**3, 3),
    }, out.detach().cpu()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    snaps = torch.load(SNAPS_PATH, map_location="cpu", weights_only=False)
    lat_2mp = snaps["vae_latent"]
    lat_3mp = torch.randn(1, 64, 148, 83, dtype=torch.float32)
    lat_4mp = torch.randn(1, 64, 170, 96, dtype=torch.float32)
    lat_1024 = torch.randn(1, 64, 64, 64, dtype=torch.float32)
    lat_512 = torch.randn(1, 64, 32, 32, dtype=torch.float32)

    vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(VAE_PATH))
    res = {}

    with torch.inference_mode():
        # Reference baseline
        c0_2, ref_2 = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        c0_4, ref_4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
        res["C0_base"] = {"2mp": c0_2, "4mp": c0_4}
        print(f"C0_base: 2MP={c0_2['warm_median_ms']}ms ({c0_2['max_in_use_gib']}GiB) | 4MP={c0_4['warm_median_ms']}ms ({c0_4['max_in_use_gib']}GiB)", flush=True)

        # Enable C1 (bit-exact DupUp3D + AvgDown3D)
        vae2_2.DupUp3D.forward = dup_up_3d_fast
        vae2_2.AvgDown3D.forward = avg_down_3d_fast
        c1_2, o1_2 = bench_decode(vae, lat_2mp, warmup=2, iters=3)
        c1_4, o1_4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
        res["C1_dupup"] = {"2mp": c1_2, "4mp": c1_4, "diff_2mp": diff_stats(o1_2, ref_2)}
        print(f"C1_dupup: 2MP={c1_2['warm_median_ms']}ms ({c1_2['max_in_use_gib']}GiB) | 4MP={c1_4['warm_median_ms']}ms ({c1_4['max_in_use_gib']}GiB) | diff={res['C1_dupup']['diff_2mp']}", flush=True)

        # S1: RMS_norm variants on top of clean C1
        for name, fn in [("S1a_rms_fp32_rsqrt", rms_norm_fp32_rsqrt), ("S1b_rms_bf16_rsqrt", rms_norm_bf16_rsqrt)]:
            wan_vae.RMS_norm.forward = fn
            r2, o2 = bench_decode(vae, lat_2mp, warmup=2, iters=3)
            res[name] = {"2mp": r2, "diff_2mp": diff_stats(o2, ref_2)}
            print(f"{name}: 2MP={r2['warm_median_ms']}ms ({r2['max_in_use_gib']}GiB) | diff={res[name]['diff_2mp']}", flush=True)
        wan_vae.RMS_norm.forward = _ORIG_RMS_NORM

        # S2: STRIP_ELEMS sweep on clean C1
        print("\n=== S2: STRIP_ELEMS sweep on clean C1 (eager) ===", flush=True)
        res["S2_strip"] = {}
        for exp in (24, 25, 26, 27, 28, 30):
            vae2_2.STRIP_ELEMS = 2 ** exp
            r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
            r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
            res["S2_strip"][f"2^{exp}"] = {"2mp": r2, "4mp": r4, "diff_2mp": diff_stats(o2, ref_2)}
            print(f"  STRIP=2^{exp}: 2MP={r2['warm_median_ms']}ms ({r2['max_in_use_gib']}GiB) | 4MP={r4['warm_median_ms']}ms ({r4['max_in_use_gib']}GiB)", flush=True)

        # S3: Compiled RMS_norm + SiLU (keep native Conv3d eager, test dynamic=True and static)
        print("\n=== S3: Compiled RMS_norm+SiLU (native Conv3d eager) ===", flush=True)
        for dyn_flag, s_exp in [(False, 24), (False, 26), (False, 28), (True, 26), (True, 28)]:
            vae2_2.STRIP_ELEMS = 2 ** s_exp
            if dyn_flag:
                fn_c = torch.compile(
                    lambda x, g: F.silu(x * (torch.rsqrt(x.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype) * g)),
                    backend="hpu_backend", dynamic=True,
                )
            else:
                fn_c = torch.compile(
                    lambda x, g: F.silu(x * (torch.rsqrt(x.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(x.dtype) * g)),
                    backend="hpu_backend", dynamic=None, options={"force_static_compile": True},
                )

            def rb_rmssilu(self_rb, x, feat_cache=None, feat_idx=[0]):
                if feat_cache is None and x.device.type == "hpu" and x.dtype == torch.bfloat16:
                    n0, _, c0, n1, _, _, c1 = self_rb.residual
                    g0 = n0.gamma.to(x)
                    g1 = n1.gamma.to(x)
                    def body(s):
                        h = c0(fn_c(s, g0))
                        h = c1(fn_c(h, g1))
                        return h + self_rb.shortcut(s)
                    return vae2_2.strip_apply(body, x, halo=2)
                return _ORIG_RB_FWD(self_rb, x, feat_cache=feat_cache, feat_idx=feat_idx)

            vae2_2.ResidualBlock.forward = rb_rmssilu
            try:
                r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
                r3, _ = bench_decode(vae, lat_3mp, warmup=1, iters=2)
                r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
                r1024, _ = bench_decode(vae, lat_1024, warmup=1, iters=2)
                k = f"S3_rmssilu_dyn{int(dyn_flag)}_strip2^{s_exp}"
                res[k] = {"2mp": r2, "3mp": r3, "4mp": r4, "1024": r1024, "diff_2mp": diff_stats(o2, ref_2), "diff_4mp": diff_stats(o4, ref_4)}
                print(f"  {k}: 2MP cold={r2['cold_ms']} warm={r2['warm_median_ms']}ms ({r2['max_in_use_gib']}GiB) | "
                      f"3MP cold={r3['cold_ms']} warm={r3['warm_median_ms']}ms | "
                      f"4MP cold={r4['cold_ms']} warm={r4['warm_median_ms']}ms ({r4['max_in_use_gib']}GiB) | "
                      f"1024 cold={r1024['cold_ms']} warm={r1024['warm_median_ms']}ms | diff={res[k]['diff_2mp']}", flush=True)
            except Exception as e:
                print(f"  S3 dyn={dyn_flag} strip=2^{s_exp} FAILED: {e}", flush=True)
            finally:
                vae2_2.ResidualBlock.forward = _ORIG_RB_FWD

        # S4: Compiled full ResidualBlock (with native CausalConv3d, NO C2!)
        print("\n=== S4: Compiled full ResidualBlock (native CausalConv3d) ===", flush=True)
        for s_exp in (24, 26, 27):
            vae2_2.STRIP_ELEMS = 2 ** s_exp
            wan_vae.RMS_norm.forward = rms_norm_bf16_rsqrt

            @torch.compile(backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
            def _rb_full(s, g0, w0, b0, g1, w1, b1, ws, bs):
                h = F.silu(s * (torch.rsqrt(s.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(s.dtype) * g0))
                h = F.conv3d(h, w0, b0, stride=(1, 1, 1), padding=(0, 1, 1))
                h = F.silu(h * (torch.rsqrt(h.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(h.dtype) * g1))
                h = F.conv3d(h, w1, b1, stride=(1, 1, 1), padding=(0, 1, 1))
                sc = s if ws is None else F.conv3d(s, ws, bs)
                return h + sc

            def rb_full_fwd(self_rb, x, feat_cache=None, feat_idx=[0]):
                if feat_cache is None and x.device.type == "hpu" and x.dtype == torch.bfloat16:
                    n0, _, c0, n1, _, _, c1 = self_rb.residual
                    g0 = n0.gamma.to(x)
                    g1 = n1.gamma.to(x)
                    w0, b0 = c0.weight[:, :, -1:].to(x), (c0.bias.to(x) if c0.bias is not None else None)
                    w1, b1 = c1.weight[:, :, -1:].to(x), (c1.bias.to(x) if c1.bias is not None else None)
                    if isinstance(self_rb.shortcut, wan_vae.CausalConv3d):
                        ws, bs = self_rb.shortcut.weight[:, :, -1:].to(x), (self_rb.shortcut.bias.to(x) if self_rb.shortcut.bias is not None else None)
                    else:
                        ws, bs = None, None
                    return vae2_2.strip_apply(lambda s: _rb_full(s, g0, w0, b0, g1, w1, b1, ws, bs), x, halo=2)
                return _ORIG_RB_FWD(self_rb, x, feat_cache=feat_cache, feat_idx=feat_idx)

            vae2_2.ResidualBlock.forward = rb_full_fwd
            try:
                r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
                r3, _ = bench_decode(vae, lat_3mp, warmup=1, iters=2)
                r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
                r1024, _ = bench_decode(vae, lat_1024, warmup=1, iters=2)
                r512, _ = bench_decode(vae, lat_512, warmup=1, iters=2)
                k = f"S4_full_rb_strip2^{s_exp}"
                res[k] = {"2mp": r2, "3mp": r3, "4mp": r4, "1024": r1024, "512": r512, "diff_2mp": diff_stats(o2, ref_2), "diff_4mp": diff_stats(o4, ref_4)}
                print(f"  {k}: 2MP cold={r2['cold_ms']} warm={r2['warm_median_ms']}ms ({r2['max_in_use_gib']}GiB) | "
                      f"3MP cold={r3['cold_ms']} warm={r3['warm_median_ms']}ms | "
                      f"4MP cold={r4['cold_ms']} warm={r4['warm_median_ms']}ms ({r4['max_in_use_gib']}GiB) | "
                      f"1024 cold={r1024['cold_ms']} warm={r1024['warm_median_ms']}ms | "
                      f"512 cold={r512['cold_ms']} warm={r512['warm_median_ms']}ms | diff={res[k]['diff_2mp']}", flush=True)
            except Exception as e:
                print(f"  S4 strip=2^{s_exp} FAILED: {e}", flush=True)
            finally:
                vae2_2.ResidualBlock.forward = _ORIG_RB_FWD
                wan_vae.RMS_norm.forward = _ORIG_RMS_NORM

        # S5: Also test full ResidualBlock with CONV2D properly (squeeze(2) with weight[:, :, -1].contiguous()!)
        print("\n=== S5: Compiled full ResidualBlock using 2D conv (contiguous w[:,:,-1]) ===", flush=True)
        for s_exp in (24, 26):
            vae2_2.STRIP_ELEMS = 2 ** s_exp

            @torch.compile(backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
            def _rb_full_2d(s2d, g0, w0, b0, g1, w1, b1, ws, bs):
                h = F.silu(s2d * (torch.rsqrt(s2d.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(s2d.dtype) * g0))
                h = F.conv2d(h, w0, b0, stride=1, padding=1)
                h = F.silu(h * (torch.rsqrt(h.float().square().mean(dim=1, keepdim=True).clamp_min(1e-12)).to(h.dtype) * g1))
                h = F.conv2d(h, w1, b1, stride=1, padding=1)
                sc = s2d if ws is None else F.conv2d(s2d, ws, bs)
                return h + sc

            def rb_full_2d_fwd(self_rb, x, feat_cache=None, feat_idx=[0]):
                if feat_cache is None and x.shape[2] == 1 and x.device.type == "hpu" and x.dtype == torch.bfloat16:
                    n0, _, c0, n1, _, _, c1 = self_rb.residual
                    g0 = n0.gamma.squeeze(-1).to(x)
                    g1 = n1.gamma.squeeze(-1).to(x)
                    w0, b0 = c0.weight[:, :, -1].contiguous().to(x), (c0.bias.to(x) if c0.bias is not None else None)
                    w1, b1 = c1.weight[:, :, -1].contiguous().to(x), (c1.bias.to(x) if c1.bias is not None else None)
                    if isinstance(self_rb.shortcut, wan_vae.CausalConv3d):
                        ws, bs = self_rb.shortcut.weight[:, :, -1].contiguous().to(x), (self_rb.shortcut.bias.to(x) if self_rb.shortcut.bias is not None else None)
                    else:
                        ws, bs = None, None
                    return vae2_2.strip_apply(lambda s: _rb_full_2d(s.squeeze(2), g0, w0, b0, g1, w1, b1, ws, bs).unsqueeze(2), x, halo=2)
                return _ORIG_RB_FWD(self_rb, x, feat_cache=feat_cache, feat_idx=feat_idx)

            vae2_2.ResidualBlock.forward = rb_full_2d_fwd
            try:
                r2, o2 = bench_decode(vae, lat_2mp, warmup=1, iters=3)
                r3, _ = bench_decode(vae, lat_3mp, warmup=1, iters=2)
                r4, o4 = bench_decode(vae, lat_4mp, warmup=1, iters=2)
                k = f"S5_full_rb2d_strip2^{s_exp}"
                res[k] = {"2mp": r2, "3mp": r3, "4mp": r4, "diff_2mp": diff_stats(o2, ref_2), "diff_4mp": diff_stats(o4, ref_4)}
                print(f"  {k}: 2MP cold={r2['cold_ms']} warm={r2['warm_median_ms']}ms ({r2['max_in_use_gib']}GiB) | "
                      f"3MP cold={r3['cold_ms']} warm={r3['warm_median_ms']}ms | "
                      f"4MP cold={r4['cold_ms']} warm={r4['warm_median_ms']}ms ({r4['max_in_use_gib']}GiB) | diff={res[k]['diff_2mp']}", flush=True)
            except Exception as e:
                print(f"  S5 strip=2^{s_exp} FAILED: {e}", flush=True)
            finally:
                vae2_2.ResidualBlock.forward = _ORIG_RB_FWD

        (OUT_DIR / "screen2.json").write_text(json.dumps(res, indent=2))
        print("\nWrote screen2.json", flush=True)


if __name__ == "__main__":
    main()
