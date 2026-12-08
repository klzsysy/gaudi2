#!/usr/bin/env python3
"""Microbenchmark: Qwen4 256E/top-8 FP8 routed MoE prefill variants on Gaudi2.

Compares Habana fused ``mixture_of_experts`` (with chunk_size sweep), the existing
pigeonhole batched path and candidate implementations for T in {2048,4096,8192}.
Routing is sampled from a power-law expert popularity (max load ~6x mean, matching
real Qwen4 layer-20 statistics) to reproduce real expert skew.
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import habana_frameworks.torch as htorch  # noqa: F401

E, H, I, K = 256, 2048, 512, 8
FP8_MAX = 224.0


def make_weights(dev):
    g = torch.Generator().manual_seed(0)

    def q(shape):
        w = torch.randn(*shape, generator=g) * 0.02
        s = w.abs().amax(dim=-1) / FP8_MAX
        wq = (w / s.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return wq.to(dev), s.float().to(dev)

    w13, s13 = q((E, 2 * I, H))
    w2, s2 = q((E, H, I))
    return w13, s13, w2, s2


def make_routing(T, alpha, dev, seed=1):
    g = torch.Generator().manual_seed(seed)
    ranks = torch.randperm(E, generator=g)
    p = (ranks.float() + 1.0).pow(-alpha)
    p = p / p.sum()
    ids = torch.multinomial(p.expand(T, E), K, replacement=False, generator=g)
    w = torch.rand(T, K, generator=g) + 0.1
    w = w / w.sum(-1, keepdim=True)
    counts = torch.bincount(ids.view(-1), minlength=E)
    return ids.to(dev), w.to(torch.bfloat16).to(dev), counts


def bench(fn, args, iters=10, warm=3):
    for _ in range(warm):
        out = fn(*args)
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(*args)
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="2048,4096,8192")
    ap.add_argument("--alpha", type=float, default=0.9)
    ap.add_argument("--chunks", default="0,128,256,512,1024,2048,4096")
    ap.add_argument("--variants", default="habana,pigeon")
    args = ap.parse_args()
    dev = torch.device("hpu")
    w13, s13, w2, s2 = make_weights(dev)

    from vllm_gaudi.extension.ops import VllmMixtureOfExpertsOpFP8PerChannel
    from vllm_gaudi.ops.hpu_moe_combine import pigeonhole_batched_gaudi2_fp8_moe

    op = VllmMixtureOfExpertsOpFP8PerChannel(
        global_num_experts=E, num_experts=E, experts_min=0, experts_max=E - 1
    )
    for i in range(E):
        op.w13_list[i].set_weight(w13[i])
        op.w13_list[i].set_scale_inv_fp8(s13[i])
        op.w2_list[i].set_weight(w2[i])
        op.w2_list[i].set_scale_inv_fp8(s2[i])
    op._cache_weight_lists()

    ref_out = {}
    for T in [int(t) for t in args.tokens.split(",")]:
        x = (torch.randn(T, H, device=dev) * 0.5).to(torch.bfloat16)
        ids, tw, counts = make_routing(T, args.alpha, dev)
        print(f"T={T} expert load mean={counts.float().mean():.0f} max={counts.max()} "
              f"min={counts.min()} >512:{int((counts > 512).sum())} >1024:{int((counts > 1024).sum())}",
              flush=True)
        flops = T * K * (2 * H * 2 * I + 2 * I * H)
        if "habana" in args.variants:
            for ch in [int(c) for c in args.chunks.split(",")]:
                op.chunk_size_list = [ch] if ch > 0 else []
                op.token_boundary_list = [1 << 30] if ch > 0 else []

                def f(x, ids, tw, _op=op):
                    return _op(x, ids, tw, permuted_weights=True, activation="silu")

                cf = torch.compile(f, backend="hpu_backend", dynamic=False)
                try:
                    ms, out = bench(cf, (x, ids, tw))
                except Exception as e:  # noqa: BLE001
                    print(f"  habana chunk={ch}: FAILED {type(e).__name__}: {str(e)[:120]}")
                    continue
                ref_out.setdefault(T, out.float())
                err = (out.float() - ref_out[T]).abs().max().item()
                print(f"  habana chunk={ch:5d}: {ms:8.3f} ms  {flops / ms / 1e9:7.1f} TFLOPS  maxdiff={err:.3e}",
                      flush=True)
        if "pigeon" in args.variants:
            def g(x, ids, tw):
                return pigeonhole_batched_gaudi2_fp8_moe(w13, s13, w2, s2, x, ids, tw)

            cg = torch.compile(g, backend="hpu_backend", dynamic=False)
            ms, out = bench(cg, (x, ids, tw))
            err = (out.float() - ref_out[T]).abs().max().item() if T in ref_out else float("nan")
            print(f"  pigeonhole        : {ms:8.3f} ms  {flops / ms / 1e9:7.1f} TFLOPS  maxdiff={err:.3e}",
                  flush=True)
        if "cap" in args.variants:
            from moe_cap_candidate import capacity_fp8_moe

            for cap in (None, 256, 384, 512):
                def h(x, ids, tw, _cap=cap):
                    return capacity_fp8_moe(w13, s13, w2, s2, x, ids, tw, cap=_cap)

                ch_ = torch.compile(h, backend="hpu_backend", dynamic=False)
                ms, out = bench(ch_, (x, ids, tw))
                err = (out.float() - ref_out[T]).abs().max().item() if T in ref_out else float("nan")
                print(f"  capacity cap={str(cap):>4s}: {ms:8.3f} ms  {flops / ms / 1e9:7.1f} TFLOPS  maxdiff={err:.3e}",
                      flush=True)


if __name__ == "__main__":
    main()
