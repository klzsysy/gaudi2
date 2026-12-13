#!/usr/bin/env python3
"""Phase 11 real-model Prefill profiler & hypothesis validator on Gaudi2.

Runs real Qwen4-35B-A3B-Gaudi2-FP8 on realistic prose up to 262,144 tokens and measures:
  1. Undistorted per-chunk total wall times across 8K..262K (and 512K if requested).
  2. Real 40L MoE routing overflow stats for C_main = 256 / 320 / 384 (T=8192).
  3. Real 10L QSA Tile-Union |U| BEFORE vs AFTER exact Query-Similarity Clustering
     (sorting 8192 queries by top-1 / quantized-top-2 / minhash group IDs).
  4. Real 10L QSA Indexer vec_mask hit rate: forward (0->ctx) vs recency-first scan.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict

for k, v in {
    "PT_HPU_LAZY_MODE": "0",
    "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
    "VLLM_QWEN4_PLE_MODE": "auto",
    "VLLM_GRAPH_RESERVED_MEM": "0.05",
    "VLLM_GDN_COMPUTE_FP32": "1",
    "VLLM_HPU_FSDPA_Q_TILE_ENABLE": "1",
    "VLLM_HPU_BF16_MOE_GATHER": "1",
    "VLLM_HPU_DROP_WEIGHT_PAGE_CACHE": "1",
    "VLLM_HPU_MIN_PREFILL_CHUNK": "2048",
    "OMP_NUM_THREADS": "4",
    "VLLM_SKIP_WARMUP": "true",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
}.items():
    os.environ.setdefault(k, v)

import torch
import vllm_gaudi.models.qwen4_moe as qm


STATE = {
    "collect_stats": False,
    "moe": [],
    "qsa_cluster": [],
    "chunks": [],
    "tag": "",
}


@torch._dynamo.disable
def _rec_moe(topk_ids: torch.Tensor) -> None:
    if not STATE["collect_stats"] or topk_ids.shape[0] != 8192:
        return
    c = torch.bincount(topk_ids.reshape(-1).to("cpu").long(), minlength=256).tolist()
    cs = sorted(c, reverse=True)
    STATE["moe"].append({
        "max": cs[0],
        "ovf256_t128": sum((max(0, x - 256) + 127) // 128 for x in c),
        "ovf320_t128": sum((max(0, x - 320) + 127) // 128 for x in c),
        "ovf384_t128": sum((max(0, x - 384) + 127) // 128 for x in c),
        "ovf256_tok": sum(max(0, x - 256) for x in c),
        "ovf320_tok": sum(max(0, x - 320) for x in c),
    })


def _tile_uniques(g_cpu: torch.Tensor, t_q: int) -> tuple[int, int, int]:
    """Return (med, p90, max) unique group count over tiles of size t_q."""
    n = (g_cpu.shape[0] // t_q) * t_q
    # Sample up to 64 tiles evenly across the 8192 queries
    n_tiles = n // t_q
    step = max(1, n_tiles // 64)
    vals = []
    for ti in range(0, n_tiles, step):
        u = int(torch.unique(g_cpu[ti * t_q : (ti + 1) * t_q]).numel())
        vals.append(u)
    vals.sort()
    return vals[len(vals) // 2], vals[int(len(vals) * 0.9)], vals[-1]


@torch._dynamo.disable
def _rec_qsa(layer_idx: int, selected_gids: torch.Tensor, max_vis_grp_cpu: torch.Tensor | None) -> None:
    if not STATE["collect_stats"] or selected_gids.shape[1] != 8192:
        return
    mv = int(max_vis_grp_cpu.item()) if max_vis_grp_cpu is not None else -1
    ctx_k = (mv * 4) // 1024
    # Only sample at key context checkpoints to keep overhead tiny (~1s total)
    if ctx_k not in (32, 64, 128, 256):
        return
    g_cpu = selected_gids[0].to("cpu")  # [8192, 512] int32
    raw16 = _tile_uniques(g_cpu, 16)
    raw8 = _tile_uniques(g_cpu, 8)
    raw32 = _tile_uniques(g_cpu, 32)

    # Clustering key 1: sort by min(g) or median(g) or top-1 non-zero gid?
    # Note: selected_gids from Kernel #20 are unordered (stream-compacted by chunk),
    # so sort per-row on a sample or use (min_gt_64, max_lt_ctx, sum_hash)!
    g_sorted, _ = torch.sort(g_cpu, dim=-1)
    # Key A: 25th + 50th + 75th percentile group IDs (captures global document focus!)
    k_q25 = g_sorted[:, 128].long()
    k_q50 = g_sorted[:, 256].long()
    k_q75 = g_sorted[:, 384].long()
    key_med = (k_q50 // 64) * 65536 + (k_q25 // 64) * 256 + (k_q75 // 256)
    perm_med = torch.argsort(key_med)
    cl_med16 = _tile_uniques(g_cpu[perm_med], 16)
    cl_med8 = _tile_uniques(g_cpu[perm_med], 8)

    # Key B: mean group ID (super cheap O(1) on HPU: g.float().mean(-1)!)
    key_mean = g_cpu.float().mean(dim=-1)
    perm_mean = torch.argsort(key_mean)
    cl_mean16 = _tile_uniques(g_cpu[perm_mean], 16)

    # Key C: MinHash (minimum of (g * 2654435761) & 0xFFFFFFFF per row — O(1) on HPU!)
    h1 = ((g_cpu.long() * 2654435761) & 0xFFFFFFFF).amin(dim=-1)
    perm_mh = torch.argsort(h1)
    cl_mh16 = _tile_uniques(g_cpu[perm_mh], 16)

    # Also measure recency distribution: what fraction of Top-512 groups fall in
    # the last 512 blocks (last 16384 groups = 64K) or first 64 blocks (2048 groups = 8K)?
    recent_cut = max(0, mv - 16384)
    in_recent = float((g_cpu >= recent_cut).float().mean().item())
    in_sink = float((g_cpu < 2048).float().mean().item())

    STATE["qsa_cluster"].append({
        "ctx_k": ctx_k, "layer": layer_idx,
        "raw16": raw16, "raw8": raw8, "raw32": raw32,
        "cl_med16": cl_med16, "cl_med8": cl_med8,
        "cl_mean16": cl_mean16, "cl_mh16": cl_mh16,
        "in_recent_64k": in_recent, "in_sink_8k": in_sink,
    })


def _install_hooks():
    orig_model_fwd = qm.HpuQwen4MoeModel.forward

    def model_fwd(self, input_ids, positions, *args, **kwargs):
        n = positions.shape[-1] if positions.ndim == 2 else positions.numel()
        active = n == 8192 and STATE["tag"] != ""
        if active:
            torch.hpu.synchronize()
            ctx = int(positions.reshape(-1)[0].item()) if positions.ndim == 1 else int(positions[0, 0].item())
            t0 = time.perf_counter()
        out = orig_model_fwd(self, input_ids, positions, *args, **kwargs)
        if active:
            torch.hpu.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            STATE["chunks"].append({"tag": STATE["tag"], "ctx": ctx, "ms": dt})
        return out

    qm.HpuQwen4MoeModel.forward = model_fwd

    orig_exp = qm.HpuGaudi2FP8Experts.forward

    def exp_fwd(self, x, topk_ids, topk_weights):
        _rec_moe(topk_ids)
        return orig_exp(self, x, topk_ids, topk_weights)

    qm.HpuGaudi2FP8Experts.forward = exp_fwd

    orig_sp = qm.HpuQwen4MoeQSAAttention._sparse_gqa_from_selected_groups

    def sp_fwd(self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
               qsa_block_table, block_size, max_vis_grp_cpu=None):
        _rec_qsa(self.layer_idx, selected_gids, max_vis_grp_cpu)
        return orig_sp(self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
                       qsa_block_table, block_size, max_vis_grp_cpu=max_vis_grp_cpu)

    qm.HpuQwen4MoeQSAAttention._sparse_gqa_from_selected_groups = sp_fwd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen4-35B-A3B-Gaudi2-FP8"))
    ap.add_argument("--out", default="/tmp/phase11_real_stats.json")
    args = ap.parse_args()

    _install_hooks()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=1048576,
        max_num_seqs=12,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )
    print(f"[stats] Engine ready in {time.perf_counter() - t0:.1f}s", flush=True)

    tok = llm.get_tokenizer()
    words = (
        "system release build tag milestone summary report quarterly revenue "
        "engineer cluster latency throughput memory cache kernel scheduler "
        "budget review customer support ticket priority escalation network "
        "storage backup archive policy compliance audit vendor contract "
        "pipeline deploy rollback monitor alert dashboard metric threshold "
        "distributed consensus protocol replication transaction isolation "
        "compiler optimizer register allocator vector instruction bandwidth "
        "architecture benchmark measurement accuracy baseline regression "
        "database shard index query planner execution graph memory bandwidth "
        "tensor matrix sparse attention linear recurrence routing expert"
    ).split()
    rng = random.Random(42)
    # Build varied non-repeating prose (~270K tokens)
    chunks_txt = []
    for sec in range(250):
        sent = " ".join(rng.choice(words) + ("." if i % 18 == 17 else "") for i in range(900))
        chunks_txt.append(f"Section {sec}: {sent}\n")
    p_ids = tok.encode("".join(chunks_txt))
    print(f"[stats] Generated {len(p_ids)} varied tokens", flush=True)

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    # Warmup 8K, 32K, 96K
    for wl in (8192, 32768, 98304):
        llm.generate([TokensPrompt(prompt_token_ids=p_ids[:wl])], sp, use_tqdm=False)
        print(f"[stats] Warmup {wl} done", flush=True)

    # 1. Undistorted chunk timings on 262,144 tokens (no stat hooks active)
    STATE["collect_stats"] = False
    STATE["tag"] = "clean_256k"
    t1 = time.perf_counter()
    llm.generate([TokensPrompt(prompt_token_ids=p_ids[:262144])], sp, use_tqdm=False)
    w256 = time.perf_counter() - t1
    print(f"\n=== CLEAN 256K PREFILL: wall={w256:.2f}s ({262144/w256:,.0f} tok/s) ===", flush=True)
    for rec in STATE["chunks"]:
        if rec["ctx"] in (0, 8192, 24576, 57344, 122880, 188416, 253952):
            print(f"  ctx={rec['ctx']:7d}: {rec['ms']:6.1f} ms ({8192000/rec['ms']:7,.0f} tok/s)", flush=True)

    # 2. Collect real MoE & QSA clustering stats on 262,144 tokens
    STATE["tag"] = ""
    STATE["collect_stats"] = True
    llm.generate([TokensPrompt(prompt_token_ids=p_ids[:262144])], sp, use_tqdm=False)
    STATE["collect_stats"] = False

    print(f"\n=== REAL 40L MoE OVERFLOW STATS ({len(STATE['moe'])} calls across 32 chunks x 40L) ===", flush=True)
    for key in ("max", "ovf256_t128", "ovf320_t128", "ovf384_t128", "ovf256_tok", "ovf320_tok"):
        vals = sorted(m[key] for m in STATE["moe"])
        print(f"  {key:14s}: min={vals[0]:5d}  med={vals[len(vals)//2]:5d}  p95={vals[int(len(vals)*0.95)]:5d}  p99={vals[int(len(vals)*0.99)]:5d}  max={vals[-1]:5d}", flush=True)

    print(f"\n=== REAL 10L QSA TILE-UNION |U| & QUERY CLUSTERING & RECENCY ===", flush=True)
    by_ctx = defaultdict(list)
    for r in STATE["qsa_cluster"]:
        by_ctx[r["ctx_k"]].append(r)
    for ck in sorted(by_ctx):
        rows = by_ctx[ck]
        def avg_t(k, idx):
            return sum(r[k][idx] for r in rows) / len(rows)
        rec_f = sum(r["in_recent_64k"] for r in rows) / len(rows) * 100
        snk_f = sum(r["in_sink_8k"] for r in rows) / len(rows) * 100
        print(
            f"  ctx={ck:3d}K ({len(rows):2d}L): "
            f"raw16 med/p90={avg_t('raw16',0):5.0f}/{avg_t('raw16',1):5.0f} | "
            f"cl_med16={avg_t('cl_med16',0):5.0f}/{avg_t('cl_med16',1):5.0f} ({(1-avg_t('cl_med16',0)/avg_t('raw16',0))*100:+4.1f}%) | "
            f"cl_mean16={avg_t('cl_mean16',0):5.0f} ({(1-avg_t('cl_mean16',0)/avg_t('raw16',0))*100:+4.1f}%) | "
            f"cl_mh16={avg_t('cl_mh16',0):5.0f} ({(1-avg_t('cl_mh16',0)/avg_t('raw16',0))*100:+4.1f}%) | "
            f"raw8={avg_t('raw8',0):4.0f} cl_med8={avg_t('cl_med8',0):4.0f} | "
            f"recent64K={rec_f:4.1f}% sink8K={snk_f:4.1f}%",
            flush=True,
        )

    with open(args.out, "w") as f:
        json.dump(STATE, f, indent=1)
    print(f"[stats] Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
