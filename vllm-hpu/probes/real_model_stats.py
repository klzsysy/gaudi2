#!/usr/bin/env python3
"""Collect real Qwen4-35B-A3B MoE routing histograms & QSA Tile-Union stats on Gaudi2."""
from __future__ import annotations

import json
import os
import random
import time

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

STATS = {"moe": [], "qsa": [], "on": False, "tag": "", "layer": 0}

orig_exp = qm.HpuGaudi2FP8Experts.forward


@torch._dynamo.disable
def _rec_moe(topk_ids):
    if not STATS["on"] or topk_ids.shape[0] != 8192:
        return
    c = torch.bincount(topk_ids.reshape(-1).to("cpu").long(), minlength=256).tolist()
    cs = sorted(c, reverse=True)
    STATS["moe"].append({
        "tag": STATS["tag"],
        "max": cs[0],
        "top4": cs[:4],
        "gt256": sum(1 for x in c if x > 256),
        "gt384": sum(1 for x in c if x > 384),
        "gt512": sum(1 for x in c if x > 512),
        "ovf256_tok": sum(max(0, x - 256) for x in c),
        "ovf256_tiles128": sum((max(0, x - 256) + 127) // 128 for x in c),
        "ovf384_tok": sum(max(0, x - 384) for x in c),
        "ovf384_tiles128": sum((max(0, x - 384) + 127) // 128 for x in c),
        "ovf512_tok": sum(max(0, x - 512) for x in c),
        "top16_ovf256_rem": sum(max(0, x - 256) for x in cs[16:]),
        "top32_ovf256_rem": sum(max(0, x - 256) for x in cs[32:]),
        "c_16": cs[15],
        "c_32": cs[31],
        "c_64": cs[63],
    })


def wrap_exp(self, x, topk_ids, topk_weights):
    _rec_moe(topk_ids)
    return orig_exp(self, x, topk_ids, topk_weights)


qm.HpuGaudi2FP8Experts.forward = wrap_exp

orig_tu = qm.HpuQwen4MoeQSAAttention._sparse_gqa_prefill_tile_union


def wrap_tu(self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
            qsa_block_table, block_size, max_vis_grp_cpu=None):
    out = orig_tu(self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
                  qsa_block_table, block_size, max_vis_grp_cpu=max_vis_grp_cpu)
    if STATS["on"] and q.shape[1] == 8192:
        mv = int(max_vis_grp_cpu.item()) if max_vis_grp_cpu is not None else -1
        # Sample n_uniq for t_q=16 on first 32 tiles on CPU
        g_cpu = selected_gids[0, :512].to("cpu")  # 32 tiles of 16
        nu16 = [int(torch.unique(g_cpu[i * 16:(i + 1) * 16]).numel()) for i in range(32)]
        nu8 = [int(torch.unique(g_cpu[i * 8:(i + 1) * 8]).numel()) for i in range(32)]
        nu32 = [int(torch.unique(g_cpu[i * 32:(i + 1) * 32]).numel()) for i in range(16)]
        # Also global unique groups hit across ALL 8192 queries!
        g_all = selected_gids[0].to("cpu").reshape(-1)
        tot_uniq = int(torch.unique(g_all).numel())
        STATS["qsa"].append({
            "tag": STATS["tag"], "layer": self.layer_idx, "max_vis_grp": mv,
            "tu_hit": out is not None,
            "nu8_med": sorted(nu8)[16], "nu16_med": sorted(nu16)[16],
            "nu16_p90": sorted(nu16)[28], "nu32_med": sorted(nu32)[8],
            "chunk_tot_uniq": tot_uniq,
        })
    return out


qm.HpuQwen4MoeQSAAttention._sparse_gqa_prefill_tile_union = wrap_tu


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=os.path.expanduser("~/models/Qwen4-35B-A3B-Gaudi2-FP8"),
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
    tok = llm.get_tokenizer()
    words = ("system release build tag milestone summary report quarterly revenue "
             "engineer cluster latency throughput memory cache kernel scheduler "
             "budget review customer support ticket priority escalation network "
             "storage backup archive policy compliance audit vendor contract "
             "pipeline deploy rollback monitor alert dashboard metric threshold "
             "distributed consensus protocol replication transaction isolation "
             "compiler optimizer register allocator vector instruction bandwidth "
             "architecture benchmark measurement accuracy baseline regression").split()
    rng = random.Random(42)
    prose = " ".join(rng.choice(words) + ("." if i % 20 == 19 else "") for i in range(60000))
    p_ids = tok.encode(prose)
    while len(p_ids) < 131072:
        p_ids = p_ids + p_ids
    p_ids = p_ids[:131072]

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    STATS["on"] = True
    STATS["tag"] = "prose_128k"
    llm.generate([TokensPrompt(prompt_token_ids=p_ids)], sp, use_tqdm=False)

    # Also 8K natural wiki/code-like varied text
    STATS["tag"] = "prose_8k_only"
    llm.generate([TokensPrompt(prompt_token_ids=p_ids[:8192])], sp, use_tqdm=False)

    # Summarize
    moe = [m for m in STATS["moe"] if m["tag"] == "prose_8k_only"]
    print(f"\n=== REAL MoE routing (40 layers, T=8192 realistic prose) ===", flush=True)
    for key in ("max", "gt256", "gt384", "gt512", "ovf256_tok", "ovf256_tiles128",
                "ovf384_tok", "ovf384_tiles128", "top16_ovf256_rem", "top32_ovf256_rem"):
        vals = [m[key] for m in moe]
        print(f"  {key:18s}: min={min(vals):5d}  med={sorted(vals)[len(vals)//2]:5d}  p90={sorted(vals)[int(len(vals)*0.9)]:5d}  max={max(vals):5d}", flush=True)
    moe128 = [m for m in STATS["moe"] if m["tag"] == "prose_128k"]
    print(f"=== REAL MoE across ALL 16 chunks x 40L = {len(moe128)} calls ===", flush=True)
    for key in ("max", "ovf256_tiles128", "ovf384_tiles128", "ovf512_tok", "gt256", "gt384"):
        vals = [m[key] for m in moe128]
        print(f"  {key:18s}: min={min(vals):5d}  med={sorted(vals)[len(vals)//2]:5d}  max={max(vals):5d}", flush=True)

    print(f"\n=== REAL QSA Tile-Union (prose_128k, by ctx) ===", flush=True)
    by_ctx = {}
    for q in STATS["qsa"]:
        c = (q["max_vis_grp"] * 4) // 1024
        by_ctx.setdefault(c, []).append(q)
    for c in sorted(by_ctx):
        rows = by_ctx[c]
        hits = sum(1 for r in rows if r["tu_hit"])
        nu8 = sum(r["nu8_med"] for r in rows) // len(rows)
        nu16 = sum(r["nu16_med"] for r in rows) // len(rows)
        nu16p = sum(r["nu16_p90"] for r in rows) // len(rows)
        nu32 = sum(r["nu32_med"] for r in rows) // len(rows)
        tu = sum(r["chunk_tot_uniq"] for r in rows) // len(rows)
        print(f"  ctx={c:3d}K: tu_hit={hits:2d}/{len(rows)} | avg med uniq: tq8={nu8:4d} tq16={nu16:4d} (p90={nu16p:4d}) tq32={nu32:4d} | chunk_tot_uniq={tu:5d} / {c*256}", flush=True)

    json.dump(STATS, open(os.path.expanduser("~/vllm-hpu/prof/real_stats.json"), "w"))


if __name__ == "__main__":
    main()
