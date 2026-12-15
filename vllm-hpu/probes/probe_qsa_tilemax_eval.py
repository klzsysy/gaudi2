#!/usr/bin/env python3
"""Real-model QSA Prefill accuracy & speed calibration on Gaudi2 (Card 0).

Compares on real Qwen4-35B-A3B-Gaudi2-FP8 across 64K / 128K / 256K contexts:
  - exact        : Phase 11 strict per-token Top-512 + Tile-Union (ground truth)
  - tm_256_640   : Pooled Tile-Max Q_TILE=256, M_sel=640 (GaudiInfer default)
  - tm_128_640   : Pooled Tile-Max Q_TILE=128, M_sel=640
  - tm_128_768   : Pooled Tile-Max Q_TILE=128, M_sel=768
  - tm_64_640    : Pooled Tile-Max Q_TILE=64,  M_sel=640

Hooks ONLY the two existing @torch._dynamo.disable prefill entry points
(_select_topk_long_prefill & _sparse_gqa_prefill_loop), so all 40 decoder
layers stay 100% compiled with zero recompiles across configs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from typing import Any

for k, v in {
    "PT_HPU_LAZY_MODE": "0",
    "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
    "PT_HPU_ACC_THREAD_VERSION": "1",
    "VLLM_QWEN4_PLE_MODE": "auto",
    "VLLM_GRAPH_RESERVED_MEM": "0.05",
    "VLLM_GDN_COMPUTE_FP32": "1",
    "VLLM_HPU_FSDPA_Q_TILE_ENABLE": "1",
    "VLLM_HPU_BF16_MOE_GATHER": "1",
    "VLLM_HPU_DROP_WEIGHT_PAGE_CACHE": "1",
    "VLLM_HPU_MIN_PREFILL_CHUNK": "2048",
    "VLLM_HPU_PREFILL_CHUNK_CAP": "8192",
    "OMP_NUM_THREADS": "4",
    "VLLM_SKIP_WARMUP": "true",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
}.items():
    os.environ.setdefault(k, v)

import torch
import torch.nn.functional as F
import vllm_gaudi.models.qwen4_moe as qm
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

MODE_CFG: dict[str, Any] = {
    "mode": "exact",
    "q_tile": 256,
    "m_sel": 640,
}

_COMPILED_TM_SCORE: dict[tuple[int, int, int, int, int], Any] = {}
_COMPILED_TM_TOPK_MERGE: dict[tuple[int, int, int], Any] = {}
_COMPILED_TM_FSDPA: dict[tuple[int, int, int, bool, int], Any] = {}


def _tm_score_chunk(
    q_flat: torch.Tensor,          # [B, L*4, D]
    comp_3d: torch.Tensor,         # [num_blocks+1, gpb, D]
    blk_slice: torch.Tensor,       # [B, n_blks] int32
    tile_loc0: torch.Tensor,       # [B, n_tiles, 1] int32
    g_start_t: torch.Tensor,       # [1] int32
    n_tiles: int,
    q_tile: int,
    n_heads: int,
    gpb: int,
    use_packed: bool,
    k_hist: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = q_flat.shape[0]
    dim = q_flat.shape[-1]
    n_grps = blk_slice.shape[1] * gpb
    blk_ids = blk_slice.reshape(-1).clamp(0, comp_3d.shape[0] - 1).long()
    k_blk = comp_3d.index_select(0, blk_ids)
    if use_packed:
        k_blk = qtpc.unpack_qsa_comp_cache(k_blk)
    k_chunk = k_blk.view(bsz, n_grps, dim)
    t_sc = F.relu(
        torch.bmm(q_flat, k_chunk.transpose(1, 2)).view(bsz, n_tiles, q_tile, n_heads, n_grps)
    ).sum(dim=3).amax(dim=2)
    gids = g_start_t.view(1, 1, 1) + torch.arange(n_grps, dtype=torch.int32, device=q_flat.device).view(1, 1, n_grps)
    valid = gids < tile_loc0
    t_sc_masked = torch.where(valid, t_sc.float(), torch.full((), -1e9, dtype=torch.float32, device=q_flat.device))
    k_take = min(k_hist, n_grps)
    top_s, top_i = torch.topk(t_sc_masked, k=k_take, dim=-1, sorted=False)
    top_g = g_start_t.view(1, 1, 1) + top_i.to(torch.int32)
    return top_s, top_g


def _tm_merge_topk(
    best_s: torch.Tensor,
    best_g: torch.Tensor,
    cur_s: torch.Tensor,
    cur_g: torch.Tensor,
    k_hist: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    cat_s = torch.cat([best_s, cur_s], dim=-1)
    cat_g = torch.cat([best_g, cur_g], dim=-1)
    top_s, top_i = torch.topk(cat_s, k=k_hist, dim=-1, sorted=False)
    return top_s, cat_g.gather(-1, top_i)


def _tm_fsdpa_macro(
    q_m: torch.Tensor,      # [M, q_tile, H, D]
    slots_m: torch.Tensor,  # [M, m_sel] int32
    gids_m: torch.Tensor,   # [M, m_sel] int32
    pos_m: torch.Tensor,    # [M, q_tile] int32
    kc_grp: torch.Tensor,   # [total_groups, 4, H_kv, D]
    vc_grp: torch.Tensor,   # [total_groups, 4, H_kv, D]
    ratio: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    fsdpa_cls: Any,
    d_scale_k: torch.Tensor | None = None,
    d_scale_v: torch.Tensor | None = None,
) -> torch.Tensor:
    m_tiles, q_tile, _, _ = q_m.shape
    m_sel = slots_m.shape[1]
    u_tok = m_sel * ratio
    device = q_m.device
    dtype = q_m.dtype

    flat_slots = slots_m.reshape(-1).long()
    k_m = kc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)
    v_m = vc_grp.index_select(0, flat_slots).view(m_tiles, u_tok, num_kv_heads, head_dim).transpose(1, 2)

    r_offs = torch.arange(ratio, device=device, dtype=torch.int32)
    tok_pos = (gids_m.unsqueeze(-1) * ratio + r_offs).reshape(m_tiles, 1, u_tok)
    tok_valid = (gids_m.unsqueeze(-1).expand(m_tiles, m_sel, ratio).reshape(m_tiles, 1, u_tok) >= 0) & (
        tok_pos <= pos_m.unsqueeze(-1)
    )
    any_valid = tok_valid.any(dim=-1, keepdim=True)
    first_col = torch.arange(u_tok, device=device, dtype=torch.int32).view(1, 1, u_tok) == 0
    tok_valid = tok_valid | (~any_valid & first_col)

    attn_bias = torch.where(
        tok_valid.unsqueeze(1),
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), -1e9, dtype=dtype, device=device),
    )
    q_t = q_m.transpose(1, 2)
    if d_scale_k is not None and d_scale_v is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = qm._hpu_fp8_sdpa_apply(q_t, k_m, v_m, d_scale_k, d_scale_v, attn_bias, scaling, softmax_mode)
    elif fsdpa_cls is not None and device.type == "hpu":
        softmax_mode = os.environ.get("VLLM_QWEN4_FSDPA_MODE", "fast")
        out = fsdpa_cls.apply(q_t, k_m, v_m, attn_bias, 0.0, False, scaling, softmax_mode, False)
    else:
        rep = q_t.shape[1] // num_kv_heads
        if rep > 1:
            k_m = k_m.repeat_interleave(rep, dim=1)
            v_m = v_m.repeat_interleave(rep, dim=1)
        scores = torch.matmul(q_t.float(), k_m.float().transpose(-2, -1)) * scaling + attn_bias.float()
        out = torch.matmul(torch.softmax(scores, dim=-1).to(dtype), v_m)
    return out.transpose(1, 2)


def _get_tm_score_fn(bsz: int, seq_len: int, chunk_bkt: int, q_tile: int, k_hist: int):
    key = (bsz, seq_len, chunk_bkt, q_tile, k_hist)
    fn = _COMPILED_TM_SCORE.get(key)
    if fn is None:
        def _w(*a, **kw):
            return _tm_score_chunk(*a, **kw)
        u = qm._clone_fn_with_unique_code(_w, f"_tm_sc_{bsz}_{seq_len}_{chunk_bkt}_{q_tile}_{k_hist}")
        fn = torch.compile(u, backend="hpu_backend", dynamic=False)
        _COMPILED_TM_SCORE[key] = fn
    return fn


def _get_tm_merge_fn(bsz: int, n_tiles: int, k_hist: int):
    key = (bsz, n_tiles, k_hist)
    fn = _COMPILED_TM_TOPK_MERGE.get(key)
    if fn is None:
        def _w(*a, **kw):
            return _tm_merge_topk(*a, **kw)
        u = qm._clone_fn_with_unique_code(_w, f"_tm_mg_{bsz}_{n_tiles}_{k_hist}")
        fn = torch.compile(u, backend="hpu_backend", dynamic=False)
        _COMPILED_TM_TOPK_MERGE[key] = fn
    return fn


def _get_tm_fsdpa_fn(q_tile: int, m_sel: int, macro_m: int, use_fp8: bool, kv_key: int):
    key = (q_tile, m_sel, macro_m, use_fp8, kv_key)
    fn = _COMPILED_TM_FSDPA.get(key)
    if fn is None:
        def _w(*a, **kw):
            return _tm_fsdpa_macro(*a, **kw)
        u = qm._clone_fn_with_unique_code(_w, f"_tm_sdpa_{q_tile}_{m_sel}_{macro_m}_{int(use_fp8)}_{abs(kv_key)}")
        fn = torch.compile(u, backend="hpu_backend", dynamic=False)
        _COMPILED_TM_FSDPA[key] = fn
    return fn


def _install_tilemax_hooks():
    orig_idx = qm.HpuQSAIndexer._select_topk_long_prefill
    orig_attn = qm.HpuQwen4MoeQSAAttention._sparse_gqa_prefill_loop

    @torch._dynamo.disable
    def patched_idx(
        self, q_flat, comp_3d, qsa_block_table, visible_groups,
        seq_len, n_heads, gpb, k_budget, chunk_blocks, max_vis_grp_cpu=None,
    ):
        bsz = q_flat.shape[0]
        q_tile = int(MODE_CFG["q_tile"])
        m_sel = int(MODE_CFG["m_sel"])
        if max_vis_grp_cpu is not None and max_vis_grp_cpu.device.type == "cpu":
            max_vis = int(max_vis_grp_cpu.item())
        else:
            max_vis = int(visible_groups.max().item()) if visible_groups.numel() > 0 else 0
        if (
            MODE_CFG["mode"] != "tilemax"
            or bsz != 1
            or seq_len < max(1024, q_tile)
            or (seq_len % q_tile) != 0
            or max_vis <= 4096
            or q_flat.device.type != "hpu"
        ):
            return orig_idx(
                self, q_flat, comp_3d, qsa_block_table, visible_groups,
                seq_len, n_heads, gpb, k_budget, chunk_blocks, max_vis_grp_cpu=max_vis_grp_cpu,
            )

        device = q_flat.device
        ratio = self.compress_ratio
        n_tiles = seq_len // q_tile
        vis_tiled = visible_groups.reshape(bsz, n_tiles, q_tile).to(torch.int32)
        # Subtract 1 safely so even p0 % 4 == 3 includes p0 // 4 cleanly!
        tile_loc0 = (vis_tiled[:, :, 0] - 1).clamp_min(0).unsqueeze(-1)  # [B, n_tiles, 1]
        max_n_loc = q_tile // ratio + 2
        k_hist = m_sel - max_n_loc

        max_blocks = qsa_block_table.shape[1]
        active_blks = min(max_blocks, max(1, (max_vis + gpb - 1) // gpb))
        chunk_plan = self._plan_qsa_tpc_chunks(active_blks, 512, exact_tail=True, recency_first=False)

        best_s = best_g = None
        for blk_start, blk_end, chunk_bkt in chunk_plan:
            blk_slice = qsa_block_table[:, blk_start:blk_end]
            if blk_slice.shape[1] < chunk_bkt:
                blk_slice = F.pad(blk_slice, (0, chunk_bkt - blk_slice.shape[1]), value=0)
            g_start_t = torch.tensor([blk_start * gpb], dtype=torch.int32, device=device)
            sc_fn = _get_tm_score_fn(bsz, seq_len, chunk_bkt, q_tile, k_hist)
            cs, cg = sc_fn(
                q_flat, comp_3d, blk_slice, tile_loc0, g_start_t,
                n_tiles, q_tile, n_heads, gpb, self._use_packed_layout, k_hist,
            )
            if best_s is None:
                best_s, best_g = cs, cg
            else:
                mg_fn = _get_tm_merge_fn(bsz, n_tiles, k_hist)
                best_s, best_g = mg_fn(best_s, best_g, cs, cg, k_hist)

        loc_offs = torch.arange(max_n_loc, dtype=torch.int32, device=device).view(1, 1, max_n_loc)
        loc_gids = tile_loc0 + loc_offs
        hist_gids = torch.where(best_s > -1e8, best_g, torch.full_like(best_g, -1))
        # Shape [B, n_tiles, m_sel] -> signals tilemax path to _sparse_gqa_prefill_loop!
        return torch.cat([hist_gids, loc_gids], dim=-1)

    @torch._dynamo.disable
    def patched_attn(
        self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
        qsa_block_table, block_size, max_vis_grp_cpu=None, max_phys_blk_cpu=None,
        shadow_block_table=None, shadow_valid_cpu=None,
    ):
        bsz, seq_len, n_heads, dim = q.shape
        if selected_gids.shape[1] == seq_len:
            return orig_attn(
                self, q, selected_gids, visible_groups, logical_pos, key_cache, value_cache,
                qsa_block_table, block_size, max_vis_grp_cpu=max_vis_grp_cpu,
                max_phys_blk_cpu=max_phys_blk_cpu, shadow_block_table=shadow_block_table,
                shadow_valid_cpu=shadow_valid_cpu,
            )

        n_tiles = selected_gids.shape[1]
        m_sel = selected_gids.shape[2]
        q_tile = seq_len // n_tiles
        ratio = self.indexer.compress_ratio
        gpb = block_size // ratio
        max_blocks = qsa_block_table.shape[1]

        sh_k = getattr(self, "_fp8_kv_shadow_k", None)
        sh_v = getattr(self, "_fp8_kv_shadow_v", None)
        sh_blks = int(getattr(self, "_fp8_kv_shadow_blks", 0))
        sh_sk = getattr(self, "_fp8_d_scale_k", None)
        sh_sv = getattr(self, "_fp8_d_scale_v", None)
        use_sh = (
            sh_k is not None and sh_blks > 0
            and shadow_valid_cpu is not None and shadow_block_table is not None
            and int(shadow_valid_cpu.item()) != 0
        )
        if use_sh:
            sh_grps = sh_blks * gpb
            kc_grp = sh_k[: sh_grps * ratio].view(sh_grps, ratio, self.num_kv_heads, dim)
            vc_grp = sh_v[: sh_grps * ratio].view(sh_grps, ratio, self.num_kv_heads, dim)
            d_scale_k, d_scale_v = sh_sk, sh_sv
            kv_key = -sh_blks
            active_bt = shadow_block_table
            total_grps = sh_grps
        else:
            total_grps = key_cache.shape[0] // ratio
            kc_grp = key_cache[: total_grps * ratio].view(total_grps, ratio, self.num_kv_heads, dim)
            vc_grp = value_cache[: total_grps * ratio].view(total_grps, ratio, self.num_kv_heads, dim)
            d_scale_k = d_scale_v = None
            kv_key = 0
            active_bt = qsa_block_table

        sel_2d = selected_gids.reshape(bsz * n_tiles, m_sel)
        resolve_fn = qm._get_compiled_qsa_resolve_slots_fn(bsz, n_tiles, m_sel, max_blocks, gpb, total_grps)
        u_slots = resolve_fn(sel_2d.clamp_min(0), active_bt)

        q_tiled = q.reshape(bsz * n_tiles, q_tile, n_heads, dim)
        pos_2d = logical_pos.reshape(bsz * n_tiles, q_tile).to(torch.int32)
        macro_m = min(bsz * n_tiles, 32 if q_tile == 256 else (64 if q_tile == 128 else 128))
        sdpa_fn = _get_tm_fsdpa_fn(q_tile, m_sel, macro_m, use_sh, kv_key)
        outs = []
        for s in range(0, bsz * n_tiles, macro_m):
            e = min(s + macro_m, bsz * n_tiles)
            outs.append(
                sdpa_fn(
                    q_tiled[s:e], u_slots[s:e], sel_2d[s:e], pos_2d[s:e],
                    kc_grp, vc_grp, ratio, self.num_kv_heads, dim,
                    self.scaling, self._fsdpa, d_scale_k, d_scale_v,
                )
            )
        return (torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]).reshape(bsz, seq_len, n_heads, dim)

    qm.HpuQSAIndexer._select_topk_long_prefill = patched_idx
    qm.HpuQwen4MoeQSAAttention._sparse_gqa_prefill_loop = patched_attn


def build_multineedle_prompt(tok, target_tokens: int, seed: int = 42):
    rng = random.Random(seed)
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
    n_secs = max(20, target_tokens // 800)
    needles = [
        (int(n_secs * 0.15), "ALPHA-7419-COBALT", "Region North"),
        (int(n_secs * 0.50), "BETA-3852-QUARTZ", "Region Central"),
        (int(n_secs * 0.85), "GAMMA-9264-SAPPHIRE", "Region South"),
    ]
    n_map = {idx: (code, reg) for idx, code, reg in needles}
    parts = ["<|im_start|>user\nBelow are quarterly engineering logs. Read carefully and answer the question at the end.\n\n"]
    for sec in range(n_secs):
        sent = " ".join(rng.choice(words) + ("." if i % 18 == 17 else "") for i in range(720))
        if sec in n_map:
            code, reg = n_map[sec]
            parts.append(f"Section {sec}: Milestone Summary — The release build tag for {reg} is {code}. {sent}\n")
        else:
            parts.append(f"Section {sec}: {sent}\n")
    parts.append(
        "\nQuestion: List the exact three release build tags for Region North, Region Central, and Region South, "
        "in that order, one per line, with no extra commentary.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    ids = tok.encode("".join(parts), add_special_tokens=False)
    return ids, [c for _, c, _ in needles]


def build_synthesis_prompt(tok, target_tokens: int, seed: int = 123):
    rng = random.Random(seed)
    topics = [
        ("Memory Subsystem", "HBM2E bandwidth saturates around 2.0 TB/s under aligned 256-byte bursts, while unaligned scatter reads degrade efficiency by 4x."),
        ("Systolic Array", "FP8 E4M3 matrix engines reach 865 TFLOPS when tile heights exceed 128 rows and per-tensor scalar scales avoid post-GEMM TPC passes."),
        ("Sparse Indexer", "Four-head compressed key scoring filters historical context into 512 four-token groups, keeping decode attention cost O(1) up to 1M tokens."),
        ("Linear Attention", "Gated DeltaNet maintains a 32x128x128 FP32 state per layer using block-recursive WY updates to parallelize prefill across 64-token chunks."),
        ("Speculative Tree", "A single-layer MTP head expands branching candidate trees verified in parallel, amortizing active MoE weights across multiple output tokens."),
    ]
    n_rep = max(10, target_tokens // 35)
    parts = ["<|im_start|>user\nReview the following architecture notes and synthesize the three most important hardware-software co-design takeaways:\n\n"]
    for i in range(n_rep):
        t, desc = topics[(i + rng.randint(0, 4)) % len(topics)]
        parts.append(f"[Note {i:05d} | {t}] {desc} Metric delta={(i * 17 + seed) % 97}%.\n")
    parts.append("\nProvide a crisp, numbered 3-point synthesis:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
    ids = tok.encode("".join(parts), add_special_tokens=False)
    if len(ids) > target_tokens:
        ids = ids[: target_tokens - 64] + ids[-64:]
    return ids


def compare_logprobs(ref_lp: dict[int, float], cand_lp: dict[int, float]) -> dict[str, float]:
    ref_top1 = max(ref_lp.items(), key=lambda kv: kv[1])[0]
    cand_top1 = max(cand_lp.items(), key=lambda kv: kv[1])[0]
    top5_ref = set(k for k, _ in sorted(ref_lp.items(), key=lambda kv: kv[1], reverse=True)[:5])
    top5_cand = set(k for k, _ in sorted(cand_lp.items(), key=lambda kv: kv[1], reverse=True)[:5])
    ref_items = sorted(ref_lp.items(), key=lambda kv: kv[1], reverse=True)[:20]
    z_ref = sum(math.exp(v) for _, v in ref_items)
    kl = 0.0
    max_abs = 0.0
    common_diffs = []
    for tid, rv in ref_items:
        p = math.exp(rv) / z_ref
        cv = cand_lp.get(tid, min(cand_lp.values()) - 2.0)
        kl += p * (rv - cv)
        if tid in cand_lp:
            d = abs(rv - cv)
            common_diffs.append(d)
            if d > max_abs:
                max_abs = d
    return {
        "top1_match": 1.0 if ref_top1 == cand_top1 else 0.0,
        "top5_overlap": len(top5_ref & top5_cand) / 5.0,
        "kl_top20": max(0.0, kl),
        "mean_lp_diff": sum(common_diffs) / max(1, len(common_diffs)),
        "max_lp_diff": max_abs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen4-35B-A3B-Gaudi2-FP8"))
    ap.add_argument("--out", default="/tmp/qsa_tilemax_eval.json")
    args = ap.parse_args()

    _install_tilemax_hooks()
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=524288,
        max_num_seqs=4,
        max_num_batched_tokens=8320,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )
    print(f"[eval] Engine loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    tok = llm.get_tokenizer()

    configs = [
        ("exact",       "exact",   256, 640),
        ("tm_256_640",  "tilemax", 256, 640),
        ("tm_128_640",  "tilemax", 128, 640),
        ("tm_128_768",  "tilemax", 128, 768),
        ("tm_64_640",   "tilemax",  64, 640),
    ]

    lengths = [65536, 131072, 262144]
    niah_prompts = {}
    synth_prompts = {}
    for L in lengths:
        niah_prompts[L] = build_multineedle_prompt(tok, L, seed=42 + L)
        synth_prompts[L] = build_synthesis_prompt(tok, L, seed=100 + L)
        print(f"[eval] Built L={L}: niah={len(niah_prompts[L][0])} tok, synth={len(synth_prompts[L])} tok", flush=True)

    sp_niah = SamplingParams(max_tokens=48, temperature=0.0)
    sp_synth = SamplingParams(max_tokens=64, temperature=0.0, logprobs=20)
    sp_speed = SamplingParams(max_tokens=1, temperature=0.0)

    results = {}
    ref_data = {}

    for name, mode, qt, msel in configs:
        MODE_CFG["mode"] = mode
        MODE_CFG["q_tile"] = qt
        MODE_CFG["m_sel"] = msel
        print(f"\n========== CONFIG: {name} (mode={mode}, q_tile={qt}, m_sel={msel}) ==========", flush=True)
        # Warmup 24K + 64K buckets so compiled graphs exist before timing
        llm.generate([TokensPrompt(prompt_token_ids=synth_prompts[65536][:24576])], sp_speed, use_tqdm=False)
        results[name] = {}

        for L in lengths:
            p_syn = synth_prompts[L]
            out_syn = llm.generate([TokensPrompt(prompt_token_ids=p_syn)], sp_synth, use_tqdm=False)[0]

            p_niah, needles = niah_prompts[L]
            out_niah = llm.generate([TokensPrompt(prompt_token_ids=p_niah)], sp_niah, use_tqdm=False)[0]
            niah_text = out_niah.outputs[0].text
            hits = sum(1 for code in needles if code in niah_text)

            syn_toks = list(out_syn.outputs[0].token_ids)
            syn_text = out_syn.outputs[0].text
            lp0_raw = out_syn.outputs[0].logprobs[0] if out_syn.outputs[0].logprobs else {}
            lp0 = {int(tid): float(obj.logprob) for tid, obj in lp0_raw.items()}

            # Pure warm prefill timing (max_tokens=1, after graphs for L are 100% warm)
            t_p0 = time.perf_counter()
            llm.generate([TokensPrompt(prompt_token_ids=p_syn)], sp_speed, use_tqdm=False)
            pf_wall = time.perf_counter() - t_p0
            pf_tps = len(p_syn) / pf_wall

            rec = {
                "prompt_len": len(p_syn),
                "pf_wall_s": round(pf_wall, 3),
                "pf_tps": round(pf_tps, 1),
                "niah_hits": hits,
                "niah_total": len(needles),
                "niah_text": niah_text.strip()[:160],
                "syn_text": syn_text.strip()[:160],
            }
            if name == "exact":
                ref_data[L] = {"lp0": lp0, "syn_toks": syn_toks}
                rec["vs_exact"] = {"top1_match": 1.0, "top5_overlap": 1.0, "kl_top20": 0.0, "prefix_match": len(syn_toks), "tok_agree": 1.0}
            else:
                cmp = compare_logprobs(ref_data[L]["lp0"], lp0)
                ref_t = ref_data[L]["syn_toks"]
                pref = 0
                for a, b in zip(ref_t, syn_toks):
                    if a == b:
                        pref += 1
                    else:
                        break
                agree = sum(1 for a, b in zip(ref_t, syn_toks) if a == b) / max(1, min(len(ref_t), len(syn_toks)))
                cmp["prefix_match"] = pref
                cmp["tok_agree"] = round(agree, 3)
                rec["vs_exact"] = {k: round(v, 4) if isinstance(v, float) else v for k, v in cmp.items()}

            results[name][str(L)] = rec
            ve = rec["vs_exact"]
            print(
                f"  {name:11s} L={L//1024:3d}K | PF={pf_tps:7.0f} tok/s ({pf_wall:5.2f}s) | "
                f"3-NIAH={hits}/3 | top1={int(ve['top1_match'])} top5={ve['top5_overlap']:.2f} "
                f"KL={ve['kl_top20']:.4f} prefix={ve['prefix_match']:2d}/64 agree={ve['tok_agree']:.2f}",
                flush=True,
            )

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[eval] Saved full results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
