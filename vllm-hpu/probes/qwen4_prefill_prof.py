#!/usr/bin/env python3
"""Offline per-module prefill chunk profiler for Qwen4-35B-A3B on Gaudi2 (vllm-gaudi).

Runs an in-process vLLM engine with the production serving configuration and
records, for every full 8192-token prefill chunk, the wall time of the model
forward and (in ``--mode detail``) a per-module split obtained by inserting
dynamo-disabled ``torch.hpu.synchronize()`` marks between submodule calls.

Detail mode adds graph breaks at module boundaries, so its total is inflated by
host launch latency; use ``--mode total`` for undistorted chunk times.

Usage (on the Gaudi2 host, with the serving env exported):
  python qwen4_prefill_prof.py --model <MODEL_DIR> --mode detail \
      --prompt-lens 16384,262144 --out prof.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict


def _setup_env() -> None:
    defaults = {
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
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)


_setup_env()

import torch  # noqa: E402

PROF: dict = {
    "mode": "total",
    "on": False,
    "label": None,
    "last": 0.0,
    "acc": defaultdict(float),
    "ltype": "",
    "records": [],
    "chunk": 8192,
}


@torch._dynamo.disable
def _mark(label: str) -> None:
    if not PROF["on"] or PROF["mode"] != "detail":
        return
    torch.hpu.synchronize()
    now = time.perf_counter()
    if PROF["label"] is not None:
        PROF["acc"][PROF["label"]] += now - PROF["last"]
    PROF["label"] = f"{PROF['ltype']}.{label}" if PROF["ltype"] else label
    PROF["last"] = now


@torch._dynamo.disable
def _set_ltype(lt: str) -> None:
    PROF["ltype"] = lt


def _install_hooks() -> None:
    import vllm_gaudi.models.qwen4_moe as qm
    import vllm_gaudi.models.qwen3_5 as q35

    # ---- Model forward: per-chunk total timing -------------------------------
    model_cls = qm.HpuQwen4MoeModel
    orig_model_fwd = model_cls.forward

    def model_forward(self, input_ids, positions, *args, **kwargs):
        n = positions.shape[-1] if positions.ndim == 2 else positions.numel()
        active = n == PROF["chunk"]
        if active:
            torch.hpu.synchronize()
            ctx = int(positions.reshape(-1)[0].item()) if positions.ndim == 1 else int(positions[0, 0].item())
            PROF["acc"] = defaultdict(float)
            PROF["label"] = None
            PROF["ltype"] = ""
            PROF["on"] = True
            t0 = time.perf_counter()
            PROF["last"] = t0
            _mark("pre_layers")
        out = orig_model_fwd(self, input_ids, positions, *args, **kwargs)
        if active:
            _mark("end")
            torch.hpu.synchronize()
            t1 = time.perf_counter()
            PROF["on"] = False
            PROF["records"].append(
                {"ctx": ctx, "total_s": t1 - t0, "segments": dict(PROF["acc"])}
            )
        return out

    model_cls.forward = model_forward

    if os.environ.get("QWEN4_PROF_MODE", "total") != "detail":
        return

    # ---- Decoder layer split -------------------------------------------------
    layer_cls = qm.HpuQwen4MoeDecoderLayer

    def layer_forward(
        self,
        hidden_states,
        prev_block_output,
        prev_injection,
        positions,
        input_ids=None,
        attn_step_meta=None,
        ple_emb=None,
        ple_step_meta=None,
    ):
        _set_ltype("gdn" if self.layer_type == "linear_attention" else "qsa")
        attn_hc = self.attn_hyper_connection
        if self.ple is not None:
            _mark("ple")
            if prev_block_output is not None:
                hidden_states = attn_hc.combine(hidden_states, prev_block_output, prev_injection)
                prev_block_output = None
                prev_injection = None
            hidden_states = self.ple(
                hidden_states, input_ids=input_ids, ple_emb=ple_emb, ple_step_meta=ple_step_meta
            )
        _mark("hc_attn")
        hidden_states, block_input, injection = attn_hc.combine_and_mix(
            hidden_states, prev_block_output, prev_injection
        )
        _mark("attn")
        if self.layer_type == "linear_attention":
            attn_out = self.linear_attn(hidden_states=block_input, gdn_step_meta=attn_step_meta)
        elif isinstance(self.self_attn, qm.HpuQwen4MoeQSAAttention):
            attn_out = self.self_attn(
                positions=positions, hidden_states=block_input, qsa_step_meta=attn_step_meta
            )
        else:
            attn_out = self.self_attn(positions=positions, hidden_states=block_input)
        _mark("hc_mlp")
        hidden_states, block_input, injection = self.mlp_hyper_connection.combine_and_mix(
            hidden_states, attn_out, injection
        )
        _mark("moe_router")
        mlp_out = self.mlp(block_input)
        _mark("between")
        _set_ltype("")
        return hidden_states, mlp_out, injection

    layer_cls.forward = layer_forward

    # ---- MoE: routed experts vs router/shared --------------------------------
    exp_cls = qm.HpuGaudi2FP8Experts
    orig_exp_fwd = exp_cls.forward

    def exp_forward(self, x, topk_ids, topk_weights):
        _mark("moe_experts")
        out = orig_exp_fwd(self, x, topk_ids, topk_weights)
        _mark("moe_shared")
        return out

    exp_cls.forward = exp_forward

    # ---- QSA: indexer top-k and sparse attention ------------------------------
    idx_cls = qm.HpuQSAIndexer
    orig_sel = idx_cls.select_topk_groups

    def sel_wrap(self, *a, **k):
        _mark("qsa_indexer")
        out = orig_sel(self, *a, **k)
        _mark("qsa_sparse_attn")
        return out

    idx_cls.select_topk_groups = sel_wrap

    attn_cls = qm.HpuQwen4MoeQSAAttention
    orig_sparse = attn_cls._sparse_gqa_from_selected_groups

    def sparse_wrap(self, *a, **k):
        out = orig_sparse(self, *a, **k)
        _mark("qsa_out_proj")
        return out

    attn_cls._sparse_gqa_from_selected_groups = sparse_wrap

    # ---- GDN: conv / chunked delta rule --------------------------------------
    orig_conv = q35.hpu_causal_conv1d_fn
    orig_core = q35.hpu_chunk_gated_delta_rule

    def conv_wrap(*a, **k):
        _mark("gdn_conv")
        out = orig_conv(*a, **k)
        return out

    def core_wrap(*a, **k):
        _mark("gdn_core")
        out = orig_core(*a, **k)
        _mark("gdn_out")
        return out

    q35.hpu_causal_conv1d_fn = conv_wrap
    q35.hpu_chunk_gated_delta_rule = core_wrap

    # ---- MTP prefill fast path -----------------------------------------------
    mtp_cls = qm.HpuQwen4MoeMTP
    if hasattr(mtp_cls, "forward_qwen4_prefill_fast"):
        orig_mtp = mtp_cls.forward_qwen4_prefill_fast

        def mtp_wrap(self, *a, **k):
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            out = orig_mtp(self, *a, **k)
            torch.hpu.synchronize()
            PROF.setdefault("mtp_s", []).append(time.perf_counter() - t0)
            return out

        mtp_cls.forward_qwen4_prefill_fast = mtp_wrap


def _make_ids(n: int, seed: int) -> list[int]:
    import random

    rng = random.Random(seed)
    # Natural-ish token ids from the common vocabulary range (avoid specials).
    return [rng.randint(1000, 120000) for _ in range(n)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["total", "detail"], default="total")
    ap.add_argument("--prompt-lens", default="16384,131072")
    ap.add_argument("--warmup-lens", default="16384")
    ap.add_argument("--max-model-len", type=int, default=1048576)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--mtp", type=int, default=2)
    ap.add_argument("--out", default="qwen4_prefill_prof.json")
    ap.add_argument("--text-prompts", default="", help="optional file with natural text to tokenize")
    args = ap.parse_args()

    os.environ["QWEN4_PROF_MODE"] = args.mode
    PROF["mode"] = args.mode
    _install_hooks()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kwargs = dict(
        model=args.model,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        max_num_seqs=12,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=False,
    )
    if args.mtp > 0:
        kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": args.mtp}
    t_load = time.perf_counter()
    llm = LLM(**kwargs)
    print(f"[prof] engine ready in {time.perf_counter() - t_load:.1f}s", flush=True)

    tok = llm.get_tokenizer()
    base_ids: list[int] = []
    if args.text_prompts and os.path.exists(args.text_prompts):
        base_ids = tok.encode(open(args.text_prompts, encoding="utf-8").read())

    def ids_for(n: int, seed: int) -> list[int]:
        if base_ids:
            out = []
            while len(out) < n:
                out.extend(base_ids)
            return out[:n]
        return _make_ids(n, seed)

    sp = SamplingParams(max_tokens=1, temperature=0.0)
    results = {"mode": args.mode, "runs": []}
    for i, n in enumerate([int(x) for x in args.warmup_lens.split(",") if x]):
        PROF["records"] = []
        llm.generate([TokensPrompt(prompt_token_ids=ids_for(n, 100 + i))], sp, use_tqdm=False)
        print(f"[prof] warmup {n} done", flush=True)
    for i, n in enumerate([int(x) for x in args.prompt_lens.split(",") if x]):
        PROF["records"] = []
        PROF["mtp_s"] = []
        t0 = time.perf_counter()
        llm.generate([TokensPrompt(prompt_token_ids=ids_for(n, 200 + i))], sp, use_tqdm=False)
        wall = time.perf_counter() - t0
        recs = list(PROF["records"])
        fwd = sum(r["total_s"] for r in recs)
        run = {
            "prompt_len": n,
            "wall_s": wall,
            "tok_s": n / wall,
            "chunks": len(recs),
            "fwd_sum_s": fwd,
            "mtp_sum_s": sum(PROF.get("mtp_s", [])),
            "records": recs,
        }
        results["runs"].append(run)
        print(
            f"[prof] len={n} wall={wall:.2f}s tok/s={n / wall:.0f} chunks={len(recs)} "
            f"fwd_sum={fwd:.2f}s mtp_sum={run['mtp_sum_s']:.2f}s",
            flush=True,
        )
        if args.mode == "detail" and recs:
            agg: dict = defaultdict(float)
            for r in recs:
                for k, v in r["segments"].items():
                    agg[k] += v
            tot = sum(agg.values())
            for k, v in sorted(agg.items(), key=lambda kv: -kv[1]):
                print(f"    {k:28s} {v * 1000 / len(recs):9.1f} ms/chunk  {100 * v / tot:5.1f}%")
    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    print(f"[prof] wrote {args.out}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
