#!/usr/bin/env python3
"""Phase 13 reusable Multi-Turn + Long-Context Accuracy & Degradation Gate.

Evaluates whether FP8 KV quantization (Phase A), sparse prefix caching (Phase B),
2-level hierarchical QSA indexing (Phase C), or MoE/GDN optimizations (Phase D/E)
cause accuracy degradation across realistic multi-turn long-context sessions:

  Scenario 1 (State-Tracking & Overwrite, 6 turns, ~16K -> ~128K tokens):
    - Multi-turn config/spec evolution with buried updates, arithmetic rule overrides,
      code modification continuity, long outputs (>128 tok crossing KV block boundaries),
      and final retrospective Turn-1 vs Turn-5 recall + multi-hop arithmetic check.
  Scenario 2 (Ultra-Long 512K Deep Multi-Turn Interrogation, 4 turns, ~480K -> ~505K):
    - Four buried project records at 10% / 35% / 65% / 90% depth, cross-project sum/diff,
      mid-session addendum overriding 2 records, and final synthesis + Python dict output.

Supports two complementary evaluation modes:
  1. Self-generated rollout (default): appends each turn's own generated assistant reply
     to chat history to test real end-to-end multi-turn stability and non-degeneration.
  2. Teacher-forced replay (`--replay-history <ref.json>`): replays a reference run's
     exact multi-turn assistant messages so per-turn Top-20 KL(ref || cand) is measured
     apples-to-apples at every turn from 16K to 505K without prefix-divergence noise.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from collections import Counter
from typing import Any

import torch
from transformers import AutoTokenizer

# Required when `--check-scales` sends `_inspect_scales` over `collective_rpc` to MP EngineCore.
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
from vllm import LLM, SamplingParams


def _make_filler_block(seed: int, tag: str) -> str:
    return "".join(
        f"[{tag}-LOG-{seed:03d}-{i:03d}] subsystem=node-{(i * 11 + seed * 7) % 89:02d} "
        f"queue_depth={(i * 3 + seed) % 31} temp_c={38 + (i + seed) % 15} "
        f"p99_ms={4.2 + ((i * 5 + seed) % 17) * 0.1:.1f} crc=ok heartbeat=nominal. "
        for i in range(48)
    )


def _pad_to_tokens(tok: Any, target_toks: int, seed: int, tag: str) -> str:
    unit = _make_filler_block(seed, tag)
    unit_t = max(1, len(tok.encode(unit, add_special_tokens=False)))
    reps = max(1, target_toks // unit_t)
    # Vary chunk slightly every 8 repetitions so content isn't trivially periodic
    parts = []
    for r in range(reps):
        if r % 8 == 0:
            parts.append(f"\n--- {tag} Segment {seed}.{r // 8} ---\n")
        parts.append(unit)
    return "".join(parts)


def _insert_at_ratios(tok: Any, total_toks: int, inserts: list[tuple[float, str]], seed: int, tag: str) -> str:
    unit = _make_filler_block(seed, tag)
    unit_t = max(1, len(tok.encode(unit, add_special_tokens=False)))
    ins_t = sum(len(tok.encode(txt, add_special_tokens=False)) for _, txt in inserts)
    rem_t = max(unit_t, total_toks - ins_t)
    total_units = max(len(inserts) + 1, rem_t // unit_t)

    sorted_ins = sorted(inserts, key=lambda x: x[0])
    out: list[str] = []
    prev_u = 0
    for idx, (ratio, txt) in enumerate(sorted_ins):
        target_u = max(prev_u + 1, min(total_units - (len(sorted_ins) - idx), int(total_units * ratio)))
        n_u = target_u - prev_u
        for r in range(n_u):
            if (prev_u + r) % 12 == 0:
                out.append(f"\n--- {tag} Block {seed}.{(prev_u + r) // 12} ---\n")
            out.append(unit)
        out.append("\n" + txt.strip() + "\n")
        prev_u = target_u
    for r in range(total_units - prev_u):
        if (prev_u + r) % 12 == 0:
            out.append(f"\n--- {tag} Block {seed}.{(prev_u + r) // 12} ---\n")
        out.append(unit)
    return "".join(out)


def build_scenario1_turns(tok: Any) -> list[dict[str, Any]]:
    """6-turn state-tracking & overwrite benchmark growing from ~16K -> ~128K tokens."""
    t1_spec = (
        "[SPEC-INIT-v1]\n"
        "Production Service Configuration Baseline (Turn 1):\n"
        "- ALPHA_TIMEOUT = 15\n"
        "- BETA_QUOTA = 400\n"
        "- GAMMA_MODE = STRICT\n"
        "- DELTA_ENDPOINT = v1/sync\n"
        "- EPSILON_RETRIES = 3\n"
        "[/SPEC-INIT-v1]"
    )
    t1_body = (
        _insert_at_ratios(tok, 15500, [(0.35, t1_spec)], seed=101, tag="S1T1")
        + "\n\nQuestion (Turn 1): Extract all 5 baseline configuration values from [SPEC-INIT-v1] "
        "in `KEY = VALUE` format, then write a concise Python function `validate_cfg(cfg: dict) -> list[str]` "
        "that checks `ALPHA_TIMEOUT > 0`, `BETA_QUOTA >= 100`, `GAMMA_MODE in {'STRICT', 'RELAXED'}`, "
        "`DELTA_ENDPOINT` starts with `'v1/'` or `'v2/'`, and `EPSILON_RETRIES >= 1`."
    )

    t2_upd = (
        "[CHANGELOG-TURN2]\n"
        "Configuration Update #1 (effective immediately):\n"
        "- ALPHA_TIMEOUT is updated from 15 to 45.\n"
        "- BETA_QUOTA is doubled from 400 to 800.\n"
        "All other keys remain unchanged.\n"
        "[/CHANGELOG-TURN2]"
    )
    t2_body = (
        _insert_at_ratios(tok, 15500, [(0.60, t2_upd)], seed=102, tag="S1T2")
        + "\n\nQuestion (Turn 2): Based on [CHANGELOG-TURN2] and our Turn 1 baseline, "
        "list the current effective value of all 5 keys and state which two keys changed."
    )

    t3_upd = (
        "[POLICY-TURN3]\n"
        "Configuration Update #2 & Derived Policy:\n"
        "- GAMMA_MODE is switched from STRICT to RELAXED.\n"
        "- Policy Rule P3: Whenever GAMMA_MODE is RELAXED, effective EPSILON_RETRIES is increased "
        "by +2 over its base value (3 + 2 = 5).\n"
        "[/POLICY-TURN3]"
    )
    t3_body = (
        _insert_at_ratios(tok, 15500, [(0.45, t3_upd)], seed=103, tag="S1T3")
        + "\n\nQuestion (Turn 3): State the new effective GAMMA_MODE and effective EPSILON_RETRIES "
        "after applying Policy Rule P3, then update `validate_cfg` to also enforce that when "
        "`GAMMA_MODE == 'RELAXED'`, `EPSILON_RETRIES` must be at least 5."
    )

    t4_upd = (
        "[INCIDENT-TURN4]\n"
        "Configuration Update #3 (post-incident adjustment):\n"
        "- DELTA_ENDPOINT is migrated from v1/sync to v2/stream.\n"
        "- BETA_QUOTA is reduced from 800 to 650.\n"
        "[/INCIDENT-TURN4]"
    )
    t4_body = (
        _insert_at_ratios(tok, 23500, [(0.70, t4_upd)], seed=104, tag="S1T4")
        + "\n\nQuestion (Turn 4): List ONLY the keys modified in [INCIDENT-TURN4] with both "
        "their immediately preceding values and their new values."
    )

    t5_upd = (
        "[OVERRIDE-TURN5]\n"
        "Safety Cap Rule P5:\n"
        "- Whenever DELTA_ENDPOINT starts with 'v2/', effective ALPHA_TIMEOUT is strictly capped at 30 "
        "(overriding Turn 2's 45).\n"
        "[/OVERRIDE-TURN5]"
    )
    t5_body = (
        _insert_at_ratios(tok, 23500, [(0.25, t5_upd)], seed=105, tag="S1T5")
        + "\n\nQuestion (Turn 5): Apply Safety Cap Rule P5 to our current state and list the complete "
        "final effective table for all 5 keys (`ALPHA_TIMEOUT`, `BETA_QUOTA`, `GAMMA_MODE`, "
        "`DELTA_ENDPOINT`, `EPSILON_RETRIES`), explaining briefly why `ALPHA_TIMEOUT` and "
        "`EPSILON_RETRIES` have their final values."
    )

    t6_body = (
        _pad_to_tokens(tok, 31500, seed=106, tag="S1T6")
        + "\n\nQuestion (Turn 6 - Final Audit): Without changing any config values, answer concisely:\n"
        "1) For ALPHA_TIMEOUT, BETA_QUOTA, and DELTA_ENDPOINT, give `ORIGINAL (Turn 1) -> FINAL (Turn 5)`.\n"
        "2) Compute the exact integer sum: `ALPHA_TIMEOUT_final + BETA_QUOTA_final + EPSILON_RETRIES_final`."
    )

    return [
        {
            "turn": 1,
            "user": t1_body,
            "max_tokens": 256,
            "checks": ["15", "400", "STRICT", "v1/sync", "3", "def validate_cfg"],
        },
        {
            "turn": 2,
            "user": t2_body,
            "max_tokens": 160,
            "checks": ["45", "800", "STRICT", "v1/sync", "3"],
        },
        {
            "turn": 3,
            "user": t3_body,
            "max_tokens": 256,
            "checks": ["RELAXED", "5", "def validate_cfg"],
        },
        {
            "turn": 4,
            "user": t4_body,
            "max_tokens": 160,
            "checks": ["v1/sync", "v2/stream", "800", "650"],
        },
        {
            "turn": 5,
            "user": t5_body,
            "max_tokens": 200,
            "checks": ["30", "650", "RELAXED", "v2/stream", "5"],
        },
        {
            "turn": 6,
            "user": t6_body,
            "max_tokens": 180,
            "checks": ["15", "30", "400", "650", "v1/sync", "v2/stream", "685"],
        },
    ]


def build_scenario2_turns(tok: Any) -> list[dict[str, Any]]:
    """4-turn ultra-long 480K -> 505K deep interrogation & mid-session override benchmark."""
    inserts = [
        (0.10, "[PROJECT-RECORD-A] Project KESTREL | Lead: Dr. Lin | Budget: 420 | Code: KST-7194"),
        (0.35, "[PROJECT-RECORD-B] Project FALCON | Lead: Eng. Patel | Budget: 580 | Code: FLC-3829"),
        (0.65, "[PROJECT-RECORD-C] Project OSPREY | Lead: Dr. Novak | Budget: 315 | Code: OSP-6402"),
        (0.90, "[PROJECT-RECORD-D] Project MERLIN | Lead: Eng. Sato | Budget: 685 | Code: MRL-9051"),
    ]
    t1_body = (
        _insert_at_ratios(tok, 476000, inserts, seed=201, tag="S2T1")
        + "\n\nQuestion (Turn 1): Based ONLY on the four PROJECT-RECORD entries in the archive above, "
        "list each project's exact Code, Lead, and Budget in order (KESTREL, FALCON, OSPREY, MERLIN)."
    )

    t2_body = (
        "Question (Turn 2): Using those exact four budgets from Turn 1:\n"
        "1) Compute the exact total budget across all four projects.\n"
        "2) Name the highest-budget project, the lowest-budget project, and their exact budget difference."
    )

    t3_add = (
        "[ARCHIVE-ADDENDUM-T3]\n"
        "Official Mid-Year Revision:\n"
        "- Project OSPREY budget is increased by +185 (from 315 to 500), and its Code is updated from OSP-6402 to OSP-8810.\n"
        "- Project KESTREL lead is transferred from Dr. Lin to Dr. Chen (Code KST-7194 and Budget 420 unchanged).\n"
        "[/ARCHIVE-ADDENDUM-T3]"
    )
    t3_body = (
        _insert_at_ratios(tok, 9500, [(0.50, t3_add)], seed=203, tag="S2T3")
        + "\n\nQuestion (Turn 3): Apply [ARCHIVE-ADDENDUM-T3] to our archive records. "
        "Report the updated records for KESTREL and OSPREY and compute the new 4-project total budget."
    )

    t4_body = (
        _pad_to_tokens(tok, 9500, seed=204, tag="S2T4")
        + "\n\nQuestion (Turn 4 - Final Synthesis): Output a concise Python dict literal `FINAL_PROJECTS` "
        "mapping each of the 4 project names (`KESTREL`, `FALCON`, `OSPREY`, `MERLIN`) to its final "
        "`{'lead': ..., 'budget': ..., 'code': ...}` reflecting Turn 3 revisions, and state the final "
        "total budget on the last line."
    )

    return [
        {
            "turn": 1,
            "user": t1_body,
            "max_tokens": 384,
            "checks": ["KST-7194", "Dr. Lin", "420", "FLC-3829", "Patel", "580", "OSP-6402", "Novak", "315", "MRL-9051", "Sato", "685"],
        },
        {
            "turn": 2,
            "user": t2_body,
            "max_tokens": 256,
            "checks": ["2000", "MERLIN", "OSPREY", "370"],
        },
        {
            "turn": 3,
            "user": t3_body,
            "max_tokens": 320,
            "checks": ["Dr. Chen", "KST-7194", "500", "OSP-8810", "2185"],
        },
        {
            "turn": 4,
            "user": t4_body,
            "max_tokens": 512,
            "checks": ["FINAL_PROJECTS", "Dr. Chen", "KST-7194", "FLC-3829", "Patel", "OSP-8810", "500", "MRL-9051", "Sato", "2185"],
        },
    ]


def _repetition_score(token_ids: list[int], n: int = 8) -> float:
    """Fraction of n-grams that are repeats (0.0 = no repetition; >0.35 indicates looping)."""
    if len(token_ids) < n * 2:
        return 0.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    cnt = Counter(grams)
    repeated = sum(v - 1 for v in cnt.values() if v > 1)
    return repeated / max(1, len(grams))


def _check_facts(text: str, checks: list[str]) -> tuple[int, int, list[str]]:
    # Normalize commas in numbers (e.g. "2,000" -> "2000") for fair numeric matching
    norm = re.sub(r"(?<=\d),(?=\d)", "", text)
    missing = [c for c in checks if c not in norm]
    return len(checks) - len(missing), len(checks), missing


def _inspect_scales(worker: Any) -> list[tuple[int, float, float, int, int, int]]:
    from vllm_gaudi.models.qwen4_moe import HpuQwen4MoeQSAAttention

    out = []
    for m in worker.model_runner.model.modules():
        if isinstance(m, HpuQwen4MoeQSAAttention):
            sc = getattr(m, "_kv_block_scales", None)
            if sc is not None:
                sc_cpu = sc.detach().cpu()
                s4 = sc_cpu[:, :4].float()
                if sc_cpu.shape[1] >= 5:
                    ts = sc_cpu.contiguous().view(torch.int32)[:, 4]
                    n_open = int((ts > 0).sum().item())
                    sealed_nz = (ts == 0) & (s4.abs().sum(dim=-1) > 0)
                else:
                    n_open = 0
                    sealed_nz = s4.abs().sum(dim=-1) > 0
                n_nz = int(sealed_nz.sum().item())
                if n_nz > 0:
                    act = s4[sealed_nz]
                    zero_ch = int((act == 0).sum().item())
                    nan_ch = int((~torch.isfinite(act)).sum().item())
                    out.append((n_nz, round(float(act.min()), 6), round(float(act.max()), 4), zero_ch, nan_ch, n_open))
                else:
                    out.append((0, 0.0, 0.0, 0, 0, n_open))
    return out


def kl_top20_union(dp: dict[str, float], dq: dict[str, float]) -> float:
    if not dp or not dq:
        return float("nan")
    dp = {str(k): float(v) for k, v in dp.items()}
    dq = {str(k): float(v) for k, v in dq.items()}
    keys = set(dp) | set(dq)
    fp = min(dp.values()) - 2.0
    fq = min(dq.values()) - 2.0
    mp = max(dp.values())
    mq = max(dq.values())
    ep = {k: math.exp(dp.get(k, fp) - mp) for k in keys}
    eq = {k: math.exp(dq.get(k, fq) - mq) for k in keys}
    zp = sum(ep.values())
    zq = sum(eq.values())
    return max(0.0, sum((ep[k] / zp) * (math.log(ep[k] / zp) - math.log(eq[k] / zq)) for k in keys))


def run_scenario(
    llm: LLM,
    tok: Any,
    mode: str,
    scen_name: str,
    turns: list[dict[str, Any]],
    check_scales: bool,
    replay_replies: list[str] | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, str]] = []
    results: list[dict[str, Any]] = []

    for idx, spec in enumerate(turns):
        messages.append({"role": "user", "content": spec["user"]})
        prompt = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_toks = len(tok.encode(prompt, add_special_tokens=False))
        sp = SamplingParams(temperature=0.0, max_tokens=spec["max_tokens"], logprobs=20)
        t0 = time.perf_counter()
        o0 = llm.generate([prompt], sp, use_tqdm=False)[0].outputs[0]
        wall = time.perf_counter() - t0

        text = o0.text.strip()
        tids = list(o0.token_ids)
        lps = [{str(k): float(v.logprob) for k, v in step_lp.items()} for step_lp in (o0.logprobs or [])[:6]]
        top3 = sorted([(str(k), round(float(v.logprob), 6)) for k, v in o0.logprobs[0].items()], key=lambda x: -x[1])[:3]
        hits, total, missing = _check_facts(text, spec["checks"])
        rep_sc = round(_repetition_score(tids), 4)

        rec: dict[str, Any] = {
            "turn": spec["turn"],
            "prompt_toks": prompt_toks,
            "gen_toks": len(tids),
            "wall_s": round(wall, 3),
            "hits": hits,
            "total": total,
            "missing": missing,
            "rep_score": rep_sc,
            "top3": top3,
            "text": text,
            "token_ids": tids,
            "lps": lps,
        }
        if check_scales:
            scs = llm.llm_engine.engine_core.collective_rpc(_inspect_scales)[0]
            rec["kv_blk_sc_zero"] = [x[3] for x in scs]
            rec["kv_blk_sc_nan"] = [x[4] for x in scs]
            rec["kv_blk_sc_L0"] = scs[0] if scs else []
            rec["kv_blk_sc_L9"] = scs[-1] if scs else []
        results.append(rec)

        status_str = f"hits={hits}/{total}" + (f" MISSING={missing}" if missing else "")
        print(
            f"[{mode.upper()} {scen_name} T{spec['turn']}] ptok={prompt_toks:6d} gtok={len(tids):3d} "
            f"wall={wall:6.2f}s {status_str} rep={rep_sc:.3f} top1={top3[0]}",
            flush=True,
        )

        # Feed either reference reply (for exact teacher-forced KL) or own reply (true rollout)
        assistant_msg = replay_replies[idx] if replay_replies is not None else text
        messages.append({"role": "assistant", "content": assistant_msg})

    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 13 Multi-Turn + Long-Context Accuracy Gate")
    ap.add_argument("--mode", required=True, help="Label for this run (e.g. bf16ref, unified, legacy)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--model", default=os.environ.get("MODEL_PATH", ""), help="Model checkpoint path")
    ap.add_argument("--replay-history", default=None, help="Optional reference JSON to replay assistant history")
    ap.add_argument("--enable-prefix-caching", action="store_true", help="Enable prefix caching")
    ap.add_argument("--scenarios", default="s1,s2", help="Comma-separated scenarios to run: s1,s2")
    ap.add_argument("--check-scales", action="store_true", help="Audit kv_blk_sc after every turn")
    args = ap.parse_args()

    if not args.model:
        raise ValueError("Pass --model or set MODEL_PATH")

    replay_data = json.load(open(args.replay_history)) if args.replay_history else None
    scens = [s.strip() for s in args.scenarios.split(",") if s.strip()]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=524288,
        max_num_seqs=4,
        max_num_batched_tokens=8320,
        gpu_memory_utilization=0.88,
        enable_prefix_caching=args.enable_prefix_caching,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
    )

    out_obj: dict[str, Any] = {
        "mode": args.mode,
        "replay_history": bool(args.replay_history),
        "enable_prefix_caching": args.enable_prefix_caching,
        "scenarios": {},
    }

    if "s1" in scens:
        turns1 = build_scenario1_turns(tok)
        rep1 = [r["text"] for r in replay_data["scenarios"]["s1_state_128k"]] if replay_data else None
        out_obj["scenarios"]["s1_state_128k"] = run_scenario(
            llm, tok, args.mode, "S1-128K", turns1, args.check_scales, replay_replies=rep1
        )
    if "s2" in scens:
        turns2 = build_scenario2_turns(tok)
        rep2 = [r["text"] for r in replay_data["scenarios"]["s2_deep_512k"]] if replay_data else None
        out_obj["scenarios"]["s2_deep_512k"] = run_scenario(
            llm, tok, args.mode, "S2-512K", turns2, args.check_scales, replay_replies=rep2
        )

    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)
    print(f"[{args.mode.upper()}] SAVED {args.out}", flush=True)


if __name__ == "__main__":
    main()
