#!/usr/bin/env python3
"""Reusable Phase 11 A/B server benchmark & Decode guardrail validator.

Measures streaming TTFT, Prefill throughput, Decode throughput, TPOT, and maxStall
against a live OpenAI-compatible vLLM server across:
  - Pure Decode BS=1 & BS=12 (Greedy + Non-Greedy)
  - C=1 exact-boundary + tail-crossing prompts (4K, 8K+5, 16K, 32K+4, 64K, 128K+99, 256K)
  - C=2 concurrent prompts (4K+30, 8K+9, 16K, 32K, 64K, 128K, optional 256K/512K)
  - C=4 x 64K concurrent decode-protection stress test
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import statistics
import time
import urllib.request
from typing import Any


WORDS = (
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


def build_prompt_approx(target_tokens: int, seed: int) -> str:
    """Build varied non-repeating English prose of approximately target_tokens."""
    rng = random.Random(seed)
    # Each space-prefixed common word from WORDS tokenizes to ~1.05 tokens in Qwen4.
    n_words = max(20, int((target_tokens - 24) / 1.05))
    parts = [f"Document {seed}: "]
    for i in range(n_words):
        w = rng.choice(WORDS)
        parts.append(w + (". " if i % 20 == 19 else " "))
    parts.append("Summarize the key architecture themes in detail.")
    return "".join(parts)


def stream_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if top_p is not None:
        payload["top_p"] = top_p
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    max_gap_ms = 0.0
    prompt_toks = 0
    comp_toks = 0
    chunks = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            usage = obj.get("usage")
            if usage:
                prompt_toks = int(usage.get("prompt_tokens", prompt_toks))
                comp_toks = int(usage.get("completion_tokens", comp_toks))
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                elif t_prev is not None:
                    gap = (now - t_prev) * 1000.0
                    if gap > max_gap_ms:
                        max_gap_ms = gap
                t_prev = now
                chunks += 1
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = max((t_end - t_first) if t_first is not None else 1e-6, 1e-6)
    dec_tok = max(comp_toks - 1, 1) if comp_toks > 1 else max(chunks - 1, 1)
    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_s * 1000.0,
        "total_ms": (t_end - t0) * 1000.0,
        "prefill_tps": prompt_toks / max(ttft_s, 1e-6),
        "decode_tps": dec_tok / dec_s,
        "tpot_ms": (dec_s * 1000.0) / dec_tok,
        "max_stall_ms": max_gap_ms,
    }


def run_batch(
    base_url: str,
    model: str,
    concurrency: int,
    target_tokens: int,
    max_tokens: int,
    seed_base: int,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> dict[str, Any]:
    prompts = [build_prompt_approx(target_tokens, seed_base + i) for i in range(concurrency)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [
            pool.submit(
                stream_request,
                base_url,
                model,
                p,
                max_tokens,
                temperature,
                top_k,
                top_p,
            )
            for p in prompts
        ]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_in = sum(r["prompt_tokens"] for r in res)
    tot_out = sum(r["completion_tokens"] for r in res)
    ttfts = sorted(r["ttft_ms"] for r in res)
    # Effective aggregate prefill throughput = total input tokens / max TTFT
    agg_prefill_tps = tot_in / (max(ttfts) / 1000.0)
    # Effective aggregate decode throughput across completion phase
    agg_dec_tps = sum(r["decode_tps"] for r in res)
    med_tpot = statistics.median(r["tpot_ms"] for r in res)
    max_stall = max(r["max_stall_ms"] for r in res)
    return {
        "c": concurrency,
        "target": target_tokens,
        "in_toks": [r["prompt_tokens"] for r in res],
        "out_toks": [r["completion_tokens"] for r in res],
        "ttfts_ms": [round(x, 1) for x in ttfts],
        "agg_prefill_tps": round(agg_prefill_tps, 1),
        "agg_decode_tps": round(agg_dec_tps, 1),
        "med_tpot_ms": round(med_tpot, 2),
        "max_stall_ms": round(max_stall, 1),
        "wall_s": round(wall_s, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--out", default="/tmp/phase11_eval.json")
    args = ap.parse_args()

    report: dict[str, Any] = {"url": args.url, "mode": args.mode, "results": []}

    def rec(tag: str, r: dict[str, Any]) -> None:
        r["tag"] = tag
        report["results"].append(r)
        print(
            f"[{tag:16s}] in={r['in_toks']} ttft={r['ttfts_ms']}ms "
            f"prefill={r['agg_prefill_tps']:7.0f} tok/s | "
            f"dec={r['agg_decode_tps']:6.1f} tok/s tpot={r['med_tpot_ms']:5.2f}ms "
            f"maxStall={r['max_stall_ms']:6.1f}ms",
            flush=True,
        )

    # 1. Pure Decode guardrails (BS=1 & BS=12, Greedy + Non-Greedy)
    rec("dec_bs1_greedy", run_batch(args.url, args.model, 1, 128, 256, 100, temperature=0.0))
    rec("dec_bs1_topk", run_batch(args.url, args.model, 1, 128, 256, 110, temperature=1.0, top_k=20, top_p=0.95))
    rec("dec_bs12_greedy", run_batch(args.url, args.model, 12, 128, 256, 120, temperature=0.0))
    rec("dec_bs12_topk", run_batch(args.url, args.model, 12, 128, 256, 140, temperature=1.0, top_k=20, top_p=0.95))

    # 2. C=1 Prefill (exact boundaries + tiny tail crossings +5, +4, +99)
    c1_out = 256 if args.mode == "quick" else 2048
    c1_cases = [
        ("c1_4k", 4080),
        ("c1_8k_p5", 8200),
        ("c1_16k", 16340),
        ("c1_32k_p4", 32780),
        ("c1_64k", 65480),
        ("c1_128k_p99", 131170),
        ("c1_256k", 262050),
    ]
    if args.mode == "full":
        c1_cases.append(("c1_512k", 524000))
    for i, (tag, tgt) in enumerate(c1_cases):
        rec(tag, run_batch(args.url, args.model, 1, tgt, c1_out, 200 + i * 10, temperature=0.0))

    # 3. C=2 Concurrent Prefill + Decode
    c2_out = 512 if args.mode == "quick" else 2048
    c2_cases = [
        ("c2_4k_p30", 4125),
        ("c2_8k_p9", 8205),
        ("c2_16k", 16360),
        ("c2_32k", 32800),
        ("c2_64k", 65480),
        ("c2_128k", 131020),
    ]
    if args.mode == "full":
        c2_cases.extend([("c2_256k", 261980), ("c2_512k", 524100)])
    for i, (tag, tgt) in enumerate(c2_cases):
        rec(tag, run_batch(args.url, args.model, 2, tgt, c2_out, 400 + i * 10, temperature=0.0))

    # 4. C=4 x 64K Concurrent Decode Protection Stress Test
    c4_out = 384 if args.mode == "quick" else 1024
    rec("c4_64k", run_batch(args.url, args.model, 4, 65480, c4_out, 600, temperature=0.0))

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
