#!/usr/bin/env python3
"""Phase 13 reusable Streaming Speed & Sanity Matrix Benchmark (C=1/2/4 x 4K..512K).

Runs concurrent OpenAI-compatible streaming requests against a live vLLM server
(e.g. serve_qwen4_35b_a3b_gaudi2.sh) and measures for every (concurrency, ctx_len) cell:
  - TTFT (min / avg / max, seconds)
  - Effective system Prefill throughput (total_prompt_tokens / ttft_max, tok/s)
  - Aggregate Decode throughput (sum(gen_toks) / decode_window, tok/s) & per-req Decode tok/s
  - Inter-token latency maxGap (ms) & total Wall time (s)
  - Built-in data integrity audit on EVERY request:
      * 3 unique buried needles at 15% / 50% / 85% depth (hits/total)
      * Output length check + 8-gram repetition/degeneration score + NaN/empty check
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections import Counter
from typing import Any

import aiohttp
from transformers import AutoTokenizer


def _repetition_score(text: str, n: int = 12) -> float:
    words = text.split()
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    cnt = Counter(grams)
    rep = sum(v - 1 for v in cnt.values() if v > 1)
    return rep / max(1, len(grams))


def build_prompt_with_needles(
    tok: Any,
    target_toks: int,
    seed: int,
    req_idx: int,
    max_tokens: int = 512,
) -> tuple[str, tuple[str, str, str], int]:
    c1 = f"ATL-{1000 + (seed * 73 + req_idx * 19) % 8999}"
    c2 = f"ORI-{1000 + (seed * 97 + req_idx * 31) % 8999}"
    c3 = f"HEL-{1000 + (seed * 53 + req_idx * 47) % 8999}"
    n1 = f"\n[REC-A-{seed}-{req_idx}] Project Atlas launch token is {c1}.\n"
    n2 = f"\n[REC-B-{seed}-{req_idx}] Sector Orion vault token is {c2}.\n"
    n3 = f"\n[REC-C-{seed}-{req_idx}] Module Helios calibration token is {c3}.\n"
    target_words = max(450, int(max_tokens * 1.05))
    n_secs = 12 if max_tokens >= 2048 else (10 if max_tokens >= 1536 else (8 if max_tokens >= 1024 else (6 if max_tokens >= 640 else 4)))
    question = (
        "\n\nTask:\n"
        "1) First, on the first three lines, list the three exact tokens from the records above:\n"
        "   - Project Atlas launch token\n"
        "   - Sector Orion vault token\n"
        "   - Module Helios calibration token\n"
        f"2) Immediately after those three lines, write a thorough, structured technical design report "
        f"(at least {target_words} words across {n_secs} numbered sections with concrete equations, "
        f"failure-mode walk-throughs, and worked numerical examples) explaining how distributed telemetry "
        f"anomaly detection, thermal margin budgeting, and end-to-end checksum verification "
        f"work together in high-density accelerator clusters."
    )
    unit = "".join(
        f"Telemetry {seed}-{req_idx}-{i:03d}: rack={(i * 7 + seed + req_idx) % 64:02d} "
        f"node={(i * 13 + req_idx * 5) % 97:02d} temp={40 + (i + seed) % 14}C "
        f"qdepth={(i * 3 + req_idx) % 29} crc=0x{(i * 257 + seed * 17 + req_idx) % 65535:04x} nominal. "
        for i in range(16)
    )
    unit_t = max(1, len(tok.encode(unit, add_special_tokens=False)))
    oh_t = len(tok.encode(n1 + n2 + n3 + question, add_special_tokens=False)) + 48
    nb = max(4, (target_toks - oh_t) // unit_t)
    b1 = max(1, int(nb * 0.15))
    b2 = max(1, int(nb * 0.35))
    b3 = max(1, int(nb * 0.35))
    b4 = max(1, nb - b1 - b2 - b3)
    body = unit * b1 + n1 + unit * b2 + n2 + unit * b3 + n3 + unit * b4 + question
    est_toks = len(tok.encode(body, add_special_tokens=False)) + 20
    return body, (c1, c2, c3), est_toks


async def run_one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    tok: Any,
    prompt: str,
    needles: tuple[str, str, str],
    max_tokens: int,
    timeout_s: float,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "ignore_eos": bool(max_tokens > 512),
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t_start = time.perf_counter()
    t_first: float | None = None
    t_prev: float | None = None
    max_gap_ms = 0.0
    chunks: list[str] = []
    chunk_events: list[tuple[float, str]] = []
    usage: dict[str, Any] = {}
    err: str | None = None

    try:
        async with session.post(
            url,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_s),
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                err = f"HTTP {resp.status}: {body[:200]}"
            else:
                async for raw in resp.content:
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        obj = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("usage"):
                        usage = obj["usage"]
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content") or ""
                        if content:
                            now = time.perf_counter()
                            if t_first is None:
                                t_first = now
                            elif t_prev is not None:
                                gap_ms = (now - t_prev) * 1000.0
                                if gap_ms > max_gap_ms:
                                    max_gap_ms = gap_ms
                            t_prev = now
                            chunks.append(content)
                            chunk_events.append((now, content))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"

    t_end = time.perf_counter()
    text = "".join(chunks)
    hits = sum(1 for c in needles if c in text)
    rep = round(_repetition_score(text), 4)
    ttft = (t_first - t_start) if t_first is not None else float("nan")
    dec_s = (t_end - t_first) if (t_first is not None and t_end > t_first) else 0.0
    ptok = int(usage.get("prompt_tokens", 0))
    gtok = int(usage.get("completion_tokens", 0))

    # Normalize per-chunk token estimates so sum(chunk_toks) == exact completion_tokens.
    raw_ctoks = [max(1, len(tok.encode(c, add_special_tokens=False))) for _, c in chunk_events]
    raw_sum = sum(raw_ctoks)
    scale = (gtok / raw_sum) if (gtok > 0 and raw_sum > 0) else 1.0
    timed_toks = [(ts, ct * scale) for (ts, _), ct in zip(chunk_events, raw_ctoks)]

    return {
        "ok": (err is None and gtok > 0),
        "err": err,
        "prompt_tokens": ptok,
        "gen_tokens": gtok,
        "ttft_s": ttft,
        "dec_s": dec_s,
        "wall_s": t_end - t_start,
        "t_first_abs": t_first,
        "t_end_abs": t_end,
        "timed_toks": timed_toks,
        "max_gap_ms": round(max_gap_ms, 1),
        "hits": hits,
        "rep_score": rep,
        "text_head": text[:400],
    }


async def run_cell(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    tok: Any,
    conc: int,
    ctx_toks: int,
    max_tokens: int,
    cell_seed: int,
    timeout_s: float,
) -> dict[str, Any]:
    prompts_data = [
        build_prompt_with_needles(tok, ctx_toks, seed=cell_seed, req_idx=i, max_tokens=max_tokens)
        for i in range(conc)
    ]
    t0 = time.perf_counter()
    tasks = [
        run_one_request(session, url, model, tok, p, n, max_tokens, timeout_s)
        for p, n, _ in prompts_data
    ]
    reqs = await asyncio.gather(*tasks)
    wall = time.perf_counter() - t0

    ok_reqs = [r for r in reqs if r["ok"]]
    all_ok = len(ok_reqs) == conc
    tot_ptok = sum(r["prompt_tokens"] for r in ok_reqs)
    tot_gtok = sum(r["gen_tokens"] for r in ok_reqs)
    ttfts = [r["ttft_s"] for r in ok_reqs if r["t_first_abs"] is not None]
    ttft_min = min(ttfts) if ttfts else float("nan")
    ttft_avg = sum(ttfts) / len(ttfts) if ttfts else float("nan")
    ttft_max = max(ttfts) if ttfts else float("nan")

    # Effective system prefill rate: all prompts complete prefill by ttft_max (concurrent interleaved)
    eff_prefill_tps = (tot_ptok / ttft_max) if (all_ok and ttft_max > 0) else 0.0
    # Aggregate decode window: from earliest first-token to latest last-token
    first_tok_abs = min((r["t_first_abs"] for r in ok_reqs if r["t_first_abs"] is not None), default=None)
    last_tok_abs = max((r["t_end_abs"] for r in ok_reqs), default=None)
    dec_win = (last_tok_abs - first_tok_abs) if (first_tok_abs is not None and last_tok_abs is not None and last_tok_abs > first_tok_abs) else 0.0
    agg_dec_tps = (tot_gtok / dec_win) if dec_win > 0 else 0.0
    per_req_dec_tps = (
        sum((r["gen_tokens"] / r["dec_s"]) for r in ok_reqs if r["dec_s"] > 0) / max(1, len(ok_reqs))
        if ok_reqs else 0.0
    )

    # Pure C-way co-resident post-prefill Decode throughput over [max(t_first), min(t_end)]:
    # during this window ALL C prompts have completed 100% of prefill, ZERO prefill chunks run,
    # and ALL C requests hold their full KV cache simultaneously while decoding in BS=C batches!
    all_prefilled_abs = max((r["t_first_abs"] for r in ok_reqs if r["t_first_abs"] is not None), default=None)
    first_done_abs = min((r["t_end_abs"] for r in ok_reqs), default=None)
    steady_c_overlap_s = (
        (first_done_abs - all_prefilled_abs)
        if (all_ok and all_prefilled_abs is not None and first_done_abs is not None and first_done_abs > all_prefilled_abs)
        else 0.0
    )
    steady_c_toks = 0.0
    if steady_c_overlap_s > 0.25 and all_prefilled_abs is not None and first_done_abs is not None:
        for r in ok_reqs:
            steady_c_toks += sum(
                ct for ts, ct in r["timed_toks"]
                if all_prefilled_abs < ts <= first_done_abs
            )
        steady_c_decode_tps = steady_c_toks / steady_c_overlap_s
    else:
        steady_c_decode_tps = 0.0

    # Sweep-line audit of peak co-resident full-prompt requests & KV tokens in HBM.
    events: list[tuple[float, int, int]] = []
    for r in ok_reqs:
        if r["t_first_abs"] is not None:
            kv_hold = int(r["prompt_tokens"]) + int(r["gen_tokens"])
            events.append((float(r["t_first_abs"]), +1, +kv_hold))
            events.append((float(r["t_end_abs"]), -1, -kv_hold))
    events.sort(key=lambda x: (x[0], -x[1]))
    cur_reqs = 0
    cur_kv = 0
    max_coresident_reqs = 0
    max_coresident_kv_toks = 0
    for _, dr, dkv in events:
        cur_reqs += dr
        cur_kv += dkv
        if cur_reqs > max_coresident_reqs:
            max_coresident_reqs = cur_reqs
        if cur_kv > max_coresident_kv_toks:
            max_coresident_kv_toks = cur_kv

    max_gap_ms = max((r["max_gap_ms"] for r in ok_reqs), default=0.0)
    tot_hits = sum(r["hits"] for r in ok_reqs)
    max_rep = max((r["rep_score"] for r in ok_reqs), default=0.0)
    errs = [r["err"] for r in reqs if r["err"]]

    return {
        "conc": conc,
        "target_ctx": ctx_toks,
        "max_tokens": max_tokens,
        "all_ok": all_ok,
        "ok_count": len(ok_reqs),
        "total_prompt_tokens": tot_ptok,
        "total_gen_tokens": tot_gtok,
        "wall_s": round(wall, 3),
        "ttft_min_s": round(ttft_min, 3),
        "ttft_avg_s": round(ttft_avg, 3),
        "ttft_max_s": round(ttft_max, 3),
        "eff_prefill_tps": round(eff_prefill_tps, 1),
        "steady_c_decode_tps": round(steady_c_decode_tps, 1),
        "steady_c_overlap_s": round(steady_c_overlap_s, 2),
        "max_coresident_reqs": max_coresident_reqs,
        "max_coresident_kv_toks": max_coresident_kv_toks,
        "agg_decode_tps": round(agg_dec_tps, 1),
        "per_req_decode_tps": round(per_req_dec_tps, 1),
        "max_gap_ms": round(max_gap_ms, 1),
        "needle_hits": tot_hits,
        "needle_total": conc * 3,
        "req_hits": [r["hits"] for r in reqs],
        "text_heads": [r["text_head"] for r in reqs],
        "max_rep": round(max_rep, 4),
        "errors": errs,
    }


async def run_matrix(args: argparse.Namespace) -> None:
    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    url = f"{args.base_url.rstrip('/')}/v1/chat/completions"

    # Full matrix: C=1 (4K..512K), C=2 (32K..512K), C=4 (4K, 64K, 128K, 256K, 512K).
    # For C>=2 long-context cells, max_tokens is sized so req 0 remains actively decoding after
    # req C-1 completes prefill, guaranteeing true C-way simultaneous HBM KV residency and a
    # clean post-prefill BS=C steady_c_decode_tps measurement window!
    top_ctx = int(args.top_ctx)
    cells: list[tuple[int, int, int]] = [
        (1, 4096, 512),
        (1, 32768, 512),
        (1, 65536, 512),
        (1, 131072, 512),
        (1, 262144, 512),
        (1, top_ctx, 512),
        (2, 32768, 512),
        (2, 65536, 512),
        (2, 131072, 512),
        (2, 262144, 512),
        (2, top_ctx, 768),
    ]
    if getattr(args, "include_c3", False):
        cells.extend([
            (3, 4096, 512),
            (3, 32768, 512),
            (3, 65536, 512),
            (3, 131072, 640),
            (3, 262144, 1024),
            (3, top_ctx, 1536),
        ])
    cells.extend([
        (4, 4096, 512),
        (4, 65536, 512),
        (4, 131072, 640),
        (4, 262144, 1024),
        (4, top_ctx, 2112),
    ])

    connector = aiohttp.TCPConnector(limit=16, force_close=True)
    async with aiohttp.ClientSession(connector=connector) as session:
        # Warmup: 1x 4K + 1x 10K (warms full 8192 prefill chunk bucket!) + 1x C=4 4K
        print(f"[{args.label}] Warming up {url} ...", flush=True)
        await run_cell(session, url, args.model, tok, 1, 4096, 64, cell_seed=1, timeout_s=180.0)
        await run_cell(session, url, args.model, tok, 1, 10240, 64, cell_seed=3, timeout_s=180.0)
        await run_cell(session, url, args.model, tok, 4, 4096, 64, cell_seed=2, timeout_s=180.0)
        print(f"[{args.label}] Warmup done. Starting {len(cells)}-point matrix ...", flush=True)

        results: list[dict[str, Any]] = []
        for idx, (conc, ctx_toks, max_toks) in enumerate(cells, start=10):
            timeout_s = 600.0 if (conc >= 3 and ctx_toks >= 250000) else 300.0
            res = await run_cell(
                session, url, args.model, tok, conc, ctx_toks, max_toks,
                cell_seed=idx, timeout_s=timeout_s,
            )
            results.append(res)
            tag = f"C={conc} {ctx_toks // 1024:>3d}K"
            print(
                f"[{args.label} {tag}] ok={res['ok_count']}/{conc} "
                f"cores={res['max_coresident_reqs']}/{conc}({res['max_coresident_kv_toks'] // 1024}K) "
                f"TTFT={res['ttft_min_s']:.2f}..{res['ttft_max_s']:.2f}s "
                f"PF={res['eff_prefill_tps']:7.1f} tok/s "
                f"DEC_C={res['steady_c_decode_tps']:5.1f}({res['steady_c_overlap_s']:4.1f}s) "
                f"DEC_agg={res['agg_decode_tps']:5.1f} (req={res['per_req_decode_tps']:5.1f}) tok/s "
                f"maxGap={res['max_gap_ms']:6.1f}ms wall={res['wall_s']:6.2f}s "
                f"needles={res['needle_hits']}/{res['needle_total']} rep={res['max_rep']:.3f}",
                flush=True,
            )

    out_obj = {"label": args.label, "base_url": args.base_url, "cells": results}
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"[{args.label}] SAVED {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 13 C=1/2/4 x 4K..512K Speed & Sanity Matrix")
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="Qwen4-35B-A3B")
    ap.add_argument("--tokenizer", default=os.environ.get("MODEL_PATH", ""))
    ap.add_argument(
        "--top-ctx",
        type=int,
        default=535000,
        help="Target context tokens for the 512K tier (535000 -> ~533.6K prompt = ~521.1 Ki >= 512 Ki).",
    )
    ap.add_argument(
        "--include-c3",
        action="store_true",
        help="Include 6 C=3 cells (4K..512K) between C=2 and C=4 (22 cells total).",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.tokenizer:
        raise ValueError("Pass --tokenizer or set MODEL_PATH")
    asyncio.run(run_matrix(args))


if __name__ == "__main__":
    main()
