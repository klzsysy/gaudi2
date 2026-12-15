#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end HTTP SSE benchmark & functional verification suite for Stage 0 (Phase 12) on Gaudi2."""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import time
import urllib.request


def _http_json(url: str, payload: dict | None = None, timeout: float = 600.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def detect_model(base_url: str) -> str:
    models = _http_json(f"{base_url.rstrip('/')}/v1/models", timeout=15.0)
    return str(models["data"][0]["id"])


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict],
    max_tokens: int = 192,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    enable_thinking: bool = False,
    stop: list[str] | None = None,
    timeout: float = 600.0,
) -> dict:
    payload: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if top_p is not None:
        payload["top_p"] = top_p
    if stop is not None:
        payload["stop"] = stop
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reason_parts: list[str] = []
    usage = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if c or r:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                if c:
                    content_parts.append(c)
                if r:
                    reason_parts.append(r)
    total = time.perf_counter() - t0
    if ttft is None:
        ttft = total
    ptok = int(usage.get("prompt_tokens", 0))
    ctok = int(usage.get("completion_tokens", 0))
    gen_s = max(total - ttft, 1e-6)
    gen_tps = max(ctok - 1, 1) / gen_s if ctok > 1 else ctok / max(total, 1e-6)
    return {
        "ttft": ttft,
        "total": total,
        "gen_s": gen_s,
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "gen_tps": gen_tps,
        "content": "".join(content_parts),
        "reasoning": "".join(reason_parts),
    }


def make_filler_prompt(approx_tokens: int, salt: str) -> str:
    # ~17 tokens per sentence for Qwen4 tokenizer.
    unit = (
        "Distributed systems balance latency, throughput, memory bandwidth, "
        "and cache locality across compute nodes. "
    )
    reps = max(1, (approx_tokens - 40) // 17)
    return f"[{salt}] " + (unit * reps) + "Reply with the single word OK."


def run_decode_suite(base_url: str, model: str, batches: list[int], max_tokens: int) -> dict:
    print("\n=== DECODE SUITE (HTTP SSE) ===", flush=True)
    out = {}
    topics = [
        "Explain how a B+ tree handles node splits and deletes in a database storage engine, with concrete pseudocode.",
        "Explain how TCP congestion control (CUBIC and BBR) adapts to packet loss and RTT inflation in detail.",
        "Write a detailed walkthrough of lock-free Michael-Scott queue algorithms and ABA mitigation strategies.",
        "Explain how modern NVMe SSDs implement wear leveling, garbage collection, and FTL mapping tables.",
        "Describe how an out-of-order superscalar CPU uses Tomasulo's algorithm, ROB, and branch target buffers.",
        "Explain how Raft consensus handles leader election, log replication, and log compaction snapshots.",
        "Describe the architecture of a generational tracing garbage collector with write barriers and card tables.",
        "Explain how SIMD vectorization and cache blocking optimize dense matrix multiplication on accelerators.",
        "Describe how QUIC combines TLS 1.3 handshake, stream multiplexing, and connection migration over UDP.",
        "Explain how LSM-tree compaction strategies (leveled vs size-tiered) trade write amplification for read latency.",
        "Describe how virtual memory page tables, TLB shootdowns, and transparent huge pages work in Linux.",
        "Explain how a compiler register allocator uses live-range splitting and Chaitin-Briggs graph coloring.",
    ]
    for mode_name, temp, tk, tp in (
        ("greedy", 0.0, None, None),
        ("nongreedy", 1.0, 20, 0.95),
    ):
        out[mode_name] = {}
        for bs in batches:
            # 1 short warm call per (mode, bs) so recipe compilation is excluded from steady-state timing.
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
                warm_futs = [
                    pool.submit(
                        stream_chat,
                        base_url,
                        model,
                        [{"role": "user", "content": f"[warm-{mode_name}-{bs}-{i}] {topics[i % len(topics)]}"}],
                        32,
                        temp,
                        tk,
                        tp,
                    )
                    for i in range(bs)
                ]
                for f in warm_futs:
                    f.result()

            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
                futs = [
                    pool.submit(
                        stream_chat,
                        base_url,
                        model,
                        [{"role": "user", "content": f"[bench-{mode_name}-{bs}-{i}] {topics[i % len(topics)]}"}],
                        max_tokens,
                        temp,
                        tk,
                        tp,
                    )
                    for i in range(bs)
                ]
                res = [f.result() for f in futs]
            wall = time.perf_counter() - t0
            tot_ctok = sum(r["completion_tokens"] for r in res)
            avg_ttft = sum(r["ttft"] for r in res) / bs
            avg_tps = sum(r["gen_tps"] for r in res) / bs
            agg_tps = tot_ctok / max(wall - avg_ttft, 1e-6)
            tpot_ms = 1000.0 / max(avg_tps, 1e-6)
            out[mode_name][bs] = {
                "avg_ttft_ms": round(avg_ttft * 1000, 1),
                "tpot_ms": round(tpot_ms, 2),
                "per_user_tps": round(avg_tps, 1),
                "total_tps": round(agg_tps, 1),
                "tot_ctok": tot_ctok,
            }
            print(
                f"  [{mode_name:9s}] BS={bs:2d}: per-user={avg_tps:5.1f} tok/s ({tpot_ms:5.2f} ms/tok) | "
                f"total={agg_tps:6.1f} tok/s | TTFT={avg_ttft*1000:5.1f} ms | toks={tot_ctok}",
                flush=True,
            )
    return out


def run_suffix_suite(base_url: str, model: str) -> dict:
    print("\n=== SUFFIX-DRAFT WORKLOAD (EXACT CODE/JSON COPY-EDIT) ===", flush=True)
    code_block = """```python
class RingBufferMetrics:
    def __init__(self, capacity: int = 1024, name: str = "default") -> None:
        self.capacity = capacity
        self.name = name
        self.samples: list[float] = []
        self.dropped: int = 0
        self.total_seen: int = 0

    def record(self, value: float) -> None:
        self.total_seen += 1
        if len(self.samples) >= self.capacity:
            self.samples.pop(0)
            self.dropped += 1
        self.samples.append(value)

    def percentile(self, p: float) -> float:
        if not self.samples:
            return 0.0
        ordered = sorted(self.samples)
        idx = min(len(ordered) - 1, max(0, int(p * (len(ordered) - 1))))
        return ordered[idx]

    def summary(self) -> dict[str, float]:
        return {
            "count": float(len(self.samples)),
            "total_seen": float(self.total_seen),
            "dropped": float(self.dropped),
            "p50": self.percentile(0.50),
            "p95": self.percentile(0.95),
            "p99": self.percentile(0.99),
        }
```"""
    prompt = (
        "Return the exact Python code below verbatim, changing ONLY the default "
        "`capacity: int = 1024` to `capacity: int = 2048` and keeping every other line identical. "
        "Do not add explanations.\n\n" + code_block
    )
    # Warm 1x then measure BS=1 and BS=4
    stream_chat(base_url, model, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0)
    r1 = stream_chat(base_url, model, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0)
    ok1 = "capacity: int = 2048" in r1["content"] and "def summary" in r1["content"]
    print(
        f"  [suffix BS=1] gen={r1['gen_tps']:5.1f} tok/s ({1000/r1['gen_tps']:5.2f} ms/tok) | "
        f"toks={r1['completion_tokens']} | ok={ok1}",
        flush=True,
    )
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                stream_chat,
                base_url,
                model,
                [{"role": "user", "content": f"# copy-{i}\n" + prompt}],
                256,
                0.0,
            )
            for i in range(4)
        ]
        r4 = [f.result() for f in futs]
    wall4 = time.perf_counter() - t0
    avg4 = sum(r["gen_tps"] for r in r4) / 4
    ttft4 = sum(r["ttft"] for r in r4) / 4
    tot4 = sum(r["completion_tokens"] for r in r4)
    agg4 = tot4 / max(wall4 - ttft4, 1e-6)
    print(
        f"  [suffix BS=4] per-user={avg4:5.1f} tok/s | total={agg4:6.1f} tok/s | toks={tot4}",
        flush=True,
    )
    return {"bs1_tps": round(r1["gen_tps"], 1), "bs1_ok": ok1, "bs4_per_user_tps": round(avg4, 1), "bs4_total_tps": round(agg4, 1)}


def run_prefill_suite(base_url: str, model: str, lengths: list[int]) -> dict:
    print("\n=== LONG-CONTEXT PREFILL SUITE (C=1) ===", flush=True)
    out = {}
    for ln in lengths:
        prompt = make_filler_prompt(ln, salt=f"pf-warm-{ln}")
        # Warm once to avoid cold-compile noise
        stream_chat(base_url, model, [{"role": "user", "content": prompt}], max_tokens=4, temperature=0.0)
        prompt2 = make_filler_prompt(ln, salt=f"pf-run-{ln}")
        r = stream_chat(base_url, model, [{"role": "user", "content": prompt2}], max_tokens=8, temperature=0.0)
        ptok = r["prompt_tokens"]
        pf_tps = ptok / max(r["ttft"], 1e-6)
        out[ln] = {"prompt_tokens": ptok, "ttft_s": round(r["ttft"], 3), "prefill_tps": round(pf_tps, 1)}
        print(f"  C=1 {ln:7d} (actual {ptok:7d} tok): TTFT={r['ttft']:6.3f}s | prefill={pf_tps:8.1f} tok/s", flush=True)
    return out


def run_niah_suite(base_url: str, model: str, lengths: list[int]) -> dict:
    print("\n=== 3-NEEDLE NIAH SUITE ===", flush=True)
    needles = [
        ("NORTH-7391", "Archival note: the catalog ID for North Station is NORTH-7391."),
        ("EAST-4826", "Archival note: the catalog ID for East Station is EAST-4826."),
        ("WEST-9154", "Archival note: the catalog ID for West Station is WEST-9154."),
    ]
    unit = (
        "Distributed systems balance latency, throughput, memory bandwidth, "
        "and cache locality across compute nodes. "
    )
    results = {}
    total_hits = 0
    total_needles = 0
    for ln in lengths:
        reps = max(30, (ln - 120) // 17)
        q1, q2, q3 = reps // 5, reps // 2, (reps * 4) // 5
        parts = [f"Below is a long technical log containing three archival station catalog IDs.\n[log-{ln}] "]
        for idx in range(reps):
            if idx == q1:
                parts.append(needles[0][1] + " ")
            elif idx == q2:
                parts.append(needles[1][1] + " ")
            elif idx == q3:
                parts.append(needles[2][1] + " ")
            parts.append(unit)
        parts.append(
            "\nQuestion: What are the three station catalog IDs (for North Station, East Station, and West Station) mentioned in the log above? Reply with the three IDs."
        )
        r = stream_chat(base_url, model, [{"role": "user", "content": "".join(parts)}], max_tokens=96, temperature=0.0)
        hits = sum(1 for code, _ in needles if code in r["content"])
        total_hits += hits
        total_needles += len(needles)
        results[ln] = {"prompt_tokens": r["prompt_tokens"], "hits": hits, "ttft_s": round(r["ttft"], 3)}
        print(
            f"  3-NIAH {ln:7d} (actual {r['prompt_tokens']:7d} tok): {hits}/3 exact | TTFT={r['ttft']:6.3f}s",
            flush=True,
        )
    print(f"  TOTAL 3-NIAH: {total_hits}/{total_needles}", flush=True)
    return {"total_hits": total_hits, "total_needles": total_needles, "by_len": results}


def run_func_suite(base_url: str, model: str) -> dict:
    print("\n=== 7/7 FUNCTIONAL VERIFICATION SUITE ===", flush=True)
    checks = {}

    # 1. Tool calling
    tool_payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the current weather in Tokyo in celsius?"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    tr = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", tool_payload)
    tc = (tr["choices"][0]["message"].get("tool_calls") or [])
    checks["tool_call"] = bool(tc and tc[0]["function"]["name"] == "get_weather")

    # 2. Reasoning (<think>)
    rr = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": "What is 17 * 23? Answer briefly."}],
        max_tokens=256,
        temperature=0.0,
        enable_thinking=True,
    )
    checks["reasoning"] = bool(rr["reasoning"] and "391" in rr["content"])

    # 3. Vision (PNG)
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (256, 256), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([32, 32, 224, 224], fill=(220, 20, 20))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    vr = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What color is the large square in this image? Reply in one word."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        max_tokens=32,
        temperature=0.0,
    )
    checks["vision"] = "red" in vr["content"].lower()

    # 4. SSE streaming
    sr = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
        max_tokens=64,
        temperature=0.0,
    )
    checks["streaming"] = "1" in sr["content"] and "10" in sr["content"] and sr["completion_tokens"] > 5

    # 5. Multi-turn
    mr = stream_chat(
        base_url,
        model,
        [
            {"role": "user", "content": "Remember the codeword: COBALT-42."},
            {"role": "assistant", "content": "Understood, I will remember COBALT-42."},
            {"role": "user", "content": "What codeword did I ask you to remember?"},
        ],
        max_tokens=32,
        temperature=0.0,
    )
    checks["multi_turn"] = "COBALT-42" in mr["content"]

    # 6. Structured JSON
    jr = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": 'Output ONLY valid JSON: {"city": "Paris", "country": "France"}'}],
        max_tokens=64,
        temperature=0.0,
    )
    try:
        txt = jr["content"].strip().strip("`")
        if txt.startswith("json"):
            txt = txt[4:].strip()
        parsed = json.loads(txt)
        checks["json"] = parsed.get("city") == "Paris" and parsed.get("country") == "France"
    except Exception:
        checks["json"] = False

    # 7. Stop sequence
    st = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": "Output exactly: ONE TWO THREE FOUR FIVE"}],
        max_tokens=32,
        temperature=0.0,
        stop=["THREE"],
    )
    checks["stop_seq"] = "ONE" in st["content"] and "THREE" not in st["content"]

    passed = sum(1 for v in checks.values() if v)
    for k, v in checks.items():
        print(f"  [{k:12s}] {'PASS' if v else 'FAIL'}", flush=True)
    print(f"  FUNCTIONAL TOTAL: {passed}/{len(checks)}", flush=True)
    return {"passed": passed, "total": len(checks), "checks": checks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8012")
    ap.add_argument("--suite", default="decode,suffix")
    ap.add_argument("--batches", default="1,2,4,8,12")
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--prefill-lens", default="4096,32768,65536,131072,262144")
    ap.add_argument("--niah-lens", default="65536,131072,262144")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    model = detect_model(args.base_url)
    suites = {s.strip() for s in args.suite.split(",") if s.strip()}
    if "all" in suites:
        suites = {"decode", "suffix", "prefill", "niah", "func"}

    report: dict = {"base_url": args.base_url, "model": model}
    if "decode" in suites:
        batches = [int(x) for x in args.batches.split(",") if x.strip()]
        report["decode"] = run_decode_suite(args.base_url, model, batches, args.max_tokens)
    if "suffix" in suites:
        report["suffix"] = run_suffix_suite(args.base_url, model)
    if "prefill" in suites:
        lens = [int(x) for x in args.prefill_lens.split(",") if x.strip()]
        report["prefill"] = run_prefill_suite(args.base_url, model, lens)
    if "niah" in suites:
        lens = [int(x) for x in args.niah_lens.split(",") if x.strip()]
        report["niah"] = run_niah_suite(args.base_url, model, lens)
    if "func" in suites:
        report["func"] = run_func_suite(args.base_url, model)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
