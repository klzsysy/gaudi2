#!/usr/bin/env python3
"""Capture Gaudi2 native timeline and 32-port AXI completion BMON for Qwen3-VL-8B FP8 & BF16 decode."""
import argparse
import collections
import copy
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")


def run_worker(model_name, wf_path, out_dir, steps=16):
    import torch
    import habana_frameworks.torch as htorch  # noqa: F401
    import comfy.sd
    from comfy.text_encoders import hpu_qwen3vl
    from moss_native_profile import NativeProfile

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wf = json.loads(Path(wf_path).read_text())
    prompt = wf["459:471"]["inputs"]["prompt"]
    sys_prompt = wf["459:475"]["inputs"]["value"]
    model_path = str(Path(os.environ.get("COMFY_MODELS_DIR", os.path.expanduser("~/ComfyUI-Models/models"))) / "text_encoders" / model_name)

    clip = comfy.sd.load_clip(ckpt_paths=[model_path], clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION)
    tokens = clip.tokenize(prompt, skip_template=False, min_length=1, thinking=False, system_prompt=sys_prompt)
    key = next(iter(tokens))
    prompt_len = len(tokens[key][0])

    clip.cond_stage_model.reset_clip_options()
    clip.load_model(tokens)
    hpu_dev = clip.patcher.load_device
    clip.cond_stage_model.set_clip_options({"layer": None})
    clip.cond_stage_model.set_clip_options({"execution_device": hpu_dev})
    clip_mod = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
    qwen = clip_mod.transformer
    tokens_only = [[t[0] for t in b] for b in tokens[key]]
    cfg = qwen.model.config

    with torch.no_grad():
        embeds, _, _, embeds_info = clip_mod.process_tokens(tokens_only, clip_mod.execution_device)
        embeds_bf = embeds.to(torch.bfloat16).contiguous()
        cap = 3328
        pkv = [
            (
                torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                torch.zeros((1, cfg.num_key_value_heads, cap, cfg.head_dim), device=hpu_dev, dtype=torch.bfloat16),
                0,
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        x, _, pkv = qwen.model.forward(None, embeds=embeds_bf.clone(), attention_mask=None, past_key_values=pkv, embeds_info=embeds_info)
        lg0 = qwen.logits(x)[:, -1]
        tok0 = int(lg0.argmax(-1)[0].item())
        pm = torch.zeros((lg0.shape[-1],), dtype=torch.bool, device=hpu_dev)
        pm.index_fill_(0, torch.tensor(tokens_only[0] + [tok0], device=hpu_dev, dtype=torch.long), 1)
        del x, lg0

        runner = hpu_qwen3vl.build_decode_runner(
            qwen, embeds_bf, pkv, rope_offset=0,
            do_sample=True, temperature=1.0, top_k=20, top_p=0.95, min_p=0.0,
            repetition_penalty=1.0, presence_penalty=1.5, seed=447606998181262,
            pen_mask=pm, init_pos=prompt_len, init_token=tok0,
            layers_per_stage=6, batch_steps=8,
        )
        # Warmup 3 batches (24 tokens)
        for _ in range(3):
            runner["pos_i32"].fill_(prompt_len)
            runner["state"]["cur_pos"] = prompt_len
            runner["run_batch"](8)
        torch.hpu.synchronize()

        # Plain unprofiled timing of `steps` tokens
        n_batches = steps // 8
        runner["pos_i32"].fill_(prompt_len)
        runner["state"]["cur_pos"] = prompt_len
        t0 = time.perf_counter()
        for _ in range(n_batches):
            runner["run_batch"](8)
        torch.hpu.synchronize()
        plain_s = time.perf_counter() - t0

        # Profiled window of `steps` tokens
        runner["pos_i32"].fill_(prompt_len)
        runner["state"]["cur_pos"] = prompt_len
        with NativeProfile(out_dir):
            t1 = time.perf_counter()
            for _ in range(n_batches):
                runner["run_batch"](8)
            torch.hpu.synchronize()
            prof_s = time.perf_counter() - t1

        (out_dir / "window.json").write_text(json.dumps({
            "model": model_name, "steps": steps, "cap": cap, "prompt_len": prompt_len,
            "plain_seconds": plain_s, "profiled_seconds": prof_s,
            "plain_ms_per_tok": round(plain_s / steps * 1000.0, 3),
            "profiled_ms_per_tok": round(prof_s / steps * 1000.0, 3),
        }, indent=2))


def summarize_dir(d: Path):
    win = json.loads((d / "window.json").read_text())
    steps = win["steps"]
    cfg = json.loads((d / "profiler.json").read_text())
    plugin = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon_cfg = plugin["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    cap_cyc = bmon_cfg["capture_window"]["value"] + 1
    bw_cyc = bmon_cfg["bandwidth_window"]["value"] + 1
    factor = cap_cyc / bw_cyc * 128.0

    def union(intervals):
        res = []
        for s, e in sorted(intervals):
            if res and s <= res[-1][1]:
                res[-1][1] = max(res[-1][1], e)
            else:
                res.append([s, e])
        return res

    def dur(intervals):
        return sum(e - s for s, e in intervals)

    stacks = collections.defaultdict(list)
    engines = {}
    events = collections.defaultdict(list)
    recipes = []
    beats = collections.defaultdict(list)

    for line in (d / "native-events.jsonl").open():
        ev = json.loads(line)
        pid, ph, ts = ev["pid"], ev["ph"], ev["ts"]
        if ph == "M" and ev["name"] == "process_name":
            nm = ev.get("metadata_name", "").split(" ")[0].lstrip("*")
            if nm in ("MME", "TPC", "EDMA", "PDMA"):
                engines[pid] = nm
        if ev["category"] == "Recipe Start":
            recipes.append((ts, ts + ev["dur"]))
        if ev["category"] == "BMON" and "counter_values" in ev:
            beats[ev["name"]].append(ev)
        if pid in engines and ph in ("B", "E"):
            k = (pid, ev["tid"], ev["id"])
            if ph == "B":
                stacks[k].append(ts)
            elif stacks[k]:
                st = stacks[k].pop()
                if ts >= st:
                    events[engines[pid]].append((st, ts))

    compute = union(events["MME"] + events["TPC"] + events["EDMA"])
    span_ms = (compute[-1][1] - compute[0][0]) / 1000.0 if compute else 0.0
    cov_ms = dur(compute) / 1000.0
    mme_ms = dur(union(events["MME"])) / 1000.0
    tpc_ms = dur(union(events["TPC"])) / 1000.0
    edma_ms = dur(union(events["EDMA"])) / 1000.0

    rd_bytes = sum(sum(e["counter_values"][2] for e in evs) * factor for nm, evs in beats.items() if "Read" in nm)
    wr_bytes = sum(sum(e["counter_values"][2] for e in evs) * factor for nm, evs in beats.items() if "Write" in nm)
    tot_bytes = rd_bytes + wr_bytes
    # Sustained HBM BW over the profiled span (and plain wall time)
    span_s = span_ms / 1000.0 if span_ms > 0 else win["profiled_seconds"]
    bw_span_tbs = (tot_bytes / span_s) / 1e12 if span_s > 0 else 0.0
    bw_plain_tbs = (tot_bytes / win["plain_seconds"]) / 1e12 if win["plain_seconds"] > 0 else 0.0

    rep = {
        **win,
        "timeline": {
            "compute_span_ms": round(span_ms, 3),
            "ms_per_tok_span": round(span_ms / steps, 3),
            "mme_ms": round(mme_ms, 3), "mme_pct": round(mme_ms / span_ms * 100, 1) if span_ms else 0.0,
            "tpc_ms": round(tpc_ms, 3), "tpc_pct": round(tpc_ms / span_ms * 100, 1) if span_ms else 0.0,
            "edma_ms": round(edma_ms, 3), "edma_pct": round(edma_ms / span_ms * 100, 1) if span_ms else 0.0,
            "covered_pct": round(cov_ms / span_ms * 100, 1) if span_ms else 0.0,
            "uncovered_pct": round((span_ms - cov_ms) / span_ms * 100, 1) if span_ms else 0.0,
            "recipes_per_tok": round(len(recipes) / steps, 2),
        },
        "bmon_32port_axi": {
            "ports_seen": len(beats),
            "read_gb_per_tok": round(rd_bytes / steps / 1e9, 3),
            "write_gb_per_tok": round(wr_bytes / steps / 1e9, 3),
            "total_gb_per_tok": round(tot_bytes / steps / 1e9, 3),
            "sustained_tb_s_over_span": round(bw_span_tbs, 3),
            "sustained_tb_s_over_plain": round(bw_plain_tbs, 3),
            "pct_of_2_45_tb_s": round(bw_plain_tbs / 2.45 * 100, 1),
        },
    }
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wf", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker-model", default=None)
    ap.add_argument("--worker-dir", default=None)
    ap.add_argument("--steps", type=int, default=16)
    args = ap.parse_args()

    if args.worker_model:
        run_worker(args.worker_model, args.wf, args.worker_dir, steps=args.steps)
        return

    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    base_cfg = root / "base-profiler.json"
    subprocess.run([
        "/opt/habanalabs/bin/synprof_configuration",
        "--config-filename", str(base_cfg),
        "--gaudi2", "--use-template", "profile_api_light",
        "--hmmu", "on", "--hmmu_bmon", "on", "--host", "off",
        "--invoc", "json,hltv", "-b", "128",
        "-o", str(root / "hw"), "-s", "hbm",
    ], check=True)
    base = json.loads(base_cfg.read_text())

    results = {}
    for tag, model_name in (("fp8", "qwen3vl_8b_fp8_scaled.safetensors"), ("bf16", "qwen3vl_8b_bf16.safetensors")):
        d = root / tag
        d.mkdir(exist_ok=True)
        cfg = copy.deepcopy(base)
        cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(d / "hw")
        cfg["GeneralSettings"]["values"]["session"]["value"] = f"qwen3vl_{tag}"
        for plugin in cfg["Plugins"]:
            if plugin["name"] == "HwTrace":
                units = plugin["values"]["archProfileUnits"]["gaudi2"]["HMMU"]
                for uname, unit in units.items():
                    if uname != "enable":
                        for mon in ("b10", "b11"):
                            unit["bmonParams"][mon] = {k: {"value": v} for k, v in dict(
                                enable=True, bmon_Bandwidth=True, bmon_Latency=False,
                                bmon_Compression=False, capture_window=16383, bandwidth_window=255,
                                bmon_AXI_Completion_Bandwidth=True,
                            ).items()}
        prof_json = d / "profiler.json"
        prof_json.write_text(json.dumps(cfg, indent=2))
        env = dict(os.environ, HABANA_PROFILE="1", HABANA_PROF_CONFIG=str(prof_json))
        subprocess.run([
            sys.executable, __file__,
            "--wf", args.wf, "--root", str(root), "--out", args.out,
            "--worker-model", model_name, "--worker-dir", str(d), "--steps", str(args.steps),
        ], env=env, check=True)
        rep = summarize_dir(d)
        results[model_name] = rep
        print(f"\n[{model_name}]", json.dumps(rep, indent=2))

    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nSaved BMON + Timeline audit to {args.out}")


if __name__ == "__main__":
    main()
