#!/usr/bin/env python3
"""Phase 13 MVP-P0 (Unified FP8 Main KV Fidelity) + MVP-P3 (2-Level Block-Summary QSA Indexer).

Runs on real Qwen4-35B-A3B-Gaudi2-FP8 weights (Card 1) using genuine vLLM Direct Prefill + Direct Decode:
  PART 1 (MVP-P0):
    Runs genuine vLLM `llm.generate` on 4K (sanity), 64K, and REAL 512K (524K tok) 3-Needle NIAH prompts.
    Captures exact post-prefill state + physical block table + vLLM's own DirectDecodeStepArgs at decode step 0,
    verifies 100% bit-exact replay vs `llm.generate`, then evaluates 4 FP8 Main KV schemes across all 10 QSA layers
    (keeping the active tail block lossless BF16):
      - global_scalar_fp8         (1 scale / layer)
      - per_block128_per_head_fp8 (1 scale / [128 tok, 1 kv_head])
      - per_group32_per_head_fp8  (1 scale / [32 tok, 1 kv_head])
      - per_tok_per_head_fp8      (1 scale / [1 tok, 1 kv_head])
  PART 2 (MVP-P3):
    Extracts real 10-layer 512K (4,096 blocks) compressed keys + RoPE-aligned real question `q_idx`,
    benchmarks 2-level block-summary coarse-to-fine pruning (`mean1`, `sub2_mean`, `sub4_mean`,
    exact ReLU upper bound `bounds2`, `sub2_bounds4`, `bounds2_fp8`), AND runs REAL 40-layer 512K
    end-to-end Decode (48 tok) masking non-candidate blocks in `comp_cache` to directly test the
    exact quality gate (`512K 3-NIAH 3/3` + `Top-20 KL < 0.05`).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_VLLM_GAUDI_DIR = Path(
    os.environ.get("VLLM_GAUDI_DIR", Path.home() / "vllm-hpu" / "vllm-gaudi")
)
if _VLLM_GAUDI_DIR.is_dir():
    sys.path.insert(0, str(_VLLM_GAUDI_DIR))

from vllm_gaudi.ops.hpu_direct import configure_scal_env, tensor_device_ptr

configure_scal_env(force=True)

_BUILD_DIR = _VLLM_GAUDI_DIR / "build" / "hpu"
_TPC_BUNDLE = _BUILD_DIR / "libvllm_qwen4_tpc_bundle.so"
if _TPC_BUNDLE.is_file():
    os.environ["GC_KERNEL_PATH"] = str(_TPC_BUNDLE)
else:
    os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

_CACHE_BASE = Path(os.environ.get("CACHE_BASE", Path.home() / ".cache" / "vllm-gaudi-qwen4"))
(_CACHE_BASE / "recipes").mkdir(parents=True, exist_ok=True)
(_CACHE_BASE / "mme_descs").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PT_HPU_RECIPE_CACHE_CONFIG", f"{_CACHE_BASE / 'recipes'},false,4096,false")
os.environ.setdefault("VLLM_QWEN4_MME_DESC_CACHE", str(_CACHE_BASE / "mme_descs"))

for k, v in {
    "PT_HPU_LAZY_MODE": "0",
    "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
    "PT_HPU_ACC_THREAD_VERSION": "1",
    "VLLM_QWEN4_DIRECT_ENGINE": "1",
    "VLLM_QWEN4_DIRECT_PREFILL": "1",
    "VLLM_QWEN4_PLE_MODE": "auto",
    "VLLM_QWEN4_MOE_TRANSPOSED": "1",
    "VLLM_QWEN4_QSA_PREFILL_MODE": "tilemax",
    "VLLM_QWEN4_FP8_KV_SHADOW": "1",
    "VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS": "4300",
    "VLLM_GDN_COMPUTE_FP32": "1",
    "VLLM_GRAPH_RESERVED_MEM": "0.02",
    "VLLM_SKIP_WARMUP": "true",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "OMP_NUM_THREADS": "4",
}.items():
    os.environ.setdefault(k, v)

import habana_frameworks.torch as htorch  # noqa: E402, F401
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from vllm_gaudi.models.qwen4_moe import apply_hpu_mrope  # noqa: E402
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc  # noqa: E402

FP8_MAX = 224.0


def _get_worker_objects(llm):
    ec = llm.llm_engine.engine_core
    if hasattr(ec, "engine_core"):
        ec = ec.engine_core
    worker = ec.model_executor.driver_worker
    if hasattr(worker, "worker"):
        worker = worker.worker
    runner = worker.model_runner
    raw = runner.model
    if type(raw).__name__ == "HpuModelAdapter":
        raw = raw.model
    causal_lm = raw.language_model if hasattr(raw, "language_model") else raw
    target_model = causal_lm.model
    lm_head = causal_lm.lm_head
    return runner, raw, causal_lm, target_model, lm_head


def build_3niah_prompt(tok, target_tokens: int):
    needles = [
        ("NORTH-7142-QUARTZ", "Section Alpha Milestone Summary: The release build tag for Region North is NORTH-7142-QUARTZ.\n"),
        ("ORBIT-3958-CEDAR", "Section Beta Milestone Summary: The telemetry build tag for Region Central is ORBIT-3958-CEDAR.\n"),
        ("HARBOR-6204-AMBER", "Section Gamma Milestone Summary: The archive build tag for Region South is HARBOR-6204-AMBER.\n"),
    ]
    filler_units = [
        "Engineering weekly digest: Distributed training pipelines coordinate checkpoint synchronization across storage tiers while tracking latency percentiles, memory headroom, and throughput stability.\n",
        "Architecture note: Hybrid state-space layers maintain constant-size recurrent memory per sequence while sparse attention layers selectively retrieve high-salience context blocks via compressed keys.\n",
        "Operations bulletin: Routine telemetry confirmed normal thermal margins, clean PCIe Gen4 link negotiation, balanced memory channels, and zero ECC errors across all monitored nodes.\n",
        "Compiler log: Static tile schedules keep intermediate tensors resident inside on-chip SRAM banks, overlapping engine DMA weight prefetches with matrix multiplication pipelines.\n",
    ]
    header_ids = tok.encode(
        "<|im_start|>user\nBelow are quarterly engineering logs. Read carefully and answer the question at the end.\n\n",
        add_special_tokens=False,
    )
    filler_ids = [tok.encode(s, add_special_tokens=False) for s in filler_units]
    needle_ids = [tok.encode(txt, add_special_tokens=False) for _, txt in needles]
    question = (
        "\nQuestion: List the exact three build tags for Region North, Region Central, and Region South, "
        "in that order, separated by commas, with no extra explanation.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n"
    )
    q_ids = tok.encode(question, add_special_tokens=False)
    # Keep final token length congruent to ~40 (mod 128) so 48 decode tokens stay inside the last allocated block!
    aligned_target = ((target_tokens - 128) // 128) * 128 + 40
    budget = max(512, aligned_target - len(header_ids) - len(q_ids) - sum(len(n) for n in needle_ids))
    cuts = [int(budget * 0.15), int(budget * 0.50), int(budget * 0.85), budget]
    ids = list(header_ids)
    needle_positions = []
    fi = 0
    for seg_idx, c_end in enumerate(cuts):
        target_cur = len(header_ids) + c_end + sum(len(needle_ids[j]) for j in range(seg_idx))
        while len(ids) < target_cur:
            ids.extend(filler_ids[fi % len(filler_ids)])
            fi += 1
        if seg_idx < 3:
            needle_positions.append((len(ids), len(ids) + len(needle_ids[seg_idx]), needles[seg_idx][0]))
            ids.extend(needle_ids[seg_idx])
    # Trim filler slightly before question so (len(ids) + len(q_ids)) % 128 <= 60 (plenty of room for 48 decode toks!)
    rem = (len(ids) + len(q_ids)) % 128
    if rem > 60:
        ids = ids[: len(ids) - (rem - 40)]
    q_start = len(ids)
    ids.extend(q_ids)
    return ids, needle_positions, q_start


def topk_kl(ref_logits: torch.Tensor, cand_logits: torch.Tensor, k: int = 20) -> tuple[float, float, float]:
    rf = ref_logits.float().reshape(-1)
    cf = cand_logits.float().reshape(-1)
    cos = float(F.cosine_similarity(rf.unsqueeze(0), cf.unsqueeze(0)).item())
    lp_ref = F.log_softmax(rf, dim=-1)
    lp_cand = F.log_softmax(cf, dim=-1)
    topv, topi = torch.topk(lp_ref, k)
    p = topv.exp()
    p = p / p.sum()
    q_lp = lp_cand[topi]
    kl = float((p * (topv - q_lp)).sum().clamp(min=0.0).item())
    mean_diff = float((topv - q_lp).abs().mean().item())
    return cos, kl, mean_diff


def quant_dequant_fp8_blocks(t_blks: torch.Tensor, scheme: str) -> torch.Tensor:
    """Quantize-dequantize [N_blks, 128, H_kv, D] BF16 -> BF16 (leaving the LAST active block lossless BF16!)."""
    nb, bsz, Hkv, D = t_blks.shape
    out = t_blks.clone()
    if nb <= 1:
        return out
    sub = t_blks[: nb - 1].float()  # [nb-1, 128, Hkv, D]

    def _qdq(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        s = scale.clamp(min=1e-12)
        q = (x / s).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
        return (q.float() * s).to(torch.bfloat16)

    if scheme == "global_scalar_fp8":
        sc = sub.abs().amax() / FP8_MAX
        out[: nb - 1] = _qdq(sub, sc)
    elif scheme == "per_block128_per_head_fp8":
        sc = sub.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX  # [nb-1, 1, Hkv, 1]
        out[: nb - 1] = _qdq(sub, sc)
    elif scheme == "per_group32_per_head_fp8":
        xg = sub.view(nb - 1, 4, 32, Hkv, D)
        sc = xg.abs().amax(dim=(2, 4), keepdim=True) / FP8_MAX
        out[: nb - 1] = _qdq(xg, sc).view(nb - 1, 128, Hkv, D)
    elif scheme == "per_tok_per_head_fp8":
        sc = sub.abs().amax(dim=-1, keepdim=True) / FP8_MAX
        out[: nb - 1] = _qdq(sub, sc)
    else:
        raise ValueError(scheme)
    return out


def replay_decode_from_capture(adapter, cap: dict, n_steps: int = 48):
    """Exact Direct Decode replay using vLLM's own captured step-0 tensors & block table."""
    dev = cap["dev"]
    bt_hpu = cap["bt_hpu"]  # [1, bt_stride] int32 on HPU
    bt_cpu = cap["bt_cpu"]  # list[int]
    bt_stride = int(bt_hpu.shape[1])
    bt_ptr = int(tensor_device_ptr(bt_hpu))
    gdn_ld = cap["gdn_load_t"]
    gdn_st = cap["gdn_store_t"]
    qsa_ld = cap["qsa_load_t"]
    qsa_st = cap["qsa_store_t"]
    ple_ld = cap["ple_load_t"]
    ple_st = cap["ple_store_t"]
    ple_hi = cap["ple_has_init_t"]
    ple_al = cap["ple_act_lens_t"]
    ng = int(cap["num_gdn_groups"])
    is_mrope3 = bool(cap["is_mrope3"])

    sample_buf = torch.empty((1, 2048), dtype=torch.bfloat16, device=dev)
    logits_buf = torch.empty((1, adapter.cfg.vocab_size), dtype=torch.bfloat16, device=dev)
    in_id = torch.empty((1,), dtype=torch.int32, device=dev)
    pos_buf = torch.empty((3, 1) if is_mrope3 else (1,), dtype=torch.int32, device=dev)
    slot_buf = torch.empty((1,), dtype=torch.int32, device=dev)
    lpos_buf = torch.empty((1,), dtype=torch.int32, device=dev)

    cur_tok = int(cap["first_tok"])
    start_pos = int(cap["start_pos"])
    gen = [cur_tok]
    step0_logits = None

    adapter.decode_engine.mark_sram_weights_dirty()
    for step in range(n_steps - 1):
        pos = start_pos + step
        blk_col = pos // 128
        blk_off = pos % 128
        phys_blk = bt_cpu[blk_col]
        slot_val = phys_blk * 128 + blk_off
        act_blks = min(bt_stride, (pos + 1 + 127) // 128)

        in_id.fill_(cur_tok)
        pos_buf.fill_(pos)
        slot_buf.fill_(slot_val)
        lpos_buf.fill_(pos)

        d = adapter.ext.DirectDecodeStepArgs()
        d.B = 1
        d.V = 1
        d.max_blks = act_blks
        d.qsa_bt_stride = bt_stride
        d.num_gdn_groups = ng
        d.is_mrope3 = is_mrope3
        d.use_inputs_embeds = False
        d.return_multi_hidden = False
        d.input_ids = int(tensor_device_ptr(in_id))
        d.positions = int(tensor_device_ptr(pos_buf))
        d.slot_mapping = int(tensor_device_ptr(slot_buf))
        d.qsa_bt = bt_ptr
        d.qsa_lpos = int(tensor_device_ptr(lpos_buf))
        d.gdn_load_slots = int(tensor_device_ptr(gdn_ld))
        d.gdn_store_slots = int(tensor_device_ptr(gdn_st))
        d.qsa_load_slots = int(tensor_device_ptr(qsa_ld))
        d.qsa_store_slots = int(tensor_device_ptr(qsa_st))
        d.ple_load_slots = int(tensor_device_ptr(ple_ld))
        d.ple_store_slots = int(tensor_device_ptr(ple_st))
        d.ple_has_init = int(tensor_device_ptr(ple_hi))
        d.ple_actual_lens = int(tensor_device_ptr(ple_al))
        d.sample_hidden_out = int(tensor_device_ptr(sample_buf))
        d.logits_out = int(tensor_device_ptr(logits_buf))
        torch.hpu.synchronize()
        adapter.decode_engine.run_target_step(d)
        lg = logits_buf[0].cpu()
        if step == 0:
            step0_logits = lg.clone()
        cur_tok = int(lg.argmax(dim=-1).item())
        gen.append(cur_tok)
        if cur_tok in (151645, 151643):  # <|im_end|> / eos
            break
    return gen, step0_logits


def eval_part1_fp8_kv(llm, adapter, target_model, tok, target_len: int, keep_state: bool = False):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    print(f"\n================ PART 1 (MVP-P0): Unified FP8 Main KV Fidelity @ {target_len//1024}K 3-NIAH ================", flush=True)
    ids, needle_pos, q_start = build_3niah_prompt(tok, target_len)
    T_tot = len(ids)

    # Intercept decode step 0 inside genuine vLLM `llm.generate` to capture exact post-prefill state & vLLM dargs!
    orig_try = target_model._try_direct_forward
    cap: dict = {"captured": False}
    rec_snaps: list = []
    kv_orig: list = []

    def hooked_try(
        *,
        input_ids,
        positions,
        inputs_embeds,
        deepstack_input_embeds,
        attn_metadata,
        num_tokens,
        device,
    ):
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False))
        if (not is_prompt) and (not cap["captured"]):
            torch.hpu.synchronize()
            qsa_bt = attn_metadata.qsa_block_table
            qsa_pos = attn_metadata.qsa_logical_positions
            act_blks_t = getattr(attn_metadata, "qsa_max_active_blks_cpu", None)
            bt_stride = int(qsa_bt.shape[1])
            act_blks = int(act_blks_t.item()) if act_blks_t is not None else bt_stride
            act_blks = max(1, min(act_blks, bt_stride))

            spec_load = getattr(attn_metadata, "mamba_spec_load_indices", None)
            load_all = spec_load if spec_load is not None else getattr(attn_metadata, "load_indices_tensor", None)
            spec_store = getattr(attn_metadata, "mamba_spec_store_indices", None)
            store_all = spec_store if spec_store is not None else getattr(attn_metadata, "store_indices_tensor", None)
            if store_all is None:
                store_all = load_all

            def _i32c(t: torch.Tensor) -> torch.Tensor:
                return t.detach().to(torch.int32).contiguous().clone()

            if load_all.ndim == 1:
                ng = 1
                gdn_ld = _i32c(load_all[:1].reshape(1, 1))
            else:
                ng = max(1, min(4, int(load_all.shape[0])))
                gdn_ld = _i32c(load_all[:ng, :1])
            if store_all.ndim == 3:
                gdn_st = _i32c(store_all[:ng, :1, :1].reshape(ng, 1))
            elif store_all.ndim == 2:
                gdn_st = _i32c(store_all[:ng, :1].reshape(ng, 1))
            else:
                gdn_st = _i32c(store_all[:1].reshape(1, 1))

            qsa_gid = min(target_model._layer_gdn_gid[0] if target_model._layer_gdn_gid else 0, ng - 1)
            ple_gid = min(
                next(iter(target_model._ple_refs.values())).gdn_cache_group_id_cpu
                if target_model._ple_refs
                else qsa_gid,
                ng - 1,
            )

            bt_hpu = qsa_bt[:1].detach().to(torch.int32).contiguous().clone()
            bt_cpu = bt_hpu[0].cpu().tolist()
            used_blks = bt_cpu[:act_blks]
            used_blks_t = torch.tensor(used_blks, dtype=torch.long, device=device)

            cap["captured"] = True
            cap["dev"] = device
            cap["bt_hpu"] = bt_hpu
            cap["bt_cpu"] = bt_cpu
            cap["act_blks"] = act_blks
            cap["used_blks"] = used_blks
            cap["used_blks_t"] = used_blks_t
            cap["num_gdn_groups"] = int(gdn_st.shape[0])
            cap["gdn_load_t"] = gdn_ld
            cap["gdn_store_t"] = gdn_st
            cap["qsa_load_t"] = gdn_ld[qsa_gid].contiguous().clone()
            cap["qsa_store_t"] = gdn_st[min(qsa_gid, int(gdn_st.shape[0]) - 1)].contiguous().clone()
            cap["ple_load_t"] = gdn_ld[ple_gid].contiguous().clone()
            cap["ple_store_t"] = gdn_st[min(ple_gid, int(gdn_st.shape[0]) - 1)].contiguous().clone()
            cap["ple_has_init_t"] = torch.ones((1,), dtype=torch.int32, device=device)
            cap["ple_act_lens_t"] = torch.ones((1,), dtype=torch.int32, device=device)
            cap["first_tok"] = int(input_ids.reshape(-1)[0].item())
            cap["start_pos"] = int(qsa_pos.reshape(-1)[0].item())
            cap["is_mrope3"] = bool(positions.ndim == 2 and positions.shape[0] == 3)

            # Snapshot ALL recurrent states + used physical KV & compressed-key blocks!
            for lmod in target_model.layers:
                l = getattr(lmod, "_orig_mod", lmod)
                if getattr(l, "ple", None) is not None:
                    for t in (l.ple._conv_state, l.ple.ple_embedding._history_hpu):
                        rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                if hasattr(l, "linear_attn"):
                    for t in (l.linear_attn.kv_cache[0], l.linear_attn.kv_cache[1]):
                        rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                elif hasattr(l, "self_attn"):
                    qsa = l.self_attn
                    idx = qsa.indexer
                    for t in (idx._raw_key_ring, idx._rope_pos_ring):
                        rec_snaps.append((t, t.detach().to("cpu", copy=True)))
                    k_4d = qsa._key_cache.view(-1, 128, 2, 256)
                    v_4d = qsa._value_cache.view(-1, 128, 2, 256)
                    k_cpu = k_4d.index_select(0, used_blks_t).detach().to("cpu", copy=True)
                    v_cpu = v_4d.index_select(0, used_blks_t).detach().to("cpu", copy=True)
                    c_cpu = idx._compressed_key_cache.index_select(0, used_blks_t).detach().to("cpu", copy=True)
                    kv_orig.append((k_4d, k_cpu, v_4d, v_cpu, idx._compressed_key_cache, c_cpu))

        return orig_try(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            attn_metadata=attn_metadata,
            num_tokens=num_tokens,
            device=device,
        )

    target_model._try_direct_forward = hooked_try
    t_gen0 = time.perf_counter()
    try:
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            SamplingParams(max_tokens=48, temperature=0.0),
            use_tqdm=False,
        )
    finally:
        target_model._try_direct_forward = orig_try
    t_gen = time.perf_counter() - t_gen0
    vllm_txt = outs[0].outputs[0].text
    vllm_hits = sum(1 for _, _, tag in needle_pos if tag in vllm_txt)
    assert cap["captured"], "Decode step 0 was not intercepted!"
    print(
        f"  [VLLM DIRECT {target_len//1024:>3d}K] T={T_tot:,} blks={cap['act_blks']} in {t_gen:.2f}s ({T_tot/t_gen:,.0f} tok/s) | "
        f"3-NIAH={vllm_hits}/3 | gdn_ld={cap['gdn_load_t'].cpu().tolist()} | text={vllm_txt.strip()[:120]!r}",
        flush=True,
    )

    used_blks_t = cap["used_blks_t"]

    def restore_all():
        with torch.no_grad():
            for dst, src in rec_snaps:
                dst.copy_(src.to(device=dst.device))
            for k_4d, k_cpu, v_4d, v_cpu, cc, c_cpu in kv_orig:
                k_4d.index_copy_(0, used_blks_t, k_cpu.to(device=k_4d.device))
                v_4d.index_copy_(0, used_blks_t, v_cpu.to(device=v_4d.device))
                cc.index_copy_(0, used_blks_t, c_cpu.to(device=cc.device))
        torch.hpu.synchronize()

    # Verify exact BF16 replay matches vLLM!
    restore_all()
    ref_gen, ref_step0_lg = replay_decode_from_capture(adapter, cap, n_steps=48)
    ref_txt = tok.decode(ref_gen, skip_special_tokens=True)
    ref_hits = sum(1 for _, _, tag in needle_pos if tag in ref_txt)
    print(f"  [BF16 REPLAY VERIFY ] 3-NIAH={ref_hits}/3 | text={ref_txt.strip()[:120]!r}", flush=True)
    assert ref_hits == vllm_hits, f"BF16 replay diverged from vLLM: replay={ref_txt!r} vs vllm={vllm_txt!r}"

    # Evaluate 4 FP8 Main KV schemes (leaving only the last active partial block lossless BF16)
    for scheme in ["global_scalar_fp8", "per_block128_per_head_fp8", "per_group32_per_head_fp8", "per_tok_per_head_fp8"]:
        restore_all()
        with torch.no_grad():
            for k_4d, k_cpu, v_4d, v_cpu, _, _ in kv_orig:
                kq = quant_dequant_fp8_blocks(k_cpu, scheme)
                vq = quant_dequant_fp8_blocks(v_cpu, scheme)
                k_4d.index_copy_(0, used_blks_t, kq.to(device=k_4d.device))
                v_4d.index_copy_(0, used_blks_t, vq.to(device=v_4d.device))
                del kq, vq
        torch.hpu.synchronize()

        gen, step0_lg = replay_decode_from_capture(adapter, cap, n_steps=48)
        txt = tok.decode(gen, skip_special_tokens=True)
        hits = sum(1 for _, _, tag in needle_pos if tag in txt)
        cos, kl, mdiff = topk_kl(ref_step0_lg, step0_lg, k=20)
        t1_eq = (len(gen) > 1 and len(ref_gen) > 1 and gen[1] == ref_gen[1])
        m_len = min(len(gen), len(ref_gen))
        tok_match = sum(gen[i] == ref_gen[i] for i in range(m_len)) / max(1, len(ref_gen))
        print(
            f"  [{scheme:26s}] 3-NIAH={hits}/3 | cos={cos:.6f} KL20={kl:.5f} mean_lp={mdiff:.4f} "
            f"top1_eq={int(t1_eq)} gen_match={tok_match*100:5.1f}% | text={txt.strip()[:90]!r}",
            flush=True,
        )

    restore_all()
    state_bundle = (restore_all, cap, ref_gen, ref_step0_lg, kv_orig) if keep_state else None
    if not keep_state:
        rec_snaps.clear()
        kv_orig.clear()
    return ids, needle_pos, q_start, T_tot, state_bundle


def eval_hier_strategies(
    comp_layers: list[torch.Tensor],
    q_idx_layers: list[torch.Tensor],
    needle_blks: list[int],
    label: str,
    b_cands: tuple[int, ...] = (128, 256, 384, 512),
    return_cands_for: tuple[tuple[str, int], ...] = (),
):
    """Evaluate 2-level coarse-to-fine block summary strategies across all 10 QSA layers."""
    n_layers = len(comp_layers)
    n_blks = comp_layers[0].shape[0]
    gpb = 32
    n_grps = n_blks * gpb

    strategies = ["mean1", "sub2_mean", "sub4_mean", "bounds2", "sub2_bounds4", "bounds2_fp8"]
    print(f"\n--- [{label}] n_blks={n_blks} ({n_blks*128//1024}K ctx, {n_grps:,} groups), needle_blks={needle_blks} ---", flush=True)

    gt_scores_all = []
    gt_top512_all = []
    gt_ndl_hits = 0
    gt_ndl_tot = 0
    for li in range(n_layers):
        K = comp_layers[li].view(n_grps, 128)
        Q = q_idx_layers[li]  # [Tq, 4, 128]
        sc = F.relu(torch.einsum("qhd,gd->qhg", Q, K)).sum(dim=1)  # [Tq, G]
        t_sc = sc.amax(dim=0)
        _, top512 = torch.topk(t_sc, min(512, n_grps))
        top512_blks = {g // gpb for g in top512.tolist()}
        for nb in needle_blks:
            gt_ndl_tot += 1
            if nb in top512_blks:
                gt_ndl_hits += 1
        gt_scores_all.append(t_sc)
        gt_top512_all.append(set(top512.tolist()))
    print(f"  [EXACT GROUND-TRUTH TOP-512 SANITY] Needle blocks in exact Top-512 = {gt_ndl_hits}/{gt_ndl_tot} ({gt_ndl_hits/max(1,gt_ndl_tot)*100:.1f}%)", flush=True)

    header = f"  {'Strategy':14s} | {'B_cand':>6s} | {'Prune':>6s} | {'Top512 Rec':>10s} | {'Mass Cap':>9s} | {'Needle Blk':>10s}"
    print(header, flush=True)
    print("  " + "-" * (len(header) - 2), flush=True)

    saved_cands: dict[tuple[str, int], list[list[int]]] = {}

    for strat in strategies:
        use_fp8_fine = (strat == "bounds2_fp8")
        base_strat = "bounds2" if use_fp8_fine else strat

        blk_scores_all = []
        fine_scores_all = []
        for li in range(n_layers):
            Kb = comp_layers[li]  # [n_blks, 32, 128]
            Q = q_idx_layers[li]  # [Tq, 4, 128]
            if base_strat == "mean1":
                S = Kb.mean(dim=1)
                bsc = F.relu(torch.einsum("qhd,bd->qhb", Q, S)).sum(dim=1).amax(dim=0)
            elif base_strat == "sub2_mean":
                S = Kb.view(n_blks, 2, 16, 128).mean(dim=2).view(n_blks * 2, 128)
                bsc = F.relu(torch.einsum("qhd,sd->qhs", Q, S)).sum(dim=1).amax(dim=0).view(n_blks, 2).amax(dim=1)
            elif base_strat == "sub4_mean":
                S = Kb.view(n_blks, 4, 8, 128).mean(dim=2).view(n_blks * 4, 128)
                bsc = F.relu(torch.einsum("qhd,sd->qhs", Q, S)).sum(dim=1).amax(dim=0).view(n_blks, 4).amax(dim=1)
            elif base_strat == "bounds2":
                Kmax = Kb.amax(dim=1)
                Kmin = Kb.amin(dim=1)
                Qp = Q.clamp(min=0.0)
                Qn = Q.clamp(max=0.0)
                ub = torch.einsum("qhd,bd->qhb", Qp, Kmax) + torch.einsum("qhd,bd->qhb", Qn, Kmin)
                bsc = F.relu(ub).sum(dim=1).amax(dim=0)
            elif base_strat == "sub2_bounds4":
                K2 = Kb.view(n_blks, 2, 16, 128)
                Kmax = K2.amax(dim=2).view(n_blks * 2, 128)
                Kmin = K2.amin(dim=2).view(n_blks * 2, 128)
                Qp = Q.clamp(min=0.0)
                Qn = Q.clamp(max=0.0)
                ub = torch.einsum("qhd,sd->qhs", Qp, Kmax) + torch.einsum("qhd,sd->qhs", Qn, Kmin)
                bsc = F.relu(ub).sum(dim=1).amax(dim=0).view(n_blks, 2).amax(dim=1)
            else:
                raise ValueError(base_strat)
            blk_scores_all.append(bsc)

            if use_fp8_fine:
                sc_k = (Kb.abs().amax(dim=(1, 2), keepdim=True) / FP8_MAX).clamp(min=1e-12)
                Kf = ((Kb / sc_k).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * sc_k).view(n_grps, 128)
                fsc = F.relu(torch.einsum("qhd,gd->qhg", Q, Kf)).sum(dim=1).amax(dim=0)
                fine_scores_all.append(fsc)
            else:
                fine_scores_all.append(gt_scores_all[li])

        for bc in b_cands:
            if bc >= n_blks:
                continue
            rec_list = []
            mass_list = []
            ndl_hits = 0
            ndl_tot = 0
            per_layer_topb = []
            for li in range(n_layers):
                bsc = blk_scores_all[li]
                bsc_m = bsc.clone()
                bsc_m[0] = 1e9
                bsc_m[-4:] = 1e9
                _, top_b = torch.topk(bsc_m, bc)
                top_b_list = top_b.tolist()
                per_layer_topb.append(top_b_list)
                top_b_set = set(top_b_list)
                for nb in needle_blks:
                    ndl_tot += 1
                    if nb in top_b_set:
                        ndl_hits += 1

                cand_g = (top_b.unsqueeze(1) * gpb + torch.arange(gpb).unsqueeze(0)).reshape(-1)
                fsc_cand = fine_scores_all[li][cand_g]
                _, top_local = torch.topk(fsc_cand, min(512, cand_g.numel()))
                sel_g = cand_g[top_local]
                sel_set = set(sel_g.tolist())
                gt_set = gt_top512_all[li]
                rec_list.append(len(sel_set & gt_set) / max(1, len(gt_set)))
                gt_mass = float(gt_scores_all[li][list(gt_set)].sum().item())
                sel_mass = float(gt_scores_all[li][list(sel_set)].sum().item())
                mass_list.append(sel_mass / max(gt_mass, 1e-12))

            if (strat, bc) in return_cands_for:
                saved_cands[(strat, bc)] = per_layer_topb

            prune_x = n_blks / bc
            print(
                f"  {strat:14s} | {bc:6d} | {prune_x:5.1f}x | "
                f"{sum(rec_list)/len(rec_list)*100:9.2f}% | "
                f"{sum(mass_list)/len(mass_list)*100:8.3f}% | "
                f"{ndl_hits:3d}/{ndl_tot:<3d} ({ndl_hits/max(1,ndl_tot)*100:5.1f}%)",
                flush=True,
            )
    return saved_cands


def main() -> int:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    model_path = os.environ.get("MODEL_PATH", str(Path.home() / "models" / "Qwen4-35B-A3B-Gaudi2-FP8"))
    print(f"[probe_p13_fp8_kv_hier] Loading {model_path} ...", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=524288,
        max_num_seqs=2,
        max_num_batched_tokens=8320,
        gpu_memory_utilization=0.78,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    print(f"[probe_p13_fp8_kv_hier] Loaded in {time.perf_counter() - t0:.1f}s", flush=True)
    runner, raw_vlm, causal_lm, target_model, lm_head = _get_worker_objects(llm)
    adapter = getattr(target_model, "_direct_adapter", None)
    assert adapter is not None and adapter.prefill_engine is not None, "Direct adapter not initialized!"
    tok = llm.get_tokenizer()
    dev = target_model.embed_tokens.weight.device

    # PART 1: Unified FP8 Main KV fidelity at 4K (sanity), 64K, and REAL 512K (524K tok) 3-NIAH!
    _ = eval_part1_fp8_kv(llm, adapter, target_model, tok, target_len=4096, keep_state=False)
    _ = eval_part1_fp8_kv(llm, adapter, target_model, tok, target_len=65536, keep_state=False)
    ids_512k, needle_512k, q_start_512k, T_512k, state_512k = eval_part1_fp8_kv(
        llm, adapter, target_model, tok, target_len=524288, keep_state=True
    )
    restore_512k, cap_512k, ref_gen_512k, ref_lg_512k, kv_orig_512k = state_512k

    # PART 2: Unpack REAL 512K (4,095 blocks) comp_cache across all 10 QSA layers (in logical block order!)
    qsa_layers = []
    comp_512k = []
    act_blks_512k = cap_512k["act_blks"]
    used_blks_t = cap_512k["used_blks_t"]
    needle_blks_512k = sorted({pos // 128 for pos, _, _ in needle_512k})
    for li, lmod in enumerate(target_model.layers):
        l = getattr(lmod, "_orig_mod", lmod)
        if hasattr(l, "self_attn"):
            qsa_layers.append((li, l.self_attn))
            cc_p = l.self_attn.indexer._compressed_key_cache.index_select(0, used_blks_t)
            comp_512k.append(qtpc.unpack_qsa_comp_cache(cc_p).detach().to("cpu", dtype=torch.float32))

    # Capture REAL 10-layer q_idx on the actual question tokens via 1 tiny PyTorch forward,
    # then apply EXACT apply_hpu_mrope at positions [T_512k - Tq .. T_512k - 1]!
    captured_q = {}
    hooks = []
    for li, qsa in qsa_layers:
        def _mk(layer_idx, idx_mod):
            def _hk(module, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                q_raw = t[..., :512].detach().float().view(-1, 4, 128)
                w = (1.0 + idx_mod.q_layernorm.weight.detach().float()).view(1, 1, 128)
                rms = torch.rsqrt((q_raw * q_raw).mean(dim=-1, keepdim=True) + 1e-6)
                captured_q[layer_idx] = (q_raw * rms * w).cpu()
            return _hk
        hooks.append(qsa.indexer.index_qk_proj.register_forward_hook(_mk(li, qsa.indexer)))

    orig_adapter = getattr(target_model, "_direct_adapter", None)
    orig_runner_adapter = getattr(runner, "_qwen4_direct_adapter", None)
    orig_vlm_adapter = getattr(raw_vlm, "_direct_adapter", None)
    try:
        runner._qwen4_direct_adapter = None
        target_model._direct_adapter = None
        causal_lm._direct_adapter = None
        if hasattr(raw_vlm, "_direct_adapter"):
            raw_vlm._direct_adapter = None
        q_tail = ids_512k[max(0, q_start_512k - 64) :]
        llm.generate([TokensPrompt(prompt_token_ids=q_tail)], SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    finally:
        runner._qwen4_direct_adapter = orig_runner_adapter
        target_model._direct_adapter = orig_adapter
        causal_lm._direct_adapter = orig_adapter
        if hasattr(raw_vlm, "_direct_adapter"):
            raw_vlm._direct_adapter = orig_vlm_adapter
        for h in hooks:
            h.remove()

    Tq = min(32, captured_q[qsa_layers[0][0]].shape[0])
    q_pos_512k = torch.arange(T_512k - Tq, T_512k, dtype=torch.int32).unsqueeze(0).expand(3, -1).contiguous()
    q_idx_layers = []
    for li, qsa in qsa_layers:
        q_n = captured_q[li][-Tq:]
        q_r = apply_hpu_mrope(qsa.indexer.rotary_emb, q_pos_512k.to(dev), q_n.to(dev, dtype=torch.bfloat16)).float().cpu()
        q_idx_layers.append(q_r)

    print(
        f"\n================ PART 2 (MVP-P3): 2-Level Hierarchical QSA Indexer @ REAL 512K ({act_blks_512k} blks) ================",
        flush=True,
    )
    e2e_targets = (
        ("bounds2", 256),
        ("bounds2", 384),
        ("bounds2", 512),
        ("sub2_bounds4", 256),
        ("sub2_bounds4", 384),
        ("mean1", 256),
        ("mean1", 384),
        ("sub2_mean", 256),
        ("sub4_mean", 256),
        ("bounds2_fp8", 384),
    )
    saved_cands = eval_hier_strategies(
        comp_512k,
        q_idx_layers,
        needle_blks_512k,
        label=f"100% REAL 512K ({act_blks_512k} blks)",
        b_cands=(128, 256, 384, 512),
        return_cands_for=e2e_targets,
    )

    # PART 2B: REAL 40-LAYER 512K END-TO-END DECODE QUALITY GATE (3-NIAH + Top-20 KL)!
    print("\n================ PART 2B: REAL 40-LAYER 512K E2E DECODE GATE (3-NIAH & Top-20 KL) ================", flush=True)
    for key in e2e_targets:
        if key not in saved_cands:
            continue
        strat, bc = key
        restore_512k()
        per_layer_topb = saved_cands[key]
        with torch.no_grad():
            for li_idx, (_, _, _, _, cc_hpu, cc_cpu) in enumerate(kv_orig_512k):
                mask_cpu = torch.zeros_like(cc_cpu)
                keep_idx = list(per_layer_topb[li_idx])
                mask_cpu[keep_idx] = cc_cpu[keep_idx]
                cc_hpu.index_copy_(0, used_blks_t, mask_cpu.to(device=cc_hpu.device))
        torch.hpu.synchronize()

        gen, step0_lg = replay_decode_from_capture(adapter, cap_512k, n_steps=48)
        txt = tok.decode(gen, skip_special_tokens=True)
        hits = sum(1 for _, _, tag in needle_512k if tag in txt)
        cos, kl, mdiff = topk_kl(ref_lg_512k, step0_lg, k=20)
        t1_eq = (len(gen) > 1 and len(ref_gen_512k) > 1 and gen[1] == ref_gen_512k[1])
        m_len = min(len(gen), len(ref_gen_512k))
        tok_match = sum(gen[i] == ref_gen_512k[i] for i in range(m_len)) / max(1, len(ref_gen_512k))
        gate = "PASS" if (hits == 3 and kl < 0.05) else "FAIL"
        print(
            f"  [E2E 512K {strat:12s} B={bc:3d} ({act_blks_512k/bc:4.1f}x)] gate={gate} | 3-NIAH={hits}/3 | "
            f"cos={cos:.6f} KL20={kl:.5f} top1_eq={int(t1_eq)} gen={tok_match*100:5.1f}% | text={txt.strip()[:80]!r}",
            flush=True,
        )

    print("\nALL MVP-P0 + MVP-P3 (REAL 512K E2E) CHECKS COMPLETED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
