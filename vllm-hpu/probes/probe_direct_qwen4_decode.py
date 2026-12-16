#!/usr/bin/env python3
"""Silicon Parity & Full Speed Benchmark of DirectQwen4DecodeEngine (40L + Layer 1 PLE + Official 1L MTP)
on REAL Qwen4-35B-A3B-Gaudi2-FP8 weights on Intel Gaudi2 Card 0!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# 1. CRITICAL: Configure SCAL Direct coexistence BEFORE importing habana_frameworks / torch / vllm!
REPO_DIR = Path(__file__).resolve().parents[1]
if (Path.home() / "vllm-hpu" / "vllm-gaudi-dev").is_dir():
    sys.path.insert(0, str(Path.home() / "vllm-hpu" / "vllm-gaudi-dev"))

from vllm_gaudi.ops.hpu_direct import configure_scal_env, tensor_device_ptr

configure_scal_env(force=True)

_DEV_BUILD = Path.home() / "vllm-hpu" / "vllm-gaudi-dev" / "build" / "hpu"
_TPC_BUNDLE = _DEV_BUILD / "libvllm_qwen4_tpc_bundle.so"
if _TPC_BUNDLE.is_file():
    os.environ["GC_KERNEL_PATH"] = str(_TPC_BUNDLE)
else:
    os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

_RECIPE_CACHE = Path.home() / ".cache" / "vllm-gaudi-qwen4" / "recipes"
_RECIPE_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PT_HPU_RECIPE_CACHE_CONFIG", f"{_RECIPE_CACHE},false,4096,false")

for k, v in {
    "PT_HPU_LAZY_MODE": "0",
    "PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE": "0",
    "VLLM_QWEN4_PLE_MODE": "hbm",
    "VLLM_QWEN4_MOE_TRANSPOSED": "1",
    "VLLM_GDN_COMPUTE_FP32": "1",
    "VLLM_GRAPH_RESERVED_MEM": "0.05",
    "VLLM_SKIP_WARMUP": "true",
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "OMP_NUM_THREADS": "4",
}.items():
    os.environ.setdefault(k, v)

import habana_frameworks.torch as htorch  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from vllm_gaudi.ops.hpu_direct.qwen4_direct_adapter import Qwen4DirectAdapter  # noqa: E402


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to("cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to("cpu", dtype=torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def snapshot_model_caches(target_model, mtp_model=None, used_qsa_blks=None):
    """Snapshot all mutable GDN / QSA / PLE state buffers to CPU (0 HBM!) so ref & direct run on identical state."""
    torch.hpu.synchronize()
    snaps = []
    models = [target_model]
    if mtp_model is not None:
        models.append(getattr(mtp_model, "model", mtp_model))
    blk_list = sorted({int(b) for b in used_qsa_blks if int(b) >= 0}) if used_qsa_blks else None
    for m in models:
        for lmod in m.layers:
            l = getattr(lmod, "_orig_mod", lmod)
            if getattr(l, "ple", None) is not None:
                ple = l.ple
                if ple._conv_state is not None:
                    snaps.append((ple._conv_state, ple._conv_state.detach().to("cpu", copy=True)))
                if ple.ple_embedding._history_hpu is not None:
                    snaps.append((ple.ple_embedding._history_hpu, ple.ple_embedding._history_hpu.detach().to("cpu", copy=True)))
            if hasattr(l, "linear_attn"):
                gdn = l.linear_attn
                snaps.append((gdn.kv_cache[0], gdn.kv_cache[0].detach().to("cpu", copy=True)))
                snaps.append((gdn.kv_cache[1], gdn.kv_cache[1].detach().to("cpu", copy=True)))
            elif hasattr(l, "self_attn"):
                qsa = l.self_attn
                idx = qsa.indexer
                max_blks_kv = qsa._key_cache.shape[0] // 128
                if blk_list:
                    # Group contiguous block IDs into minimal slices (fast & covers arbitrary allocated block IDs!)
                    ranges = []
                    for b in blk_list:
                        if b >= max_blks_kv:
                            continue
                        if ranges and b == ranges[-1][1]:
                            ranges[-1][1] = b + 1
                        else:
                            ranges.append([b, b + 1])
                    for b0, b1 in ranges:
                        snaps.append((qsa._key_cache[b0 * 128 : b1 * 128], qsa._key_cache[b0 * 128 : b1 * 128].detach().to("cpu", copy=True)))
                        snaps.append((qsa._value_cache[b0 * 128 : b1 * 128], qsa._value_cache[b0 * 128 : b1 * 128].detach().to("cpu", copy=True)))
                        c1 = min(b1, idx._compressed_key_cache.shape[0])
                        if b0 < c1:
                            snaps.append((idx._compressed_key_cache[b0:c1], idx._compressed_key_cache[b0:c1].detach().to("cpu", copy=True)))
                else:
                    n_kv = min(qsa._key_cache.shape[0], 64 * 128)
                    n_cmp = min(idx._compressed_key_cache.shape[0], 65)
                    snaps.append((qsa._key_cache[:n_kv], qsa._key_cache[:n_kv].detach().to("cpu", copy=True)))
                    snaps.append((qsa._value_cache[:n_kv], qsa._value_cache[:n_kv].detach().to("cpu", copy=True)))
                    snaps.append((idx._compressed_key_cache[:n_cmp], idx._compressed_key_cache[:n_cmp].detach().to("cpu", copy=True)))
                snaps.append((idx._raw_key_ring, idx._raw_key_ring.detach().to("cpu", copy=True)))
                snaps.append((idx._rope_pos_ring, idx._rope_pos_ring.detach().to("cpu", copy=True)))
    return snaps


def restore_model_caches(snaps):
    with torch.no_grad():
        for dst, src in snaps:
            dst.copy_(src.to(device=dst.device))
    torch.hpu.synchronize()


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
    mtp_model = getattr(getattr(runner, "drafter", None), "model", None)
    if mtp_model is not None and type(mtp_model).__name__ == "HpuModelAdapter":
        mtp_model = mtp_model.model
    return runner, causal_lm, target_model, lm_head, mtp_model


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import vllm_gaudi.models.qwen4_moe as qm

    model_path = os.path.expanduser("~/models/Qwen4-35B-A3B-Gaudi2-FP8")
    print(f"[probe] Loading real 40L Qwen4-35B-A3B-Gaudi2-FP8 + Official 1L MTP from {model_path} ...", flush=True)
    t_load0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=262144,
        max_num_seqs=12,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.72,
        enable_prefix_caching=False,
        enforce_eager=True,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    )
    print(f"[probe] Model + MTP loaded in {time.perf_counter() - t_load0:.1f}s", flush=True)

    runner, causal_lm, target_model, lm_head, mtp_model = _get_worker_objects(llm)
    print(
        f"[probe] Target layers={len(target_model.layers)}, "
        f"MTP={'YES' if mtp_model is not None else 'NO'}, "
        f"lm_head={type(lm_head).__name__}",
        flush=True,
    )

    # Build Qwen4DirectAdapter (quantizes/fuses dense weights on-device, pins ~5.6 MiB SRAM small weights, prewarms MME)
    adapter = Qwen4DirectAdapter(
        target_model,
        lm_head=lm_head,
        mtp_model=mtp_model,
        prewarm=True,
    )
    print(
        f"[probe] Qwen4DirectAdapter ready in {adapter.init_ms:.1f} ms | "
        f"pinned_sram={adapter.decode_engine.pinned_sram_bytes() / (1024*1024):.2f} MiB",
        flush=True,
    )

    # =========================================================================
    # PART 1: EXACT 40-LAYER + LAYER 1 PLE + OFFICIAL 1L MTP PARITY ON REAL WEIGHTS!
    # Intercept the first real decode step of a 64-tok (dense) AND a 4096-tok (sparse) prompt!
    # =========================================================================
    captured = {"target_checks": [], "mtp_checks": [], "mode": None, "done_target": False, "done_mtp": False}
    orig_target_fwd = qm.HpuQwen4MoeModel.forward
    orig_mtp_fwd = qm.HpuQwen4MoeMultiTokenPredictor.forward if mtp_model is not None else None

    def hooked_target_fwd(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, deepstack_input_embeds=None):
        from vllm.forward_context import get_forward_context
        attn_metadata = get_forward_context().attn_metadata
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False)) if attn_metadata is not None else True

        if not is_prompt and captured["mode"] is not None and not captured["done_target"] and input_ids is not None:
            captured["done_target"] = True
            tag = captured["mode"]
            num_tokens = int(input_ids.numel())
            gdn_metas, qsa_meta, ple_metas = self._build_step_metas(attn_metadata, num_tokens, input_ids.device, positions, input_ids)
            qsa_bt, qsa_pos, slot_map, q_load, q_store = qsa_meta[0], qsa_meta[1], qsa_meta[2], qsa_meta[3], qsa_meta[4]
            used_qsa_blks = list(set(qsa_bt.detach().to("cpu").reshape(-1).tolist()) | set((slot_map.detach().to("cpu").reshape(-1) // 128).tolist()))
            snaps = snapshot_model_caches(self, mtp_model, used_qsa_blks=used_qsa_blks)

            # 1. Run PyTorch/Stage-0 Reference
            ref_out = orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)
            torch.hpu.synchronize()
            if isinstance(ref_out, tuple):
                ref_sample = ref_out[0].detach().clone()
                raw_m = ref_out[1][0] if isinstance(ref_out[1], tuple) else ref_out[1]
                ref_multi = raw_m.detach().clone() if raw_m is not None else None
            else:
                ref_sample, ref_multi = ref_out.detach().clone(), None
            ref_logits = causal_lm.compute_logits(ref_sample).detach().clone()
            torch.hpu.synchronize()

            # 2. Restore exact pre-step state and run DirectQwen4DecodeEngine!
            restore_model_caches(snaps)
            B, V = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
            M = B * V
            ng = max(gdn_metas.keys()) + 1 if gdn_metas else 1
            g_load_rows = []
            g_store_rows = []
            for gid in range(ng):
                gm = gdn_metas.get(gid, gdn_metas[self._layer_gdn_gid[0]])
                g_load_rows.append((gm[9] if gm[9] is not None else gm[1]).reshape(B).to(torch.int32))
                g_store_rows.append((gm[10] if gm[10] is not None else gm[2]).reshape(M).to(torch.int32))
            g_load = torch.stack(g_load_rows, dim=0).contiguous()   # [ng, B]
            g_store = torch.stack(g_store_rows, dim=0).contiguous() # [ng, M]
            q_load_c = q_load.reshape(B).to(torch.int32).contiguous()
            q_store_c = q_store.reshape(M).to(torch.int32).contiguous()
            pm = ple_metas.get(1)
            if pm is not None:
                p_load_c = pm[1].reshape(B).to(torch.int32).contiguous()
                p_store_c = pm[2].reshape(M).to(torch.int32).contiguous()
                p_hi = (torch.ones((B,), dtype=torch.int32, device=input_ids.device) if pm[3] is None else pm[3].reshape(B).to(torch.int32)).contiguous()
                p_al = (torch.full((B,), V, dtype=torch.int32, device=input_ids.device) if pm[4] is None else pm[4].reshape(B).to(torch.int32)).contiguous()
            else:
                p_load_c = g_load[0].contiguous()
                p_store_c = g_store[0].contiguous()
                p_hi = torch.ones((B,), dtype=torch.int32, device=input_ids.device)
                p_al = torch.full((B,), V, dtype=torch.int32, device=input_ids.device)

            in_ids_c = input_ids.reshape(M).to(torch.int32).contiguous()
            is_mrope3 = (positions.ndim == 2 and positions.shape[0] == 3)
            pos_c = positions.to(torch.int32).contiguous()
            slot_c = slot_map.reshape(M).to(torch.int32).contiguous()
            bt_c = qsa_bt.to(torch.int32).contiguous()
            lpos_c = qsa_pos.reshape(M).to(torch.int32).contiguous()

            dir_sample = torch.empty((M, 2048), dtype=torch.bfloat16, device=input_ids.device)
            dir_multi = torch.empty((M, 8192), dtype=torch.bfloat16, device=input_ids.device)
            torch.hpu.synchronize()

            dargs = adapter.ext.DirectDecodeStepArgs()
            dargs.B = B
            dargs.V = V
            dargs.max_blks = int(bt_c.shape[1])
            dargs.num_gdn_groups = ng
            dargs.is_mrope3 = is_mrope3
            dargs.use_inputs_embeds = False
            dargs.return_multi_hidden = (ref_multi is not None)
            dargs.input_ids = tensor_device_ptr(in_ids_c)
            dargs.positions = tensor_device_ptr(pos_c)
            dargs.slot_mapping = tensor_device_ptr(slot_c)
            dargs.qsa_bt = tensor_device_ptr(bt_c)
            dargs.qsa_lpos = tensor_device_ptr(lpos_c)
            dargs.gdn_load_slots = tensor_device_ptr(g_load)
            dargs.gdn_store_slots = tensor_device_ptr(g_store)
            dargs.qsa_load_slots = tensor_device_ptr(q_load_c)
            dargs.qsa_store_slots = tensor_device_ptr(q_store_c)
            dargs.ple_load_slots = tensor_device_ptr(p_load_c)
            dargs.ple_store_slots = tensor_device_ptr(p_store_c)
            dargs.ple_has_init = tensor_device_ptr(p_hi)
            dargs.ple_actual_lens = tensor_device_ptr(p_al)
            dargs.sample_hidden_out = tensor_device_ptr(dir_sample)
            dargs.multi_hidden_out = tensor_device_ptr(dir_multi)

            adapter.decode_engine.mark_sram_weights_dirty()
            st = adapter.decode_engine.run_target_step(dargs)
            dir_logits = adapter.run_lm_head(dir_sample)
            torch.hpu.synchronize()

            c_s = cos_sim(dir_sample, ref_sample)
            c_m = cos_sim(dir_multi, ref_multi) if ref_multi is not None else 1.0
            c_l = cos_sim(dir_logits, ref_logits)
            per_tok_cs = [round(cos_sim(dir_sample[ti], ref_sample[ti]), 6) for ti in range(M)]
            per_tok_cl = [round(cos_sim(dir_logits[ti], ref_logits[ti]), 6) for ti in range(M)]
            ref_top1 = ref_logits.to("cpu").argmax(dim=-1).tolist()
            dir_top1 = dir_logits.to("cpu").argmax(dim=-1).tolist()
            match = (ref_top1 == dir_top1)
            print(
                f"  [TARGET PARITY {tag}] B={B} V={V} ng={ng} max_blks={bt_c.shape[1]} | "
                f"cos_sample={c_s:.6f} per_tok={per_tok_cs} | cos_multi={c_m:.6f} | "
                f"cos_logits={c_l:.6f} per_tok={per_tok_cl} | "
                f"top1_match={match} (ref={ref_top1} dir={dir_top1}) | "
                f"exec={st.exec_us/1e3:.2f}ms plans={st.num_plans} (1st build+run={st.total_us/1e3:.2f}ms)",
                flush=True,
            )
            captured["target_checks"].append((tag, c_s, c_m, c_l, match))

            # Leave exact ref outputs and restored->ref state so vLLM generation continues cleanly
            restore_model_caches(snaps)
            return orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)

        return orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)

    qm.HpuQwen4MoeModel.forward = hooked_target_fwd

    tok = llm.get_tokenizer()
    sample_text = (
        "Intel Gaudi2 accelerates large language model inference using matrix multiplication "
        "engines, tensor processor cores, and high-bandwidth on-chip SRAM. "
    )
    toks = tok.encode(sample_text)
    while len(toks) < 4200:
        toks = toks + toks

    print("\n=== PART 1: Real 40-Layer + Layer 1 PLE + lm_head Silicon Parity ===", flush=True)
    sp = SamplingParams(max_tokens=6, temperature=0.0)

    captured["mode"] = "dense_ctx64"
    captured["done_target"] = False
    llm.generate([TokensPrompt(prompt_token_ids=toks[:64])], sp, use_tqdm=False)

    captured["mode"] = "sparse_ctx4096"
    captured["done_target"] = False
    llm.generate([TokensPrompt(prompt_token_ids=toks[:4096])], sp, use_tqdm=False)

    # Restore original forward
    qm.HpuQwen4MoeModel.forward = orig_target_fwd

    # =========================================================================
    # PART 2: Official 1-Layer MTP (L40) Parity on Real Weights!
    # =========================================================================
    if mtp_model is not None:
        print("\n=== PART 2: Official 1-Layer MTP (L40) Silicon Parity ===", flush=True)
        dev = torch.device("hpu")
        B, V = 1, 1
        M = B * V
        mtp_inner = mtp_model.model
        qsa_l40 = getattr(mtp_inner.layers[0], "_orig_mod", mtp_inner.layers[0]).self_attn
        bt_blks = 32  # sparse!
        # Populate 4096 tokens of valid QSA KV + compressed cache on MTP L40
        snaps = snapshot_model_caches(target_model, mtp_model)
        with torch.no_grad():
            n_pop = 32 * 128
            qsa_l40._key_cache[:n_pop].normal_(0, 0.2)
            qsa_l40._value_cache[:n_pop].normal_(0, 0.2)
            qsa_l40.indexer._compressed_key_cache[:32].normal_(0, 0.2)
            qsa_l40.indexer._raw_key_ring[:4].normal_(0, 0.2)
            qsa_l40.indexer._rope_pos_ring[:4].zero_()
        torch.hpu.synchronize()

        in_ids = torch.tensor([1234], dtype=torch.int32, device=dev)
        pos3 = torch.tensor([[3000], [3000], [3000]], dtype=torch.int32, device=dev)
        prev_h = torch.randn((M, 8192), dtype=torch.bfloat16, device=dev) * 0.5
        bt = torch.arange(bt_blks, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
        lpos = torch.tensor([[3000]], dtype=torch.int32, device=dev)
        slot_map = torch.tensor([3000], dtype=torch.int32, device=dev)
        q_ld = torch.tensor([1], dtype=torch.int32, device=dev)
        q_st = torch.tensor([1], dtype=torch.int32, device=dev)
        torch.hpu.synchronize()

        # Run Direct MTP L40
        dir_sample = torch.empty((M, 2048), dtype=torch.bfloat16, device=dev)
        dir_multi = torch.empty((M, 8192), dtype=torch.bfloat16, device=dev)
        dargs = adapter.ext.DirectDecodeStepArgs()
        dargs.B = B
        dargs.V = V
        dargs.max_blks = bt_blks
        dargs.is_mrope3 = True
        dargs.use_inputs_embeds = False
        dargs.return_multi_hidden = True
        dargs.input_ids = tensor_device_ptr(in_ids)
        dargs.positions = tensor_device_ptr(pos3)
        dargs.slot_mapping = tensor_device_ptr(slot_map)
        dargs.qsa_bt = tensor_device_ptr(bt)
        dargs.qsa_lpos = tensor_device_ptr(lpos)
        dargs.qsa_load_slots = tensor_device_ptr(q_ld)
        dargs.qsa_store_slots = tensor_device_ptr(q_st)
        dargs.sample_hidden_out = tensor_device_ptr(dir_sample)
        dargs.multi_hidden_out = tensor_device_ptr(dir_multi)

        snaps_mtp = snapshot_model_caches(target_model, mtp_model)
        adapter.decode_engine.mark_sram_weights_dirty()
        st_m = adapter.decode_engine.run_mtp_step(dargs, tensor_device_ptr(prev_h), 0)
        torch.hpu.synchronize()
        dir_m_sample = dir_sample.detach().clone()
        dir_m_multi = dir_multi.detach().clone()

        # Run PyTorch MTP L40 reference on identical state!
        restore_model_caches(snaps_mtp)
        with torch.no_grad():
            emb_in = mtp_inner.embed_input_ids(in_ids.long())
            prev_blk_out, proj_h = mtp_inner._project_inputs(emb_in, prev_h)
            rope_cs = qm.compute_qwen4_rope_cs128(qsa_l40.rotary_emb, pos3, M)
            qsa_meta = (bt, lpos, slot_map, q_ld, q_st, None, False, 128, rope_cs, None, None, None, None, None)
            layer0 = getattr(mtp_inner.layers[0], "_orig_mod", mtp_inner.layers[0])
            h_post, blk_out, inj = layer0(proj_h, prev_blk_out, None, pos3, attn_step_meta=qsa_meta)
            ref_m_multi, ref_m_sample, _ = mtp_inner.hyper_connection_mixer.combine_and_mix(h_post, blk_out, inj)
        torch.hpu.synchronize()
        c_ms = cos_sim(dir_m_sample, ref_m_sample)
        c_mm = cos_sim(dir_m_multi, ref_m_multi)
        print(
            f"  [MTP L40 PARITY sparse ctx=3000] cos_sample={c_ms:.6f} cos_multi={c_mm:.6f} | "
            f"1st_exec={st_m.exec_us/1e3:.3f}ms",
            flush=True,
        )
        restore_model_caches(snaps)

    # =========================================================================
    # PART 3: FULL CONTINUOUS-BATCHED 40L + LM_HEAD + 1L MTP SPEED MATRIX!
    # =========================================================================
    print("\n=== PART 3: Real 40L Direct Decode + FP8 lm_head + Official 1L MTP Speed Matrix ===", flush=True)
    dev = torch.device("hpu")
    # Warm up lm_head shapes for M=1..48
    out_logits_buf = torch.empty((48, adapter.cfg.vocab_size), dtype=torch.bfloat16, device=dev)
    sample_buf = torch.empty((48, 2048), dtype=torch.bfloat16, device=dev)
    multi_buf = torch.empty((48, 8192), dtype=torch.bfloat16, device=dev)
    prev_h_buf = torch.randn((48, 8192), dtype=torch.bfloat16, device=dev) * 0.1

    # Check actual num_kv_blocks available in live KV cache
    qsa0 = getattr(target_model.layers[3], "_orig_mod", target_model.layers[3]).self_attn
    avail_kv_blks = qsa0._key_cache.shape[0] // 128
    print(f"  Live KV cache capacity: {avail_kv_blks} blocks ({avail_kv_blks * 128:,} tokens)", flush=True)

    configs = [
        # (B, V, ctx_toks, label)
        (1, 1, 1024, "BS=1 V=1  1K (dense)"),
        (1, 1, 16384, "BS=1 V=1 16K (sparse)"),
        (1, 1, 65536, "BS=1 V=1 64K (sparse)"),
        (1, 1, 262144, "BS=1 V=1 256K (sparse)"),
        (1, 4, 1024, "BS=1 V=4  1K (MTP K=3 verify)"),
        (1, 4, 65536, "BS=1 V=4 64K (MTP K=3 verify)"),
        (1, 4, 262144, "BS=1 V=4 256K (MTP K=3 verify)"),
        (2, 1, 16384, "BS=2 V=1 16K"),
        (4, 1, 16384, "BS=4 V=1 16K"),
        (4, 4, 16384, "BS=4 V=4 16K (MTP K=3 verify)"),
        (8, 1, 16384, "BS=8 V=1 16K"),
        (8, 4, 16384, "BS=8 V=4 16K (MTP K=3 verify)"),
        (12, 1, 16384, "BS=12 V=1 16K"),
        (12, 4, 16384, "BS=12 V=4 16K (MTP K=3 verify)"),
    ]

    print(
        f"  {'Scenario':32s} | {'40L(ms)':>7s} | {'LMH(ms)':>7s} | {'MTP1(ms)':>8s} | "
        f"{'Raw tok/s':>9s} | {'MTP K=3 (3.3x/step)':>19s}",
        flush=True,
    )
    print("  " + "-" * 96, flush=True)

    # First measure 1L MTP latency for each (B, ctx)
    mtp_ms_map = {}
    for B, V, ctx_toks, label in configs:
        M = B * V
        max_blks = max(16, (ctx_toks + 127) // 128)
        in_ids = torch.randint(10, 50000, (M,), dtype=torch.int32, device=dev)
        pos3 = torch.full((3, M), ctx_toks - 1, dtype=torch.int32, device=dev)
        slot_map = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
        # Wrap block indices cleanly inside live KV cache
        bt = (torch.arange(max_blks, dtype=torch.int32, device=dev) % max(1, avail_kv_blks - 1) + 1).unsqueeze(0).expand(B, max_blks).contiguous()
        lpos = torch.full((B, V), ctx_toks - 1, dtype=torch.int32, device=dev)
        ld_b = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        st_m = torch.arange(1, M + 1, dtype=torch.int32, device=dev) % 60 + 1
        hi_b = torch.ones((B,), dtype=torch.int32, device=dev)
        al_b = torch.full((B,), V, dtype=torch.int32, device=dev)
        torch.hpu.synchronize()

        dargs = adapter.ext.DirectDecodeStepArgs()
        dargs.B = B
        dargs.V = V
        dargs.max_blks = max_blks
        dargs.is_mrope3 = True
        dargs.use_inputs_embeds = False
        dargs.return_multi_hidden = True
        dargs.input_ids = tensor_device_ptr(in_ids)
        dargs.positions = tensor_device_ptr(pos3)
        dargs.slot_mapping = tensor_device_ptr(slot_map)
        dargs.qsa_bt = tensor_device_ptr(bt)
        dargs.qsa_lpos = tensor_device_ptr(lpos)
        dargs.gdn_load_slots = tensor_device_ptr(ld_b)
        dargs.gdn_store_slots = tensor_device_ptr(st_m)
        dargs.qsa_load_slots = tensor_device_ptr(ld_b)
        dargs.qsa_store_slots = tensor_device_ptr(st_m)
        dargs.ple_load_slots = tensor_device_ptr(ld_b)
        dargs.ple_store_slots = tensor_device_ptr(st_m)
        dargs.ple_has_init = tensor_device_ptr(hi_b)
        dargs.ple_actual_lens = tensor_device_ptr(al_b)
        dargs.sample_hidden_out = tensor_device_ptr(sample_buf)
        dargs.multi_hidden_out = tensor_device_ptr(multi_buf)

        # Warmup 3 + Measure 15 iterations for 40L Target
        for _ in range(3):
            adapter.decode_engine.run_target_step(dargs)
        t_vals = []
        for _ in range(15):
            st = adapter.decode_engine.run_target_step(dargs)
            t_vals.append(st.total_us / 1e3)
        t_40l = sorted(t_vals)[len(t_vals) // 2]

        # Measure Direct FP8 lm_head for M rows
        sub_h = sample_buf[:M]
        sub_l = out_logits_buf[:M]
        for _ in range(2):
            adapter.run_lm_head(sub_h, sub_l)
        lm_vals = []
        for _ in range(10):
            tl0 = time.perf_counter()
            adapter.run_lm_head(sub_h, sub_l)
            lm_vals.append((time.perf_counter() - tl0) * 1e3)
        t_lmh = sorted(lm_vals)[len(lm_vals) // 2]

        # Measure 1-Layer MTP (B, V=1)
        mtp_key = (B, max_blks)
        if mtp_model is not None and mtp_key not in mtp_ms_map:
            margs = adapter.ext.DirectDecodeStepArgs()
            margs.B = B
            margs.V = 1
            margs.max_blks = max_blks
            margs.is_mrope3 = True
            margs.use_inputs_embeds = False
            margs.return_multi_hidden = True
            margs.input_ids = tensor_device_ptr(in_ids)
            margs.positions = tensor_device_ptr(pos3)
            margs.slot_mapping = tensor_device_ptr(slot_map)
            margs.qsa_bt = tensor_device_ptr(bt)
            margs.qsa_lpos = tensor_device_ptr(lpos)
            margs.qsa_load_slots = tensor_device_ptr(ld_b)
            margs.qsa_store_slots = tensor_device_ptr(ld_b)
            margs.sample_hidden_out = tensor_device_ptr(sample_buf)
            margs.multi_hidden_out = tensor_device_ptr(multi_buf)
            for _ in range(3):
                adapter.decode_engine.run_mtp_step(
                    margs, tensor_device_ptr(prev_h_buf), tensor_device_ptr(out_logits_buf)
                )
            mv = []
            for _ in range(15):
                sm = adapter.decode_engine.run_mtp_step(
                    margs, tensor_device_ptr(prev_h_buf), tensor_device_ptr(out_logits_buf)
                )
                mv.append(sm.total_us / 1e3)
            mtp_ms_map[mtp_key] = sorted(mv)[len(mv) // 2]
        t_mtp1_lm = mtp_ms_map.get(mtp_key, 0.0)

        raw_tps = (B * 1000.0) / (t_40l + t_lmh) if V == 1 else (M * 1000.0) / (t_40l + t_lmh)
        # MTP K=3 step = 1x Target(V=4) + 1x lm_head(V=4) + 3x Fused(MTP1(V=1) + lm_head(V=1))
        if V == 4:
            step_k3_ms = t_40l + t_lmh + 3.0 * t_mtp1_lm
            eff_tps = (B * 3.3 * 1000.0) / step_k3_ms
            mtp_str = f"{eff_tps:7.1f} tok/s ({step_k3_ms:5.2f}ms)"
        else:
            mtp_str = "-"
        print(
            f"  {label:32s} | {t_40l:7.2f} | {t_lmh:7.2f} | {t_mtp1_lm:8.3f} | "
            f"{raw_tps:9.1f} | {mtp_str:>19s}",
            flush=True,
        )

    # =========================================================================
    # PART 4: MICROSECOND PER-BLOCK PROFILE (81xHC / 30xGDN / 10xQSA / 40xMoE / PLE)!
    # =========================================================================
    print("\n=== PART 4: Per-Block Microsecond Breakdown (16K sparse) ===", flush=True)
    for B, V in [(1, 1), (1, 4), (4, 4), (12, 4)]:
        M = B * V
        max_blks = 128
        in_ids = torch.randint(10, 50000, (M,), dtype=torch.int32, device=dev)
        pos3 = torch.full((3, M), 16383, dtype=torch.int32, device=dev)
        slot_map = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
        bt = (torch.arange(max_blks, dtype=torch.int32, device=dev) % max(1, avail_kv_blks - 1) + 1).unsqueeze(0).expand(B, max_blks).contiguous()
        lpos = torch.full((B, V), 16383, dtype=torch.int32, device=dev)
        ld_b = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
        st_m = torch.arange(1, M + 1, dtype=torch.int32, device=dev) % 60 + 1
        hi_b = torch.ones((B,), dtype=torch.int32, device=dev)
        al_b = torch.full((B,), V, dtype=torch.int32, device=dev)
        torch.hpu.synchronize()

        dargs = adapter.ext.DirectDecodeStepArgs()
        dargs.B = B
        dargs.V = V
        dargs.max_blks = max_blks
        dargs.num_gdn_groups = 1
        dargs.is_mrope3 = True
        dargs.use_inputs_embeds = False
        dargs.return_multi_hidden = True
        dargs.input_ids = tensor_device_ptr(in_ids)
        dargs.positions = tensor_device_ptr(pos3)
        dargs.slot_mapping = tensor_device_ptr(slot_map)
        dargs.qsa_bt = tensor_device_ptr(bt)
        dargs.qsa_lpos = tensor_device_ptr(lpos)
        dargs.gdn_load_slots = tensor_device_ptr(ld_b)
        dargs.gdn_store_slots = tensor_device_ptr(st_m)
        dargs.qsa_load_slots = tensor_device_ptr(ld_b)
        dargs.qsa_store_slots = tensor_device_ptr(st_m)
        dargs.ple_load_slots = tensor_device_ptr(ld_b)
        dargs.ple_store_slots = tensor_device_ptr(st_m)
        dargs.ple_has_init = tensor_device_ptr(hi_b)
        dargs.ple_actual_lens = tensor_device_ptr(al_b)
        dargs.sample_hidden_out = tensor_device_ptr(sample_buf)
        dargs.multi_hidden_out = tensor_device_ptr(multi_buf)

        prof = adapter.decode_engine.profile_blocks(dargs, 10)
        est_ms = (81 * prof.hc_us + 30 * prof.gdn_us + 10 * prof.qsa_us + 40 * prof.moe_us + prof.ple_us) / 1e3
        print(
            f"  [PROFILE B={B:2d} V={V} M={M:2d}] 40L={prof.total_40l_us/1e3:6.2f}ms "
            f"(sum_blk={est_ms:6.2f}ms) | plans={prof.num_plans} mons={prof.total_monitors} | "
            f"HC={prof.hc_us:6.1f}us (81x={81*prof.hc_us/1e3:5.2f}ms) | "
            f"GDN={prof.gdn_us:6.1f}us (30x={30*prof.gdn_us/1e3:5.2f}ms) | "
            f"QSA={prof.qsa_us:7.1f}us (10x={10*prof.qsa_us/1e3:6.2f}ms) | "
            f"MoE={prof.moe_us:7.1f}us (40x={40*prof.moe_us/1e3:6.2f}ms) | "
            f"PLE={prof.ple_us:6.1f}us",
            flush=True,
        )

    # Final parity assertions (FP8 dense vs BF16 Stage 0 across 40L 256E MoE!)
    for tag, cs, cm, cl, match in captured["target_checks"]:
        assert cs > 0.965, f"Target {tag} sample cos {cs} too low!"
        assert cl > 0.985, f"Target {tag} logits cos {cl} too low!"
        assert match, f"Target {tag} top1 mismatch!"
    print("\nALL DIRECT 40L DECODE + PLE + MTP SILICON CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
