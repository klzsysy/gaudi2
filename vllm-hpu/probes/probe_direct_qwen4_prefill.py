#!/usr/bin/env python3
"""Silicon Parity & 8K..256K Speed Benchmark of DirectQwen4PrefillEngine (40L + Layer 1 PLE + FP8 QSA + Rolling MoE)
on REAL Qwen4-35B-A3B-Gaudi2-FP8 weights on Intel Gaudi2 Card 0!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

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
    "VLLM_QWEN4_QSA_PREFILL_MODE": "fp8",
    "VLLM_QWEN4_FP8_KV_SHADOW": "1",
    "VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS": "4096",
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


def snapshot_model_caches(target_model, used_qsa_blks=None):
    torch.hpu.synchronize()
    snaps = []
    blk_list = sorted({int(b) for b in used_qsa_blks if int(b) >= 0}) if used_qsa_blks else None
    for lmod in target_model.layers:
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
            sh_k = getattr(qsa, "_fp8_kv_shadow_k", None)
            sh_v = getattr(qsa, "_fp8_kv_shadow_v", None)
            sh_sk = getattr(qsa, "_fp8_d_scale_k", None)
            sh_sv = getattr(qsa, "_fp8_d_scale_v", None)
            if blk_list:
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
                    if sh_k is not None and b1 * 128 <= sh_k.shape[0]:
                        snaps.append((sh_k[b0 * 128 : b1 * 128], sh_k[b0 * 128 : b1 * 128].detach().to("cpu", copy=True)))
                        snaps.append((sh_v[b0 * 128 : b1 * 128], sh_v[b0 * 128 : b1 * 128].detach().to("cpu", copy=True)))
            if sh_sk is not None:
                snaps.append((sh_sk, sh_sk.detach().to("cpu", copy=True)))
                snaps.append((sh_sv, sh_sv.detach().to("cpu", copy=True)))
            snaps.append((idx._raw_key_ring, idx._raw_key_ring.detach().to("cpu", copy=True)))
            snaps.append((idx._rope_pos_ring, idx._rope_pos_ring.detach().to("cpu", copy=True)))
    return snaps


def restore_model_caches(snaps):
    with torch.no_grad():
        for dst, src in snaps:
            dst.copy_(src.to(device=dst.device))
    torch.hpu.synchronize()


def build_prefill_args_from_meta(ext, model, attn_metadata, input_ids, positions, dir_sample, dir_multi):
    """Translate live vLLM HPU prefill attn_metadata into DirectPrefillStepArgs."""
    num_tokens = int(input_ids.numel())
    gdn_metas, qsa_meta, ple_metas = model._build_step_metas(
        attn_metadata, num_tokens, input_ids.device, positions=positions, input_ids=input_ids
    )
    assert qsa_meta is not None
    qsa_bt = qsa_meta[0].to(torch.int32).contiguous()          # [B, max_blks]
    qsa_pos = qsa_meta[1].to(torch.int32).contiguous()         # [B, seq_stride]
    slot_map = qsa_meta[2].reshape(-1).to(torch.int32).contiguous()
    q_load = qsa_meta[3].reshape(-1).to(torch.int32).cpu().tolist()
    q_store = qsa_meta[4].reshape(-1).to(torch.int32).cpu().tolist()
    has_init_t = qsa_meta[5]
    sh_bt = qsa_meta[11].to(torch.int32).contiguous() if qsa_meta[11] is not None else None
    sh_slot_map = qsa_meta[12].reshape(-1).to(torch.int32).contiguous() if qsa_meta[12] is not None else None
    sh_valid = bool(int(qsa_meta[13].item()) != 0) if qsa_meta[13] is not None else False

    B, seq_stride = int(qsa_pos.shape[0]), int(qsa_pos.shape[1])
    max_blks = int(qsa_bt.shape[1])
    qsa_pos_cpu = qsa_pos.cpu().tolist()
    has_init_cpu = (
        [bool(x) for x in has_init_t.reshape(-1).cpu().tolist()]
        if has_init_t is not None
        else [False] * B
    )
    seq_lens_t = getattr(attn_metadata, "seq_lens_tensor", None)
    ple_qlens_cpu = getattr(attn_metadata, "ple_query_lens_cpu", None)
    if ple_qlens_cpu is not None:
        qlens = [int(x) for x in ple_qlens_cpu.reshape(-1).tolist()]
    elif seq_lens_t is not None:
        qlens = [int(x) for x in seq_lens_t.reshape(-1).cpu().tolist()]
    else:
        qlens = [sum(1 for p in row if p >= 0) for row in qsa_pos_cpu]

    # Per-GDN-group load/store slots
    ng = max(gdn_metas.keys()) + 1 if gdn_metas else 1
    gdn_ld_list = []
    gdn_st_list = []
    for gid in range(4):
        gm = gdn_metas.get(gid, gdn_metas[model._layer_gdn_gid[0]])
        ld = gm[1].reshape(-1).to(torch.int32).cpu().tolist() if gm[1] is not None else [0] * B
        st = gm[2].reshape(-1).to(torch.int32).cpu().tolist() if gm[2] is not None else ld
        gdn_ld_list.append(ld)
        gdn_st_list.append(st)

    pm = ple_metas.get(1)
    if pm is not None:
        p_load = pm[1].reshape(-1).to(torch.int32).cpu().tolist()
        p_store = pm[2].reshape(-1).to(torch.int32).cpu().tolist()
        p_hi = [bool(x) for x in pm[3].reshape(-1).cpu().tolist()] if pm[3] is not None else has_init_cpu
    else:
        p_load, p_store, p_hi = q_load, q_store, has_init_cpu

    # Compact B==1 real token length (zero wasted compute on bucket padding!)
    real_seqs = [b for b in range(B) if b < len(qlens) and qlens[b] > 0]
    if len(real_seqs) == 1 and real_seqs[0] == 0:
        T_exec = int(qlens[0])
    else:
        T_exec = num_tokens

    in_ids_c = input_ids.reshape(-1)[:T_exec].to(torch.int32).contiguous()
    is_mrope3 = (positions.ndim == 2 and positions.shape[0] == 3)
    pos_c = (positions[:, :T_exec] if is_mrope3 else positions.reshape(-1)[:T_exec]).to(torch.int32).contiguous()
    slot_c = slot_map[:T_exec].contiguous()
    fp8_slot_c = sh_slot_map[:T_exec].contiguous() if (sh_valid and sh_slot_map is not None) else None

    keep = [in_ids_c, pos_c, slot_c, qsa_bt]
    if fp8_slot_c is not None:
        keep.append(fp8_slot_c)
    if sh_bt is not None:
        keep.append(sh_bt)

    args = ext.DirectPrefillStepArgs()
    args.T = T_exec
    args.is_mrope3 = is_mrope3
    args.use_inputs_embeds = False
    args.return_multi_hidden = (dir_multi is not None)
    args.input_ids = int(tensor_device_ptr(in_ids_c))
    args.positions = int(tensor_device_ptr(pos_c))
    args.slot_mapping = int(tensor_device_ptr(slot_c))
    args.fp8_slot_mapping = int(tensor_device_ptr(fp8_slot_c)) if fp8_slot_c is not None else 0
    args.sample_hidden_out = int(tensor_device_ptr(dir_sample))
    args.multi_hidden_out = int(tensor_device_ptr(dir_multi)) if dir_multi is not None else 0

    seqs = []
    qsa_bt_base = int(tensor_device_ptr(qsa_bt))
    sh_bt_base = int(tensor_device_ptr(sh_bt)) if (sh_valid and sh_bt is not None) else 0
    for b in real_seqs:
        s = ext.DirectPrefillSeq()
        s.tok_offset = b * seq_stride
        s.tok_len = int(qlens[b])
        s.lpos_start = max(0, int(qsa_pos_cpu[b][0]))
        s.has_init = bool(has_init_cpu[b])
        s.max_blks = max_blks
        s.active_blks = max(1, (s.lpos_start + s.tok_len + 127) // 128)
        s.qsa_bt_row = qsa_bt_base + b * max_blks * 4
        s.shadow_bt_row = (sh_bt_base + b * max_blks * 4) if sh_bt_base != 0 else 0
        s.gdn_load_slots = [int(gdn_ld_list[g][b]) for g in range(4)]
        s.gdn_store_slots = [int(gdn_st_list[g][b]) for g in range(4)]
        s.qsa_load_slot = int(q_load[b])
        s.qsa_store_slot = int(q_store[b])
        s.ple_load_slot = int(p_load[b])
        s.ple_store_slot = int(p_store[b])
        s.ple_has_init = bool(p_hi[b])
        seqs.append(s)
    args.seqs = seqs
    return args, T_exec, qsa_bt, slot_map, keep


def main():
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import vllm_gaudi.models.qwen4_moe as qm

    model_path = os.path.expanduser("~/models/Qwen4-35B-A3B-Gaudi2-FP8")
    print(f"[probe] Loading real 40L Qwen4-35B-A3B-Gaudi2-FP8 from {model_path} ...", flush=True)
    t_load0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        served_model_name="Qwen4-35B-A3B",
        dtype="bfloat16",
        trust_remote_code=True,
        max_model_len=262144,
        max_num_seqs=4,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.72,
        enable_prefix_caching=False,
        enforce_eager=True,
    )
    print(f"[probe] Model loaded in {time.perf_counter() - t_load0:.1f}s", flush=True)

    runner, causal_lm, target_model, lm_head, _ = _get_worker_objects(llm)
    adapter = Qwen4DirectAdapter(
        target_model,
        lm_head=lm_head,
        prewarm=True,
        enable_prefill=True,
        max_prefill_tokens=8192,
    )
    assert adapter.prefill_engine is not None, "DirectQwen4PrefillEngine was not initialized (missing FP8 KV shadow?)"
    print(
        f"[probe] Qwen4DirectAdapter (Decode + Prefill) ready in {adapter.init_ms:.1f} ms | "
        f"prefill_scratch={adapter._prefill_scratch.numel() / (1024*1024):.1f} MiB | "
        f"pinned_sram={adapter.decode_engine.pinned_sram_bytes() / (1024*1024):.2f} MiB",
        flush=True,
    )

    # =========================================================================
    # PART 1: 40L DIRECT PREFILL PARITY VS STAGE 0 PYTORCH (T=64 dense, T=4096 sparse, Chunked 4096+4096 + Decode handoff!)
    # =========================================================================
    orig_target_fwd = qm.HpuQwen4MoeModel.forward
    state = {"tag": None, "checks": [], "use_direct_for_handoff": False, "chunk_idx": 0}

    def hooked_target_fwd(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, deepstack_input_embeds=None):
        from vllm.forward_context import get_forward_context
        attn_metadata = get_forward_context().attn_metadata
        is_prompt = bool(getattr(attn_metadata, "is_prompt", False)) if attn_metadata is not None else True

        if is_prompt and state["tag"] is not None and input_ids is not None:
            tag = state["tag"]
            state["chunk_idx"] += 1
            num_tokens = int(input_ids.numel())
            dir_sample = torch.empty((num_tokens, 2048), dtype=torch.bfloat16, device=input_ids.device)
            dir_multi = torch.empty((num_tokens, 8192), dtype=torch.bfloat16, device=input_ids.device)
            args, T_exec, qsa_bt, slot_map, _keep = build_prefill_args_from_meta(
                adapter.ext, self, attn_metadata, input_ids, positions, dir_sample, dir_multi
            )
            used_blks = list(
                set(qsa_bt.detach().cpu().reshape(-1).tolist())
                | set((slot_map.detach().cpu().reshape(-1) // 128).tolist())
            )
            snaps = snapshot_model_caches(self, used_qsa_blks=used_blks)

            # 1. Stage 0 PyTorch Reference
            t_r0 = time.perf_counter()
            ref_out = orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)
            torch.hpu.synchronize()
            ref_ms = (time.perf_counter() - t_r0) * 1e3
            if isinstance(ref_out, tuple):
                ref_sample = ref_out[0].detach().clone()
                raw_m = ref_out[1][0] if isinstance(ref_out[1], tuple) else ref_out[1]
                ref_multi = raw_m.detach().clone() if raw_m is not None else None
            else:
                ref_sample, ref_multi = ref_out.detach().clone(), None
            ref_last_logits = causal_lm.compute_logits(ref_sample[T_exec - 1 : T_exec]).detach().clone()
            torch.hpu.synchronize()

            # 2. Restore exact pre-step state and run DirectQwen4PrefillEngine!
            restore_model_caches(snaps)
            torch.hpu.synchronize()
            st = adapter.run_prefill_step(args)
            dir_last_logits = adapter.run_lm_head(dir_sample[T_exec - 1 : T_exec])
            torch.hpu.synchronize()

            c_samp = cos_sim(ref_sample[:T_exec], dir_sample[:T_exec])
            c_last = cos_sim(ref_sample[T_exec - 1], dir_sample[T_exec - 1])
            c_mult = cos_sim(ref_multi[:T_exec], dir_multi[:T_exec]) if ref_multi is not None else 1.0
            c_log = cos_sim(ref_last_logits, dir_last_logits)
            ref_top1 = int(ref_last_logits.argmax(dim=-1).item())
            dir_top1 = int(dir_last_logits.argmax(dim=-1).item())
            res = {
                "tag": f"{tag}_c{state['chunk_idx']}",
                "T": T_exec,
                "lpos0": args.seqs[0].lpos_start if args.seqs else 0,
                "has_init": args.seqs[0].has_init if args.seqs else False,
                "cos_sample": c_samp,
                "cos_last": c_last,
                "cos_multi": c_mult,
                "cos_logits": c_log,
                "top1_match": (ref_top1 == dir_top1),
                "ref_top1": ref_top1,
                "dir_top1": dir_top1,
                "ref_ms": ref_ms,
                "dir_ms": st.total_ms,
                "breakdown": f"hc={st.hc_ms:.1f} gdn={st.gdn_ms:.1f} qsa={st.qsa_ms:.1f} moe={st.moe_ms:.1f} ple={st.ple_ms:.1f} oth={st.other_ms:.1f}",
            }
            state["checks"].append(res)
            print(
                f"[PARITY {res['tag']}] T={T_exec} lpos0={res['lpos0']} init={res['has_init']} | "
                f"cos_samp={c_samp:.4f} cos_last={c_last:.4f} cos_multi={c_mult:.4f} cos_logits={c_log:.4f} | "
                f"top1={ref_top1}/{dir_top1} ({'MATCH' if res['top1_match'] else 'DIFF'}) | "
                f"ref={ref_ms:.1f}ms dir={st.total_ms:.1f}ms ({res['breakdown']})",
                flush=True,
            )

            # Keep Direct-populated caches when testing handoff to Decode/next chunk!
            if not state["use_direct_for_handoff"]:
                restore_model_caches(snaps)
                return orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)
            # Return Direct outputs with Direct caches live!
            if isinstance(ref_out, tuple):
                return dir_sample, (dir_multi,)
            return dir_sample

        return orig_target_fwd(self, input_ids, positions, intermediate_tensors, inputs_embeds, deepstack_input_embeds)

    qm.HpuQwen4MoeModel.forward = hooked_target_fwd
    try:
        tok = llm.get_tokenizer()
        base_ids = tok.encode(
            "In computer architecture, Intel Gaudi2 combines 24 Tensor Processor Cores (TPC), "
            "2 Matrix Multiplication Engines (MME), 5 Engine DMA units, and 48 MiB of high-bandwidth SRAM. "
            "Explain how overlapping EDMA weight streaming with FP8 MME GEMM and TPC epilogues accelerates MoE: "
        )
        sp = SamplingParams(max_tokens=1, temperature=0.0)

        # Case 1: T=64 dense prompt
        p64 = (base_ids * 4)[:64]
        state["tag"] = "dense_64"
        state["chunk_idx"] = 0
        state["use_direct_for_handoff"] = False
        llm.generate([TokensPrompt(prompt_token_ids=p64)], sp, use_tqdm=False)

        # Case 2: T=4096 sparse prompt
        p4k = (base_ids * 120)[:4096]
        state["tag"] = "sparse_4096"
        state["chunk_idx"] = 0
        state["use_direct_for_handoff"] = False
        llm.generate([TokensPrompt(prompt_token_ids=p4k)], sp, use_tqdm=False)

        # Case 3: Chunked Prefill (10240 tokens -> 8192 + 2048 chunks with has_init=True on chunk 2!)
        # Keep Direct-written caches live from chunk 1 -> chunk 2 -> Decode!
        p10k = (base_ids * 300)[:10240]
        state["tag"] = "chunked_10k"
        state["chunk_idx"] = 0
        state["use_direct_for_handoff"] = True
        out_dir = llm.generate([TokensPrompt(prompt_token_ids=p10k)], SamplingParams(max_tokens=4, temperature=0.0), use_tqdm=False)
        state["tag"] = None
        state["use_direct_for_handoff"] = False
        out_ref = llm.generate([TokensPrompt(prompt_token_ids=p10k)], SamplingParams(max_tokens=4, temperature=0.0), use_tqdm=False)
        dir_gen = list(out_dir[0].outputs[0].token_ids)
        ref_gen = list(out_ref[0].outputs[0].token_ids)
        print(f"[HANDOFF chunked_10k -> 4-tok greedy] direct_prefill_gen={dir_gen} vs ref_gen={ref_gen} (match={dir_gen == ref_gen})", flush=True)
    finally:
        qm.HpuQwen4MoeModel.forward = orig_target_fwd

    # =========================================================================
    # PART 2: REAL 19.074 GiB 2 MiB THP HOST PMMU PLE PARITY INSIDE 40L DIRECT PREFILL!
    # =========================================================================
    print("\n=== PART 2: 19.074 GiB 2 MiB THP Host PMMU Zero-Copy PLE inside 40L Direct Prefill ===", flush=True)
    ple_l1 = getattr(target_model.layers[1], "_orig_mod", target_model.layers[1]).ple
    ple_hbm = ple_l1.ple_embedding.hbm_weight
    ple_bytes = int(ple_hbm.numel() * ple_hbm.element_size())
    print(f"[THP-PLE] Copying {ple_bytes / (1024**3):.3f} GiB PLE table from HBM -> 2 MiB THP Host PMMU ...", flush=True)
    t_thp0 = time.perf_counter()
    h_ptr, dev_va, mapped_sz = adapter.rt.alloc_host_thp(ple_bytes)
    try:
        # Copy HBM -> Host THP via 256 MiB chunks using ctypes + d2h_bytes (or PyTorch CPU copy)
        import ctypes
        chunk_rows = 2048 * 1024  # 2M rows * 128B = 256 MiB
        n_rows = int(ple_hbm.shape[0])
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(n_rows, r0 + chunk_rows)
            cpu_chunk = ple_hbm[r0:r1].detach().to("cpu", non_blocking=False).contiguous()
            nbytes = cpu_chunk.numel() * cpu_chunk.element_size()
            ctypes.memmove(h_ptr + r0 * 128, cpu_chunk.data_ptr(), nbytes)
        print(f"[THP-PLE] Populated {ple_bytes / (1024**3):.3f} GiB Host THP at dev_va=0x{dev_va:x} in {time.perf_counter() - t_thp0:.2f}s", flush=True)

        # Build a lightweight THP-PLE config copy sharing ALL HBM weights + scratch!
        cfg_thp = adapter.cfg
        orig_ple_va = cfg_thp.ple.table_dev_va
        cfg_thp.ple.table_dev_va = dev_va
        pf_thp = adapter.ext.DirectQwen4PrefillEngine(
            adapter.rt,
            adapter.kdir,
            cfg_thp,
            int(tensor_device_ptr(adapter._prefill_scratch)),
            int(adapter._prefill_scratch.numel()),
            8192,
        )
        # Run identical T=512 prefill on HBM PLE vs THP Host PMMU PLE!
        T_thp = 512
        dev = target_model.embed_tokens.weight.device
        t_ids = torch.tensor((base_ids * 20)[:T_thp], dtype=torch.int32, device=dev)
        t_pos = torch.arange(T_thp, dtype=torch.int32, device=dev).unsqueeze(0).expand(3, -1).contiguous()
        t_slot = (torch.arange(T_thp, dtype=torch.int32, device=dev) + 128).contiguous()
        t_bt = torch.arange(1, 9, dtype=torch.int32, device=dev).contiguous()
        out_hbm = torch.empty((T_thp, 2048), dtype=torch.bfloat16, device=dev)
        out_thp = torch.empty((T_thp, 2048), dtype=torch.bfloat16, device=dev)

        def make_simple_args(out_t):
            a = adapter.ext.DirectPrefillStepArgs()
            a.T = T_thp
            a.is_mrope3 = True
            a.use_inputs_embeds = False
            a.return_multi_hidden = False
            a.input_ids = int(tensor_device_ptr(t_ids))
            a.positions = int(tensor_device_ptr(t_pos))
            a.slot_mapping = int(tensor_device_ptr(t_slot))
            a.fp8_slot_mapping = 0
            a.sample_hidden_out = int(tensor_device_ptr(out_t))
            s = adapter.ext.DirectPrefillSeq()
            s.tok_offset = 0
            s.tok_len = T_thp
            s.lpos_start = 0
            s.has_init = False
            s.max_blks = 8
            s.active_blks = 4
            s.qsa_bt_row = int(tensor_device_ptr(t_bt))
            s.shadow_bt_row = 0
            s.gdn_load_slots = [1, 1, 1, 1]
            s.gdn_store_slots = [1, 1, 1, 1]
            s.qsa_load_slot = 1
            s.qsa_store_slot = 1
            s.ple_load_slot = 1
            s.ple_store_slot = 1
            s.ple_has_init = False
            a.seqs = [s]
            return a

        torch.hpu.synchronize()
        st_h = adapter.run_prefill_step(make_simple_args(out_hbm))
        st_t = pf_thp.run_prefill_step(make_simple_args(out_thp))
        torch.hpu.synchronize()
        max_diff = float((out_hbm.float() - out_thp.float()).abs().max().item())
        c_thp = cos_sim(out_hbm, out_thp)
        print(
            f"[THP-PLE vs HBM-PLE 40L T={T_thp}] max_diff={max_diff:.6f} cos={c_thp:.6f} | "
            f"hbm_ple={st_h.ple_ms:.2f}ms vs thp_ple={st_t.ple_ms:.2f}ms",
            flush=True,
        )
        cfg_thp.ple.table_dev_va = orig_ple_va
    finally:
        adapter.rt.free_host_thp(dev_va)

    # =========================================================================
    # PART 3: FULL 8K-CHUNK PREFILL SPEED MATRIX ACROSS 8K / 32K / 64K / 128K / 256K CONTEXT!
    # =========================================================================
    print("\n=== PART 3: 40L DirectQwen4PrefillEngine Speed Matrix (T=8192 chunk, 8K..256K context) ===", flush=True)
    dev = target_model.embed_tokens.weight.device
    qsa0 = getattr(target_model.layers[3], "_orig_mod", target_model.layers[3]).self_attn
    max_phys_blks = min(int(qsa0._key_cache.shape[0] // 128) - 2, int(qsa0._fp8_kv_shadow_blks) - 2)
    print(f"[bench] Available physical QSA + FP8 shadow blocks: {max_phys_blks} ({max_phys_blks * 128} tokens)", flush=True)

    T = 8192
    b_ids = torch.tensor((base_ids * 300)[:T], dtype=torch.int32, device=dev).contiguous()
    b_out = torch.empty((T, 2048), dtype=torch.bfloat16, device=dev)
    b_multi = torch.empty((T, 8192), dtype=torch.bfloat16, device=dev)
    b_slot = (torch.arange(T, dtype=torch.int32, device=dev) + 128).contiguous()

    for ctx in [8192, 32768, 65536, 131072, 262144]:
        lpos0 = ctx - T
        act_blks = ctx // 128
        # Wrap block IDs safely within [1 .. max_phys_blks] so memory access is valid and exact size
        bt_vals = [1 + (i % max_phys_blks) for i in range(act_blks)]
        b_bt = torch.tensor(bt_vals, dtype=torch.int32, device=dev).contiguous()
        b_pos = (torch.arange(T, dtype=torch.int32, device=dev) + lpos0).unsqueeze(0).expand(3, -1).contiguous()

        a = adapter.ext.DirectPrefillStepArgs()
        a.T = T
        a.is_mrope3 = True
        a.use_inputs_embeds = False
        a.return_multi_hidden = True
        a.input_ids = int(tensor_device_ptr(b_ids))
        a.positions = int(tensor_device_ptr(b_pos))
        a.slot_mapping = int(tensor_device_ptr(b_slot))
        a.fp8_slot_mapping = 0
        a.sample_hidden_out = int(tensor_device_ptr(b_out))
        a.multi_hidden_out = int(tensor_device_ptr(b_multi))
        s = adapter.ext.DirectPrefillSeq()
        s.tok_offset = 0
        s.tok_len = T
        s.lpos_start = lpos0
        s.has_init = (lpos0 > 0)
        s.max_blks = act_blks
        s.active_blks = act_blks
        s.qsa_bt_row = int(tensor_device_ptr(b_bt))
        s.shadow_bt_row = 0
        s.gdn_load_slots = [1, 1, 1, 1]
        s.gdn_store_slots = [1, 1, 1, 1]
        s.qsa_load_slot = 1
        s.qsa_store_slot = 1
        s.ple_load_slot = 1
        s.ple_store_slot = 1
        s.ple_has_init = (lpos0 > 0)
        a.seqs = [s]

        torch.hpu.synchronize()
        st_w = adapter.run_prefill_step(a)  # warmup / 1st run (0 ms cold compile!)
        runs = [adapter.run_prefill_step(a) for _ in range(3)]
        tot = min(r.total_ms for r in runs)
        best = min(runs, key=lambda r: r.total_ms)
        toks = T / (tot * 1e-3)
        print(
            f"[SPEED ctx={ctx // 1024:>3d}K T=8192] 1st={st_w.total_ms:6.1f}ms | best={tot:6.1f}ms ({toks:7.0f} tok/s) | "
            f"hc={best.hc_ms:5.1f} gdn={best.gdn_ms:5.1f} qsa={best.qsa_ms:5.1f} "
            f"moe={best.moe_ms:5.1f} ple={best.ple_ms:4.1f} oth={best.other_ms:4.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
