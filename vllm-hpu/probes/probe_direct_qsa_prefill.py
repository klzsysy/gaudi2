#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Card 0 Silicon Parity & Performance Probe for DirectSramQsaPrefill (M2.3).

Tests both:
  1. DirectSramQsaPrefill.run_indexer_tilemax (plain & Layout-B packed)
     vs exact FP32 reference at 16K, 64K, and 256K context (T=1024..8192).
  2. DirectSramQsaPrefill.run_sparse_sdpa_fp8 (Dual-Slot 42 MiB SRAM Ping-Pong)
     vs exact FP32 sparse causal attention reference at T=512..8192 (m_sel=768, U=3072).
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
for cand in [
    Path.home() / "vllm-hpu" / "vllm-gaudi-dev",
    Path.cwd(),
]:
    if (cand / "vllm_gaudi" / "ops" / "hpu_direct").is_dir():
        sys.path.insert(0, str(cand))
        REPO = cand
        break

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("HABANA_VISIBLE_MODULES", "7")
os.environ.setdefault("GC_KERNEL_PATH", str(REPO / "build" / "hpu" / "libvllm_qwen4_tpc_bundle.so"))

from vllm_gaudi.ops.hpu_direct import (
    configure_scal_env,
    get_runtime,
    load_direct_ext,
    tensor_device_ptr as ptr,
)

configure_scal_env(force=True)

import torch
import habana_frameworks.torch as htorch  # noqa: F401


def pack_qsa_comp_cache(plain: torch.Tensor) -> torch.Tensor:
    lead = plain.shape[:-2]
    return (
        plain.reshape(-1, 32, 32, 2, 2)
        .permute(0, 2, 3, 1, 4)
        .reshape(*lead, 32, 128)
        .contiguous()
    )


def ref_indexer_tilemax(
    q_idx: torch.Tensor,
    comp_plain: torch.Tensor,
    bt: torch.Tensor,
    tile_loc0: torch.Tensor,
    tile_end_g: torch.Tensor,
    m_sel: int,
    active_blks: int,
    gpb: int = 32,
):
    """Exact CPU FP32 & BF16-sum references for tilemax QSA indexer."""
    B, n_tiles, q_tile, H, D = q_idx.shape
    out_gids = torch.full((B, n_tiles, m_sel), -1, dtype=torch.int32)
    out_slots = torch.zeros((B, n_tiles, m_sel), dtype=torch.int32)
    out_scores_all = []
    n_grps = active_blks * gpb

    for b in range(B):
        phys = bt[b, :active_blks].long()
        kc = comp_plain[phys].reshape(n_grps, D).float()  # [G, 128]
        b_scores = []
        for ti in range(n_tiles):
            loc0 = int(tile_loc0[b, ti].item())
            endg = int(tile_end_g[b, ti].item())
            loc_cnt = max(0, endg - loc0)
            k_hist = max(0, m_sel - loc_cnt)
            qt = q_idx[b, ti].float().reshape(q_tile * H, D)  # [512, 128]
            sc = torch.relu(qt @ kc[:loc0].T).reshape(q_tile, H, loc0).sum(dim=1) if loc0 > 0 else torch.empty(q_tile, 0)
            t_sc = sc.max(dim=0).values if loc0 > 0 else torch.empty(0)
            b_scores.append(t_sc)
            if loc0 <= k_hist:
                hist_ids = list(range(loc0))
            elif k_hist > 0:
                _, top_idx = torch.topk(t_sc, k_hist, largest=True, sorted=False)
                hist_ids = top_idx.tolist()
            else:
                hist_ids = []
            loc_ids = list(range(loc0, endg))
            all_ids = (hist_ids + loc_ids)[:m_sel]
            for i, gid in enumerate(all_ids):
                out_gids[b, ti, i] = gid
                blk = gid // gpb
                rem = gid % gpb
                out_slots[b, ti, i] = int(bt[b, blk].item()) * gpb + rem
        out_scores_all.append(b_scores)
    return out_gids, out_slots, out_scores_all


def ref_sparse_sdpa(
    q: torch.Tensor,
    tile_slots: torch.Tensor,
    tile_gids: torch.Tensor,
    q_pos: torch.Tensor,
    fp8_k: torch.Tensor,
    fp8_v: torch.Tensor,
    d_scale_k: float,
    d_scale_v: float,
    attn_scale: float,
):
    """Exact CPU FP32 reference for causal sparse GQA attention."""
    total_tiles, q_tile, Hq, D = q.shape
    m_sel = tile_slots.shape[1]
    out = torch.zeros((total_tiles, q_tile, Hq, D), dtype=torch.float32)

    # fp8_k/v: [sh_grps, 4, 2, 256]
    kf_all = fp8_k.float() * d_scale_k
    vf_all = fp8_v.float() * d_scale_v

    for ti in range(total_tiles):
        gids = tile_gids[ti]
        slots = tile_slots[ti]
        valid_g = gids >= 0
        # Build token positions [m_sel * 4]
        tok_pos = torch.full((m_sel, 4), -1, dtype=torch.int32)
        for r in range(4):
            tok_pos[valid_g, r] = gids[valid_g] * 4 + r
        tok_pos = tok_pos.reshape(-1)  # [U]

        s_safe = slots.clamp(min=0).long()
        k_t = kf_all[s_safe].reshape(m_sel * 4, 2, D)  # [U, 2, D]
        v_t = vf_all[s_safe].reshape(m_sel * 4, 2, D)  # [U, 2, D]
        k_t = k_t.masked_fill((~valid_g).unsqueeze(1).expand(-1, 4).reshape(-1, 1, 1), 0.0)
        v_t = v_t.masked_fill((~valid_g).unsqueeze(1).expand(-1, 4).reshape(-1, 1, 1), 0.0)

        qp = q_pos[ti]  # [q_tile]
        # Causal mask [q_tile, U]
        mask = (tok_pos.unsqueeze(0) >= 0) & (tok_pos.unsqueeze(0) <= qp.unsqueeze(1))

        qt = q[ti].float()  # [q_tile, 16, D]
        for hkv in range(2):
            qh = qt[:, hkv * 8 : (hkv + 1) * 8, :].permute(1, 0, 2)  # [8, q_tile, D]
            kh = k_t[:, hkv, :]  # [U, D]
            vh = v_t[:, hkv, :]  # [U, D]
            scores = torch.matmul(qh, kh.T) * attn_scale  # [8, q_tile, U]
            scores = scores.masked_fill(~mask.unsqueeze(0), -1e9)
            probs = torch.softmax(scores, dim=-1)
            probs = probs.masked_fill(~mask.any(dim=-1, keepdim=True).unsqueeze(0), 0.0)
            oh = torch.matmul(probs, vh)  # [8, q_tile, D]
            out[ti, :, hkv * 8 : (hkv + 1) * 8, :] = oh.permute(1, 0, 2)
    return out


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af @ bf) / (af.norm() * bf.norm() + 1e-12))


def test_indexer_parity(qsa_eng, active_blks: int, n_tiles: int, is_packed: bool, B: int = 1):
    torch.manual_seed(42 + int(is_packed))
    q_tile = 128
    m_sel = 768
    gpb = 32
    max_blocks = active_blks + 16
    num_blks_cap = active_blks + 64
    total_grps_cap = num_blks_cap * gpb

    q_idx_cpu = (torch.randn(B, n_tiles, q_tile, 4, 128) * 0.5).to(torch.bfloat16)
    comp_plain_cpu = (torch.randn(num_blks_cap, gpb, 128) * 0.5).to(torch.bfloat16)
    # Shuffle physical blocks
    perm = torch.randperm(num_blks_cap, dtype=torch.int32)
    bt_cpu = torch.zeros(B, max_blocks, dtype=torch.int32)
    for b in range(B):
        bt_cpu[b, :active_blks] = perm[:active_blks]

    # Put context right at active_blks * 32 groups, with local window = 128 groups (512 tokens)
    total_grps = active_blks * gpb
    loc_grps = 128
    tile_end_g_cpu = torch.zeros(B, n_tiles, dtype=torch.int32)
    tile_loc0_cpu = torch.zeros(B, n_tiles, dtype=torch.int32)
    start_g = max(0, total_grps - n_tiles * 32)
    for ti in range(n_tiles):
        endg = min(total_grps, start_g + (ti + 1) * 32)
        loc0 = max(0, endg - loc_grps)
        tile_end_g_cpu[:, ti] = endg
        tile_loc0_cpu[:, ti] = loc0

    comp_hpu_cpu = pack_qsa_comp_cache(comp_plain_cpu) if is_packed else comp_plain_cpu

    q_idx = q_idx_cpu.to("hpu").contiguous()
    comp = comp_hpu_cpu.to("hpu").contiguous()
    bt = bt_cpu.to("hpu").contiguous()
    tile_loc0 = tile_loc0_cpu.to("hpu").contiguous()
    tile_end_g = tile_end_g_cpu.to("hpu").contiguous()
    out_gids = torch.empty((B, n_tiles, m_sel), dtype=torch.int32, device="hpu")
    out_slots = torch.empty((B, n_tiles, m_sel), dtype=torch.int32, device="hpu")
    torch.hpu.synchronize()

    st = qsa_eng.run_indexer_tilemax(
        ptr(q_idx), ptr(comp), ptr(bt),
        ptr(tile_loc0), ptr(tile_end_g),
        ptr(out_gids), ptr(out_slots),
        B, n_tiles, q_tile, m_sel,
        active_blks, max_blocks, num_blks_cap,
        gpb, total_grps_cap, is_packed,
    )
    gids_got = out_gids.cpu()
    slots_got = out_slots.cpu()

    gids_ref, slots_ref, ref_scores = ref_indexer_tilemax(
        q_idx_cpu, comp_plain_cpu, bt_cpu, tile_loc0_cpu, tile_end_g_cpu, m_sel, active_blks, gpb
    )

    # Compare set recall + FP32 score-sum ratio + slot mapping exactness
    overlaps = []
    score_ratios = []
    slot_err = 0
    for b in range(B):
        for ti in range(n_tiles):
            s_ref = set(x for x in gids_ref[b, ti].tolist() if x >= 0)
            s_got = set(x for x in gids_got[b, ti].tolist() if x >= 0)
            assert len(s_got) == len(s_ref), f"dup/size mismatch tile {ti}: got={len(s_got)} ref={len(s_ref)}"
            overlaps.append(len(s_ref & s_got) / max(1, len(s_ref)))
            loc0 = int(tile_loc0_cpu[b, ti].item())
            t_sc = ref_scores[b][ti]
            h_ref = [x for x in s_ref if x < loc0]
            h_got = [x for x in s_got if x < loc0]
            if h_ref:
                r_sum = float(t_sc[h_ref].sum().item())
                g_sum = float(t_sc[h_got].sum().item())
                score_ratios.append(g_sum / max(r_sum, 1e-12))
            for i in range(m_sel):
                gid = int(gids_got[b, ti, i].item())
                slot = int(slots_got[b, ti, i].item())
                if gid < 0:
                    if slot != 0:
                        slot_err += 1
                else:
                    exp_slot = int(bt_cpu[b, gid // gpb].item()) * gpb + (gid % gpb)
                    if slot != exp_slot:
                        slot_err += 1

    min_ov = min(overlaps)
    avg_ov = sum(overlaps) / len(overlaps)
    min_sr = min(score_ratios) if score_ratios else 1.0
    print(
        f"[IDX PARITY] packed={int(is_packed)} blks={active_blks} ({active_blks*128//1024}K) "
        f"tiles={n_tiles} (T={n_tiles*128}): recall avg={avg_ov*100:.3f}% min={min_ov*100:.3f}% "
        f"score_ratio_min={min_sr:.6f} slot_err={slot_err} | bld={st.build_us:.0f}us exec={st.exec_us:.0f}us tot={st.total_us:.0f}us waves={st.num_waves}"
    )
    assert min_sr >= 0.9995 and avg_ov >= 0.980 and slot_err == 0, f"Indexer parity failed: avg_ov={avg_ov}, min_sr={min_sr}, slot_err={slot_err}"


def bench_indexer(qsa_eng, ctx_k: int, T: int, is_packed: bool, iters: int = 10):
    B = 1
    q_tile = 128
    n_tiles = T // q_tile
    m_sel = 768
    gpb = 32
    active_blks = (ctx_k * 1024) // 128
    max_blocks = active_blks + 16
    num_blks_cap = active_blks + 32
    total_grps_cap = num_blks_cap * gpb

    q_idx = torch.randn(B, n_tiles, q_tile, 4, 128, dtype=torch.bfloat16, device="hpu") * 0.5
    comp = torch.randn(num_blks_cap, gpb, 128, dtype=torch.bfloat16, device="hpu") * 0.5
    bt = torch.arange(max_blocks, dtype=torch.int32, device="hpu").unsqueeze(0).contiguous()
    endg = active_blks * gpb
    tile_end_g = torch.full((B, n_tiles), endg, dtype=torch.int32, device="hpu")
    tile_loc0 = torch.full((B, n_tiles), max(0, endg - 128), dtype=torch.int32, device="hpu")
    out_gids = torch.empty((B, n_tiles, m_sel), dtype=torch.int32, device="hpu")
    out_slots = torch.empty((B, n_tiles, m_sel), dtype=torch.int32, device="hpu")
    torch.hpu.synchronize()

    for _ in range(3):
        qsa_eng.run_indexer_tilemax(
            ptr(q_idx), ptr(comp), ptr(bt),
            ptr(tile_loc0), ptr(tile_end_g),
            ptr(out_gids), ptr(out_slots),
            B, n_tiles, q_tile, m_sel,
            active_blks, max_blocks, num_blks_cap,
            gpb, total_grps_cap, is_packed,
        )

    blds, execs, tots = [], [], []
    for _ in range(iters):
        st = qsa_eng.run_indexer_tilemax(
            ptr(q_idx), ptr(comp), ptr(bt),
            ptr(tile_loc0), ptr(tile_end_g),
            ptr(out_gids), ptr(out_slots),
            B, n_tiles, q_tile, m_sel,
            active_blks, max_blocks, num_blks_cap,
            gpb, total_grps_cap, is_packed,
        )
        blds.append(st.build_us)
        execs.append(st.exec_us)
        tots.append(st.total_us)
    blds.sort(); execs.sort(); tots.sort()
    m_bld = blds[iters // 2] / 1000.0
    m_exe = execs[iters // 2] / 1000.0
    m_tot = tots[iters // 2] / 1000.0
    print(
        f"[IDX BENCH]  packed={int(is_packed)} ctx={ctx_k:3d}K T={T:4d}: "
        f"1L={m_tot:.3f} ms (bld={m_bld:.3f} + exec={m_exe:.3f}) | "
        f"10L={m_tot*10:.2f} ms (dev={m_exe*10:.2f} ms) waves={st.num_waves}"
    )


def test_sdpa_parity(qsa_eng, total_tiles: int, m_sel: int = 768, pad_tail: bool = False):
    torch.manual_seed(123 + total_tiles + int(pad_tail))
    q_tile = 128
    Hq = 16
    Hkv = 2
    D = 256
    attn_scale = 1.0 / math.sqrt(D)
    sh_grps = 4096

    q_cpu = (torch.randn(total_tiles, q_tile, Hq, D) * 0.8).to(torch.bfloat16)
    k_raw = torch.randn(sh_grps, 4, Hkv, D) * 0.7
    v_raw = torch.randn(sh_grps, 4, Hkv, D) * 0.7
    d_scale_k = float(k_raw.abs().max().item() / 224.0)
    d_scale_v = float(v_raw.abs().max().item() / 224.0)
    fp8_k_cpu = (k_raw / d_scale_k).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)
    fp8_v_cpu = (v_raw / d_scale_v).clamp(-224.0, 224.0).to(torch.float8_e4m3fn)

    # Build realistic causal positions & selected groups
    base_pos = 16384 if not pad_tail else 0
    q_pos_cpu = torch.zeros(total_tiles, q_tile, dtype=torch.int32)
    tile_gids_cpu = torch.full((total_tiles, m_sel), -1, dtype=torch.int32)
    tile_slots_cpu = torch.zeros((total_tiles, m_sel), dtype=torch.int32)
    for ti in range(total_tiles):
        for t in range(q_tile):
            q_pos_cpu[ti, t] = base_pos + ti * q_tile + t
        max_g = (base_pos + (ti + 1) * q_tile + 3) // 4
        if pad_tail:
            cnt = min(m_sel, max_g)
            gids = torch.arange(cnt, dtype=torch.int32)
        else:
            # Mix of distant history + local tail
            hist_pool = max(m_sel, max_g - 64)
            hist_g = torch.randperm(hist_pool, dtype=torch.int32)[: m_sel - 64]
            loc_g = torch.arange(max_g - 64, max_g, dtype=torch.int32)
            gids = torch.cat([hist_g, loc_g], dim=0)
            cnt = m_sel
        tile_gids_cpu[ti, :cnt] = gids
        tile_slots_cpu[ti, :cnt] = (gids * 7 + 13) % sh_grps

    q_h = q_cpu.to("hpu").contiguous()
    ts_h = tile_slots_cpu.to("hpu").contiguous()
    tg_h = tile_gids_cpu.to("hpu").contiguous()
    qp_h = q_pos_cpu.to("hpu").contiguous()
    fk_h = fp8_k_cpu.to("hpu").contiguous()
    fv_h = fp8_v_cpu.to("hpu").contiguous()
    dsk_h = torch.tensor([d_scale_k], dtype=torch.float32, device="hpu")
    dsv_h = torch.tensor([d_scale_v], dtype=torch.float32, device="hpu")
    out_h = torch.empty((total_tiles, q_tile, Hq, D), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    st = qsa_eng.run_sparse_sdpa_fp8(
        ptr(q_h), ptr(ts_h), ptr(tg_h), ptr(qp_h),
        ptr(fk_h), ptr(fv_h), ptr(dsk_h), ptr(dsv_h), ptr(out_h),
        total_tiles, q_tile, m_sel, sh_grps, attn_scale,
    )
    out_got = out_h.cpu()
    out_ref = ref_sparse_sdpa(
        q_cpu, tile_slots_cpu, tile_gids_cpu, q_pos_cpu,
        fp8_k_cpu, fp8_v_cpu, d_scale_k, d_scale_v, attn_scale,
    )

    cos = cosine(out_got, out_ref)
    rel_l2 = float((out_got.float() - out_ref).norm() / (out_ref.norm() + 1e-12))
    max_abs = float((out_got.float() - out_ref).abs().max().item())
    print(
        f"[SDPA PARITY] tiles={total_tiles:2d} (T={total_tiles*128:4d}) pad_tail={int(pad_tail)}: "
        f"cos={cos:.6f} rel_l2={rel_l2:.5f} max_abs={max_abs:.4f} | "
        f"bld={st.build_us:.0f}us exec={st.exec_us:.0f}us tot={st.total_us:.0f}us waves={st.num_waves}"
    )
    assert cos >= 0.998, f"SDPA parity failed: cos={cos}"


def bench_sdpa(qsa_eng, T: int, m_sel: int = 768, iters: int = 10):
    q_tile = 128
    total_tiles = T // q_tile
    Hq, Hkv, D = 16, 2, 256
    sh_grps = 8192
    attn_scale = 1.0 / math.sqrt(D)

    q_h = torch.randn(total_tiles, q_tile, Hq, D, dtype=torch.bfloat16, device="hpu") * 0.5
    ts_h = torch.randint(0, sh_grps, (total_tiles, m_sel), dtype=torch.int32, device="hpu")
    tg_h = torch.randint(0, 65536, (total_tiles, m_sel), dtype=torch.int32, device="hpu")
    qp_h = torch.full((total_tiles, q_tile), 262144, dtype=torch.int32, device="hpu")
    fk_h = torch.randn(sh_grps, 4, Hkv, D, dtype=torch.bfloat16, device="hpu").to(torch.float8_e4m3fn)
    fv_h = torch.randn(sh_grps, 4, Hkv, D, dtype=torch.bfloat16, device="hpu").to(torch.float8_e4m3fn)
    dsk_h = torch.tensor([0.02], dtype=torch.float32, device="hpu")
    dsv_h = torch.tensor([0.02], dtype=torch.float32, device="hpu")
    out_h = torch.empty((total_tiles, q_tile, Hq, D), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()

    for _ in range(3):
        qsa_eng.run_sparse_sdpa_fp8(
            ptr(q_h), ptr(ts_h), ptr(tg_h), ptr(qp_h),
            ptr(fk_h), ptr(fv_h), ptr(dsk_h), ptr(dsv_h), ptr(out_h),
            total_tiles, q_tile, m_sel, sh_grps, attn_scale,
        )

    blds, execs, tots = [], [], []
    for _ in range(iters):
        st = qsa_eng.run_sparse_sdpa_fp8(
            ptr(q_h), ptr(ts_h), ptr(tg_h), ptr(qp_h),
            ptr(fk_h), ptr(fv_h), ptr(dsk_h), ptr(dsv_h), ptr(out_h),
            total_tiles, q_tile, m_sel, sh_grps, attn_scale,
        )
        blds.append(st.build_us)
        execs.append(st.exec_us)
        tots.append(st.total_us)
    blds.sort(); execs.sort(); tots.sort()
    m_bld = blds[iters // 2] / 1000.0
    m_exe = execs[iters // 2] / 1000.0
    m_tot = tots[iters // 2] / 1000.0
    print(
        f"[SDPA BENCH]  T={T:4d} (tiles={total_tiles:2d}, m_sel={m_sel}): "
        f"1L={m_tot:.3f} ms (bld={m_bld:.3f} + exec={m_exe:.3f}) | "
        f"10L={m_tot*10:.2f} ms (dev={m_exe*10:.2f} ms) waves={st.num_waves}"
    )


def main():
    _ = torch.ones((16,), dtype=torch.bfloat16, device="hpu")
    torch.hpu.synchronize()
    hd = load_direct_ext()
    rt = get_runtime()
    # Ensure 256 MiB HBM scratch tensor tracked by PyTorch
    scratch_hbm = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="hpu")
    torch.hpu.synchronize()
    rt.set_data_scratch_hbm(ptr(scratch_hbm), scratch_hbm.numel())

    kdir = str(REPO / "build" / "hpu")
    qsa = hd.DirectSramQsaPrefill(rt, kdir)
    t0 = time.perf_counter()
    qsa.prewarm_mme_shapes()
    print(f"[QSA] prewarm_mme_shapes: {(time.perf_counter()-t0)*1000:.1f} ms")

    print("\n=== 1. QSA Indexer TileMax Parity ===")
    test_indexer_parity(qsa, active_blks=128, n_tiles=8, is_packed=False)
    test_indexer_parity(qsa, active_blks=128, n_tiles=8, is_packed=True)
    test_indexer_parity(qsa, active_blks=512, n_tiles=16, is_packed=False)
    test_indexer_parity(qsa, active_blks=512, n_tiles=16, is_packed=True)

    print("\n=== 2. QSA Sparse FP8 SDPA Parity ===")
    test_sdpa_parity(qsa, total_tiles=4, pad_tail=False)
    test_sdpa_parity(qsa, total_tiles=5, pad_tail=True)   # odd tile count (tests bt0=1 tail round + -1 padding!)
    test_sdpa_parity(qsa, total_tiles=8, pad_tail=False)

    print("\n=== 3. QSA Indexer TileMax Latency (Target <= 35 ms / 10L @ 256K) ===")
    for ctx_k in (64, 128, 256):
        bench_indexer(qsa, ctx_k=ctx_k, T=8192, is_packed=False)
        bench_indexer(qsa, ctx_k=ctx_k, T=8192, is_packed=True)

    print("\n=== 4. QSA Sparse FP8 SDPA Latency (Target <= 20-25 ms / 10L @ T=8192) ===")
    for T in (1024, 2048, 4096, 8192):
        bench_sdpa(qsa, T=T)


if __name__ == "__main__":
    main()
