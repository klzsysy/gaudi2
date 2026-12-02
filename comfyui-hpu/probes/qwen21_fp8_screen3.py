"""Screen 3 for Qwen-Image 2.1 FP8 DiT Phase-2 on Gaudi2:
Test 4 high-impact hardware optimizations head-to-head on real captured L15 2MP inputs:
1. qwen_expmax_fp8:
   - Hybrid row_vlm[64] + spillover SRAM read for 8704 < k_pad <= 10240 (2MP pos k_pad=9728, 4MP pos k_pad=9216)
   - On-chip SRAM placement of P_fp8:
     (a) baseline p_secs in HBM (4 slots, ~15.9 MiB ws)
     (b) disjoint S+P inside a single <= 16 MiB RMW section (256B ws, 0 HBM P traffic!)
     (c) disjoint S+P inside a single <= 24 MiB RMW section (test if Synapse accepts >16 MiB RMW)
     (d) separate rmw_s (<=16 MiB) + rmw_p (<=8 MiB) RMW sections
2. Pipelined 24-core-balanced Q/K/V prep overlapping to_q/to_k/to_v GEMMs:
   - qwen_rope_hnd (row-parallel across all 24 cores, 0 spills, 1 pe_cs read per row, handles Q and K+pk+pad)
   - qwen_v_quant_prep (0-spill V amax + all_lanes FP8 quant, both 32-head and 24-core-balanced 2-step)
   - Compare compiled pre_tpc_monolithic (3.295 ms) vs pre_tpc_pipelined vs pre_pt!
3. 1-pass sum+sumsq qwen_res_adaln_quant (0 spills, eliminates Pass 1b over VLM)
4. Compiled post A/B:
   - post_1p_pt (hnd_sum_q + to_out + 1-pass res_adaln_q + gate_up + PyTorch SwiGLU+q + mlp.out + res2)
   - post_1p_s12 (same with comfy_qwen35_silu_mul_quant_s1/s2)
   - post_pt_all (hnd_sum_q + to_out + PyTorch res+adaln+q + gate_up + PyTorch SwiGLU+q + mlp.out + res2)
"""
import ctypes as C
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-fp8-base-2026-11-26"))
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3-qwen21-fp8-2026-11-26"))

# 1. qwen_expmax_fp8 with:
#    - Fast path 1 (1536 <= k_pad <= 8704): 16 KiB single-read double-row interleaved (from Screen 1)
#    - Fast path 1b (8704 < k_pad <= 10240): 16 KiB hybrid VLM (first 64 vecs = 8192 elems in row_vlm[64],
#      last 4 vecs = 512 elems in VRF t0..t3, ONLY middle 512..1536 elems re-read from SRAM!)
#    - Fast path 2: 0-VLM 2-pass 4-vec unrolled
#    - General fallback
EXPMAX_HYB_C = r"""
__local__ bfloat128 row_vlm[64];

#define COMPUTE_E(M_CUR, X, E_OUT)                                                               \
    do {                                                                                         \
        bfloat128 _d = v_bf16_sub_b((M_CUR), (X), 0, (X), 1, 0);                                 \
        ushort128 _u = v_convert_bf16_to_u16_b(_d, SW_RHNE, (ushort128){0}, 1, 0);               \
        (E_OUT) = (bfloat128)v_u16_sub_b(c_bias_u16, _u, SW_SAT, _u, 1, 0);                      \
    } while (0)

#define EXPMAX_4(INC_P)                                                                          \
    do {                                                                                         \
        bfloat128 e0, e1, e2, e3;                                                                \
        COMPUTE_E(m_cur, x0, e0);                                                                \
        COMPUTE_E(m_cur, x1, e1);                                                                \
        COMPUTE_E(m_cur, x2, e2);                                                                \
        COMPUTE_E(m_cur, x3, e3);                                                                \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                            \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                            \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                            \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                            \
        v_f8_st_tnsr(p0, p_out,                                                                  \
            v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        v_f8_st_tnsr(p1, p_out,                                                                  \
            v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        if (INC_P) { p0[0] += 512; p1[0] += 512; }                                               \
    } while (0)

static inline bfloat128 mask_tail_128(bfloat128 x, int rem, short128 lane_id, bfloat128 neg_inf_v) {
    if (rem >= 128) return x;
    if (rem <= 0) return neg_inf_v;
    bool128 m = v_i16_cmp_less_b(lane_id, (short)rem, 0, (bool128){0}, 1, 0);
    return v_bf16_mov_vb(neg_inf_v, 0, x, m, 1);
}

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float max_to_ln = 0.00541521235f;

    // Fast path 1: 16 KiB VLM double-row interleaved single-read (1536 <= k_pad <= 8704).
    if (k_pad >= 1536 && k_pad <= 8704 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512) && (r1 - r0) >= 2) {
        const int n_body = k_pad - 512;
        const int body_v = n_body >> 7;
        const int loop_end = (body_v - 8) & ~7;
        const int odd4 = body_v & 4;
        const int rem512 = valid_keys - n_body;
        const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){0}, 1, 0);
        const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){0}, 1, 0);
        const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){0}, 1, 0);
        const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){0}, 1, 0);

        bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
        int5 c0 = {0, r0, 0, 0, 0}, c1 = {128, r0, 0, 0, 0}, c2 = {256, r0, 0, 0, 0}, c3 = {384, r0, 0, 0, 0};
        for (int vi = 0; vi < body_v; vi += 4) {
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
        }
        bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
        bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
        bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
        bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
        m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
        bfloat128 m_cur = v_bf16_reduce_nolut_max(
            v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0));

        for (int r = r0; r < r1 - 1; ++r) {
            const int rn = r + 1;
            bfloat128 nm0 = neg_inf_v, nm1 = neg_inf_v, nm2 = neg_inf_v, nm3 = neg_inf_v;
            bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
            int5 nc0 = {0, rn, 0, 0, 0}, nc1 = {128, rn, 0, 0, 0}, nc2 = {256, rn, 0, 0, 0}, nc3 = {384, rn, 0, 0, 0};
            int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};

            bfloat128 a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
            bfloat128 b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
            bfloat128 b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
            bfloat128 b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
            bfloat128 b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;

            for (int vi = 0; vi < loop_end; vi += 8) {
                {
                    bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                    row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                    a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                    a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                    a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                    EXPMAX_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                    row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                    nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                    b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                    b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                    b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                    b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                    EXPMAX_4(1);
                }
            }
            int vi = loop_end;
            if (odd4) {
                {
                    bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                    row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                    a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                    a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                    a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                    EXPMAX_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                    row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                    nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                    b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                    b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                    EXPMAX_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                    row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    EXPMAX_4(1);
                }
                { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPMAX_4(0); }
                t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
                t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
            } else {
                {
                    bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                    row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                    a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                    EXPMAX_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                    row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                    nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                    EXPMAX_4(1);
                }
                { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPMAX_4(0); }
                t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
                t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
            }
            nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
            nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
            float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
            float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
            float64 tot = v_f32_reduce_nolut_add(
                v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                            v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
            float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
            m_cur = v_bf16_reduce_nolut_max(
                v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
        }

        const int rl = r1 - 1;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 p0 = {0, rl, 0, 0, 0}, p1 = {256, rl, 0, 0, 0};
        for (int vi = 0; vi < body_v; vi += 4) {
            bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
            EXPMAX_4(1);
        }
        { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPMAX_4(0); }
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(
            v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                        v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
        v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        return;
    }

    // Fast path 1b: Hybrid 16 KiB VLM (first 8192 elems in row_vlm[64], tail 512 elems in t0..t3,
    // only middle [8192..k_pad-512) re-read once from SRAM) for 8704 < k_pad <= 10240!
    if (k_pad > 8704 && k_pad <= 10240 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512)) {
        const int n_body = k_pad - 512;
        const int rem512 = valid_keys - n_body;
        const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){0}, 1, 0);
        const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){0}, 1, 0);
        const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){0}, 1, 0);
        const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){0}, 1, 0);
        for (int r = r0; r < r1; ++r) {
            bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
            int5 c0 = {0, r, 0, 0, 0}, c1 = {128, r, 0, 0, 0}, c2 = {256, r, 0, 0, 0}, c3 = {384, r, 0, 0, 0};
            for (int vi = 0; vi < 64; vi += 4) {
                bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
                bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
                bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
                bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
                m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
            }
            for (int c = 8192; c < n_body; c += 512) {
                bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
                bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
                bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
                bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
                m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
                m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
            }
            bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
            bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
            bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
            bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
            m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
            bfloat128 m_cur = v_bf16_reduce_nolut_max(
                v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0));

            bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
            int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
            for (int vi = 0; vi < 64; vi += 4) {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                EXPMAX_4(1);
            }
            int5 l0 = {8192, r, 0, 0, 0}, l1 = {8320, r, 0, 0, 0}, l2 = {8448, r, 0, 0, 0}, l3 = {8576, r, 0, 0, 0};
            for (int c = 8192; c < n_body; c += 512) {
                bfloat128 x0 = v_bf16_ld_tnsr_b(l0, s_in); l0[0] += 512;
                bfloat128 x1 = v_bf16_ld_tnsr_b(l1, s_in); l1[0] += 512;
                bfloat128 x2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
                bfloat128 x3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
                EXPMAX_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPMAX_4(0); }
            float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
            float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
            float64 tot = v_f32_reduce_nolut_add(
                v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                            v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
            float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        }
        return;
    }

    // General fallback: k_pad % 256 == 0
    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = neg_inf_v, m1 = neg_inf_v;
        for (int c = 0; c < k_pad; c += 256) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            bfloat128 x1 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, s_in), valid_keys - (c + 128), lane_id, neg_inf_v);
            m0 = v_bf16_max_b(m0, x0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, x1, 0, m1, 1, 0);
        }
        bfloat128 m_cur = v_bf16_reduce_nolut_max(v_bf16_max_b(m0, m1, 0, m0, 1, 0));
        bfloat128 acc0 = zero_bf, acc1 = zero_bf;
        for (int c = 0; c < k_pad; c += 256) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            bfloat128 x1 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c + 128, r, 0, 0, 0}, s_in), valid_keys - (c + 128), lane_id, neg_inf_v);
            bfloat128 e0, e1;
            COMPUTE_E(m_cur, x0, e0); COMPUTE_E(m_cur, x1, e1);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0); acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            v_f8_st_tnsr((int5){c, r, 0, 0, 0}, p_out,
                v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0));
        }
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
    }
}
"""

# 2. Row-parallel 24-core balanced Q or K+prefix+pad RMSNorm + interleaved RoPE + HND transpose (0 VLM, 0 spills!)
#    If has_prefix == 0: indexSpace = Q, writes qh[128, Q, 32]
#    If has_prefix == 1: indexSpace = k_pad, writes kh[128, k_pad, 32] (0..P-1 from pk, P..P+Q-1 from x_raw+RoPE, P+Q..k_pad-1 zeros)
ROPE_HND_C = r"""
static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

void main(tensor x_raw, tensor px, tensor norm_w, tensor pe_cs, tensor out_hnd,
          int Q, int P, int k_pad, int has_prefix, float eps, float scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_rows = has_prefix ? k_pad : Q;
    const int r0 = begin[0];
    const int r1 = (end[0] < total_rows) ? end[0] : total_rows;
    if (r0 >= r1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w), 0, (float128){0}, 1, 0);
    float64 w0 = wf.v1 * scale;
    float64 w1 = wf.v2 * scale;

    if (!has_prefix) {
        for (int r = r0; r < r1; ++r) {
            float64 cs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sn = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            for (int h = 0; h < 32; ++h) {
                float128 xf = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, x_raw), 0, (float128){0}, 1, 0);
                float64 ss = v_f32_reduce_nolut_noshuffle_add(xf.v1 * xf.v1 + xf.v2 * xf.v2, m32);
                float64 rs = rsqrt_nolut_f32(ss * inv_128 + eps);
                float64 a0 = xf.v1 * rs * w0;
                float64 a1 = xf.v2 * rs * w1;
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, out_hnd,
                    v_convert_f32_to_bf16_all_b((float128){a0 * cs - a1 * sn, a1 * cs + a0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
        }
        return;
    }

    const int kv_len = P + Q;
    for (int row = r0; row < r1; ++row) {
        if (row < P) {
            for (int h = 0; h < 32; h += 2) {
                bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, h, row, 0, 0}, px);
                bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, h + 1, row, 0, 0}, px);
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd, v0);
                v_bf16_st_tnsr((int5){0, row, h + 1, 0, 0}, out_hnd, v1);
            }
        } else if (row < kv_len) {
            const int r = row - P;
            float64 cs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sn = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            for (int h = 0; h < 32; ++h) {
                float128 xf = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b((int5){h * 128, r, 0, 0, 0}, x_raw), 0, (float128){0}, 1, 0);
                float64 ss = v_f32_reduce_nolut_noshuffle_add(xf.v1 * xf.v1 + xf.v2 * xf.v2, m32);
                float64 rs = rsqrt_nolut_f32(ss * inv_128 + eps);
                float64 a0 = xf.v1 * rs * w0;
                float64 a1 = xf.v2 * rs * w1;
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd,
                    v_convert_f32_to_bf16_all_b((float128){a0 * cs - a1 * sn, a1 * cs + a0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
        } else {
            for (int h = 0; h < 32; h += 2) {
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd, zero_bf);
                v_bf16_st_tnsr((int5){0, row, h + 1, 0, 0}, out_hnd, zero_bf);
            }
        }
    }
}
"""

# 3. 0-spill V FP8 all_lanes quant prep (variant A: 32 heads self-contained; variant B: 24-core balanced taking precomputed v_scales)
V_QUANT_32H_C = r"""
void main(tensor v_raw, tensor pv, tensor vh_q_out, tensor v_scales, int Q, int P, int k_pad) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int kv_len = P + Q;

    for (int h = begin[0]; h < end[0] && h < 32; ++h) {
        const int col = h * 128;
        bfloat128 vmax0 = zero_bf, vmax1 = zero_bf;
        int p = 0;
        for (; p + 1 < P; p += 2) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
            vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(b, 0, b, 1, 0), 0, vmax1, 1, 0);
        }
        if (p < P) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
        }
        int r = 0;
        for (; r + 1 < Q; r += 2) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, v_raw);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, v_raw);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
            vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(b, 0, b, 1, 0), 0, vmax1, 1, 0);
        }
        if (r < Q) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, v_raw);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
        }
        bfloat128 vmax_b = v_bf16_max_b(vmax0, vmax1, 0, vmax0, 1, 0);
        float128 vmax_f = v_convert_bf16_to_f32_all_b(vmax_b, 0, (float128){0}, 1, 0);
        float64 vamax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(vmax_f.v1, vmax_f.v2, 0, vmax_f.v1, 1, 0), m32);
        float64 vscale = v_f32_max_b(vamax, 1e-12f, 0, vamax, 1, 0) * inv_240;
        v_f32_st_tnsr((int5){0, h, 0, 0, 0}, v_scales, vscale);
        float64 inv_vs = (float64)1.0f / vscale;
        bfloat128 inv_vsb = v_convert_f32_to_bf16_all_b((float128){inv_vs, inv_vs}, SW_RHNE, zero_bf, 1, 0);

        const int total_blks = k_pad >> 8;
        for (int blk = 0; blk < total_blks; ++blk) {
            const int src_base = blk << 8;
            const int dst_base = blk << 7;
            if (src_base >= P && src_base + 256 <= kv_len) {
                const int vb = src_base - P;
                for (int j = 0; j < 128; j += 2) {
                    bfloat128 lo0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + j, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + 128 + j, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 lo1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + j + 1, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + 129 + j, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo0, hi0}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                    v_f8_st_tnsr((int5){0, dst_base + j + 1, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo1, hi1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            } else if (src_base + 256 <= P) {
                for (int j = 0; j < 128; j += 2) {
                    bfloat128 lo0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + 128 + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 lo1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + j + 1, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + 129 + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo0, hi0}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                    v_f8_st_tnsr((int5){0, dst_base + j + 1, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo1, hi1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            } else {
                for (int j = 0; j < 128; ++j) {
                    const int sl = src_base + j, sh = src_base + 128 + j;
                    bfloat128 lo = zero_bf, hi = zero_bf;
                    if (sl < P) lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sl, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    else if (sl < kv_len) lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sl - P, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    if (sh < P) hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sh, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    else if (sh < kv_len) hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sh - P, 0, 0, 0}, v_raw), inv_vsb, 0, inv_vsb, 1, 0);
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo, hi}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            }
        }
    }
}
"""

# 4. 1-pass sum+sumsq qwen_res_adaln_quant (8 KiB VLM, 0 spills, eliminates Pass 1b!)
RES_ADALN_1P_C = r"""
__local__ bfloat128 row_vlm[32];

static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

void main(tensor x, tensor res, tensor gate, tensor scale_p1,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, int has_res, float inv_dim, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int r = r0; r < r1; ++r) {
        float64 s0 = 0.0f, s1 = 0.0f, q0 = 0.0f, q1 = 0.0f;
        if (has_res) {
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
                bfloat128 x0 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p0, res), v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p0, x), 0, 1, 0);
                bfloat128 x1 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p1, res), v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p1, x), 0, 1, 0);
                v_bf16_st_tnsr(p0, out_x, x0);
                v_bf16_st_tnsr(p1, out_x, x1);
                row_vlm[j] = x0; row_vlm[j + 1] = x1;
                float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
                s0 = s0 + (f0.v1 + f0.v2);
                s1 = s1 + (f1.v1 + f1.v2);
                q0 = v_f32_mac_b(f0.v1, f0.v1, q0, 0, 1, 0);
                q0 = v_f32_mac_b(f0.v2, f0.v2, q0, 0, 1, 0);
                q1 = v_f32_mac_b(f1.v1, f1.v1, q1, 0, 1, 0);
                q1 = v_f32_mac_b(f1.v2, f1.v2, q1, 0, 1, 0);
            }
        } else {
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x);
                row_vlm[j] = x0; row_vlm[j + 1] = x1;
                float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
                s0 = s0 + (f0.v1 + f0.v2);
                s1 = s1 + (f1.v1 + f1.v2);
                q0 = v_f32_mac_b(f0.v1, f0.v1, q0, 0, 1, 0);
                q0 = v_f32_mac_b(f0.v2, f0.v2, q0, 0, 1, 0);
                q1 = v_f32_mac_b(f1.v1, f1.v1, q1, 0, 1, 0);
                q1 = v_f32_mac_b(f1.v2, f1.v2, q1, 0, 1, 0);
            }
        }
        float64 mean = v_f32_reduce_nolut_noshuffle_add(s0 + s1, m32) * inv_dim;
        float64 mean_sq = v_f32_reduce_nolut_noshuffle_add(q0 + q1, m32) * inv_dim;
        float64 var = v_f32_max_b(mean_sq - mean * mean, 0.0f, 0, mean, 1, 0);
        float64 rstd = rsqrt_nolut_f32(var + eps);

        bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            float128 f0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 n0 = v_convert_f32_to_bf16_all_b((float128){(f0.v1 - mean) * rstd, (f0.v2 - mean) * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 n1 = v_convert_f32_to_bf16_all_b((float128){(f1.v1 - mean) * rstd, (f1.v2 - mean) * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 y0 = v_bf16_mul_b(n0, v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, scale_p1), 0, n0, 1, 0);
            bfloat128 y1 = v_bf16_mul_b(n1, v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, scale_p1), 0, n1, 1, 0);
            row_vlm[j] = y0; row_vlm[j + 1] = y1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = (float64)1.0f / sc;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

        for (int j = 0; j < n128; j += 2) {
            bfloat128 z0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 z1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){z0, z1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

PARAMS_H = r"""
#pragma once
#include <cstdint>
struct ExpMaxParams { int32_t valid_keys; };
struct RopeHndParams { int32_t has_prefix; float eps; float scale; };
struct ResAdalnParams { int32_t has_res; float eps; };
"""

GLUE_CPP = r"""
#include <cstring>
#include <cstdint>
#include <tpc_kernel_lib_interface.h>
#include "scr3_params.h"

using namespace tpc_lib_api;

extern "C" {
extern const unsigned char em_hyb_start[], em_hyb_end[];
extern const unsigned char rope_hnd_start[], rope_hnd_end[];
extern const unsigned char v_q32_start[], v_q32_end[];
extern const unsigned char res_1p_start[], res_1p_end[];
extern const unsigned char hnd_q_start[], hnd_q_end[];
}

static const char* const kGuids[] = {
    "scr3_em_hyb", "scr3_rope_hnd", "scr3_v_q32", "scr3_res_1p", "scr3_hnd_q"
};
static constexpr uint32_t kNumGuids = 5;
static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

extern "C" {
uint64_t GetLibVersion() { return 1; }

GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? kNumGuids : 0;
    if (guids && cap >= kNumGuids && *count) {
        for (uint32_t i = 0; i < kNumGuids; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, kGuids[i]);
        }
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strcmp(name, "scr3_em_hyb")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& g0 = out->outputTensors[0]->geometry; g0 = sg; g0.dataType = DATA_F8_143;
        for (int oi = 1; oi <= 2; ++oi) {
            auto& gx = out->outputTensors[oi]->geometry; std::memset(&gx, 0, sizeof(gx));
            gx.dims = 1; gx.dataType = DATA_F32; gx.maxSizes[0] = gx.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr3_rope_hnd")) {
        const auto* prm = static_cast<const RopeHndParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t rows = prm->has_prefix ? (((P + Q + 511) / 512) * 512) : Q;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 3; g0.dataType = DATA_BF16;
        g0.maxSizes[0]=g0.minSizes[0]=128; g0.maxSizes[1]=g0.minSizes[1]=rows; g0.maxSizes[2]=g0.minSizes[2]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr3_v_q32")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 3; g0.dataType = DATA_F8_143;
        g0.maxSizes[0]=g0.minSizes[0]=256; g0.maxSizes[1]=g0.minSizes[1]=k_pad/2; g0.maxSizes[2]=g0.minSizes[2]=32;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims = 2; g1.dataType = DATA_F32;
        g1.maxSizes[0]=g1.minSizes[0]=64; g1.maxSizes[1]=g1.minSizes[1]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr3_res_1p")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        auto& g0 = out->outputTensors[0]->geometry; g0 = xg;
        if (!prm->has_res) { g0.maxSizes[0]=g0.minSizes[0]=1; g0.maxSizes[1]=g0.minSizes[1]=1; }
        auto& g1 = out->outputTensors[1]->geometry; g1 = xg; g1.dataType = DATA_F8_143;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims = 1; g2.dataType = DATA_F32; g2.maxSizes[0]=g2.minSizes[0]=xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr3_hnd_q")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 2; g0.dataType = DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=4096; g0.maxSizes[1]=g0.minSizes[1]=rows;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims = 1; g1.dataType = DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=rows;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "scr3_em_hyb")) {
        const auto* prm = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams);
        uint64_t k_pad = p->inputTensors[0].geometry.maxSizes[0];
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(ia));
        ia.fullyAccessedOnce = (k_pad <= 8704) ? 1 : 0;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi]; std::memset(&ox, 0, sizeof(ox));
            ox.noRmwAccess = 1; ox.fullyWritten = 1;
            ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, em_hyb_start, em_hyb_end);
    }
    if (!std::strcmp(name, "scr3_rope_hnd")) {
        const auto* prm = static_cast<const RopeHndParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511) / 512) * 512;
        uint64_t rows = prm->has_prefix ? k_pad : Q;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        if (!prm->has_prefix) {
            auto& i0 = out->inputTensorAccessPattern[0]; std::memset(&i0, 0, sizeof(i0));
            i0.fullyAccessedOnce = 1;
            i0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true};
            i0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
            for (int i = 1; i < 4; ++i) {
                std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
                out->inputTensorAccessPattern[i].allRequired = 1;
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
                out->inputTensorAccessPattern[i].allRequired = 1;
            }
        }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        o0.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), uint32_t(prm->has_prefix), f2u(prm->eps), f2u(prm->scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, rope_hnd_start, rope_hnd_end);
    }
    if (!std::strcmp(name, "scr3_v_q32")) {
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 255.0f, true};
        o0.mapping[1] = {0, 0.0f, 0.0f, float(k_pad / 2 - 1), true};
        o0.mapping[2] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 0.0f, 0.0f, 63.0f, true};
        o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, v_q32_start, v_q32_end);
    }
    if (!std::strcmp(name, "scr3_res_1p")) {
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0];
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(ia0));
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& ia1 = out->inputTensorAccessPattern[1]; std::memset(&ia1, 0, sizeof(ia1));
        if (prm->has_res) {
            ia1.fullyAccessedOnce = 1;
            ia1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else { ia1.allRequired = 1; }
        for (int i = 2; i < 4; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess = 1;
        if (prm->has_res) {
            o0.fullyWritten = 1;
            o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else { o0.allRequired = 1; }
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(o2));
        o2.noRmwAccess = 1; o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, res_1p_start, res_1p_end);
    }
    if (!std::strcmp(name, "scr3_hnd_q")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(ia0));
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        for (int i = 1; i <= 2; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_q_start, hnd_q_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include "scr3_params.h"

static habana::PartialOutputMetaDataVector meta_rope(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    auto px = s.at(1).toTensor();
    int64_t hp = s.at(4).toInt();
    int64_t rows = hp ? (((px.size(0) + x.size(0) + 511) / 512) * 512) : x.size(0);
    return {{at::kBFloat16, {32, rows, 128}}};
}
static std::shared_ptr<void> fill_rope(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(RopeHndParams);
    params->has_prefix = static_cast<int32_t>(s.at(4).toInt());
    params->eps = static_cast<float>(s.at(5).toDouble());
    params->scale = static_cast<float>(s.at(6).toDouble());
    return params;
}
static at::Tensor exec_rope(
    const at::Tensor& x, const at::Tensor& px, const at::Tensor& nw, const at::Tensor& pe,
    int64_t hp, double eps, double sc) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr3_op::rope_hnd");
    return op.execute({x, px, nw, pe, hp, eps, sc})[0];
}

static habana::PartialOutputMetaDataVector meta_vq(const at::Stack& s) {
    auto v = s.at(0).toTensor();
    auto pv = s.at(1).toTensor();
    int64_t kp = ((pv.size(0) + v.size(0) + 511) / 512) * 512;
    return {{at::kFloat8_e4m3fn, {32, kp / 2, 256}}, {at::kFloat, {32, 64}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_vq(const at::Tensor& v, const at::Tensor& pv) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr3_op::v_q32");
    auto r = op.execute({v, pv});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_res(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    int64_t hr = s.at(4).toInt();
    return {
        {at::kBFloat16, hr ? std::vector<int64_t>{x.size(0), x.size(1)} : std::vector<int64_t>{1, 1}},
        {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}},
        {at::kFloat, {x.size(0)}},
    };
}
static std::shared_ptr<void> fill_res(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResAdalnParams);
    params->has_res = static_cast<int32_t>(s.at(4).toInt());
    params->eps = static_cast<float>(s.at(5).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate, const at::Tensor& sp1, int64_t hr, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr3_op::res_1p");
    auto r = op.execute({x, res, gate, sp1, hr, eps});
    return {r[0], r[1], r[2]};
}

static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 4096}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& a, const at::Tensor& hs, const at::Tensor& sm) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr3_op::hnd_q");
    auto r = op.execute({a, hs, sm});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(scr3_op, lib) {
    lib.def("rope_hnd(Tensor x, Tensor px, Tensor nw, Tensor pe, int hp, float eps, float sc) -> Tensor");
    habana::custom_op::registerUserCustomOp("scr3_op::rope_hnd", "scr3_rope_hnd", meta_rope, fill_rope);
    lib.def("v_q32(Tensor v, Tensor pv) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr3_op::v_q32", "scr3_v_q32", meta_vq, nullptr);
    lib.def("res_1p(Tensor x, Tensor res, Tensor gate, Tensor sp1, int hr, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr3_op::res_1p", "scr3_res_1p", meta_res, fill_res);
    lib.def("hnd_q(Tensor a, Tensor hs, Tensor sm) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr3_op::hnd_q", "scr3_hnd_q", meta_hnd, nullptr);
}
TORCH_LIBRARY_IMPL(scr3_op, HPU, lib) {
    lib.impl("rope_hnd", exec_rope);
    lib.impl("v_q32", exec_vq);
    lib.impl("res_1p", exec_res);
    lib.impl("hnd_q", exec_hnd);
}
"""

# RMW harness testing p_mode:
#   0 = non-RMW p_secs[0..3] (HBM workspace)
#   1 = disjoint S + P inside ONE RMW section (s0, s1, p0, p1 all in rmw_s -> 256B ws!)
#   2 = separate rmw_s (S) + rmw_p (P)
RMW_HARNESS_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct ExpMaxParams { int32_t valid_keys; };
struct Binding { std::string name; unsigned buf; uint64_t off; uint64_t id=0; unsigned dims; uint64_t sz[3]; };
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> secs;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> linfo;
    uint64_t ws = 0;
    unsigned gh = 1;
    uint64_t hs[6] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : secs) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) { if (st != synSuccess) throw std::runtime_error(std::string(op)+":"+std::to_string(st)); }
static synSectionHandle mksec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s=nullptr; chk(synSectionCreate(&s, 0, p.graph), "sec"); p.secs.push_back(s);
    chk(synSectionSetPersistent(s, pers), "pers"); if (rmw) chk(synSectionSetRMW(s, true), "rmw"); return s;
}
static synTensor mkt(Plan& p, const std::string& nm, unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t=nullptr; chk(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, nm.c_str()), "t");
    synTensorGeometry g{}; g.dims=dims; g.sizes[0]=s0; g.sizes[1]=s1; g.sizes[2]=s2;
    chk(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "geo");
    chk(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) chk(synTensorAssignToSection(t, sec, off), "ass");
    return t;
}
static synTensor mkp(Plan& p, const std::string& nm, unsigned buf, uint64_t off, unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mkt(p, nm, dims, s0, s1, s2, dt, sec, off);
    p.bindings.push_back({nm, buf, off, 0, dims, {s0, s1, s2}});
    return t;
}

extern "C" void* build_scr3_plan(unsigned Q, unsigned kb, unsigned k_stride, unsigned vk,
                                 unsigned gh, unsigned tile, unsigned slots, int p_mode,
                                 const char* guid, const char* rname) {
    try {
        const uint64_t s_bytes = ((uint64_t)kb * tile * 2 + 255ULL) & ~255ULL;
        const uint64_t p_bytes = ((uint64_t)kb * tile * 1 + 255ULL) & ~255ULL;
        const uint64_t k_hs = (uint64_t)k_stride * 128ULL * 2ULL;
        const uint64_t v_hs = (uint64_t)k_stride * 128ULL * 1ULL;
        const uint64_t st_hs = ((uint64_t)Q * 4 + 127ULL) & ~127ULL;

        auto p = std::make_unique<Plan>();
        p->gh = gh;
        p->hs[0] = (uint64_t)Q * 128 * 2;
        p->hs[1] = k_hs; p->hs[2] = v_hs;
        p->hs[3] = (uint64_t)Q * 128 * 2;
        p->hs[4] = st_hs; p->hs[5] = st_hs;

        chk(synGraphCreate(&p->graph, synDeviceGaudi2), "gc");
        std::vector<synSectionHandle> io;
        for (int i=0;i<6;++i) io.push_back(mksec(*p, true, false));
        synSectionHandle rmw_s = mksec(*p, false, true);
        synSectionHandle rmw_p = (p_mode == 2) ? mksec(*p, false, true) : nullptr;
        std::vector<synSectionHandle> p_hbm;
        if (p_mode == 0) { for (int k=0;k<4;++k) p_hbm.push_back(mksec(*p, false, false)); }

        unsigned tph = (Q + tile - 1) / tile;
        unsigned nops = gh * tph;
        unsigned ax1 = 1, ax0 = 0;

        synTensor q_full = mkp(*p, "q", 0, 0, 2, 128, Q*gh, 1, syn_type_bf16, io[0]);
        synTensor o_full = mkp(*p, "o", 3, 0, 2, 128, Q*gh, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> kh(gh), vh(gh), sh(gh), mh(gh);
        for (unsigned h=0;h<gh;++h) {
            kh[h] = mkp(*p, "kh"+std::to_string(h), 1, h*k_hs, 2, 128, kb, 1, syn_type_bf16, io[1]);
            vh[h] = mkp(*p, "vh"+std::to_string(h), 2, h*v_hs, 2, 128, kb, 1, syn_type_fp8_143, io[2]);
            sh[h] = mkp(*p, "sh"+std::to_string(h), 4, h*st_hs, 1, Q, 1, 1, syn_type_float, io[4]);
            mh[h] = mkp(*p, "mh"+std::to_string(h), 5, h*st_hs, 1, Q, 1, 1, syn_type_float, io[5]);
        }

        std::vector<synTensor> qt(nops), ot(nops), smt(nops), mxt(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h=0;h<gh;++h) {
            for (unsigned st=0;st<Q;st+=tile,++op) {
                unsigned rw = std::min(tile, Q - st);
                std::string sf = std::to_string(op);
                qt[op] = mkt(*p, "q"+sf, 2, 128, rw, 1, syn_type_bf16, nullptr, 0);
                ot[op] = mkt(*p, "o"+sf, 2, 128, rw, 1, syn_type_bf16, nullptr, 0);
                smt[op] = (tph==1) ? sh[h] : mkt(*p, "sm"+sf, 1, rw, 1, 1, syn_type_float, nullptr, 0);
                mxt[op] = (tph==1) ? mh[h] : mkt(*p, "mx"+sf, 1, rw, 1, 1, syn_type_float, nullptr, 0);
                oh[op] = h; orows[op] = rw;
            }
        }
        if (nops > 1) {
            chk(synNodeCreate(p->graph, &q_full, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
            chk(synNodeCreate(p->graph, ot.data(), &o_full, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
            if (tph > 1) {
                for (unsigned h=0;h<gh;++h) {
                    chk(synNodeCreate(p->graph, &smt[h*tph], &sh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cs"+std::to_string(h)).c_str(), nullptr, nullptr), "cs");
                    chk(synNodeCreate(p->graph, &mxt[h*tph], &mh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cm"+std::to_string(h)).c_str(), nullptr, nullptr), "cm");
                }
            }
        } else { qt[0]=q_full; ot[0]=o_full; }

        std::vector<synTensor> stt(nops), ptt(nops);
        for (unsigned i=0;i<nops;++i) {
            unsigned rw = orows[i];
            std::string sf = std::to_string(i);
            stt[i] = mkt(*p, "s"+sf, 2, kb, rw, 1, syn_type_bf16, rmw_s, (i % slots) * s_bytes);
            if (p_mode == 0) {
                ptt[i] = mkt(*p, "p"+sf, 2, kb, rw, 1, syn_type_fp8_143, p_hbm[i % 4], 0);
            } else if (p_mode == 1) {
                ptt[i] = mkt(*p, "p"+sf, 2, kb, rw, 1, syn_type_fp8_143, rmw_s, slots * s_bytes + (i % slots) * p_bytes);
            } else {
                ptt[i] = mkt(*p, "p"+sf, 2, kb, rw, 1, syn_type_fp8_143, rmw_p, (i % slots) * p_bytes);
            }
        }
        synGEMMParams qkp(false, true), avp(false, false);
        ExpMaxParams emp{static_cast<int32_t>(vk)};
        std::vector<synNodeId> qid(nops), eid(nops), aid(nops);
        auto eqk = [&](unsigned i) {
            synTensor in[] = {qt[i], kh[oh[i]]};
            chk(synNodeCreateWithId(p->graph, in, &stt[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk"+std::to_string(i)).c_str(), &qid[i], nullptr, nullptr), "qk");
        };
        auto esp = [&](unsigned i) {
            synTensor eo[] = {ptt[i], smt[i], mxt[i]};
            chk(synNodeCreateWithId(p->graph, &stt[i], eo, 1, 3, &emp, sizeof(emp), guid, ("em"+std::to_string(i)).c_str(), &eid[i], nullptr, nullptr), "em");
            synTensor ai[] = {ptt[i], vh[oh[i]]};
            chk(synNodeCreateWithId(p->graph, ai, &ot[i], 2, 1, &avp, sizeof(avp), "gemm", ("av"+std::to_string(i)).c_str(), &aid[i], nullptr, nullptr), "av");
        };
        if (slots >= 2 && nops >= 2) {
            eqk(0);
            for (unsigned i=1;i<nops;++i) { eqk(i); esp(i-1); }
            esp(nops-1);
        } else {
            for (unsigned i=0;i<nops;++i) { eqk(i); esp(i); }
        }
        for (unsigned i=0;i<nops;++i) {
            if (i >= slots) chk(synNodeDependencySet(p->graph, &aid[i - slots], &qid[i], 1, 1), "sr");
            if (slots >= 2 && i >= 1) {
                chk(synNodeDependencySet(p->graph, &qid[i-1], &qid[i], 1, 1), "qo");
                chk(synNodeDependencySet(p->graph, &qid[i], &aid[i-1], 1, 1), "qa");
                chk(synNodeDependencySet(p->graph, &aid[i-1], &aid[i], 1, 1), "ao");
            }
        }
        chk(synGraphCompile(&p->recipe, p->graph, rname, nullptr), "compile");
        chk(synWorkspaceGetSize(&p->ws, p->recipe), "ws");
        std::vector<const char*> nms;
        std::vector<uint64_t> ids(p->bindings.size());
        for (auto& b : p->bindings) nms.push_back(b.name.c_str());
        chk(synTensorRetrieveIds(p->recipe, nms.data(), ids.data(), ids.size()), "ids");
        p->linfo.resize(p->bindings.size());
        for (size_t i=0;i<p->bindings.size();++i) {
            p->bindings[i].id = ids[i];
            synLaunchTensorInfo li{}; li.tensorName = p->bindings[i].name.c_str(); li.tensorId = ids[i]; li.tensorType = DATA_TENSOR;
            for (unsigned d=0;d<p->bindings[i].dims;++d) li.tensorSize[d] = p->bindings[i].sz[d];
            p->linfo[i] = li;
        }
        return p.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "build_scr3_plan error: %s\n", e.what());
        return nullptr;
    }
}
extern "C" uint64_t scr3_ws(void* h) { return static_cast<Plan*>(h)->ws; }
extern "C" int scr3_launch(void* h, void* strm, const uint64_t* base, uint64_t ws, unsigned H) {
    auto& p = *static_cast<Plan*>(h);
    for (unsigned i=0;i<H;i+=p.gh) {
        for (size_t k=0;k<p.bindings.size();++k) {
            auto& b = p.bindings[k];
            p.linfo[k].pTensorAddress = base[b.buf] + b.off + (uint64_t)i * p.hs[b.buf];
        }
        synStatus st = synLaunch(static_cast<synStreamHandle>(strm), p.linfo.data(), p.bindings.size(), ws, p.recipe, 0);
        if (st != synSuccess) return (int)st;
    }
    return 0;
}
extern "C" void scr3_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    scr2 = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen2-qwen21-fp8-2026-11-26"))
    (BUILD_DIR / "em_hyb.c").write_text(EXPMAX_HYB_C)
    (BUILD_DIR / "rope_hnd.c").write_text(ROPE_HND_C)
    (BUILD_DIR / "v_q32.c").write_text(V_QUANT_32H_C)
    (BUILD_DIR / "res_1p.c").write_text(RES_ADALN_1P_C)
    (BUILD_DIR / "hnd_q.c").write_text((scr2 / "hnd_q.c").read_text())
    (BUILD_DIR / "scr3_params.h").write_text(PARAMS_H)
    (BUILD_DIR / "glue.cpp").write_text(GLUE_CPP)
    (BUILD_DIR / "bridge.cpp").write_text(BRIDGE_CPP)
    (BUILD_DIR / "rmw_harness.cpp").write_text(RMW_HARNESS_CPP)

    tpc = "/opt/habanalabs/bin/tpc-clang" if os.path.isfile("/opt/habanalabs/bin/tpc-clang") else "tpc-clang"
    specs = [("em_hyb", "em_hyb.c"), ("rope_hnd", "rope_hnd.c"), ("v_q32", "v_q32.c"), ("res_1p", "res_1p.c"), ("hnd_q", "hnd_q.c")]
    asm_stats = {}
    blobs = [".section .rodata"]
    for sym, fn in specs:
        obj, asm = BUILD_DIR / f"{sym}.o", BUILD_DIR / f"{sym}.s"
        subprocess.run([tpc, "-march=gaudi2", "-O2", "-c", str(BUILD_DIR / fn), "-o", str(obj)], check=True)
        subprocess.run([tpc, "-march=gaudi2", "-O2", "-S", str(BUILD_DIR / fn), "-o", str(asm)], check=True)
        txt = asm.read_text()
        import re
        hex_offs = [int(m, 16) for m in re.findall(r"(?:st_l_v|ld_l_v)[^;\n]*?0x([0-9a-fA-F]+)", txt)]
        asm_stats[sym] = {
            "st_l_v": sum(1 for l in txt.splitlines() if "st_l_v" in l),
            "ld_l_v": sum(1 for l in txt.splitlines() if "ld_l_v" in l),
            "fixed_spill_hex": hex(max(hex_offs)) if hex_offs else "0x0",
        }
        blobs.extend([f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{obj}"', f"{sym}_end:"])
    blobs.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(blobs))
    subprocess.run(["g++", "-fPIC", "-c", str(BUILD_DIR / "blobs.S"), "-o", str(BUILD_DIR / "blobs.o")], check=True)
    klib = BUILD_DIR / "libscr3_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs", f"-I{BUILD_DIR}",
                    str(BUILD_DIR / "glue.cpp"), str(BUILD_DIR / "blobs.o"), "-o", str(klib)], check=True)
    hlib = BUILD_DIR / "libscr3_rmw.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                    str(BUILD_DIR / "rmw_harness.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(hlib)], check=True)

    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load
    pkg = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "scr3_bridge.so"):
        (BUILD_DIR / stale).unlink(missing_ok=True)
    load(
        name="scr3_bridge",
        sources=[str(BUILD_DIR / "bridge.cpp")],
        build_directory=str(BUILD_DIR),
        extra_include_paths=[str(pkg / "include"), str(BUILD_DIR)],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    print("Built Screen 3 libs. ASM stats:", json.dumps(asm_stats), flush=True)
    return klib, BUILD_DIR / "scr3_bridge.so", hlib


def run_screen(klib: Path, blib: Path, hlib: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import torch.nn.functional as F
    import habana_frameworks.torch  # noqa: F401
    import comfy.sd
    import comfy.model_management
    import comfy.quant_ops
    from comfy.text_encoders import hpu_qwen35_tpc
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    torch.ops.load_library(str(blib))

    @torch.library.register_fake("scr3_op::rope_hnd")
    def _fk_rope(x, px, nw, pe, hp, eps, sc):
        rows = (((px.shape[0] + x.shape[0] + 511) // 512) * 512) if hp else x.shape[0]
        return x.new_empty((32, rows, 128))

    @torch.library.register_fake("scr3_op::v_q32")
    def _fk_vq(v, pv):
        kp = ((pv.shape[0] + v.shape[0] + 511) // 512) * 512
        return v.new_empty((32, kp // 2, 256), dtype=torch.float8_e4m3fn), v.new_empty((32, 64), dtype=torch.float32)

    @torch.library.register_fake("scr3_op::res_1p")
    def _fk_res(x, res, gate, sp1, hr, eps):
        ox = torch.empty_like(x) if hr else x.new_empty((1, 1))
        return ox, x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("scr3_op::hnd_q")
    def _fk_hnd(a, hs, sm):
        return a.new_empty((a.shape[1], 4096), dtype=torch.float8_e4m3fn), a.new_empty((a.shape[1],), dtype=torch.float32)

    rmw = C.CDLL(str(hlib))
    rmw.build_scr3_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p, C.c_char_p]
    rmw.build_scr3_plan.restype = C.c_void_p
    rmw.scr3_ws.argtypes = [C.c_void_p]; rmw.scr3_ws.restype = C.c_uint64
    rmw.scr3_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; rmw.scr3_launch.restype = C.c_int
    rmw.scr3_destroy.argtypes = [C.c_void_p]; rmw.scr3_destroy.restype = None

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()
    def bench(fn, warmup=3, iters=12):
        for _ in range(warmup): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); fn(); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)
    def rrmse(a, b):
        af, bf = a.detach().cpu().float(), b.detach().cpu().float()
        return float((af - bf).norm() / bf.norm().clamp_min(1e-12)) * 100.0

    workload = json.loads((AUDIT_DIR / "workload.json").read_text())
    snaps2 = torch.load(AUDIT_DIR / "snapshots_2mp.pt", map_location="cpu", weights_only=False)
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model
    blk = dm.transformer_blocks[15]
    cb = snaps2["pos_layers"][15]

    with torch.inference_mode():
        lx = cb["x"].to("hpu")
        lmod = tuple((m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu") for m in cb["mod"])
        lpe = cb["pe"].to("hpu")
        lpk = cb["pk"].to("hpu")
        lpv = cb["pv"].to("hpu")
        scale1, gate1, scale2, gate2, zero = lmod
        Q, P = lx.shape[1], lpk.shape[1]
        KV = P + Q
        pe_cs_128 = torch.cat((lpe[0, :, 0, :, 0, 0], lpe[0, :, 0, :, 1, 0]), dim=-1).contiguous()
        q_scale = (128.0 * math.log2(math.e)) / math.sqrt(128.0)

        wq, sq = blk.attn.to_q.weight._qdata, blk.attn.to_q.weight._params.scale
        wk, sk = blk.attn.to_k.weight._qdata, blk.attn.to_k.weight._params.scale
        wv, sv = blk.attn.to_v.weight._qdata, blk.attn.to_v.weight._params.scale
        wo, so = blk.attn.to_out[0].weight._qdata, blk.attn.to_out[0].weight._params.scale
        wgu, sgu = blk.img_mlp.gate_up.weight._qdata, blk.img_mlp.gate_up.weight._params.scale
        wout, sout = blk.img_mlp.out.weight._qdata, blk.img_mlp.out.weight._params.scale
        nq, nk = blk.attn.norm_q.weight.contiguous(), blk.attn.norm_k.weight.contiguous()
        sp1_1 = (1.0 + scale1[1][0, 0]).contiguous()
        sp1_2 = (1.0 + scale2[1][0, 0]).contiguous()
        g1_v = gate1[1][0, 0].contiguous()
        g2_v = gate2[1][0, 0].contiguous()
        pk0, pv0 = lpk[0].contiguous(), lpv[0].contiguous()

        # --- PART 1: Verify accuracy of rope_hnd, v_q32, res_1p ---
        h_ref = comfy.quant_ops.ck.adaln(lx, scale1[1], zero, 1e-6)
        _, q1_1p, s1_1p = torch.ops.scr3_op.res_1p(lx[0].contiguous(), lx[0].contiguous(), g1_v, sp1_1, 0, 1e-6)
        res_t = (torch.randn_like(lx[0]) * 0.5).contiguous()
        mid_1p, q2_1p, s2_1p = torch.ops.scr3_op.res_1p(lx[0].contiguous(), res_t, g1_v, sp1_2, 1, 1e-6)
        mid_ref = lx[0] + res_t * g1_v
        h2_ref = comfy.quant_ops.ck.adaln(mid_ref.unsqueeze(0), scale2[1], zero, 1e-6)[0]
        print(f"[ACC res_1p] hr=0 deq={rrmse(q1_1p.float()*s1_1p.unsqueeze(-1), h_ref[0]):.4f}% | "
              f"hr=1 mid={rrmse(mid_1p, mid_ref):.4f}% deq={rrmse(q2_1p.float()*s2_1p.unsqueeze(-1), h2_ref):.4f}%", flush=True)

        q_raw = blk.attn.to_q(h_ref)[0].contiguous()
        k_raw = blk.attn.to_k(h_ref)[0].contiguous()
        v_raw = blk.attn.to_v(h_ref)[0].contiguous()
        qh = torch.ops.scr3_op.rope_hnd(q_raw, pk0, nq, pe_cs_128, 0, 1e-6, q_scale)
        kh = torch.ops.scr3_op.rope_hnd(k_raw, pk0, nk, pe_cs_128, 1, 1e-6, 1.0)
        vq256, vs = torch.ops.scr3_op.v_q32(v_raw, pv0)
        vq = vq256.view(32, kh.shape[1], 128)
        torch.hpu.synchronize()

        # --- PART 2: Isolated kernel timings ---
        print("\n=== ISOLATED KERNELS (2MP pos Q=8160, P=1150, KV=9310) ===", flush=True)
        print(f"  rope_hnd(Q) : {bench(lambda: torch.ops.scr3_op.rope_hnd(q_raw, pk0, nq, pe_cs_128, 0, 1e-6, q_scale)):.3f} ms", flush=True)
        print(f"  rope_hnd(K) : {bench(lambda: torch.ops.scr3_op.rope_hnd(k_raw, pk0, nk, pe_cs_128, 1, 1e-6, 1.0)):.3f} ms", flush=True)
        print(f"  v_q32       : {bench(lambda: torch.ops.scr3_op.v_q32(v_raw, pv0)):.3f} ms", flush=True)
        print(f"  res_1p(hr=0): {bench(lambda: torch.ops.scr3_op.res_1p(lx[0], lx[0], g1_v, sp1_1, 0, 1e-6)):.3f} ms", flush=True)
        print(f"  res_1p(hr=1): {bench(lambda: torch.ops.scr3_op.res_1p(lx[0], res_t, g1_v, sp1_2, 1, 1e-6)):.3f} ms", flush=True)

        # --- PART 3: Compiled pre_pipelined vs pre_pt ---
        opts = {"force_static_compile": True}
        def pre_pipelined(x, sp1, dummy_g, wq_, sq_, wk_, sk_, wv_, sv_, pk_, pv_, nq_, nk_, pecs):
            _, q_in, sc_ = torch.ops.scr3_op.res_1p(x[0], x[0], dummy_g, sp1, 0, 1e-6)
            sc2 = sc_.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(q_in, False, wq_, True, None, torch.bfloat16, sc2, sq_, None, False)
            qh_ = torch.ops.scr3_op.rope_hnd(qr, pk_, nq_, pecs, 0, 1e-6, q_scale)
            kr = torch.ops.hpu.fp8_gemm_v2(q_in, False, wk_, True, None, torch.bfloat16, sc2, sk_, None, False)
            kh_ = torch.ops.scr3_op.rope_hnd(kr, pk_, nk_, pecs, 1, 1e-6, 1.0)
            vr = torch.ops.hpu.fp8_gemm_v2(q_in, False, wv_, True, None, torch.bfloat16, sc2, sv_, None, False)
            vq_, vs_ = torch.ops.scr3_op.v_q32(vr, pv_)
            return qh_, kh_, vq_, vs_

        c_pre_pipe = torch.compile(pre_pipelined, backend="hpu_backend", dynamic=None, options=opts)
        t_pre_pipe = bench(lambda: c_pre_pipe(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        print(f"\n=== COMPILED PRE_PIPELINED (was 3.295 ms monolithic) ===", flush=True)
        print(f"  pre_pipe  : {t_pre_pipe:.3f} ms (x32={t_pre_pipe*32:.1f} ms)", flush=True)

        # --- PART 4: Compiled post A/B ---
        attn_t = (torch.randn((32, Q, 128), dtype=torch.bfloat16, device="hpu") * 50.0).contiguous()
        sum_t = (torch.rand((32, ((Q + 31)//32)*32), dtype=torch.float32, device="hpu") * 50.0 + 1.0).contiguous()

        def post_1p_pt(x, ao, vs_, sm_, g1, sp2, g2, wo_, so_, wgu_, sgu_, wout_, sout_):
            oq, os_ = torch.ops.scr3_op.hnd_q(ao, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo_, True, None, torch.bfloat16, os_.unsqueeze(-1), so_, None, False)
            mid, q2, s2 = torch.ops.scr3_op.res_1p(x[0], po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu_, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu_, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout_, True, None, torch.bfloat16, s3, sout_, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        def post_1p_s12(x, ao, vs_, sm_, g1, sp2, g2, wo_, so_, wgu_, sgu_, wout_, sout_):
            oq, os_ = torch.ops.scr3_op.hnd_q(ao, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo_, True, None, torch.bfloat16, os_.unsqueeze(-1), so_, None, False)
            mid, q2, s2 = torch.ops.scr3_op.res_1p(x[0], po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu_, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu_, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            q3, s3 = hpu_qwen35_tpc.silu_mul_quant(g_.contiguous(), u_.contiguous())
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout_, True, None, torch.bfloat16, s3, sout_, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        def post_pt_all(x, ao, vs_, sm_, g1, sc2, z, g2, wo_, so_, wgu_, sgu_, wout_, sout_):
            oq, os_ = torch.ops.scr3_op.hnd_q(ao, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo_, True, None, torch.bfloat16, os_.unsqueeze(-1), so_, None, False)
            mid = torch.addcmul(x, po.unsqueeze(0), g1)
            h2 = comfy.quant_ops.ck.adaln(mid, sc2, z, 1e-6)[0]
            s2 = h2.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q2 = torch.ops.hpu.cast_to_fp8_v2(h2, s2.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu_, True, None, torch.bfloat16, s2, sgu_, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout_, True, None, torch.bfloat16, s3, sout_, None, False)
            return torch.addcmul(mid[0], fo, g2).unsqueeze(0)

        c_post_1p_pt = torch.compile(post_1p_pt, backend="hpu_backend", dynamic=None, options=opts)
        c_post_1p_s12 = torch.compile(post_1p_s12, backend="hpu_backend", dynamic=None, options=opts)
        c_post_pt_all = torch.compile(post_pt_all, backend="hpu_backend", dynamic=None, options=opts)

        print("\n=== COMPILED POST A/B (was 5.077 ms in Screen 2) ===", flush=True)
        t_p1 = bench(lambda: c_post_1p_pt(lx, attn_t, vs, sum_t, g1_v, sp1_2, g2_v, wo, so, wgu, sgu, wout, sout))
        t_p2 = bench(lambda: c_post_1p_s12(lx, attn_t, vs, sum_t, g1_v, sp1_2, g2_v, wo, so, wgu, sgu, wout, sout))
        t_p3 = bench(lambda: c_post_pt_all(lx, attn_t, vs, sum_t, gate1[1], scale2[1], zero, g2_v, wo, so, wgu, sgu, wout, sout))
        print(f"  post_1p_pt  : {t_p1:.3f} ms (x32={t_p1*32:.1f} ms)", flush=True)
        print(f"  post_1p_s12 : {t_p2:.3f} ms (x32={t_p2*32:.1f} ms)", flush=True)
        print(f"  post_pt_all : {t_p3:.3f} ms (x32={t_p3*32:.1f} ms)", flush=True)

        # --- PART 5: qwen_expmax_fp8 Hybrid VLM + SRAM P placement tests! ---
        print("\n=== RMW FP8 EXPMAX: HYBRID VLM (k_pad=9728) + SRAM P PLACEMENT ===", flush=True)
        # Prepare both 2MP pos (KV=9310, kb=9728) and 2MP neg (KV=8607, kb=8704)
        k_pos, v_pos = kh, vq
        # Build neg K/V slice
        kv_neg, kb_neg = 8607, 8704
        k_neg = k_pos[:, :kb_neg].contiguous()
        v_neg = v_pos[:, :kb_neg].contiguous()
        stat_s = ((Q + 31) // 32) * 32
        out_b = torch.empty((32, Q, 128), dtype=torch.bfloat16, device="hpu")
        sum_b = torch.empty((32, stat_s), dtype=torch.float32, device="hpu")
        max_b = torch.empty((32, stat_s), dtype=torch.float32, device="hpu")

        # Exact FP64 ref on 64 queries for pos to verify hybrid VLM correctness!
        cb_q = F.rms_norm(q_raw.view(Q, 32, 128), (128,), nq, 1e-6)
        idx = torch.linspace(0, Q - 1, 64).long()
        q64 = (qh[:, idx].cpu().double() / q_scale)
        k64 = k_pos[:, :KV].cpu().double()
        v64 = (v_pos[:, :KV].cpu().double() * vs[:, 0].cpu().double().view(32, 1, 1))
        # Unpermute v_pos to verify exact reference:
        v_unp = vq256.cpu().view(32, kh.shape[1] // 256, 128, 2, 128).permute(0, 1, 3, 2, 4).reshape(32, kh.shape[1], 128)[:, :KV].double() * vs[:, 0].cpu().double().view(32, 1, 1)
        ref_pos = torch.matmul(torch.softmax(torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0), dim=-1), v_unp).float()

        cases = [
            ("pos_hbmP_hyb",   KV, 9728, 408, 4, 0, k_pos, v_pos),
            ("pos_1rmw16_hyb", KV, 9728, 264, 4, 1, k_pos, v_pos),
            ("pos_1rmw24_hyb", KV, 9728, 408, 4, 1, k_pos, v_pos),
            ("pos_2rmw_hyb",   KV, 9728, 408, 4, 2, k_pos, v_pos),
            ("neg_hbmP_1r",    kv_neg, kb_neg, 480, 4, 0, k_neg, v_neg),
            ("neg_1rmw16_1r",  kv_neg, kb_neg, 288, 4, 1, k_neg, v_neg),
            ("neg_1rmw24_1r",  kv_neg, kb_neg, 456, 4, 1, k_neg, v_neg),
            ("neg_2rmw_1r",    kv_neg, kb_neg, 480, 4, 2, k_neg, v_neg),
        ]
        best_pos_em, best_neg_em = 999.0, 999.0
        for label, vk_, kb_, tile_, gh_, pmode, kt, vt in cases:
            t0 = time.perf_counter()
            plan = rmw.build_scr3_plan(Q, kb_, kb_, vk_, gh_, tile_, 2, pmode, b"scr3_em_hyb", f"scr3_{label}".encode())
            ct = time.perf_counter() - t0
            if not plan:
                print(f"  {label:16s}: BUILD FAILED (pmode={pmode}, tile={tile_})", flush=True)
                continue
            ws_b = int(rmw.scr3_ws(plan))
            ws_t = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
            def run_once():
                _debug_eager_C.join_pending_pipeline_threads()
                strm = _compute_stream()
                ptrs = (C.c_uint64 * 6)(addr(qh), addr(kt), addr(vt), addr(out_b), addr(sum_b), addr(max_b))
                st = rmw.scr3_launch(plan, strm, ptrs, addr(ws_t), 32)
                if st != 0:
                    raise RuntimeError(f"launch failed st={st}")
            try:
                ms = bench(run_once, warmup=2, iters=10)
                acc_str = ""
                if label.startswith("pos_"):
                    got = (out_b[:, idx].cpu().float() * (vs[:, 0:1].cpu().float() / sum_b[:, idx].cpu().float()).unsqueeze(-1))
                    acc_str = f" rrmse={rrmse(got, ref_pos):.3f}%"
                    best_pos_em = min(best_pos_em, ms)
                else:
                    best_neg_em = min(best_neg_em, ms)
                print(f"  {label:16s}: {ms:6.3f} ms/L (x32={ms*32:5.1f} ms) compile={ct:.2f}s ws={ws_b/1048576:5.2f}MiB{acc_str}", flush=True)
            except Exception as e:
                print(f"  {label:16s}: EXEC FAILED ({e})", flush=True)
            rmw.scr3_destroy(plan)

        best_post = min(t_p1, t_p2, t_p3)
        tot_pos = (t_pre_pipe + best_pos_em + best_post) * 32
        tot_neg = (t_pre_pipe + best_neg_em + best_post) * 32
        print(f"\n>>> NEW ESTIMATED 32-LAYER FWD: pos={tot_pos:.1f} ms (base 553 ms), neg={tot_neg:.1f} ms (base 537 ms) <<<", flush=True)
        print(f">>> NEW ESTIMATED 8-STEP DIT (16 fwd + 0.25s step0): {(tot_pos + tot_neg)*8/1000 + 0.25:.2f} s (base 8.98 s) <<<", flush=True)


if __name__ == "__main__":
    if os.environ.get("SCR3_CHILD") != "1":
        klib, blib, hlib = build_all()
        env = os.environ.copy()
        env["SCR3_CHILD"] = "1"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"{klib}:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:/usr/lib/habanalabs/libtpc_kernels.so"
        subprocess.run([sys.executable, __file__, str(klib), str(blib), str(hlib)], env=env, check=True)
    else:
        run_screen(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
