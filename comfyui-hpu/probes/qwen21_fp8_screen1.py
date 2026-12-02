"""Screen 1 for Qwen-Image 2.1 FP8 DiT Phase-2 on Gaudi2:
1. Verify exact Gaudi2 TPC v_convert_bf16_to_f32_all_b lane mapping for zero-overhead interleaved RoPE.
2. Compile and asm-check qwen_expmax_fp8 variants (direct, 185-plain, 185-sym4; 16KiB single-read vs 0-VLM 2-pass).
3. Benchmark & accuracy-check RMW FP8 ExpMax Attention (single-block & multi-block K Flash-RMW) on real
   captured Qwen FP8 Layer 0, 15, 31 inputs across 2MP, 3MP, 4MP, 5MP.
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
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-fp8-2026-11-26"))

LANE_PROBE_C = r"""
void main(tensor x_in, tensor v1_out, tensor v2_out) {
    bfloat128 xb = v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, x_in);
    float128 f = v_convert_bf16_to_f32_all_b(xb, 0, (float128){0}, 1, 0);
    v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, v1_out, f.v1);
    v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, v2_out, f.v2);
}
"""

# Unified qwen_expmax_fp8 with compile-time mode macros:
#   MODE_DIRECT  : scores pre-scaled by 128*log2(e)/sqrt(128); d = m - x; max_to_ln = ln(2)/128
#   MODE_185     : scores pre-scaled by 128^-0.25 * sqrt(128*log2(e)/185); d = (m - x)*185; max_to_ln = 185*ln(2)/128
#   MODE_185_SYM4: same as MODE_185 + quadratic mantissa correction before FP8 cast
#   FORCE_2PASS  : disable 16 KiB single-read fast path to compare 0-VLM 2-pass head-to-head at k_pad <= 8704
EXPMAX_FP8_C = r"""
#ifndef FORCE_2PASS
__local__ bfloat128 row_vlm[64];
#endif

#if defined(MODE_DIRECT)
#define COMPUTE_E(M_CUR, X, E_OUT)                                                               \
    do {                                                                                         \
        bfloat128 _d = v_bf16_sub_b((M_CUR), (X), 0, (X), 1, 0);                                 \
        ushort128 _u = v_convert_bf16_to_u16_b(_d, SW_RHNE, (ushort128){0}, 1, 0);               \
        (E_OUT) = (bfloat128)v_u16_sub_b(c_bias_u16, _u, SW_SAT, _u, 1, 0);                      \
    } while (0)
#define MAX_TO_LN (0.00541521235f)
#elif defined(MODE_185)
#define COMPUTE_E(M_CUR, X, E_OUT)                                                               \
    do {                                                                                         \
        bfloat128 _d = v_bf16_mul_b(v_bf16_sub_b((M_CUR), (X), 0, (X), 1, 0), (bfloat)185.0f, 0, (X), 1, 0); \
        ushort128 _u = v_convert_bf16_to_u16_b(_d, SW_RHNE, (ushort128){0}, 1, 0);               \
        (E_OUT) = (bfloat128)v_u16_sub_b(c_bias_u16, _u, SW_SAT, _u, 1, 0);                      \
    } while (0)
#define MAX_TO_LN (1.0018142843f)
#elif defined(MODE_185_SYM4)
#define COMPUTE_E(M_CUR, X, E_OUT)                                                               \
    do {                                                                                         \
        bfloat128 _d = v_bf16_mul_b(v_bf16_sub_b((M_CUR), (X), 0, (X), 1, 0), (bfloat)185.0f, 0, (X), 1, 0); \
        ushort128 _u = v_convert_bf16_to_u16_b(_d, SW_RHNE, (ushort128){0}, 1, 0);               \
        ushort128 _eb = v_u16_sub_b(c_bias_u16, _u, SW_SAT, _u, 1, 0);                           \
        ushort128 _m = v_u16_and_b(_eb, (unsigned short)0x007f, 0, _eb, 1, 0);                   \
        bfloat128 _t = v_bf16_sub_b((bfloat128)v_u16_or_b(_m, (unsigned short)0x3f80, 0, _m, 1, 0), (bfloat)1.5f, 0, (X), 1, 0); \
        bfloat128 _q = v_bf16_mac_b(v_bf16_mul_b(_t, _t, 0, _t, 1, 0), (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        (E_OUT) = v_bf16_mul_b((bfloat128)_eb, _q, 0, _q, 1, 0);                                 \
    } while (0)
#define MAX_TO_LN (1.0018142843f)
#endif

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
    const float max_to_ln = MAX_TO_LN;

#ifndef FORCE_2PASS
    // Fast path 1: 16 KiB VLM double-row interleaved single-read (1536 <= k_pad <= 8704, k_pad % 512 == 0).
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
#endif

    // Fast path 2: 0-VLM 2-pass 4-vector unrolled (k_pad >= 512, k_pad % 512 == 0, valid_keys > k_pad - 512).
    if (k_pad >= 512 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512)) {
        const int n_body = k_pad - 512;
        const int rem512 = valid_keys - n_body;
        const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){0}, 1, 0);
        const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){0}, 1, 0);
        const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){0}, 1, 0);
        const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){0}, 1, 0);
        for (int r = r0; r < r1; ++r) {
            bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
            int5 c0 = {0, r, 0, 0, 0}, c1 = {128, r, 0, 0, 0}, c2 = {256, r, 0, 0, 0}, c3 = {384, r, 0, 0, 0};
            for (int c = 0; c < n_body; c += 512) {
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
            int5 l0 = {0, r, 0, 0, 0}, l1 = {128, r, 0, 0, 0}, l2 = {256, r, 0, 0, 0}, l3 = {384, r, 0, 0, 0};
            int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
            for (int c = 0; c < n_body; c += 512) {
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
            COMPUTE_E(m_cur, x0, e0);
            COMPUTE_E(m_cur, x1, e1);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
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

GLUE_CPP = r"""
#include <cstring>
#include <cstdint>
#include <tpc_kernel_lib_interface.h>

using namespace tpc_lib_api;

extern "C" {
extern const unsigned char lane_probe_start[], lane_probe_end[];
extern const unsigned char em_direct_start[], em_direct_end[];
extern const unsigned char em_185_start[], em_185_end[];
extern const unsigned char em_185_sym4_start[], em_185_sym4_end[];
extern const unsigned char em_185_2p_start[], em_185_2p_end[];
}

struct ExpParams { int32_t valid_keys; };

static const char* const kGuids[] = {
    "scr_lane_probe", "scr_em_direct", "scr_em_185", "scr_em_185_sym4", "scr_em_185_2p"
};
static constexpr uint32_t kNumGuids = 5;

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
    if (!std::strcmp(name, "scr_lane_probe")) {
        for (int i = 0; i < 2; ++i) {
            auto& g = out->outputTensors[i]->geometry;
            std::memset(&g, 0, sizeof(TensorGeometry));
            g.dims = 1; g.dataType = DATA_F32; g.maxSizes[0] = g.minSizes[0] = 64;
        }
        return GLUE_SUCCESS;
    }
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry;
    o0 = sg; o0.dataType = DATA_F8_143;
    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensors[oi]->geometry;
        std::memset(&ox, 0, sizeof(TensorGeometry));
        ox.dims = 1; ox.dataType = DATA_F32;
        ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* n = p->guid.name;
    if (!std::strcmp(n, "scr_lane_probe")) {
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 1;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        std::memset(&out->inputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[0].allRequired = 1;
        for (int i = 0; i < 2; ++i) {
            std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->outputTensorAccessPattern[i].allRequired = 1;
            out->outputTensorAccessPattern[i].noRmwAccess = 1;
        }
        out->kernel.paramsNr = 0;
        return copy_elf(out, lane_probe_start, lane_probe_end);
    }
    const unsigned char *bs = nullptr, *be = nullptr;
    if (!std::strcmp(n, "scr_em_direct")) { bs = em_direct_start; be = em_direct_end; }
    else if (!std::strcmp(n, "scr_em_185")) { bs = em_185_start; be = em_185_end; }
    else if (!std::strcmp(n, "scr_em_185_sym4")) { bs = em_185_sym4_start; be = em_185_sym4_end; }
    else if (!std::strcmp(n, "scr_em_185_2p")) { bs = em_185_2p_start; be = em_185_2p_end; }
    else return GLUE_NODE_NOT_FOUND;

    const auto* prm = static_cast<const ExpParams*>(p->nodeParams.nodeParams);
    uint64_t k_pad = p->inputTensors[0].geometry.maxSizes[0];
    uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = rows;
    out->auxiliaryTensorNr = 0;
    out->preferredSplitDim = 0;
    auto& ia = out->inputTensorAccessPattern[0];
    std::memset(&ia, 0, sizeof(TensorAccessPattern));
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o0 = out->outputTensorAccessPattern[0];
    std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.noRmwAccess = 1; o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensorAccessPattern[oi];
        std::memset(&ox, 0, sizeof(TensorAccessPattern));
        ox.noRmwAccess = 1; ox.fullyWritten = 1;
        ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    return copy_elf(out, bs, be);
}
}
"""

RUNNER_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Binding { std::string name; unsigned buf; uint64_t off; uint64_t id=0; unsigned dims; uint64_t sz[3]; };
struct ExpParams { int32_t valid_keys; };

struct Plan {
    synGraphHandle graph=nullptr;
    synRecipeHandle recipe=nullptr;
    std::vector<synSectionHandle> secs;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> linfo;
    uint64_t ws=0;
    unsigned gh=1;
    uint64_t strides[6]={};
    ~Plan(){
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s: secs) synSectionDestroy(s);
    }
};

static void ck(synStatus st, const char* m) { if (st != synSuccess) throw std::runtime_error(std::string(m)+":"+std::to_string(st)); }
static synSectionHandle mksec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s=nullptr; ck(synSectionCreate(&s,0,p.graph),"sec");
    p.secs.push_back(s); ck(synSectionSetPersistent(s,pers),"pers");
    if (rmw) ck(synSectionSetRMW(s,true),"rmw");
    return s;
}
static synTensor mkt(Plan& p, const std::string& name, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t=nullptr; ck(synTensorHandleCreate(&t,p.graph,DATA_TENSOR,name.c_str()),"t");
    synTensorGeometry g{}; g.dims=d; g.sizes[0]=s0; g.sizes[1]=s1; g.sizes[2]=s2;
    ck(synTensorSetGeometry(t,&g,synGeometryMaxSizes),"g");
    ck(synTensorSetDeviceDataType(t,dt),"dt");
    if (sec) ck(synTensorAssignToSection(t,sec,off),"a");
    return t;
}
static synTensor mkp(Plan& p, const std::string& name, unsigned buf, uint64_t off, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mkt(p,name,d,s0,s1,s2,dt,sec,off);
    p.bindings.push_back(Binding{name,buf,off,0,d,{s0,s1,s2}});
    return t;
}

extern "C" void* build_lane_probe() {
    try {
        auto p = std::make_unique<Plan>();
        ck(synGraphCreate(&p->graph, synDeviceGaudi2), "gc");
        auto s0 = mksec(*p,true,false), s1 = mksec(*p,true,false), s2 = mksec(*p,true,false);
        auto tin = mkp(*p,"x",0,0,1,128,1,1,syn_type_bf16,s0);
        auto tv1 = mkp(*p,"v1",1,0,1,64,1,1,syn_type_float,s1);
        auto tv2 = mkp(*p,"v2",2,0,1,64,1,1,syn_type_float,s2);
        synTensor outs[] = {tv1, tv2};
        ck(synNodeCreate(p->graph, &tin, outs, 1, 2, nullptr, 0, "scr_lane_probe", "lp", nullptr, nullptr), "lp");
        ck(synGraphCompile(&p->recipe, p->graph, "scr_lane_probe", nullptr), "comp");
        ck(synWorkspaceGetSize(&p->ws, p->recipe), "ws");
        std::vector<const char*> nm; std::vector<uint64_t> ids(3);
        for (auto& b: p->bindings) nm.push_back(b.name.c_str());
        ck(synTensorRetrieveIds(p->recipe, nm.data(), ids.data(), 3), "ids");
        p->linfo.resize(3);
        for (size_t i=0;i<3;++i){ p->bindings[i].id=ids[i]; p->linfo[i]={}; p->linfo[i].tensorName=p->bindings[i].name.c_str(); p->linfo[i].tensorId=ids[i]; p->linfo[i].tensorType=DATA_TENSOR; p->linfo[i].tensorSize[0]=p->bindings[i].sz[0]; }
        return p.release();
    } catch (...) { return nullptr; }
}

extern "C" void* build_fp8_em_plan(unsigned queries, unsigned keys, unsigned k_stride, unsigned valid_keys,
                                   unsigned gh, unsigned tile, unsigned slots, unsigned p_slots,
                                   const char* kernel_name, const char* rname) {
    try {
        const uint64_t sb = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * sb > 16ULL * 1024ULL * 1024ULL) return nullptr;
        const uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;
        auto p = std::make_unique<Plan>();
        p->gh = gh;
        p->strides[0] = (uint64_t)queries * 128 * 2;
        p->strides[1] = (uint64_t)k_stride * 128 * 2;
        p->strides[2] = (uint64_t)k_stride * 128 * 1;
        p->strides[3] = (uint64_t)queries * 128 * 2;
        p->strides[4] = stat_stride;
        p->strides[5] = stat_stride;

        ck(synGraphCreate(&p->graph, synDeviceGaudi2), "gc");
        std::vector<synSectionHandle> io;
        for (int i=0;i<6;++i) io.push_back(mksec(*p,true,false));
        synSectionHandle rmw_s = mksec(*p,false,true);
        std::vector<synSectionHandle> psecs;
        for (unsigned k=0;k<p_slots;++k) psecs.push_back(mksec(*p,false,false));

        const unsigned tph = (queries + tile - 1) / tile;
        const unsigned nops = gh * tph;
        unsigned ax1 = 1, ax0 = 0;

        auto q_full = mkp(*p,"q",0,0,2,128,queries*gh,1,syn_type_bf16,io[0]);
        auto o_full = mkp(*p,"o",3,0,2,128,queries*gh,1,syn_type_bf16,io[3]);
        std::vector<synTensor> kh(gh), vh(gh), sh(gh), mh(gh);
        for (unsigned h=0; h<gh; ++h) {
            kh[h] = mkp(*p,"kh"+std::to_string(h),1,h*p->strides[1],2,128,keys,1,syn_type_bf16,io[1]);
            vh[h] = mkp(*p,"vh"+std::to_string(h),2,h*p->strides[2],2,128,keys,1,syn_type_fp8_143,io[2]);
            sh[h] = mkp(*p,"sh"+std::to_string(h),4,h*stat_stride,1,queries,1,1,syn_type_float,io[4]);
            mh[h] = mkp(*p,"mh"+std::to_string(h),5,h*stat_stride,1,queries,1,1,syn_type_float,io[5]);
        }

        std::vector<synTensor> qt(nops), ot(nops), st(nops), mt(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op=0;
        for (unsigned h=0; h<gh; ++h) {
            for (unsigned start=0; start<queries; start+=tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                std::string sf = std::to_string(op);
                qt[op] = mkt(*p,"q"+sf,2,128,rows,1,syn_type_bf16,nullptr,0);
                ot[op] = mkt(*p,"o"+sf,2,128,rows,1,syn_type_bf16,nullptr,0);
                st[op] = (tph==1) ? sh[h] : mkt(*p,"su"+sf,1,rows,1,1,syn_type_float,nullptr,0);
                mt[op] = (tph==1) ? mh[h] : mkt(*p,"ma"+sf,1,rows,1,1,syn_type_float,nullptr,0);
                oh[op]=h; orows[op]=rows;
            }
        }
        if (nops == 1) { qt[0]=q_full; ot[0]=o_full; }
        else {
            ck(synNodeCreate(p->graph,&q_full,qt.data(),1,nops,&ax1,sizeof(ax1),"split","sq",nullptr,nullptr),"sq");
            ck(synNodeCreate(p->graph,ot.data(),&o_full,nops,1,&ax1,sizeof(ax1),"concat","co",nullptr,nullptr),"co");
            if (tph > 1) {
                for (unsigned h=0; h<gh; ++h) {
                    ck(synNodeCreate(p->graph,&st[h*tph],&sh[h],tph,1,&ax0,sizeof(ax0),"concat",("cs"+std::to_string(h)).c_str(),nullptr,nullptr),"cs");
                    ck(synNodeCreate(p->graph,&mt[h*tph],&mh[h],tph,1,&ax0,sizeof(ax0),"concat",("cm"+std::to_string(h)).c_str(),nullptr,nullptr),"cm");
                }
            }
        }
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i=0;i<nops;++i) {
            std::string sf = std::to_string(i);
            s_t[i] = mkt(*p,"s"+sf,2,keys,orows[i],1,syn_type_bf16,rmw_s,(i%slots)*sb);
            p_t[i] = mkt(*p,"p"+sf,2,keys,orows[i],1,syn_type_fp8_143,psecs[i%p_slots],0);
        }
        synGEMMParams qkp(false,true), avp(false,false);
        ExpParams ep{static_cast<int32_t>(valid_keys)};
        std::vector<synNodeId> qkid(nops), emid(nops), avid(nops);
        auto emit_qk = [&](unsigned i){
            synTensor in[]={qt[i],kh[oh[i]]};
            ck(synNodeCreateWithId(p->graph,in,&s_t[i],2,1,&qkp,sizeof(qkp),"gemm",("qk"+std::to_string(i)).c_str(),&qkid[i],nullptr,nullptr),"qk");
        };
        auto emit_sp = [&](unsigned i){
            synTensor eo[]={p_t[i],st[i],mt[i]};
            ck(synNodeCreateWithId(p->graph,&s_t[i],eo,1,3,&ep,sizeof(ep),kernel_name,("em"+std::to_string(i)).c_str(),&emid[i],nullptr,nullptr),"em");
            synTensor ai[]={p_t[i],vh[oh[i]]};
            ck(synNodeCreateWithId(p->graph,ai,&ot[i],2,1,&avp,sizeof(avp),"gemm",("av"+std::to_string(i)).c_str(),&avid[i],nullptr,nullptr),"av");
        };
        if (slots >= 2 && nops >= 2) {
            emit_qk(0);
            for (unsigned i=1;i<nops;++i){ emit_qk(i); emit_sp(i-1); }
            emit_sp(nops-1);
        } else {
            for (unsigned i=0;i<nops;++i){ emit_qk(i); emit_sp(i); }
        }
        for (unsigned i=0;i<nops;++i){
            if (i>=slots) ck(synNodeDependencySet(p->graph,&avid[i-slots],&qkid[i],1,1),"sr");
            if (slots>=2 && i>=1){
                ck(synNodeDependencySet(p->graph,&qkid[i-1],&qkid[i],1,1),"qo");
                ck(synNodeDependencySet(p->graph,&qkid[i],&avid[i-1],1,1),"qa");
                ck(synNodeDependencySet(p->graph,&avid[i-1],&avid[i],1,1),"ao");
            }
        }
        ck(synGraphCompile(&p->recipe, p->graph, rname, nullptr), "comp");
        ck(synWorkspaceGetSize(&p->ws, p->recipe), "ws");
        std::vector<const char*> nm; std::vector<uint64_t> ids(p->bindings.size());
        for (auto& b: p->bindings) nm.push_back(b.name.c_str());
        ck(synTensorRetrieveIds(p->recipe, nm.data(), ids.data(), ids.size()), "ids");
        p->linfo.resize(p->bindings.size());
        for (size_t i=0;i<p->bindings.size();++i){
            p->bindings[i].id=ids[i];
            synLaunchTensorInfo info{};
            info.tensorName=p->bindings[i].name.c_str(); info.tensorId=ids[i]; info.tensorType=DATA_TENSOR;
            for (unsigned d=0;d<p->bindings[i].dims;++d) info.tensorSize[d]=p->bindings[i].sz[d];
            p->linfo[i]=info;
        }
        return p.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "build_fp8_em_plan failed: %s\n", e.what());
        return nullptr;
    }
}

extern "C" uint64_t plan_ws(void* h) { return static_cast<Plan*>(h)->ws; }
extern "C" int launch_plan(void* h, void* stream, const uint64_t* base, uint64_t ws, unsigned total_heads) {
    auto& p = *static_cast<Plan*>(h);
    size_t n = p.bindings.size();
    auto* info = p.linfo.data();
    for (unsigned hd=0; hd<total_heads; hd+=p.gh) {
        for (size_t i=0;i<n;++i) {
            auto& b = p.bindings[i];
            info[i].pTensorAddress = base[b.buf] + b.off + (uint64_t)hd * p.strides[b.buf];
        }
        synStatus st = synLaunch(static_cast<synStreamHandle>(stream), info, n, ws, p.recipe, 0);
        if (st != synSuccess) return int(st);
    }
    return 0;
}
extern "C" void destroy_plan(void* h) { delete static_cast<Plan*>(h); }
"""


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "lane_probe.c").write_text(LANE_PROBE_C)
    (BUILD_DIR / "expmax.c").write_text(EXPMAX_FP8_C)
    (BUILD_DIR / "glue.cpp").write_text(GLUE_CPP)
    (BUILD_DIR / "runner.cpp").write_text(RUNNER_CPP)

    tpc = "/opt/habanalabs/bin/tpc-clang"
    if not os.path.isfile(tpc):
        tpc = "tpc-clang"
    specs = [
        ("lane_probe", "lane_probe.c", []),
        ("em_direct", "expmax.c", ["-DMODE_DIRECT"]),
        ("em_185", "expmax.c", ["-DMODE_185"]),
        ("em_185_sym4", "expmax.c", ["-DMODE_185_SYM4"]),
        ("em_185_2p", "expmax.c", ["-DMODE_185", "-DFORCE_2PASS"]),
    ]
    asm_stats = {}
    blobs = [".section .rodata"]
    for sym, src, defs in specs:
        obj = BUILD_DIR / f"{sym}.o"
        asm = BUILD_DIR / f"{sym}.s"
        subprocess.run([tpc, "-march=gaudi2", "-O2", *defs, "-c", str(BUILD_DIR / src), "-o", str(obj)], check=True)
        subprocess.run([tpc, "-march=gaudi2", "-O2", *defs, "-S", str(BUILD_DIR / src), "-o", str(asm)], check=True)
        s_txt = asm.read_text()
        st_lv = sum(1 for ln in s_txt.splitlines() if "st_l_v" in ln)
        ld_lv = sum(1 for ln in s_txt.splitlines() if "ld_l_v" in ln)
        asm_stats[sym] = {"st_l_v": st_lv, "ld_l_v": ld_lv}
        blobs.extend([f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{obj}"', f"{sym}_end:"])
    blobs.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(blobs))
    subprocess.run(["g++", "-fPIC", "-c", str(BUILD_DIR / "blobs.S"), "-o", str(BUILD_DIR / "blobs.o")], check=True)
    klib = BUILD_DIR / "libscr1_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs",
                    str(BUILD_DIR / "glue.cpp"), str(BUILD_DIR / "blobs.o"), "-o", str(klib)], check=True)
    rlib = BUILD_DIR / "libscr1_run.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                    str(BUILD_DIR / "runner.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(rlib)], check=True)
    print("Built Screen 1 libs. ASM VLM stats:", json.dumps(asm_stats), flush=True)
    return klib, rlib


def permute_v_all_lanes_cpu(v_fp8):
    # v_fp8: [H, k_pad, 128] uint8 (fp8 bytes), k_pad % 256 == 0
    # Matches all_lanes 256-elem interleave: block of 256 rows -> (lo=0..127, hi=128..255) interleaved as [lo0, hi0, lo1, hi1...]
    H, K, D = v_fp8.shape
    v = v_fp8.view(H, K // 256, 2, 128, D)
    return v.permute(0, 1, 3, 2, 4).reshape(H, K, D).contiguous()


def run_screen(klib: Path, rlib: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    import comfy.sd
    import comfy.model_management
    from comfy.ldm.qwen_image21 import hpu as q21_hpu

    lib = C.CDLL(str(rlib))
    lib.build_lane_probe.restype = C.c_void_p
    lib.build_fp8_em_plan.argtypes = [C.c_uint]*8 + [C.c_char_p, C.c_char_p]
    lib.build_fp8_em_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]; lib.plan_ws.restype = C.c_uint64
    lib.launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    lib.launch_plan.restype = C.c_int
    lib.destroy_plan.argtypes = [C.c_void_p]

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()

    # 1. Verify v_convert_bf16_to_f32_all_b exact lane permutation!
    lp = lib.build_lane_probe()
    assert lp, "lane probe build failed"
    xin = torch.arange(128, dtype=torch.bfloat16, device="hpu")
    v1 = torch.empty(64, dtype=torch.float32, device="hpu")
    v2 = torch.empty(64, dtype=torch.float32, device="hpu")
    ws0 = torch.empty(max(256, int(lib.plan_ws(lp))), dtype=torch.uint8, device="hpu")
    _debug_eager_C.join_pending_pipeline_threads()
    ptrs0 = (C.c_uint64 * 6)(addr(xin), addr(v1), addr(v2), 0, 0, 0)
    assert lib.launch_plan(lp, _compute_stream(), ptrs0, addr(ws0), 1) == 0
    torch.hpu.synchronize()
    v1_l = [int(x) for x in v1.cpu().tolist()]
    v2_l = [int(x) for x in v2.cpu().tolist()]
    print("=== v_convert_bf16_to_f32_all_b LANE MAPPING ===")
    print("v1:", v1_l)
    print("v2:", v2_l)
    print("v2 - v1:", [b - a for a, b in zip(v1_l, v2_l)])
    lib.destroy_plan(lp)

    # 2. Extract real Q, K, V from captured Layer 0, 15, 31 on 2MP pos (KV=9310) & 2MP neg (synthetic/sliced KV=8607)
    workload = json.loads((AUDIT_DIR / "workload.json").read_text())
    snaps2 = torch.load(AUDIT_DIR / "snapshots_2mp.pt", map_location="cpu", weights_only=False)
    model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model

    real_qkv = {}
    with torch.inference_mode():
        for bi in (0, 15, 31):
            cb = snaps2["pos_layers"][bi]
            blk = dm.transformer_blocks[bi]
            lx = cb["x"].to("hpu")
            lmod = tuple((m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu") for m in cb["mod"])
            lpe = cb["pe"].to("hpu")
            lpk = cb["pk"].to("hpu")
            lpv = cb["pv"].to("hpu")
            # Run exact attention Q,K,V prep in BF16/FP8 linear
            scale1, _, _, _, zero = lmod
            h = comfy.quant_ops.ck.adaln(lx, scale1[1], zero, blk.img_norm1.eps)
            q = blk.attn.norm_q(blk.attn.to_q(h).view(1, -1, 32, 128))
            k = blk.attn.norm_k(blk.attn.to_k(h).view(1, -1, 32, 128))
            v = blk.attn.to_v(h).view(1, -1, 32, 128)
            cos, sin = q21_hpu.pack_pe_cs(lpe)
            q = torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1).to(torch.bfloat16)
            k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(torch.bfloat16)
            qh = q[0].transpose(0, 1).contiguous()
            kh = torch.cat((lpk[0], k[0]), dim=0).transpose(0, 1).contiguous()
            vh = torch.cat((lpv[0], v[0]), dim=0).transpose(0, 1).contiguous()
            # Exact BF16 SDPA reference on HPU + FP64 slice on CPU
            sdpa_ref = torch.nn.functional.scaled_dot_product_attention(
                qh.unsqueeze(0), kh.unsqueeze(0), vh.unsqueeze(0)
            )[0].cpu().float()
            idx = torch.linspace(0, qh.shape[1] - 1, 64).long()
            q64 = qh[:, idx].cpu().double()
            k64 = kh.cpu().double()
            v64 = vh.cpu().double()
            fp64_ref = torch.matmul(torch.softmax(torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0), dim=-1), v64).float()
            real_qkv[bi] = {"q": qh.cpu(), "k": kh.cpu(), "v": vh.cpu(), "sdpa_ref": sdpa_ref, "fp64_ref": fp64_ref, "idx": idx}
            sdpa_err = (sdpa_ref[:, idx] - fp64_ref).norm() / fp64_ref.norm()
            print(f"[Real L{bi} 2MP pos Q={qh.shape[1]} KV={kh.shape[1]}] BF16-SDPA vs FP64 RRMSE={sdpa_err.item()*100:.3f}%", flush=True)

    del model, dm
    comfy.model_management.unload_all_models()
    comfy.model_management.soft_empty_cache()
    torch.hpu.synchronize()

    # Helper to prepare inputs for FP8 expmax kernel
    def prep_inputs(q_cpu, k_cpu, v_cpu, mode, max_k_blk=10240):
        H, Q, D = q_cpu.shape
        KV = k_cpu.shape[1]
        num_blocks = max(1, (KV + max_k_blk - 1) // max_k_blk)
        k_blk = (((KV + num_blocks - 1) // num_blocks + 511) // 512) * 512
        blocks = []
        off = 0
        for _ in range(num_blocks):
            if off >= KV: break
            end = min(KV, off + k_blk)
            vb = end - off
            kb_pad = max(512, ((vb + 511) // 512) * 512)
            blocks.append((off, vb, kb_pad))
            off += kb_pad
        total_k_pad = off
        pad = total_k_pad - KV
        if mode == "direct":
            qs = (128.0 * math.log2(math.e)) / math.sqrt(128.0)
            ks = 1.0
        else:
            qs = ks = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)
        qh = (q_cpu.float() * qs).to(torch.bfloat16).to("hpu").contiguous()
        k_full = torch.cat((k_cpu, torch.zeros((H, pad, D), dtype=torch.bfloat16)), dim=1) if pad else k_cpu
        kh = (k_full.float() * ks).to(torch.bfloat16).to("hpu").contiguous()
        # Per-head V FP8 quant + all_lanes 256-row permute
        v_full = torch.cat((v_cpu, torch.zeros((H, pad, D), dtype=torch.bfloat16)), dim=1) if pad else v_cpu
        v_scale = v_cpu.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
        vq_lin = (v_full.float() / v_scale).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        vq_perm = permute_v_all_lanes_cpu(vq_lin.view(torch.uint8)).view(torch.float8_e4m3fn).to("hpu").contiguous()
        return qh, kh, vq_perm, v_scale.to("hpu"), total_k_pad, blocks

    def run_multi_block(qh, kh, vq, v_scale, kv_len, blocks, total_k_pad, kernel_name, gh, p_slots=4, tile_step=24):
        H, Q, _ = qh.shape
        plans = []
        t_comp = 0.0
        max_ws = 256
        for off, vb, kb_pad in blocks:
            max_tile = (16 * 1024 * 1024) // (2 * kb_pad * 2)
            tile = min(512, Q) if max_tile >= 512 else min((max_tile // tile_step) * tile_step, Q)
            while tile > tile_step and 2 * (((kb_pad * tile * 2) + 255) & ~255) > 16 * 1024 * 1024:
                tile -= tile_step
            tc0 = time.perf_counter()
            pl = lib.build_fp8_em_plan(Q, kb_pad, total_k_pad, vb, gh, tile, 2, p_slots,
                                       kernel_name.encode(), f"{kernel_name}_q{Q}_k{kb_pad}_g{gh}_t{tile}".encode())
            t_comp += time.perf_counter() - tc0
            assert pl, f"plan build failed: Q={Q} kb={kb_pad} gh={gh} tile={tile}"
            max_ws = max(max_ws, int(lib.plan_ws(pl)))
            plans.append((pl, off, tile, kb_pad))
        ws = torch.empty(max_ws, dtype=torch.uint8, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        outs_b = [torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu") for _ in plans]
        sums_b = [torch.empty((H, stat_s), dtype=torch.float32, device="hpu") for _ in plans]
        maxs_b = [torch.empty((H, stat_s), dtype=torch.float32, device="hpu") for _ in plans]

        def exec_once():
            _debug_eager_C.join_pending_pipeline_threads()
            st = _compute_stream()
            bq, bk, bv, bws = addr(qh), addr(kh), addr(vq), addr(ws)
            for idx_b, (pl, off, _, _) in enumerate(plans):
                ptrs = (C.c_uint64 * 6)(bq, bk + off * 128 * 2, bv + off * 128 * 1,
                                        addr(outs_b[idx_b]), addr(sums_b[idx_b]), addr(maxs_b[idx_b]))
                rc = lib.launch_plan(pl, st, ptrs, bws, H)
                assert rc == 0, f"launch failed {rc}"

        for _ in range(3): exec_once()
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            exec_once()
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med_ms = statistics.median(ts)

        # Compute final normalized output on CPU FP32 for exact accuracy measurement
        if len(plans) == 1:
            final = (outs_b[0].cpu().float() * v_scale.cpu().float()) / sums_b[0][:, :Q].cpu().float().clamp_min(1e-12).unsqueeze(-1)
        else:
            o_acc = outs_b[0].cpu().float()
            s_acc = sums_b[0][:, :Q].cpu().float()
            m_acc = maxs_b[0][:, :Q].cpu().float()
            for bi in range(1, len(plans)):
                ob = outs_b[bi].cpu().float()
                sb = sums_b[bi][:, :Q].cpu().float()
                mb = maxs_b[bi][:, :Q].cpu().float()
                mm = torch.maximum(m_acc, mb)
                w0 = torch.exp(m_acc - mm)
                w1 = torch.exp(mb - mm)
                o_acc = o_acc * w0.unsqueeze(-1) + ob * w1.unsqueeze(-1)
                s_acc = s_acc * w0 + sb * w1
                m_acc = mm
            final = (o_acc * v_scale.cpu().float()) / s_acc.clamp_min(1e-12).unsqueeze(-1)

        for pl, _, _, _ in plans:
            lib.destroy_plan(pl)
        return med_ms, t_comp, max_ws, [t for _, _, t, _ in plans], final

    print("\n=== ACCURACY & SPEED ON REAL L0 / L15 / L31 (2MP pos KV=9310 & 2MP neg slice KV=8607) ===", flush=True)
    for kv_tag, kv_slice in (("pos_9310", 9310), ("neg_8607", 8607)):
        for mode, kname, max_kb in [
            ("direct", "scr_em_direct", 10240),
            ("185", "scr_em_185", 10240),
            ("185", "scr_em_185_2p", 10240),
            ("185_sym4", "scr_em_185_sym4", 10240),
            ("185", "scr_em_185", 8704),
        ]:
            if kv_slice == 8607 and max_kb == 8704:
                continue
            errs_fp64 = []
            errs_sdpa = []
            ms_list = []
            for bi in (0, 15, 31):
                q_c = real_qkv[bi]["q"]
                k_c = real_qkv[bi]["k"][:, :kv_slice]
                v_c = real_qkv[bi]["v"][:, :kv_slice]
                qh, kh, vq, vs, tkp, blks = prep_inputs(q_c, k_c, v_c, mode, max_k_blk=max_kb)
                ms, t_comp, ws_b, tiles, out_f = run_multi_block(qh, kh, vq, vs, kv_slice, blks, tkp, kname, gh=4, p_slots=4)
                ms_list.append(ms)
                if kv_slice == 9310:
                    idx = real_qkv[bi]["idx"]
                    r64 = (out_f[:, idx] - real_qkv[bi]["fp64_ref"]).norm() / real_qkv[bi]["fp64_ref"].norm()
                    rsd = (out_f - real_qkv[bi]["sdpa_ref"]).norm() / real_qkv[bi]["sdpa_ref"].norm()
                    errs_fp64.append(f"L{bi}:{r64.item()*100:.2f}%")
                    errs_sdpa.append(f"L{bi}:{rsd.item()*100:.2f}%")
            print(f"[{kv_tag}] {kname:15s} max_kb={max_kb:5d} bk={len(blks)} tiles={tiles} ws={ws_b/1048576:.2f}MiB "
                  f"ms={statistics.median(ms_list):.3f} (x32={statistics.median(ms_list)*32:.1f}ms) comp={t_comp:.2f}s "
                  f"vs_fp64={errs_fp64} vs_sdpa={errs_sdpa}", flush=True)

    print("\n=== MULTI-RESOLUTION & GROUP_HEADS SWEEP (scr_em_185) ===", flush=True)
    for rname, Q, KV, max_kb in [
        ("1MP_pos", 4096, 5246, 10240),
        ("2MP_neg", 8160, 8607, 10240),
        ("2MP_pos", 8160, 9310, 10240),
        ("3MP_pos", 12284, 13434, 10240),
        ("4MP_pos", 16320, 17470, 10240),
        ("4MP_pos_8704", 16320, 17470, 8704),
        ("5MP_pos", 20437, 21587, 10240),
    ]:
        g = torch.Generator().manual_seed(42)
        qc = (torch.randn((32, Q, 128), generator=g, dtype=torch.bfloat16) * 0.5)
        kc = (torch.randn((32, KV, 128), generator=g, dtype=torch.bfloat16) * 0.5)
        vc = (torch.randn((32, KV, 128), generator=g, dtype=torch.bfloat16) * 0.5)
        qh, kh, vq, vs, tkp, blks = prep_inputs(qc, kc, vc, "185", max_k_blk=max_kb)
        for gh in (4, 2, 1):
            if Q >= 16320 and gh == 4:
                continue
            ms, t_comp, ws_b, tiles, _ = run_multi_block(qh, kh, vq, vs, KV, blks, tkp, "scr_em_185", gh=gh, p_slots=4)
            print(f"[{rname:12s}] gh={gh} bk={len(blks)} tiles={tiles} ws={ws_b/1048576:.2f}MiB "
                  f"ms={ms:.3f} (x32={ms*32:.1f}ms) comp={t_comp:.2f}s", flush=True)


if __name__ == "__main__":
    if os.environ.get("SCR1_CHILD") != "1":
        klib, rlib = build_all()
        env = os.environ.copy()
        env["SCR1_CHILD"] = "1"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"{klib}:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:/usr/lib/habanalabs/libtpc_kernels.so"
        subprocess.run([sys.executable, __file__, str(klib), str(rlib)], env=env, check=True)
    else:
        run_screen(Path(sys.argv[1]), Path(sys.argv[2]))
