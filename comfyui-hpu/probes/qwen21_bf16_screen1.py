"""Screen 1 for Qwen-Image 2.1 BF16 on Gaudi2:
Custom 16 KiB small-VLM BF16 expmax TPC-C kernel + RMW SRAM attention topologies
across 2MP (Q=8160, KV=9310), 3MP (Q=12284, KV=13434), 4MP (Q=16320, KV=17470), and 5MP (Q=20437, KV=21587).

Compares:
  - Baseline PyTorch compiled BF16 SDPA (from Qwen-Image 2.1 model.py)
  - Topo A: Single-block RMW in-place (S and P share single <=16 MiB rmw_s via inputReusabilityBinding, ws=256B)
  - Topo B: Single-block RMW (rmw_s <=16 MiB) + psec[0..3] non-RMW P sections
  - Topo C: Multi-block K Flash-RMW (B_k blocks with K_blk <= 8704 single-read 16 KiB VLM + tile=480 + online softmax merge)
Also compares expmax accuracy (u16_sat_quad vs u16_sat_plain) against exact FP64 and BF16 SDPA on real captured L0/L15 inputs.
"""
import ctypes as C
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-2026-11-23"))
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-bf16-2026-11-23"))

TPC_KERNEL_C = r"""
// Custom 16 KiB small-VLM pure-BF16 expmax kernel for Gaudi2 RMW SRAM Attention.
//
// Inputs:
//   s_in       : [k_pad, rows] BF16 (scores = (Q*sc) @ (K*sc)^T, standard scale * sqrt(184.664965/185.0))
// Outputs:
//   p_out      : [k_pad, rows] BF16 (unnormalized exp(s - max), exact 0.0 on padded cols >= valid_keys)
//   sum_out    : [rows] FP32 (row-wise sum of p_out)
//   max_out    : [rows] FP32 (row-wise max of s_in, used for multi-block K online Flash-RMW merge)
//
// Precision:
//   d = m_cur - x (BF16, full 7-bit precision near 0)
//   d_scaled = d * 185.0f (exact 128*log2(e) when Q,K include sqrt(184.664965/185.0) = 0.9990941)
//   u = round_to_u16(d_scaled)
//   e = (bfloat128)u16_sat_sub(16256, u)   // 16256 = 0x3f80 = 1.0 in BF16; masked -inf -> u=65535 -> e=0.0
//   If quad_corr != 0:
//     r1 = ((e_bits & 0x007f) | 0x3f80)    // 1 + m/128 in [1, 2)
//     t  = r1 - 1.5f
//     e  = e * ((0.226979f * t + 0.010501f) * t + 0.942337f)  // <= 1 BF16 ULP error (~0.21% mean)
//
// Fast path 1 (single-read 16 KiB VLM double-row interleaved):
//   1536 <= k_pad <= 8704, k_pad % 512 == 0, valid_keys > k_pad - 512, r1 - r0 >= 2
//   Safe for IN-PLACE (p_out == s_in) because row r writes p_out[r] while prefetching s_in[r+1]!
// Fast path 2 (2-pass SRAM read, 4-vector unrolled, zero inner-loop branches):
//   k_pad >= 512, k_pad % 512 == 0, valid_keys > k_pad - 512, any k_pad (9728, 13824, 17920, 22016...)
//   Safe for IN-PLACE (p_out == s_in) because Pass 1 finishes reading row r before Pass 2 writes row r!
// General fallback: arbitrary k_pad >= 128 (k_pad % 128 == 0).

__local__ bfloat128 row_vlm[48];

#define EXPMAX_BF16_4_QUAD(INC_P)                                                                    \
    do {                                                                                             \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0), (bfloat)185.0f, 0, x0, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0), (bfloat)185.0f, 0, x1, 1, 0); \
        bfloat128 d2 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0), (bfloat)185.0f, 0, x2, 1, 0); \
        bfloat128 d3 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0), (bfloat)185.0f, 0, x3, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                               \
        ushort128 eb1 = v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                               \
        ushort128 eb2 = v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                               \
        ushort128 eb3 = v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                               \
        bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, x0, 1, 0); \
        bfloat128 t1_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb1, (unsigned short)0x007f, 0, eb1, 1, 0), (unsigned short)0x3f80, 0, eb1, 1, 0), (bfloat)1.5f, 0, x1, 1, 0); \
        bfloat128 t2_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb2, (unsigned short)0x007f, 0, eb2, 1, 0), (unsigned short)0x3f80, 0, eb2, 1, 0), (bfloat)1.5f, 0, x2, 1, 0); \
        bfloat128 t3_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb3, (unsigned short)0x007f, 0, eb3, 1, 0), (unsigned short)0x3f80, 0, eb3, 1, 0), (bfloat)1.5f, 0, x3, 1, 0); \
        bfloat128 q0 = v_bf16_mac_b(v_bf16_mac_b(t0_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.01050086f, 0, 1, 0), t0_, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 q1 = v_bf16_mac_b(v_bf16_mac_b(t1_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.01050086f, 0, 1, 0), t1_, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 q2 = v_bf16_mac_b(v_bf16_mac_b(t2_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.01050086f, 0, 1, 0), t2_, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 q3 = v_bf16_mac_b(v_bf16_mac_b(t3_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.01050086f, 0, 1, 0), t3_, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, q0, 0, x0, 1, 0);                                \
        bfloat128 e1 = v_bf16_mul_b((bfloat128)eb1, q1, 0, x1, 1, 0);                                \
        bfloat128 e2 = v_bf16_mul_b((bfloat128)eb2, q2, 0, x2, 1, 0);                                \
        bfloat128 e3 = v_bf16_mul_b((bfloat128)eb3, q3, 0, x3, 1, 0);                                \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                                \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                                \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                                \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                                \
        v_bf16_st_tnsr(p0, p_out, e0);                                                               \
        v_bf16_st_tnsr(p1, p_out, e1);                                                               \
        v_bf16_st_tnsr(p2, p_out, e2);                                                               \
        v_bf16_st_tnsr(p3, p_out, e3);                                                               \
        if (INC_P) {                                                                                 \
            p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;                                  \
        }                                                                                            \
    } while (0)

#define EXPMAX_BF16_4_PLAIN(INC_P)                                                                   \
    do {                                                                                             \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0), (bfloat)185.0f, 0, x0, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0), (bfloat)185.0f, 0, x1, 1, 0); \
        bfloat128 d2 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0), (bfloat)185.0f, 0, x2, 1, 0); \
        bfloat128 d3 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0), (bfloat)185.0f, 0, x3, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);                   \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);                   \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                     \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                     \
        bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                     \
        bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                     \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                                \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                                \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                                \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                                \
        v_bf16_st_tnsr(p0, p_out, e0);                                                               \
        v_bf16_st_tnsr(p1, p_out, e1);                                                               \
        v_bf16_st_tnsr(p2, p_out, e2);                                                               \
        v_bf16_st_tnsr(p3, p_out, e3);                                                               \
        if (INC_P) {                                                                                 \
            p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;                                  \
        }                                                                                            \
    } while (0)

#ifdef USE_PLAIN
#define EXPMAX_BF16_4(INC_P) EXPMAX_BF16_4_PLAIN(INC_P)
#else
#define EXPMAX_BF16_4(INC_P) EXPMAX_BF16_4_QUAD(INC_P)
#endif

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
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)16256; // 0x3f80 = 1.0f in BF16
    const bfloat128 zero_bf = (bfloat128)0.0f;

    // Fast path 1: single-read 16 KiB VLM double-row interleaved (1536 <= k_pad <= 6656, k_pad % 512 == 0).
    if (k_pad >= 1536 && k_pad <= 6656 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512) && (r1 - r0) >= 2) {
        const int n_body = k_pad - 512;
        const int body_v = n_body >> 7;
        const int loop_end = (body_v - 8) & ~7;
        const int odd4 = body_v & 4;
        const int rem512 = valid_keys - n_body;
        const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){0}, 1, 0);
        const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){0}, 1, 0);
        const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){0}, 1, 0);
        const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){0}, 1, 0);

        // Prologue: load row r0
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
            int5 p0 = {0, r, 0, 0, 0}, p1 = {128, r, 0, 0, 0}, p2 = {256, r, 0, 0, 0}, p3 = {384, r, 0, 0, 0};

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
                    EXPMAX_BF16_4(1);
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
                    EXPMAX_BF16_4(1);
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
                    EXPMAX_BF16_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                    row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                    nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                    b0 = v_bf16_ld_tnsr_b(nc0, s_in);
                    b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                    b2 = v_bf16_ld_tnsr_b(nc2, s_in);
                    b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                    EXPMAX_BF16_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                    row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    EXPMAX_BF16_4(1);
                }
                {
                    bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
                    EXPMAX_BF16_4(0);
                }
                t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1);
                t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
                t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1);
                t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
            } else {
                {
                    bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                    row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                    nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                    a0 = v_bf16_ld_tnsr_b(nc0, s_in);
                    a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                    a2 = v_bf16_ld_tnsr_b(nc2, s_in);
                    a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                    EXPMAX_BF16_4(1);
                }
                {
                    bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                    row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                    nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                    nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                    EXPMAX_BF16_4(1);
                }
                {
                    bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
                    EXPMAX_BF16_4(0);
                }
                t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1);
                t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
                t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1);
                t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
            }

            nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
            nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
            float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
            float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
            float64 tot = v_f32_reduce_nolut_add(
                v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                            v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
            float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
            m_cur = v_bf16_reduce_nolut_max(
                v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
        }

        const int rl = r1 - 1;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 p0 = {0, rl, 0, 0, 0}, p1 = {128, rl, 0, 0, 0}, p2 = {256, rl, 0, 0, 0}, p3 = {384, rl, 0, 0, 0};
        for (int vi = 0; vi < body_v; vi += 4) {
            bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
            EXPMAX_BF16_4(1);
        }
        {
            bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
            EXPMAX_BF16_4(0);
        }
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(
            v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                        v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
        v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        return;
    }

    // Fast path 2: 2-pass SRAM read, 4-vector unrolled, zero branches (for k_pad > 8704, k_pad % 512 == 0).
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
            int5 p0 = {0, r, 0, 0, 0}, p1 = {128, r, 0, 0, 0}, p2 = {256, r, 0, 0, 0}, p3 = {384, r, 0, 0, 0};
            for (int c = 0; c < n_body; c += 512) {
                bfloat128 x0 = v_bf16_ld_tnsr_b(l0, s_in); l0[0] += 512;
                bfloat128 x1 = v_bf16_ld_tnsr_b(l1, s_in); l1[0] += 512;
                bfloat128 x2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
                bfloat128 x3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
                EXPMAX_BF16_4(1);
            }
            {
                bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
                EXPMAX_BF16_4(0);
            }
            float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
            float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
            float64 tot = v_f32_reduce_nolut_add(
                v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                            v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
            float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        }
        return;
    }

    // General fallback: any k_pad % 128 == 0
    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = neg_inf_v;
        for (int c = 0; c < k_pad; c += 128) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            m0 = v_bf16_max_b(m0, x0, 0, m0, 1, 0);
        }
        bfloat128 m_cur = v_bf16_reduce_nolut_max(m0);
        bfloat128 acc0 = zero_bf;
        for (int c = 0; c < k_pad; c += 128) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0), (bfloat)185.0f, 0, x0, 1, 0);
            ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);
            ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);
#ifdef USE_PLAIN
            bfloat128 e0 = (bfloat128)eb0;
#else
            bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, x0, 1, 0);
            bfloat128 q0 = v_bf16_mac_b(v_bf16_mac_b(t0_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.01050086f, 0, 1, 0), t0_, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);
            bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, q0, 0, x0, 1, 0);
#endif
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, p_out, e0);
        }
        float128 f01 = v_convert_bf16_to_f32_all_b(acc0, 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
    }
}
"""

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstring>
#include <cstdint>

using namespace tpc_lib_api;

extern "C" const unsigned char qwen_expmax_quad_start[], qwen_expmax_quad_end[];
extern "C" const unsigned char qwen_expmax_plain_start[], qwen_expmax_plain_end[];

struct ExpMaxParams {
    int32_t valid_keys;
};

static const char* const kGuids[] = {
    "scr_qwen_expmax_bf16_quad",
    "scr_qwen_expmax_bf16_quad_reuse",
    "scr_qwen_expmax_bf16_plain",
};

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t sz = static_cast<uint32_t>(e - s);
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = sz;
    if (!out->kernel.kernelElf || cap < sz) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, sz);
    return GLUE_SUCCESS;
}

extern "C" {

uint64_t GetLibVersion() { return 1; }

GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? 3 : 0;
    if (guids && cap >= *count && *count) {
        std::memset(guids, 0, sizeof(GuidInfo) * 3);
        for (uint32_t i = 0; i < 3; ++i) std::strcpy(guids[i].name, kGuids[i]);
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    bool ok = false;
    for (int i = 0; i < 3; ++i) if (!std::strcmp(name, kGuids[i])) ok = true;
    if (!ok) return GLUE_NODE_NOT_FOUND;
    out->outputTensors[0]->geometry = p->inputTensors[0]->geometry;
    out->outputTensors[0]->geometry.dataType = DATA_BF16;
    for (int oi = 1; oi <= 2; ++oi) {
        auto& g = out->outputTensors[oi]->geometry;
        g = p->inputTensors[0]->geometry;
        g.dims = 1;
        g.maxSizes[0] = g.minSizes[0] = p->inputTensors[0]->geometry.maxSizes[1];
        g.dataType = DATA_F32;
    }
    return GLUE_SUCCESS;
}

GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    const bool is_quad  = !std::strcmp(name, "scr_qwen_expmax_bf16_quad");
    const bool is_reuse = !std::strcmp(name, "scr_qwen_expmax_bf16_quad_reuse");
    const bool is_plain = !std::strcmp(name, "scr_qwen_expmax_bf16_plain");
    if (p->deviceId != DEVICE_ID_GAUDI2 || (!is_quad && !is_reuse && !is_plain)) return GLUE_NODE_NOT_FOUND;
    if (p->inputTensorNr != 1 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;

    const auto& sg = p->inputTensors[0].geometry;
    const uint64_t k_pad = sg.maxSizes[0];
    const uint64_t rows  = sg.maxSizes[1];
    int32_t valid_keys = static_cast<int32_t>(k_pad);
    if (p->nodeParams.nodeParams && p->nodeParams.nodeParamsSize >= sizeof(ExpMaxParams)) {
        valid_keys = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams)->valid_keys;
    }

    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = rows;
    out->auxiliaryTensorNr = 0;
    out->preferredSplitDim = 0;

    auto& ia = out->inputTensorAccessPattern[0];
    std::memset(&ia, 0, sizeof(TensorAccessPattern));
    ia.allRequired = 0;
    ia.fullyAccessedOnce = (k_pad <= 6656) ? 1 : 0;
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};

    auto& o0 = out->outputTensorAccessPattern[0];
    std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.allRequired = 0;
    o0.noRmwAccess = 1;
    o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    if (is_reuse) {
        o0.inputsReusability = 1;
        o0.inputReusabilityBinding = 1;
    }

    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensorAccessPattern[oi];
        std::memset(&ox, 0, sizeof(TensorAccessPattern));
        ox.allRequired = 0;
        ox.noRmwAccess = 1;
        ox.fullyWritten = 1;
        ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }

    uint32_t sp[] = {uint32_t(valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;

    if (is_plain) return copy_elf(out, qwen_expmax_plain_start, qwen_expmax_plain_end);
    return copy_elf(out, qwen_expmax_quad_start, qwen_expmax_quad_end);
}

}  // extern "C"
"""

PLAN_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct ExpMaxParams {
    int32_t valid_keys;
};

struct Binding {
    std::string name;
    unsigned buffer;
    uint64_t offset;
    uint64_t id = 0;
    unsigned dims;
    uint64_t sizes[3];
};

struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0;
    unsigned group_heads = 1;
    uint64_t head_strides[6] = {};

    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};

static void check(synStatus st, const char* op) {
    if (st != synSuccess) throw std::runtime_error(std::string(op) + " -> " + std::to_string(st));
}

static synSectionHandle make_section(Plan& p, bool persistent, bool rmw) {
    synSectionHandle s = nullptr;
    check(synSectionCreate(&s, 0, p.graph), "sec");
    p.sections.push_back(s);
    check(synSectionSetPersistent(s, persistent), "pers");
    if (rmw) check(synSectionSetRMW(s, true), "rmw");
    return s;
}

static synTensor make_tensor(Plan& p, const std::string& name, unsigned dims,
                             uint64_t s0, uint64_t s1, uint64_t s2,
                             synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr;
    check(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, name.c_str()), "t");
    synTensorGeometry g{};
    g.dims = dims; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    check(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "geom");
    check(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) check(synTensorAssignToSection(t, sec, off), "assign");
    return t;
}

static synTensor make_persistent(Plan& p, const std::string& name, unsigned buf, uint64_t off,
                                 unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2,
                                 synDataType dt, synSectionHandle sec) {
    auto t = make_tensor(p, name, dims, s0, s1, s2, dt, sec, off);
    p.bindings.push_back({name, buf, off, 0, dims, {s0, s1, s2}});
    return t;
}

// Single-block BF16 RMW plan.
// mode: 0 = in-place rmw_s (reuse guid), 1 = separate psec[0..p_slots-1] (quad guid), 2 = separate psec (plain guid)
extern "C" void* build_bf16_rmw_plan(unsigned queries, unsigned keys, unsigned valid_keys,
                                     unsigned group_heads, unsigned tile, unsigned slots,
                                     unsigned p_slots, int mode, const char* recipe_name) {
    try {
        const uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * score_bytes > 16ULL * 1024ULL * 1024ULL) return nullptr;
        const uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 2;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = stat_stride;
        plan->head_strides[5] = stat_stride;

        check(synGraphCreate(&plan->graph, synDeviceGaudi2), "graph");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(make_section(*plan, true, false));
        synSectionHandle rmw_s = make_section(*plan, false, true);
        std::vector<synSectionHandle> p_secs;
        if (mode != 0) {
            for (unsigned k = 0; k < p_slots; ++k) p_secs.push_back(make_section(*plan, false, false));
        }

        const unsigned tph = (queries + tile - 1) / tile;
        const unsigned nops = group_heads * tph;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full = make_persistent(*plan, "q", 0, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full = make_persistent(*plan, "k", 1, 0, 2, 128, keys * group_heads, 1, syn_type_bf16, io[1]);
        synTensor v_full = make_persistent(*plan, "v", 2, 0, 2, 128, keys * group_heads, 1, syn_type_bf16, io[2]);
        synTensor o_full = make_persistent(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> sum_h(group_heads), max_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            sum_h[h] = make_persistent(*plan, "sum_h" + std::to_string(h), 4, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[4]);
            max_h[h] = make_persistent(*plan, "max_h" + std::to_string(h), 5, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[5]);
        }

        std::vector<synTensor> kh(group_heads), vh(group_heads);
        if (group_heads == 1) {
            kh[0] = k_full; vh[0] = v_full;
        } else {
            for (unsigned h = 0; h < group_heads; ++h) {
                kh[h] = make_tensor(*plan, "k" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
                vh[h] = make_tensor(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
            }
            check(synNodeCreate(plan->graph, &k_full, kh.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
            check(synNodeCreate(plan->graph, &v_full, vh.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");
        }

        std::vector<synTensor> qt(nops), ot(nops), st_out(nops), mt_out(nops);
        std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned s = 0; s < queries; s += tile, ++op) {
                unsigned r = std::min(tile, queries - s);
                std::string sf = std::to_string(op);
                qt[op] = make_tensor(*plan, "q" + sf, 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                ot[op] = make_tensor(*plan, "o" + sf, 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                st_out[op] = (tph == 1) ? sum_h[h] : make_tensor(*plan, "sum" + sf, 1, r, 1, 1, syn_type_float, nullptr, 0);
                mt_out[op] = (tph == 1) ? max_h[h] : make_tensor(*plan, "max" + sf, 1, r, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = r;
            }
        }
        check(synNodeCreate(plan->graph, &q_full, qt.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        check(synNodeCreate(plan->graph, ot.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        if (tph > 1) {
            for (unsigned h = 0; h < group_heads; ++h) {
                check(synNodeCreate(plan->graph, &st_out[h * tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
                check(synNodeCreate(plan->graph, &mt_out[h * tph], &max_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm" + std::to_string(h)).c_str(), nullptr, nullptr), "cm");
            }
        }

        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned r = op_r[i];
            std::string sf = std::to_string(i);
            uint64_t off = (i % slots) * score_bytes;
            s_t[i] = make_tensor(*plan, "s" + sf, 2, keys, r, 1, syn_type_bf16, rmw_s, off);
            if (mode == 0) {
                p_t[i] = make_tensor(*plan, "p" + sf, 2, keys, r, 1, syn_type_bf16, rmw_s, off);
            } else {
                p_t[i] = make_tensor(*plan, "p" + sf, 2, keys, r, 1, syn_type_bf16, p_secs[i % p_slots], 0);
            }
        }

        const char* guid = (mode == 0) ? "scr_qwen_expmax_bf16_quad_reuse"
                         : (mode == 2) ? "scr_qwen_expmax_bf16_plain"
                                       : "scr_qwen_expmax_bf16_quad";
        synGEMMParams qk_p(false, true), av_p(false, false);
        ExpMaxParams em_p{static_cast<int32_t>(valid_keys)};
        std::vector<synNodeId> qk_id(nops), em_id(nops), av_id(nops);

        auto emit_qk = [&](unsigned i) {
            synTensor in[] = {qt[i], kh[op_h[i]]};
            check(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + std::to_string(i)).c_str(), &qk_id[i], nullptr, nullptr), "qk");
        };
        auto emit_sp = [&](unsigned i) {
            synTensor out[] = {p_t[i], st_out[i], mt_out[i]};
            check(synNodeCreateWithId(plan->graph, &s_t[i], out, 1, 3, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            synTensor av_in[] = {p_t[i], vh[op_h[i]]};
            check(synNodeCreateWithId(plan->graph, av_in, &ot[i], 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + std::to_string(i)).c_str(), &av_id[i], nullptr, nullptr), "av");
        };

        if (slots >= 2 && nops >= 2) {
            emit_qk(0);
            for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
            emit_sp(nops - 1);
        } else {
            for (unsigned i = 0; i < nops; ++i) { emit_qk(i); emit_sp(i); }
        }
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) check(synNodeDependencySet(plan->graph, &av_id[i - slots], &qk_id[i], 1, 1), "reuse");
            if (slots >= 2 && i >= 1) {
                check(synNodeDependencySet(plan->graph, &qk_id[i - 1], &qk_id[i], 1, 1), "qk_ord");
                check(synNodeDependencySet(plan->graph, &qk_id[i], &av_id[i - 1], 1, 1), "qk_av");
                check(synNodeDependencySet(plan->graph, &av_id[i - 1], &av_id[i], 1, 1), "av_ord");
            }
        }

        check(synGraphCompile(&plan->recipe, plan->graph, recipe_name, nullptr), "compile");
        check(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> names;
        std::vector<uint64_t> ids(plan->bindings.size());
        for (auto& b : plan->bindings) names.push_back(b.name.c_str());
        check(synTensorRetrieveIds(plan->recipe, names.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(plan->bindings.size());
        for (size_t i = 0; i < plan->bindings.size(); ++i) {
            plan->bindings[i].id = ids[i];
            synLaunchTensorInfo info{};
            info.tensorName = plan->bindings[i].name.c_str();
            info.tensorId = ids[i];
            info.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) info.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = info;
        }
        return plan.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "build_bf16_rmw_plan error: %s\n", e.what());
        return nullptr;
    }
}

extern "C" uint64_t plan_ws(void* h) { return static_cast<Plan*>(h)->workspace; }

extern "C" int plan_launch(void* h, void* stream, const uint64_t* addrs, uint64_t ws, unsigned total_heads) {
    auto& p = *static_cast<Plan*>(h);
    const size_t n = p.bindings.size();
    auto* info = p.launch_info.data();
    for (unsigned hd = 0; hd < total_heads; hd += p.group_heads) {
        for (size_t i = 0; i < n; ++i) {
            auto& b = p.bindings[i];
            info[i].pTensorAddress = addrs[b.buffer] + b.offset + (uint64_t)hd * p.head_strides[b.buffer];
        }
        synStatus st = synLaunchWithExternalEvents(
            reinterpret_cast<synStreamHandle>(stream), info, n, ws, p.recipe, nullptr, 0, 0);
        if (st != synSuccess) return static_cast<int>(st);
    }
    return 0;
}

extern "C" void plan_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def build_libs():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Compile quad & plain TPC kernels with tpc-clang -march=gaudi2 and check small VLM <= 16 KiB
    src_c = BUILD_DIR / "qwen_expmax_bf16.c"
    src_c.write_text(TPC_KERNEL_C)
    import shutil
    tpc_clang = shutil.which("tpc-clang") or "/opt/habanalabs/bin/tpc-clang"
    objs = []
    for tag, extra in [("quad", []), ("plain", ["-DUSE_PLAIN=1"])]:
        o_tpc = BUILD_DIR / f"qwen_expmax_{tag}.tpc.o"
        s_tpc = BUILD_DIR / f"qwen_expmax_{tag}.s"
        cmd_s = [tpc_clang, "-cc1", "-triple", "tpc", "-S", "-O2", "-target-cpu", "gaudi2",
                 "-I/usr/include/tpc", "-I/usr/lib/habanalabs", *extra, str(src_c), "-o", str(s_tpc)]
        # Use standard driver invocation matching build_qwen35_tpc.py
        cmd_o = [tpc_clang, "-march=gaudi2", "-O2", "-c", *extra, str(src_c), "-o", str(o_tpc)]
        subprocess.run(cmd_o, check=True)
        cmd_asm = [tpc_clang, "-march=gaudi2", "-O2", "-S", *extra, str(src_c), "-o", str(s_tpc)]
        subprocess.run(cmd_asm, check=True)
        asm = s_tpc.read_text()
        # Check max VLM offset (must be < 16384 = 0x4000)
        import re
        vlm_offs = [int(m, 16) for m in re.findall(r"(?:ld_l_v|st_l_v)[^\n]*0x([0-9a-fA-F]+)", asm)]
        max_vlm = max(vlm_offs) if vlm_offs else 0
        print(f"Built {tag}: size={o_tpc.stat().st_size}B, max_vlm_off=0x{max_vlm:x} ({max_vlm} B <= 16384: {max_vlm < 16384})")
        assert max_vlm < 16384, f"VLM overflow in {tag}: {max_vlm}"

        # Embed ELF into host .o
        sym = f"qwen_expmax_{tag}"
        wrap_s = BUILD_DIR / f"embed_{tag}.S"
        wrap_s.write_text(f"""
.section .rodata
.globl {sym}_start
.globl {sym}_end
.align 8
{sym}_start:
.incbin "{o_tpc}"
{sym}_end:
""")
        o_host = BUILD_DIR / f"embed_{tag}.o"
        subprocess.run(["gcc", "-c", "-fPIC", str(wrap_s), "-o", str(o_host)], check=True)
        objs.append(str(o_host))

    # 2. Build TPC glue library libscr_qwen_tpc.so
    glue_cpp = BUILD_DIR / "glue.cpp"
    glue_cpp.write_text(GLUE_CPP)
    tpc_so = BUILD_DIR / "libscr_qwen_tpc.so"
    subprocess.run([
        "g++", "-O2", "-shared", "-fPIC", "-std=c++17",
        "-I/usr/include/habanalabs", "-I/usr/include/tpc",
        str(glue_cpp), *objs, "-o", str(tpc_so)
    ], check=True)

    # 3. Build Synapse plan library libscr_plan.so
    plan_cpp = BUILD_DIR / "plan.cpp"
    plan_cpp.write_text(PLAN_CPP)
    plan_so = BUILD_DIR / "libscr_plan.so"
    subprocess.run([
        "g++", "-O2", "-shared", "-fPIC", "-std=c++17",
        "-I/usr/include/habanalabs",
        str(plan_cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-Wl,-rpath,/usr/lib/habanalabs",
        "-o", str(plan_so)
    ], check=True)
    return tpc_so, plan_so


def run_screen(plan_so: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from comfy.ldm.qwen_image21 import model as q21_mod

    lib = C.CDLL(str(plan_so))
    lib.build_bf16_rmw_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_bf16_rmw_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]
    lib.plan_ws.restype = C.c_uint64
    lib.plan_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    lib.plan_launch.restype = C.c_int
    lib.plan_destroy.argtypes = [C.c_void_p]

    def addr(t):
        return _data_ptr(t) + t.storage_offset() * t.element_size()

    scale_corr = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)

    def run_single_block(qh, kh, vh, valid_keys, gh, tile, slots, p_slots, mode, label):
        heads, Q, _ = qh.shape
        k_pad = kh.shape[1]
        t_c0 = time.perf_counter()
        plan = lib.build_bf16_rmw_plan(Q, k_pad, valid_keys, gh, tile, slots, p_slots, mode, label.encode())
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        if not plan:
            return None
        ws_b = int(lib.plan_ws(plan))
        ws = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
        out = torch.empty((heads, Q, 128), dtype=torch.bfloat16, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        sum_out = torch.empty((heads, stat_s), dtype=torch.float32, device="hpu")
        max_out = torch.empty((heads, stat_s), dtype=torch.float32, device="hpu")
        ptrs = (C.c_uint64 * 6)(addr(qh), addr(kh), addr(vh), addr(out), addr(sum_out), addr(max_out))

        def step():
            _debug_eager_C.join_pending_pipeline_threads()
            st = lib.plan_launch(plan, _compute_stream(), ptrs, addr(ws), heads)
            assert st == 0, f"{label} synStatus={st}"

        for _ in range(3):
            step()
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            step()
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        # Normalize out / sum_out
        norm_out = (out.float() / sum_out[:, :Q].unsqueeze(-1)).to(torch.bfloat16)
        lib.plan_destroy(plan)
        return {"label": label, "compile_ms": round(compile_ms, 1), "ws_mb": round(ws_b / (1024**2), 2), "ms": round(med, 3), "out": norm_out}

    def run_multi_block_flash(qh, k_orig, v_orig, num_blocks, gh, tile, slots, p_slots, mode, label):
        heads, Q, _ = qh.shape
        KV = k_orig.shape[1]
        # Split KV into num_blocks chunks; pad each chunk to multiple of 512 (<= 8704 for single-read VLM!)
        chunk_base = (KV + num_blocks - 1) // num_blocks
        # Make first (num_blocks-1) chunks exact multiple of 512 so valid == k_blk_pad!
        k_blk = ((chunk_base + 511) // 512) * 512
        chunks = []
        for b in range(num_blocks):
            s = b * k_blk
            e = min(KV, s + k_blk)
            valid_b = e - s
            if valid_b <= 0:
                continue
            kb_pad = ((valid_b + 511) // 512) * 512
            if kb_pad < 1536:
                kb_pad = 1536
            kb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            vb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            kb[:, :valid_b] = k_orig[:, s:e]
            vb[:, :valid_b] = v_orig[:, s:e]
            chunks.append((kb, vb, valid_b, kb_pad))
        # Build plans for each unique (kb_pad, valid_b)
        plans = []
        ws_max = 256
        t_c0 = time.perf_counter()
        for bi, (kb, vb, vb_len, kb_pad) in enumerate(chunks):
            p = lib.build_bf16_rmw_plan(Q, kb_pad, vb_len, gh, tile, slots, p_slots, mode, f"{label}_b{bi}".encode())
            if not p:
                for p0, *_ in plans:
                    lib.plan_destroy(p0)
                return None
            ws_max = max(ws_max, int(lib.plan_ws(p)))
            plans.append((p, kb, vb))
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        ws = torch.empty(ws_max, dtype=torch.uint8, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        outs = [torch.empty((heads, Q, 128), dtype=torch.bfloat16, device="hpu") for _ in chunks]
        sums = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        maxs = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        ptrs_list = [
            (C.c_uint64 * 6)(addr(qh), addr(kb), addr(vb), addr(outs[bi]), addr(sums[bi]), addr(maxs[bi]))
            for bi, (_, kb, vb) in enumerate(plans)
        ]

        # Compiled online softmax merge (PyTorch baseline for merge overhead check)
        def merge_2(o0, s0, m0, o1, s1, m1):
            m = torch.maximum(m0, m1)
            w0 = torch.exp(m0 - m)
            w1 = torch.exp(m1 - m)
            denom = (w0 * s0 + w1 * s1).unsqueeze(-1)
            return ((o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)) / denom).to(torch.bfloat16)

        def merge_3(o0, s0, m0, o1, s1, m1, o2, s2, m2):
            m = torch.maximum(torch.maximum(m0, m1), m2)
            w0 = torch.exp(m0 - m)
            w1 = torch.exp(m1 - m)
            w2 = torch.exp(m2 - m)
            denom = (w0 * s0 + w1 * s1 + w2 * s2).unsqueeze(-1)
            return ((o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1) + o2.float() * w2.unsqueeze(-1)) / denom).to(torch.bfloat16)

        def merge_4(o0, s0, m0, o1, s1, m1, o2, s2, m2, o3, s3, m3):
            m = torch.maximum(torch.maximum(m0, m1), torch.maximum(m2, m3))
            w0, w1, w2, w3 = torch.exp(m0 - m), torch.exp(m1 - m), torch.exp(m2 - m), torch.exp(m3 - m)
            denom = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * s3).unsqueeze(-1)
            num = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)
                   + o2.float() * w2.unsqueeze(-1) + o3.float() * w3.unsqueeze(-1))
            return (num / denom).to(torch.bfloat16)

        c_merge2 = torch.compile(merge_2, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_merge3 = torch.compile(merge_3, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_merge4 = torch.compile(merge_4, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})

        def step_core():
            _debug_eager_C.join_pending_pipeline_threads()
            st_h = _compute_stream()
            for bi, (p, _, _) in enumerate(plans):
                st = lib.plan_launch(p, st_h, ptrs_list[bi], addr(ws), heads)
                assert st == 0

        def step_full():
            step_core()
            if len(chunks) == 2:
                return c_merge2(outs[0], sums[0][:, :Q], maxs[0][:, :Q], outs[1], sums[1][:, :Q], maxs[1][:, :Q])
            if len(chunks) == 3:
                return c_merge3(outs[0], sums[0][:, :Q], maxs[0][:, :Q], outs[1], sums[1][:, :Q], maxs[1][:, :Q], outs[2], sums[2][:, :Q], maxs[2][:, :Q])
            return c_merge4(outs[0], sums[0][:, :Q], maxs[0][:, :Q], outs[1], sums[1][:, :Q], maxs[1][:, :Q], outs[2], sums[2][:, :Q], maxs[2][:, :Q], outs[3], sums[3][:, :Q], maxs[3][:, :Q])

        for _ in range(3):
            res = step_full()
        torch.hpu.synchronize()
        ts_core, ts_full = [], []
        for _ in range(8):
            t0 = time.perf_counter(); step_core(); torch.hpu.synchronize(); ts_core.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(8):
            t0 = time.perf_counter(); res = step_full(); torch.hpu.synchronize(); ts_full.append((time.perf_counter() - t0) * 1000.0)
        for p, _, _ in plans:
            lib.plan_destroy(p)
        return {
            "label": label,
            "k_blks": [c[3] for c in chunks],
            "compile_ms": round(compile_ms, 1),
            "ws_mb": round(ws_max / (1024**2), 2),
            "core_ms": round(statistics.median(ts_core), 3),
            "full_ms": round(statistics.median(ts_full), 3),
            "out": res,
        }

    # Test on real captured Layer 15 & Layer 0 inputs at 2MP, 3MP, 4MP + synthetic 5MP!
    with torch.inference_mode():
        # Load UNET weights for L0 & L15 to generate real Q, K, V from captured snapshots
        import comfy.sd, comfy.model_management
        workload = json.loads((AUDIT_DIR / "workload.json").read_text())
        model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
        comfy.model_management.load_models_gpu([model])
        dm = model.model.diffusion_model

        for rkey in ("2mp", "3mp", "4mp", "5mp"):
            if rkey != "5mp":
                snaps = torch.load(AUDIT_DIR / f"snapshots_{rkey}.pt", map_location="cpu", weights_only=False)
                c15 = snaps["pos_layers"][15]
                blk = dm.transformer_blocks[15]
                lx = c15["x"].to("hpu")
                lmod = tuple((m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu") for m in c15["mod"])
                lpe, lpk, lpv = c15["pe"].to("hpu"), c15["pk"].to("hpu"), c15["pv"].to("hpu")
                Q = lx.shape[1]
                h1 = q21_mod._modulated_norm(blk.img_norm1, lx, lmod[0], 0, lmod[4])
                q = blk.attn.to_q(h1).view(1, Q, 32, 128)
                k = blk.attn.to_k(h1).view(1, Q, 32, 128)
                v = blk.attn.to_v(h1).view(1, Q, 32, 128)
                q, k = q21_mod._hpu_rms_rope(q, k, lpe, blk.attn.norm_q.weight.to(h1.dtype), blk.attn.norm_k.weight.to(h1.dtype), blk.attn.norm_q.eps)
                qh_raw = q[0].transpose(0, 1).contiguous()           # [32, Q, 128]
                kh_raw = torch.cat([lpk, k], dim=1)[0].transpose(0, 1).contiguous()  # [32, KV, 128]
                vh_raw = torch.cat([lpv, v], dim=1)[0].transpose(0, 1).contiguous()  # [32, KV, 128]
                KV = kh_raw.shape[1]
            else:
                Q, KV = 20437, 21587
                qh_raw = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16)
                kh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)
                vh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)

            print(f"\n==================== {rkey.upper()} (Q={Q}, KV={KV}) ====================", flush=True)
            # Reference BF16 SDPA (exact baseline)
            c_sdpa = torch.compile(lambda a, b, c: torch.nn.functional.scaled_dot_product_attention(a, b, c),
                                   backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
            for _ in range(2):
                ref_sdpa = c_sdpa(qh_raw.unsqueeze(0), kh_raw.unsqueeze(0), vh_raw.unsqueeze(0))[0]
            torch.hpu.synchronize()
            ts_sdpa = []
            for _ in range(6):
                t0 = time.perf_counter()
                ref_sdpa = c_sdpa(qh_raw.unsqueeze(0), kh_raw.unsqueeze(0), vh_raw.unsqueeze(0))[0]
                torch.hpu.synchronize()
                ts_sdpa.append((time.perf_counter() - t0) * 1000.0)
            sdpa_ms = statistics.median(ts_sdpa)
            mme_lb = (32 * 4.0 * Q * KV * 128) / 432e12 * 1000.0
            print(f"  Baseline BF16 SDPA: {sdpa_ms:.3f} ms (MME LB = {mme_lb:.3f} ms, {sdpa_ms/mme_lb:.2f}x LB)", flush=True)

            # CPU FP64 spot-check on first 64 queries of heads 0, 15, 31
            q64 = qh_raw[[0, 15, 31], :64].cpu().double()
            k64 = kh_raw[[0, 15, 31]].cpu().double()
            v64 = vh_raw[[0, 15, 31]].cpu().double()
            sc64 = torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0)
            p64 = torch.softmax(sc64, dim=-1)
            ref_fp64 = torch.matmul(p64, v64)
            sdpa_sub = ref_sdpa[[0, 15, 31], :64].cpu().double()
            sdpa_fp64_rrmse = (sdpa_sub - ref_fp64).norm() / ref_fp64.norm() * 100.0
            print(f"  Baseline SDPA vs FP64 RRMSE (64q x 3h): {sdpa_fp64_rrmse:.4f}%", flush=True)

            # Prepare pre-scaled Q, K, V
            qh = (qh_raw * scale_corr).contiguous()
            kh_unpad = (kh_raw * scale_corr).contiguous()
            k_pad = ((KV + 511) // 512) * 512
            kh_pad = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16)
            vh_pad = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16)
            kh_pad[:, :KV] = kh_unpad
            vh_pad[:, :KV] = vh_raw

            # Max tile for slots=2 in 16 MiB
            max_tile_1b = int((16 * 1024 * 1024) // (2 * k_pad * 2))
            tile_1b = (max_tile_1b // 24) * 24
            tile_1b = min(480, max(96, tile_1b))

            def report_res(r):
                if r is None:
                    print("  FAILED to build plan", flush=True)
                    return
                out = r["out"]
                vs_sdpa = (out.float() - ref_sdpa.float()).norm() / ref_sdpa.float().norm() * 100.0
                out_sub = out[[0, 15, 31], :64].cpu().double()
                vs_fp64 = (out_sub - ref_fp64).norm() / ref_fp64.norm() * 100.0
                ms_v = r.get("full_ms", r.get("ms"))
                extra = f" core={r['core_ms']:.3f}ms k_blks={r['k_blks']}" if "core_ms" in r else ""
                print(
                    f"  {r['label']:32s}: {ms_v:6.3f} ms ({sdpa_ms/ms_v:4.2f}x vs SDPA, ws={r['ws_mb']:5.2f}MB, "
                    f"cmp={r['compile_ms']:5.0f}ms){extra} | vs_SDPA={vs_sdpa:.4f}% vs_FP64={vs_fp64:.4f}%",
                    flush=True,
                )

            # Topo A: Single-block in-place RMW (mode=0)
            for gh in (4, 8):
                report_res(run_single_block(qh, kh_pad, vh_pad, KV, gh, tile_1b, 2, 0, 0, f"A_inplace_g{gh}_t{tile_1b}"))

            # Topo B: Single-block RMW + psec[0..3] (mode=1 quad, mode=2 plain)
            for gh in (4, 8):
                report_res(run_single_block(qh, kh_pad, vh_pad, KV, gh, tile_1b, 2, 4, 1, f"B_psec4_quad_g{gh}_t{tile_1b}"))
            report_res(run_single_block(qh, kh_pad, vh_pad, KV, 4, tile_1b, 2, 4, 2, f"B_psec4_plain_g4_t{tile_1b}"))

            # Topo C: Multi-block K Flash-RMW (K_blk <= 6656 single-read 16 KiB VLM, tile=480!)
            n_blks = max(2, math.ceil(KV / 6144))
            for m_tag, m_id, ps in [("inplace", 0, 0), ("psec4", 1, 4)]:
                for gh in (4, 8):
                    # Ensure 2 * max_k_blk * tile * 2 <= 16 MiB
                    kb_est = ((math.ceil(KV / n_blks) + 511) // 512) * 512
                    t_c = min(480, (int((16 * 1024 * 1024) // (4 * kb_est)) // 24) * 24)
                    report_res(run_multi_block_flash(qh, kh_unpad, vh_raw, n_blks, gh, t_c, 2, ps, m_id,
                                                     f"C_flash{n_blks}_{m_tag}_g{gh}_t{t_c}"))

            del qh_raw, kh_raw, vh_raw, qh, kh_unpad, kh_pad, vh_pad, ref_sdpa
            torch.hpu.synchronize()


def main():
    if os.environ.get("SCREEN1_CHILD") == "1":
        run_screen(Path(os.environ["SCREEN1_PLAN_SO"]))
        return
    tpc_so, plan_so = build_libs()
    env = os.environ.copy()
    env["SCREEN1_CHILD"] = "1"
    env["SCREEN1_PLAN_SO"] = str(plan_so)
    base_gc = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")
    env["GC_KERNEL_PATH"] = f"{base_gc}:{tpc_so}"
    subprocess.run([sys.executable, __file__], env=env, check=True)


if __name__ == "__main__":
    main()
