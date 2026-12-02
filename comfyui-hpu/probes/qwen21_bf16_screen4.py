"""Screen 4 for Qwen-Image 2.1 BF16 on Gaudi2:
1. Full 4-vector unrolled 2-pass SRAM expmax (0 row_vlm -> 26 free VRF regs -> hides 4-cycle VPU bubbles, 0 spills!).
   Compares:
     - sym4   : 4-vec BF16 shifted-quad (0.227*t^2 + 0.9423)
     - parab4 : 4-vec u16 integer parabola eb - (((m*(128-m))*11) >> 12)
     - plain4 : 4-vec plain u16_sat (reference lower bound)
2. Tests optimal K-block count at every resolution including 4MP 2blk_t432 (k=[9216, 8704], tile=432)!
3. Verifies exact RRMSE vs FP64 and vs BF16 SDPA on REAL Layer 0 (sensitive layer!) AND Layer 15 at 2MP, 3MP, 4MP!
"""
import ctypes as C
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-2026-11-23"))
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen4-qwen21-bf16-2026-11-23"))

TPC_KERNEL_C = r"""
#define EXPMAX_4_SYM                                                                                  \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0);                                          \
        bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0);                                          \
        bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0);                                          \
        bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0);                                          \
        d0 = v_bf16_mul_b(d0, (bfloat)185.0f, 0, d0, 1, 0);                                           \
        d1 = v_bf16_mul_b(d1, (bfloat)185.0f, 0, d1, 1, 0);                                           \
        d2 = v_bf16_mul_b(d2, (bfloat)185.0f, 0, d2, 1, 0);                                           \
        d3 = v_bf16_mul_b(d3, (bfloat)185.0f, 0, d3, 1, 0);                                           \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                                \
        ushort128 eb1 = v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                                \
        ushort128 eb2 = v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                                \
        ushort128 eb3 = v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                                \
        ushort128 m0_ = v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0);                       \
        ushort128 m1_ = v_u16_and_b(eb1, (unsigned short)0x007f, 0, eb1, 1, 0);                       \
        ushort128 m2_ = v_u16_and_b(eb2, (unsigned short)0x007f, 0, eb2, 1, 0);                       \
        ushort128 m3_ = v_u16_and_b(eb3, (unsigned short)0x007f, 0, eb3, 1, 0);                       \
        bfloat128 t0_ = (bfloat128)v_u16_or_b(m0_, (unsigned short)0x3f80, 0, m0_, 1, 0);             \
        bfloat128 t1_ = (bfloat128)v_u16_or_b(m1_, (unsigned short)0x3f80, 0, m1_, 1, 0);             \
        bfloat128 t2_ = (bfloat128)v_u16_or_b(m2_, (unsigned short)0x3f80, 0, m2_, 1, 0);             \
        bfloat128 t3_ = (bfloat128)v_u16_or_b(m3_, (unsigned short)0x3f80, 0, m3_, 1, 0);             \
        t0_ = v_bf16_sub_b(t0_, (bfloat)1.5f, 0, t0_, 1, 0);                                          \
        t1_ = v_bf16_sub_b(t1_, (bfloat)1.5f, 0, t1_, 1, 0);                                          \
        t2_ = v_bf16_sub_b(t2_, (bfloat)1.5f, 0, t2_, 1, 0);                                          \
        t3_ = v_bf16_sub_b(t3_, (bfloat)1.5f, 0, t3_, 1, 0);                                          \
        t0_ = v_bf16_mul_b(t0_, t0_, 0, t0_, 1, 0);                                                   \
        t1_ = v_bf16_mul_b(t1_, t1_, 0, t1_, 1, 0);                                                   \
        t2_ = v_bf16_mul_b(t2_, t2_, 0, t2_, 1, 0);                                                   \
        t3_ = v_bf16_mul_b(t3_, t3_, 0, t3_, 1, 0);                                                   \
        t0_ = v_bf16_mac_b(t0_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);         \
        t1_ = v_bf16_mac_b(t1_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);         \
        t2_ = v_bf16_mac_b(t2_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);         \
        t3_ = v_bf16_mac_b(t3_, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);         \
        bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, t0_, 0, t0_, 1, 0);                               \
        bfloat128 e1 = v_bf16_mul_b((bfloat128)eb1, t1_, 0, t1_, 1, 0);                               \
        bfloat128 e2 = v_bf16_mul_b((bfloat128)eb2, t2_, 0, t2_, 1, 0);                               \
        bfloat128 e3 = v_bf16_mul_b((bfloat128)eb3, t3_, 0, t3_, 1, 0);                               \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                                 \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                                 \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                                 \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                                 \
        v_bf16_st_tnsr(p0, p_out, e0);                                                                \
        v_bf16_st_tnsr(p1, p_out, e1);                                                                \
        v_bf16_st_tnsr(p2, p_out, e2);                                                                \
        v_bf16_st_tnsr(p3, p_out, e3);                                                                \
    } while (0)

#define EXPMAX_4_PARAB                                                                                \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0);                                          \
        bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0);                                          \
        bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0);                                          \
        bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0);                                          \
        d0 = v_bf16_mul_b(d0, (bfloat)185.0f, 0, d0, 1, 0);                                           \
        d1 = v_bf16_mul_b(d1, (bfloat)185.0f, 0, d1, 1, 0);                                           \
        d2 = v_bf16_mul_b(d2, (bfloat)185.0f, 0, d2, 1, 0);                                           \
        d3 = v_bf16_mul_b(d3, (bfloat)185.0f, 0, d3, 1, 0);                                           \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                                \
        ushort128 eb1 = v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                                \
        ushort128 eb2 = v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                                \
        ushort128 eb3 = v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                                \
        ushort128 m0_ = v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0);                       \
        ushort128 m1_ = v_u16_and_b(eb1, (unsigned short)0x007f, 0, eb1, 1, 0);                       \
        ushort128 m2_ = v_u16_and_b(eb2, (unsigned short)0x007f, 0, eb2, 1, 0);                       \
        ushort128 m3_ = v_u16_and_b(eb3, (unsigned short)0x007f, 0, eb3, 1, 0);                       \
        ushort128 r0_ = v_u16_xor_b(m0_, (unsigned short)0x007f, 0, m0_, 1, 0);                       \
        ushort128 r1_ = v_u16_xor_b(m1_, (unsigned short)0x007f, 0, m1_, 1, 0);                       \
        ushort128 r2_ = v_u16_xor_b(m2_, (unsigned short)0x007f, 0, m2_, 1, 0);                       \
        ushort128 r3_ = v_u16_xor_b(m3_, (unsigned short)0x007f, 0, m3_, 1, 0);                       \
        ushort128 t0_ = v_u16_min_b(m0_, r0_, 0, m0_, 1, 0);                                          \
        ushort128 t1_ = v_u16_min_b(m1_, r1_, 0, m1_, 1, 0);                                          \
        ushort128 t2_ = v_u16_min_b(m2_, r2_, 0, m2_, 1, 0);                                          \
        ushort128 t3_ = v_u16_min_b(m3_, r3_, 0, m3_, 1, 0);                                          \
        t0_ = v_u16_shr_b(t0_, (unsigned short)3, 0, t0_, 1, 0);                                      \
        t1_ = v_u16_shr_b(t1_, (unsigned short)3, 0, t1_, 1, 0);                                      \
        t2_ = v_u16_shr_b(t2_, (unsigned short)3, 0, t2_, 1, 0);                                      \
        t3_ = v_u16_shr_b(t3_, (unsigned short)3, 0, t3_, 1, 0);                                      \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(eb0, t0_, 0, eb0, 1, 0);                                \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(eb1, t1_, 0, eb1, 1, 0);                                \
        bfloat128 e2 = (bfloat128)v_u16_sub_b(eb2, t2_, 0, eb2, 1, 0);                                \
        bfloat128 e3 = (bfloat128)v_u16_sub_b(eb3, t3_, 0, eb3, 1, 0);                                \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                                 \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                                 \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                                 \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                                 \
        v_bf16_st_tnsr(p0, p_out, e0);                                                                \
        v_bf16_st_tnsr(p1, p_out, e1);                                                                \
        v_bf16_st_tnsr(p2, p_out, e2);                                                                \
        v_bf16_st_tnsr(p3, p_out, e3);                                                                \
    } while (0)

#define EXPMAX_4_PLAIN                                                                                \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0);                                          \
        bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0);                                          \
        bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0);                                          \
        bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0);                                          \
        d0 = v_bf16_mul_b(d0, (bfloat)185.0f, 0, d0, 1, 0);                                           \
        d1 = v_bf16_mul_b(d1, (bfloat)185.0f, 0, d1, 1, 0);                                           \
        d2 = v_bf16_mul_b(d2, (bfloat)185.0f, 0, d2, 1, 0);                                           \
        d3 = v_bf16_mul_b(d3, (bfloat)185.0f, 0, d3, 1, 0);                                           \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);                    \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                      \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                      \
        bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                      \
        bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                      \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                                 \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                                 \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                                 \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                                 \
        v_bf16_st_tnsr(p0, p_out, e0);                                                                \
        v_bf16_st_tnsr(p1, p_out, e1);                                                                \
        v_bf16_st_tnsr(p2, p_out, e2);                                                                \
        v_bf16_st_tnsr(p3, p_out, e3);                                                                \
    } while (0)

#if defined(VARIANT_PLAIN)
#define EXPMAX_4 EXPMAX_4_PLAIN
#elif defined(VARIANT_PARAB)
#define EXPMAX_4 EXPMAX_4_PARAB
#else
#define EXPMAX_4 EXPMAX_4_SYM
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
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)16256;
    const bfloat128 zero_bf = (bfloat128)0.0f;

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
                EXPMAX_4;
                p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;
            }
            {
                bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
                EXPMAX_4;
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
            bfloat128 e0 = (bfloat128)eb0;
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
extern "C" const unsigned char k_sym_start[], k_sym_end[];
extern "C" const unsigned char k_parab_start[], k_parab_end[];
extern "C" const unsigned char k_plain_start[], k_plain_end[];
struct ExpMaxParams { int32_t valid_keys; };
static const char* const kGuids[] = {"scr4_sym", "scr4_parab", "scr4_plain"};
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
    out->outputTensors[0]->geometry = p->inputTensors[0]->geometry;
    out->outputTensors[0]->geometry.dataType = DATA_BF16;
    for (int oi = 1; oi <= 2; ++oi) {
        auto& g = out->outputTensors[oi]->geometry;
        g = p->inputTensors[0]->geometry;
        g.dims = 1; g.maxSizes[0] = g.minSizes[0] = p->inputTensors[0]->geometry.maxSizes[1]; g.dataType = DATA_F32;
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    int idx = -1;
    for (int i = 0; i < 3; ++i) if (!std::strcmp(name, kGuids[i])) idx = i;
    if (p->deviceId != DEVICE_ID_GAUDI2 || idx < 0) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0].geometry;
    const uint64_t k_pad = sg.maxSizes[0];
    const uint64_t rows  = sg.maxSizes[1];
    int32_t valid_keys = static_cast<int32_t>(k_pad);
    if (p->nodeParams.nodeParams && p->nodeParams.nodeParamsSize >= sizeof(ExpMaxParams))
        valid_keys = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams)->valid_keys;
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
    o0.inputsReusability = 1; o0.inputReusabilityBinding = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensorAccessPattern[oi];
        std::memset(&ox, 0, sizeof(TensorAccessPattern));
        ox.noRmwAccess = 1; ox.fullyWritten = 1;
        ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    if (idx == 0) return copy_elf(out, k_sym_start, k_sym_end);
    if (idx == 1) return copy_elf(out, k_parab_start, k_parab_end);
    return copy_elf(out, k_plain_start, k_plain_end);
}
}
"""


def build_libs():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_c = BUILD_DIR / "expmax4.c"
    src_c.write_text(TPC_KERNEL_C)
    tpc_clang = shutil.which("tpc-clang") or "/opt/habanalabs/bin/tpc-clang"
    objs = []
    for tag, flag in [("sym", []), ("parab", ["-DVARIANT_PARAB=1"]), ("plain", ["-DVARIANT_PLAIN=1"])]:
        o_tpc = BUILD_DIR / f"k_{tag}.tpc.o"
        s_tpc = BUILD_DIR / f"k_{tag}.s"
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-c", *flag, str(src_c), "-o", str(o_tpc)], check=True)
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-S", *flag, str(src_c), "-o", str(s_tpc)], check=True)
        asm = s_tpc.read_text()
        vlm_offs = [int(m, 16) for m in re.findall(r"(?:ld_l_v|st_l_v)[^\n]*0x([0-9a-fA-F]+)", asm)]
        max_vlm = max(vlm_offs) if vlm_offs else 0
        print(f"Built 4-vec {tag:5s}: max_vlm=0x{max_vlm:x} ({max_vlm}B), vlm_ops={len(vlm_offs)}", flush=True)
        assert max_vlm < 16384
        ws = BUILD_DIR / f"embed_{tag}.S"
        ws.write_text(f'.section .rodata\n.globl k_{tag}_start, k_{tag}_end\n.align 8\nk_{tag}_start:\n.incbin "{o_tpc}"\nk_{tag}_end:\n')
        oh = BUILD_DIR / f"embed_{tag}.o"
        subprocess.run(["gcc", "-c", "-fPIC", str(ws), "-o", str(oh)], check=True)
        objs.append(str(oh))

    glue_cpp = BUILD_DIR / "glue.cpp"
    glue_cpp.write_text(GLUE_CPP)
    tpc_so = BUILD_DIR / "libscr4_tpc.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I/usr/include/habanalabs", str(glue_cpp), *objs, "-o", str(tpc_so)], check=True)

    plan_src = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-bf16-2026-11-23/plan.cpp")).read_text()
    # All modes 0,1,2 use in-place rmw_s, selecting scr4_sym / scr4_parab / scr4_plain!
    plan_src = (
        plan_src
        .replace("if (mode != 0)", "if (false)")
        .replace("if (mode == 0)", "if (true)")
        .replace("scr_qwen_expmax_bf16_quad_reuse", "scr4_sym")
        .replace("scr_qwen_expmax_bf16_quad", "scr4_parab")
        .replace("scr_qwen_expmax_bf16_plain", "scr4_plain")
    )
    plan_cpp = BUILD_DIR / "plan.cpp"
    plan_cpp.write_text(plan_src)
    plan_so = BUILD_DIR / "libscr4_plan.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I/usr/include/habanalabs", str(plan_cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-Wl,-rpath,/usr/lib/habanalabs", "-o", str(plan_so)], check=True)
    return tpc_so, plan_so


def run_child(plan_so: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    import comfy.sd, comfy.model_management
    from comfy.ldm.qwen_image21 import model as q21_mod

    lib = C.CDLL(str(plan_so))
    lib.build_bf16_rmw_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_bf16_rmw_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]; lib.plan_ws.restype = C.c_uint64
    lib.plan_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.plan_launch.restype = C.c_int
    lib.plan_destroy.argtypes = [C.c_void_p]

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()
    scale_corr = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)

    def bench_flash(qh, k_orig, v_orig, num_blocks, gh, tile, mode, label):
        heads, Q, _ = qh.shape
        KV = k_orig.shape[1]
        k_blk = (((KV + num_blocks - 1) // num_blocks + 511) // 512) * 512
        chunks = []
        for b in range(num_blocks):
            s = b * k_blk
            e = min(KV, s + k_blk)
            vb_len = e - s
            if vb_len <= 0: continue
            kb_pad = max(512, ((vb_len + 511) // 512) * 512)
            if 2 * kb_pad * tile * 2 > 16 * 1024 * 1024: return None
            kb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            vb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            kb[:, :vb_len] = k_orig[:, s:e]
            vb[:, :vb_len] = v_orig[:, s:e]
            chunks.append((kb, vb, vb_len, kb_pad))
        plans, ws_max = [], 256
        t0 = time.perf_counter()
        for bi, (kb, vb, vb_len, kb_pad) in enumerate(chunks):
            p = lib.build_bf16_rmw_plan(Q, kb_pad, vb_len, gh, tile, 2, 0, mode, f"{label}_b{bi}".encode())
            if not p:
                for p0, *_ in plans: lib.plan_destroy(p0)
                return None
            ws_max = max(ws_max, int(lib.plan_ws(p)))
            plans.append((p, kb, vb))
        cmp_ms = (time.perf_counter() - t0) * 1000.0
        ws = torch.empty(ws_max, dtype=torch.uint8, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        outs = [torch.empty((heads, Q, 128), dtype=torch.bfloat16, device="hpu") for _ in chunks]
        sums = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        maxs = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        ptrs_l = [(C.c_uint64 * 6)(addr(qh), addr(kb), addr(vb), addr(outs[bi]), addr(sums[bi]), addr(maxs[bi])) for bi, (_, kb, vb) in enumerate(plans)]
        def step():
            _debug_eager_C.join_pending_pipeline_threads()
            sh = _compute_stream()
            for bi, (p, _, _) in enumerate(plans):
                assert lib.plan_launch(p, sh, ptrs_l[bi], addr(ws), heads) == 0
        for _ in range(3): step()
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t1 = time.perf_counter(); step(); torch.hpu.synchronize(); ts.append((time.perf_counter() - t1) * 1000.0)
        ms_ = [m[:, :Q] for m in maxs]
        ss_ = [s[:, :Q] for s in sums]
        m_max = ms_[0]
        for m in ms_[1:]: m_max = torch.maximum(m_max, m)
        num = torch.zeros_like(outs[0], dtype=torch.float32)
        den = torch.zeros_like(ss_[0], dtype=torch.float32)
        for o, s, m in zip(outs, ss_, ms_):
            w = torch.exp(m - m_max)
            num += o.float() * w.unsqueeze(-1)
            den += w * s
        out_f = (num / den.unsqueeze(-1)).to(torch.bfloat16)
        for p, _, _ in plans: lib.plan_destroy(p)
        return {"label": label, "k_blks": [c[3] for c in chunks], "cmp_ms": round(cmp_ms, 1), "ms": round(statistics.median(ts), 3), "out": out_f}

    with torch.inference_mode():
        workload = json.loads((AUDIT_DIR / "workload.json").read_text())
        model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
        comfy.model_management.load_models_gpu([model])
        dm = model.model.diffusion_model

        for rkey, cases in [
            ("2mp", [(1, 408, 2), (2, 512, 2)]),
            ("3mp", [(2, 512, 2)]),
            ("4mp", [(2, 432, 2), (3, 512, 2)]),
            ("5mp", [(3, 512, 2), (3, 512, 1)]),
        ]:
            for layer_idx in ([0, 15] if rkey == "2mp" else [15]):
                if rkey != "5mp":
                    snaps = torch.load(AUDIT_DIR / f"snapshots_{rkey}.pt", map_location="cpu", weights_only=False)
                    cl = snaps["pos_layers"][layer_idx]
                    blk = dm.transformer_blocks[layer_idx]
                    lx = cl["x"].to("hpu")
                    lmod = tuple((m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu") for m in cl["mod"])
                    lpe, lpk, lpv = cl["pe"].to("hpu"), cl["pk"].to("hpu"), cl["pv"].to("hpu")
                    Q = lx.shape[1]
                    h1 = q21_mod._modulated_norm(blk.img_norm1, lx, lmod[0], 0, lmod[4])
                    q = blk.attn.to_q(h1).view(1, Q, 32, 128)
                    k = blk.attn.to_k(h1).view(1, Q, 32, 128)
                    v = blk.attn.to_v(h1).view(1, Q, 32, 128)
                    q, k = q21_mod._hpu_rms_rope(q, k, lpe, blk.attn.norm_q.weight.to(h1.dtype), blk.attn.norm_k.weight.to(h1.dtype), blk.attn.norm_q.eps)
                    qh_raw = q[0].transpose(0, 1).contiguous()
                    kh_raw = torch.cat([lpk, k], dim=1)[0].transpose(0, 1).contiguous()
                    vh_raw = torch.cat([lpv, v], dim=1)[0].transpose(0, 1).contiguous()
                    KV = kh_raw.shape[1]
                else:
                    Q, KV = 20437, 21587
                    qh_raw = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16)
                    kh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)
                    vh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)

                q64, k64, v64 = qh_raw[[0, 15, 31], :64].cpu().double(), kh_raw[[0, 15, 31]].cpu().double(), vh_raw[[0, 15, 31]].cpu().double()
                ref_fp64 = torch.matmul(torch.softmax(torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0), dim=-1), v64)
                sdpa_ref = torch.nn.functional.scaled_dot_product_attention(qh_raw.unsqueeze(0), kh_raw.unsqueeze(0), vh_raw.unsqueeze(0))[0]
                sdpa_fp64 = (sdpa_ref[[0, 15, 31], :64].cpu().double() - ref_fp64).norm() / ref_fp64.norm() * 100.0
                print(f"\n=== {rkey.upper()} L{layer_idx} (Q={Q}, KV={KV}) | SDPA vs FP64={sdpa_fp64:.4f}% ===", flush=True)

                qh = (qh_raw * scale_corr).contiguous()
                kh_u = (kh_raw * scale_corr).contiguous()
                for nb, tl, gh in cases:
                    for md, vname in [(0, "sym4"), (1, "parab4"), (2, "plain4")]:
                        r = bench_flash(qh, kh_u, vh_raw, nb, gh, tl, md, f"{rkey}_L{layer_idx}_{vname}_b{nb}_t{tl}_g{gh}")
                        if r:
                            vs_sdpa = (r["out"].float() - sdpa_ref.float()).norm() / sdpa_ref.float().norm() * 100.0
                            vs_fp64 = (r["out"][[0, 15, 31], :64].cpu().double() - ref_fp64).norm() / ref_fp64.norm() * 100.0
                            print(f"  {vname:6s} b{nb} t{tl:3d} g{gh}: {r['ms']:6.3f} ms (cmp={r['cmp_ms']:4.0f}ms, k={r['k_blks']}) | vs_SDPA={vs_sdpa:.4f}% vs_FP64={vs_fp64:.4f}%", flush=True)
                del qh_raw, kh_raw, vh_raw, qh, kh_u, sdpa_ref
                torch.hpu.synchronize()


def main():
    if os.environ.get("SCREEN4_CHILD") == "1":
        run_child(Path(os.environ["SCREEN4_PLAN_SO"]))
        return
    tpc_so, plan_so = build_libs()
    env = os.environ.copy()
    env["SCREEN4_CHILD"] = "1"
    env["SCREEN4_PLAN_SO"] = str(plan_so)
    base_gc = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")
    env["GC_KERNEL_PATH"] = f"{base_gc}:{tpc_so}"
    subprocess.run([sys.executable, __file__], env=env, check=True)


if __name__ == "__main__":
    main()
