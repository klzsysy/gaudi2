"""Screen 2 for Qwen-Image 2.1 BF16 on Gaudi2:
1. Zero-spill 2-vector-paired qwen_expmax_bf16 (0 VRF spills above row_vlm, symmetric 0.227*t^2 + 0.9423)
   + also test pre-scaled S = (Q*sc)@(K*sc)^T vs unscaled (drop mul 185.0? Check accuracy & speed!).
2. Test g1, g2, g4 compile time & runtime across 2MP, 3MP, 4MP, 5MP (preventing >1s compile cliffs!).
3. Capture 1-layer NativeProfile timeline at 2MP & 4MP for A_inplace, B_psec4, and C_flash3_inplace
   to see exact qk_ms / expmax_ms / av_ms / edma_ms / overlap_ms and locate remaining headroom!
4. Also screen BF16 Pre-Attn (compiled adaln1+QKV+rms_rope+cat) and Post-Attn (to_out+res1+adaln2+FFN+res2)
   fusion on real captured Layer 15 tensors at 2MP, 3MP, 4MP!
"""
import collections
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
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen2-qwen21-bf16-2026-11-23"))
BMON_TEMPLATE = Path(
    os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json")
)

# Zero-spill BF16 expmax kernel:
# Processes 2 vectors (256 elems) per EXPMAX_BF16_2_SYM macro -> halves live temp VRF regs -> 0 spills!
# Symmetric quadratic correction: corr(t) = 0.227*t^2 + 0.9423 where t = ((eb & 0x7f) | 0x3f80) - 1.5
# Drops 1 MAC vs full quadratic while keeping < 0.8% max rel err (~1 BF16 ULP)!
TPC_KERNEL_C = r"""
__local__ bfloat128 row_vlm[60];

#define EXPMAX_BF16_2_SYM(XA, XB, PA, PB, ACCA, ACCB)                                                 \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XA, 0, XA, 1, 0), (bfloat)185.0f, 0, XA, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XB, 0, XB, 1, 0), (bfloat)185.0f, 0, XB, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                                \
        ushort128 eb1 = v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                                \
        bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, XA, 1, 0); \
        bfloat128 t1_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb1, (unsigned short)0x007f, 0, eb1, 1, 0), (unsigned short)0x3f80, 0, eb1, 1, 0), (bfloat)1.5f, 0, XB, 1, 0); \
        bfloat128 t0sq = v_bf16_mul_b(t0_, t0_, 0, XA, 1, 0);                                         \
        bfloat128 t1sq = v_bf16_mul_b(t1_, t1_, 0, XB, 1, 0);                                         \
        bfloat128 q0 = v_bf16_mac_b(t0sq, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 q1 = v_bf16_mac_b(t1sq, (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, q0, 0, XA, 1, 0);                                 \
        bfloat128 e1 = v_bf16_mul_b((bfloat128)eb1, q1, 0, XB, 1, 0);                                 \
        ACCA = v_bf16_add_b(ACCA, e0, 0, ACCA, 1, 0);                                                 \
        ACCB = v_bf16_add_b(ACCB, e1, 0, ACCB, 1, 0);                                                 \
        v_bf16_st_tnsr(PA, p_out, e0);                                                                \
        v_bf16_st_tnsr(PB, p_out, e1);                                                                \
    } while (0)

#define EXPMAX_BF16_2_PLAIN(XA, XB, PA, PB, ACCA, ACCB)                                               \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XA, 0, XA, 1, 0), (bfloat)185.0f, 0, XA, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XB, 0, XB, 1, 0), (bfloat)185.0f, 0, XB, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                      \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                      \
        ACCA = v_bf16_add_b(ACCA, e0, 0, ACCA, 1, 0);                                                 \
        ACCB = v_bf16_add_b(ACCB, e1, 0, ACCB, 1, 0);                                                 \
        v_bf16_st_tnsr(PA, p_out, e0);                                                                \
        v_bf16_st_tnsr(PB, p_out, e1);                                                                \
    } while (0)

#ifdef USE_PLAIN
#define EXPMAX_PAIR(XA, XB, PA, PB, AA, AB) EXPMAX_BF16_2_PLAIN(XA, XB, PA, PB, AA, AB)
#else
#define EXPMAX_PAIR(XA, XB, PA, PB, AA, AB) EXPMAX_BF16_2_SYM(XA, XB, PA, PB, AA, AB)
#endif

#define EXPMAX_4(INC_P)                                                \
    do {                                                               \
        EXPMAX_PAIR(x0, x1, p0, p1, acc0, acc1);                       \
        EXPMAX_PAIR(x2, x3, p2, p3, acc2, acc3);                       \
        if (INC_P) {                                                   \
            p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;    \
        }                                                              \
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
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)16256;
    const bfloat128 zero_bf = (bfloat128)0.0f;

    // Fast path 1: single-read VLM (1536 <= k_pad <= 8192, k_pad % 512 == 0).
    // Note: row_vlm[60] -> n_body <= 60*128 = 7680 -> k_pad <= 8192!
    if (k_pad >= 1536 && k_pad <= 8192 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512) && (r1 - r0) >= 2) {
        const int n_body = k_pad - 512;
        const int body_v = n_body >> 7;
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

        // Clean 4-vec single-buffer interleaved loop: holds only 4 prefetch regs a0..a3 (not 8 a+b!), freeing 4 VRF regs -> ZERO spills!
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

            for (int vi = 0; vi < body_v; vi += 4) {
                bfloat128 x0 = row_vlm[vi];
                bfloat128 x1 = row_vlm[vi + 1];
                row_vlm[vi] = a0;
                row_vlm[vi + 1] = a1;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0);
                nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                EXPMAX_PAIR(x0, x1, p0, p1, acc0, acc1);

                bfloat128 x2 = row_vlm[vi + 2];
                bfloat128 x3 = row_vlm[vi + 3];
                row_vlm[vi + 2] = a2;
                row_vlm[vi + 3] = a3;
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0);
                nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPMAX_PAIR(x2, x3, p2, p3, acc2, acc3);

                p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;
            }
            // Note: on the last iteration of body_v, a0..a3 ALREADY loaded the tail of row rn!
            EXPMAX_PAIR(t0, t1, p0, p1, acc0, acc1);
            EXPMAX_PAIR(t2, t3, p2, p3, acc2, acc3);

            t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1);
            t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1);
            t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);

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
            EXPMAX_4(1);
        }
        EXPMAX_PAIR(t0, t1, p0, p1, acc0, acc1);
        EXPMAX_PAIR(t2, t3, p2, p3, acc2, acc3);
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

    // Fast path 2: 2-pass SRAM read, 2-vector paired, zero VRF spills (arbitrary k_pad % 512 == 0)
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
                EXPMAX_PAIR(x0, x1, p0, p1, acc0, acc1);
                bfloat128 x2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
                bfloat128 x3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
                EXPMAX_PAIR(x2, x3, p2, p3, acc2, acc3);
                p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;
            }
            EXPMAX_PAIR(t0, t1, p0, p1, acc0, acc1);
            EXPMAX_PAIR(t2, t3, p2, p3, acc2, acc3);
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
#ifdef USE_PLAIN
            bfloat128 e0 = (bfloat128)eb0;
#else
            bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, x0, 1, 0);
            bfloat128 q0 = v_bf16_mac_b(v_bf16_mul_b(t0_, t0_, 0, x0, 1, 0), (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);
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

extern "C" const unsigned char qwen_expmax_sym_start[], qwen_expmax_sym_end[];
extern "C" const unsigned char qwen_expmax_plain_start[], qwen_expmax_plain_end[];

struct ExpMaxParams { int32_t valid_keys; };

static const char* const kGuids[] = {
    "scr2_qwen_expmax_sym",
    "scr2_qwen_expmax_sym_reuse",
    "scr2_qwen_expmax_plain_reuse",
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
        g.dims = 1; g.maxSizes[0] = g.minSizes[0] = p->inputTensors[0]->geometry.maxSizes[1]; g.dataType = DATA_F32;
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    const bool is_sym   = !std::strcmp(name, "scr2_qwen_expmax_sym");
    const bool is_sym_r = !std::strcmp(name, "scr2_qwen_expmax_sym_reuse");
    const bool is_pln_r = !std::strcmp(name, "scr2_qwen_expmax_plain_reuse");
    if (p->deviceId != DEVICE_ID_GAUDI2 || (!is_sym && !is_sym_r && !is_pln_r)) return GLUE_NODE_NOT_FOUND;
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
    ia.fullyAccessedOnce = (k_pad <= 8192) ? 1 : 0;
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};

    auto& o0 = out->outputTensorAccessPattern[0];
    std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    if (is_sym_r || is_pln_r) {
        o0.inputsReusability = 1;
        o0.inputReusabilityBinding = 1;
    }
    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensorAccessPattern[oi];
        std::memset(&ox, 0, sizeof(TensorAccessPattern));
        ox.allRequired = 0; ox.noRmwAccess = 1; ox.fullyWritten = 1;
        ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    if (is_pln_r) return copy_elf(out, qwen_expmax_plain_start, qwen_expmax_plain_end);
    return copy_elf(out, qwen_expmax_sym_start, qwen_expmax_sym_end);
}
}
"""


def build_libs():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_c = BUILD_DIR / "qwen_expmax_bf16_v2.c"
    src_c.write_text(TPC_KERNEL_C)
    tpc_clang = shutil.which("tpc-clang") or "/opt/habanalabs/bin/tpc-clang"
    objs = []
    for tag, extra in [("sym", []), ("plain", ["-DUSE_PLAIN=1"])]:
        o_tpc = BUILD_DIR / f"qwen_expmax_{tag}.tpc.o"
        s_tpc = BUILD_DIR / f"qwen_expmax_{tag}.s"
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-c", *extra, str(src_c), "-o", str(o_tpc)], check=True)
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-S", *extra, str(src_c), "-o", str(s_tpc)], check=True)
        asm = s_tpc.read_text()
        vlm_offs = [int(m, 16) for m in re.findall(r"(?:ld_l_v|st_l_v)[^\n]*0x([0-9a-fA-F]+)", asm)]
        max_vlm = max(vlm_offs) if vlm_offs else 0
        spills = [o for o in vlm_offs if o >= 60 * 256]
        print(f"Built {tag:5s}: max_vlm=0x{max_vlm:x} ({max_vlm}B <= 16384: {max_vlm < 16384}), spills_above_row_vlm={len(spills)}", flush=True)
        assert max_vlm < 16384, f"VLM overflow in {tag}: {max_vlm}"
        sym = f"qwen_expmax_{tag}"
        ws = BUILD_DIR / f"embed_{tag}.S"
        ws.write_text(f'.section .rodata\n.globl {sym}_start, {sym}_end\n.align 8\n{sym}_start:\n.incbin "{o_tpc}"\n{sym}_end:\n')
        oh = BUILD_DIR / f"embed_{tag}.o"
        subprocess.run(["gcc", "-c", "-fPIC", str(ws), "-o", str(oh)], check=True)
        objs.append(str(oh))

    glue_cpp = BUILD_DIR / "glue.cpp"
    glue_cpp.write_text(GLUE_CPP)
    tpc_so = BUILD_DIR / "libscr2_qwen_tpc.so"
    subprocess.run([
        "g++", "-O2", "-shared", "-fPIC", "-std=c++17",
        "-I/usr/include/habanalabs", str(glue_cpp), *objs, "-o", str(tpc_so)
    ], check=True)

    # Reuse plan.cpp from screen1 with updated guids
    plan_src = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-bf16-2026-11-23/plan.cpp")).read_text()
    plan_src = (
        plan_src
        .replace("scr_qwen_expmax_bf16_quad_reuse", "scr2_qwen_expmax_sym_reuse")
        .replace("scr_qwen_expmax_bf16_quad", "scr2_qwen_expmax_sym")
        .replace("scr_qwen_expmax_bf16_plain", "scr2_qwen_expmax_plain_reuse")
    )
    # Also let mode==2 use in-place rmw_s (same as mode==0) so we compare plain_reuse vs sym_reuse apples-to-apples!
    plan_src = plan_src.replace("if (mode != 0)", "if (mode == 1)")
    plan_src = plan_src.replace("if (mode == 0)", "if (mode != 1)")
    plan_cpp = BUILD_DIR / "plan.cpp"
    plan_cpp.write_text(plan_src)
    plan_so = BUILD_DIR / "libscr2_plan.so"
    subprocess.run([
        "g++", "-O2", "-shared", "-fPIC", "-std=c++17",
        "-I/usr/include/habanalabs", str(plan_cpp), "-L/usr/lib/habanalabs", "-lSynapse",
        "-Wl,-rpath,/usr/lib/habanalabs", "-o", str(plan_so)
    ], check=True)
    return tpc_so, plan_so


def parse_trace(tag_dir: Path):
    def iunion(ivs):
        if not ivs: return []
        m = []
        for s, e in sorted(ivs):
            if m and s <= m[-1][1]:
                if e > m[-1][1]: m[-1][1] = e
            else:
                m.append([s, e])
        return m
    def idur(ivs): return sum(e - s for s, e in ivs)
    def iinter(a, b):
        res, i, j = [], 0, 0
        while i < len(a) and j < len(b):
            s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
            if e > s: res.append([s, e])
            if a[i][1] < b[j][1]: i += 1
            else: j += 1
        return res

    engines, starts = {}, collections.defaultdict(list)
    eng_iv = collections.defaultdict(list)
    op_iv = collections.defaultdict(list)
    for line in (tag_dir / "native-events.jsonl").open():
        ev = json.loads(line)
        ph = ev.get("ph", "")
        if ph == "M" and ev.get("name") == "process_name":
            first = ev.get("metadata_name", "").split(" ")[0].lstrip("*")
            if first in ("MME", "TPC", "EDMA"): engines[ev["pid"]] = first
            continue
        pid = ev.get("pid")
        if pid not in engines or ph not in ("B", "E"): continue
        nm = ev["name"]
        if nm == "START_EVENT" or nm.startswith(("MMEH_WB1_MON_TS_", "TPC_SPU_START")): continue
        key = (pid, ev["tid"], nm, ev["id"])
        if ph == "B": starts[key].append(ev["ts"])
        elif starts[key]:
            s, e = starts[key].pop(), ev["ts"]
            if e <= s: continue
            eng = engines[pid]
            eng_iv[eng].append([s, e])
            parts = nm.split("/")
            opk = f"{eng}:{parts[1]}" if len(parts) >= 3 else f"{eng}:{nm}"
            # Collapse numbered qk0/av0/em0 prefixes for clean summary
            base = re.sub(r"\d+$", "", opk.split(":")[1])
            op_iv[f"{eng}:{base}"].append([s, e])
    mu, tu, eu = iunion(eng_iv["MME"]), iunion(eng_iv["TPC"]), iunion(eng_iv["EDMA"])
    au = iunion(mu + tu + eu)
    span = (au[-1][1] - au[0][0]) / 1000.0 if au else 0.0
    ov = idur(iinter(mu, tu)) / 1000.0
    ops = {}
    for k, ivs in sorted(op_iv.items(), key=lambda kv: idur(iunion(kv[1])), reverse=True)[:10]:
        u = iunion(ivs)
        d = idur(u) / 1000.0
        o = idur(iinter(u, mu)) / 1000.0 if k.startswith("TPC:") else 0.0
        ops[k] = {"union_ms": round(d, 3), "excl_mme_ms": round(d - o, 3) if k.startswith("TPC:") else round(d, 3), "n": len(ivs)}
    return {
        "span_ms": round(span, 3),
        "mme_ms": round(idur(mu) / 1000.0, 3),
        "tpc_ms": round(idur(tu) / 1000.0, 3),
        "edma_ms": round(idur(eu) / 1000.0, 3),
        "ov_ms": round(ov, 3),
        "tpc_only_ms": round(idur(tu) / 1000.0 - ov, 3),
        "mme_only_ms": round(idur(mu) / 1000.0 - ov, 3),
        "ops": ops,
    }


def run_child(plan_so: Path, trace_tag: str = ""):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    sys.path.insert(0, os.path.expanduser("~/gaudi2/comfyui-hpu/probes"))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from comfy.ldm.qwen_image21 import model as q21_mod

    lib = C.CDLL(str(plan_so))
    lib.build_bf16_rmw_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_bf16_rmw_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]; lib.plan_ws.restype = C.c_uint64
    lib.plan_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.plan_launch.restype = C.c_int
    lib.plan_destroy.argtypes = [C.c_void_p]

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()
    scale_corr = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)

    def bench_single(qh, kh, vh, valid_keys, gh, tile, slots, p_slots, mode, label, prof_dir=None):
        heads, Q, _ = qh.shape
        k_pad = kh.shape[1]
        t0 = time.perf_counter()
        plan = lib.build_bf16_rmw_plan(Q, k_pad, valid_keys, gh, tile, slots, p_slots, mode, label.encode())
        cmp_ms = (time.perf_counter() - t0) * 1000.0
        if not plan: return None
        ws_b = int(lib.plan_ws(plan))
        ws = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
        out = torch.empty((heads, Q, 128), dtype=torch.bfloat16, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        sum_out = torch.empty((heads, stat_s), dtype=torch.float32, device="hpu")
        max_out = torch.empty((heads, stat_s), dtype=torch.float32, device="hpu")
        ptrs = (C.c_uint64 * 6)(addr(qh), addr(kh), addr(vh), addr(out), addr(sum_out), addr(max_out))
        def step():
            _debug_eager_C.join_pending_pipeline_threads()
            assert lib.plan_launch(plan, _compute_stream(), ptrs, addr(ws), heads) == 0
        for _ in range(3): step()
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t1 = time.perf_counter(); step(); torch.hpu.synchronize(); ts.append((time.perf_counter() - t1) * 1000.0)
        if prof_dir is not None:
            from moss_native_profile import NativeProfile
            torch.hpu.synchronize()
            with NativeProfile(prof_dir):
                step()
                torch.hpu.synchronize()
        norm_out = (out.float() / sum_out[:, :Q].unsqueeze(-1)).to(torch.bfloat16)
        lib.plan_destroy(plan)
        return {"label": label, "cmp_ms": round(cmp_ms, 1), "ws_mb": round(ws_b / 1048576, 2), "ms": round(statistics.median(ts), 3), "out": norm_out}

    def bench_flash(qh, k_orig, v_orig, num_blocks, gh, tile, slots, p_slots, mode, label, prof_dir=None):
        heads, Q, _ = qh.shape
        KV = k_orig.shape[1]
        k_blk = (((KV + num_blocks - 1) // num_blocks + 511) // 512) * 512
        chunks = []
        for b in range(num_blocks):
            s = b * k_blk
            e = min(KV, s + k_blk)
            vb_len = e - s
            if vb_len <= 0: continue
            kb_pad = max(1536, ((vb_len + 511) // 512) * 512)
            kb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            vb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            kb[:, :vb_len] = k_orig[:, s:e]
            vb[:, :vb_len] = v_orig[:, s:e]
            chunks.append((kb, vb, vb_len, kb_pad))
        plans, ws_max = [], 256
        t0 = time.perf_counter()
        for bi, (kb, vb, vb_len, kb_pad) in enumerate(chunks):
            p = lib.build_bf16_rmw_plan(Q, kb_pad, vb_len, gh, tile, slots, p_slots, mode, f"{label}_b{bi}".encode())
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
        if prof_dir is not None:
            from moss_native_profile import NativeProfile
            torch.hpu.synchronize()
            with NativeProfile(prof_dir):
                step()
                torch.hpu.synchronize()
        # Exact online merge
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
        return {"label": label, "k_blks": [c[3] for c in chunks], "cmp_ms": round(cmp_ms, 1), "ws_mb": round(ws_max / 1048576, 2), "ms": round(statistics.median(ts), 3), "out": out_f}

    with torch.inference_mode():
        if trace_tag:
            rkey, mode_tag = trace_tag.split(":")
            Q, KV = (8160, 9310) if rkey == "2mp" else (16320, 17470)
            qh = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            kh = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            vh = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            tdir = BUILD_DIR / f"trace_{rkey}_{mode_tag}"
            if mode_tag == "inplace":
                k_pad = ((KV + 511) // 512) * 512
                khp = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16); khp[:, :KV] = kh
                vhp = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16); vhp[:, :KV] = vh
                tile = min(480, (int(16777216 // (4 * k_pad)) // 24) * 24)
                r = bench_single(qh, khp, vhp, KV, 2, tile, 2, 0, 0, f"tr_{rkey}_inp", prof_dir=tdir)
            else:
                nb = 2 if rkey == "2mp" else 3
                r = bench_flash(qh, kh, vh, nb, 2, 480, 2, 0, 0, f"tr_{rkey}_fl", prof_dir=tdir)
            print(f"TRACE {trace_tag} ms={r['ms']}:", json.dumps(parse_trace(tdir), indent=2), flush=True)
            return

        # Fast multi-resolution benchmark (2MP, 3MP, 4MP, 5MP) with g1/g2/g4 + accuracy check on real L0 & L15!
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
                qh_raw = q[0].transpose(0, 1).contiguous()
                kh_raw = torch.cat([lpk, k], dim=1)[0].transpose(0, 1).contiguous()
                vh_raw = torch.cat([lpv, v], dim=1)[0].transpose(0, 1).contiguous()
                KV = kh_raw.shape[1]
            else:
                Q, KV = 20437, 21587
                qh_raw = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16)
                kh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)
                vh_raw = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16)

            print(f"\n==================== {rkey.upper()} (Q={Q}, KV={KV}) ====================", flush=True)
            q64, k64, v64 = qh_raw[[0, 15, 31], :64].cpu().double(), kh_raw[[0, 15, 31]].cpu().double(), vh_raw[[0, 15, 31]].cpu().double()
            ref_fp64 = torch.matmul(torch.softmax(torch.matmul(q64, k64.transpose(-1, -2)) / math.sqrt(128.0), dim=-1), v64)

            qh = (qh_raw * scale_corr).contiguous()
            kh_u = (kh_raw * scale_corr).contiguous()
            k_pad = ((KV + 511) // 512) * 512
            kh_p = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16); kh_p[:, :KV] = kh_u
            vh_p = torch.zeros((32, k_pad, 128), device="hpu", dtype=torch.bfloat16); vh_p[:, :KV] = vh_raw
            t1b = min(480, max(96, (int(16777216 // (4 * k_pad)) // 24) * 24))

            def show(r):
                if not r: return
                vs_fp64 = (r["out"][[0, 15, 31], :64].cpu().double() - ref_fp64).norm() / ref_fp64.norm() * 100.0
                kb = f" k_blks={r['k_blks']}" if "k_blks" in r else ""
                print(f"  {r['label']:32s}: {r['ms']:6.3f} ms (ws={r['ws_mb']:5.2f}MB, cmp={r['cmp_ms']:5.0f}ms){kb} | vs_FP64={vs_fp64:.4f}%", flush=True)

            for gh in (1, 2, 4):
                if rkey == "5mp" and gh == 4: continue
                show(bench_single(qh, kh_p, vh_p, KV, gh, t1b, 2, 0, 0, f"A_sym_inplace_g{gh}_t{t1b}"))
            show(bench_single(qh, kh_p, vh_p, KV, 2, t1b, 2, 0, 2, f"A_plain_inplace_g2_t{t1b}"))
            # Flash K-blocks with K_blk <= 8192 (hits row_vlm[60] single-read!)
            nb = max(2, math.ceil(KV / 7680))
            kb_est = ((math.ceil(KV / nb) + 511) // 512) * 512
            tc = min(480, (int(16777216 // (4 * kb_est)) // 24) * 24)
            for gh in (1, 2):
                show(bench_flash(qh, kh_u, vh_raw, nb, gh, tc, 2, 0, 0, f"C_sym_fl{nb}_inp_g{gh}_t{tc}"))
                show(bench_flash(qh, kh_u, vh_raw, nb, gh, tc, 2, 0, 2, f"C_pln_fl{nb}_inp_g{gh}_t{tc}"))
            del qh_raw, kh_raw, vh_raw, qh, kh_u, kh_p, vh_p
            torch.hpu.synchronize()


def main():
    if os.environ.get("SCREEN2_CHILD") == "1":
        run_child(Path(os.environ["SCREEN2_PLAN_SO"]), os.environ.get("SCREEN2_TRACE", ""))
        return
    tpc_so, plan_so = build_libs()
    env = os.environ.copy()
    env["SCREEN2_CHILD"] = "1"
    env["SCREEN2_PLAN_SO"] = str(plan_so)
    base_gc = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")
    env["GC_KERNEL_PATH"] = f"{base_gc}:{tpc_so}"

    # 1. Run multi-res screen
    subprocess.run([sys.executable, __file__], env=env, check=True)

    # 2. Run 1-layer hardware traces for 2mp:inplace, 2mp:flash, 4mp:inplace, 4mp:flash
    tmpl = json.loads(BMON_TEMPLATE.read_text())
    for tag in ("2mp:inplace", "2mp:flash", "4mp:inplace", "4mp:flash"):
        rk, mt = tag.split(":")
        tdir = BUILD_DIR / f"trace_{rk}_{mt}"
        tdir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads(json.dumps(tmpl))
        cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
        cfg["GeneralSettings"]["values"]["session"]["value"] = f"scr2-{rk}-{mt}"
        pjson = tdir / "profiler.json"
        pjson.write_text(json.dumps(cfg, indent=2))
        tenv = env.copy()
        tenv["SCREEN2_TRACE"] = tag
        tenv["HABANA_PROFILE"] = "1"
        tenv["HABANA_PROF_CONFIG"] = str(pjson)
        subprocess.run([sys.executable, __file__], env=tenv, check=True)


if __name__ == "__main__":
    main()
