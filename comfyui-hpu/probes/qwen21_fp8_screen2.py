"""Screen 2 for Qwen-Image 2.1 FP8 DiT Phase-2 on Gaudi2:
Build, asm-verify, accuracy-check, and benchmark the 4 Qwen FP8 TPC-C block kernels
and full compiled pre_attn + RMW + post_attn_ffn block on real captured Layer 15 2MP pos inputs:
  1. qwen_qkv_prep_fp8          (0-VLM interleaved QK-RMSNorm+RoPE + prefix cat + pad + per-head V FP8 all_lanes)
  2. qwen_hnd_scale_sum_quant   (12 KiB VLM, 32 heads, 8x batched FP32 div, HND->NHD + FP8 quant)
  3. qwen_res_adaln_quant       (8 KiB VLM, dim=4096, gated residual + exact FP32 LayerNorm*(1+s) + FP8 quant, has_res=0/1)
  4. qwen_swiglu_quant          (15 KiB hybrid VLM vs 0-VLM 2-pass vs PyTorch compiled SwiGLU+quant, dim=12288)
  5. Full Layer 15 block benchmark comparing:
     - Baseline Plan A+B (current 72ff96aa)
     - Candidate A: PyTorch pre_adaln + qwen_qkv_prep + RMW FP8 + qwen_hnd_scale_sum_quant + qwen_res_adaln_quant + SwiGLU variants
     - Candidate B: qwen_adaln_quant (has_res=0) in pre_attn vs PyTorch adaln+quant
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
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen2-qwen21-fp8-2026-11-26"))

QKV_PREP_C = r"""
// Fused Qwen-Image 2.1 Q/K FP32 RMSNorm + interleaved RoPE + prefix K/V concat + 512-pad
// + Q/K scale + HND transpose + per-head V FP8 E4M3 quantization (all_lanes 256-row permuted).
// 0 B VLM, 0 spills.
// Inputs:
//   q_raw    : [4096, Q] BF16
//   k_raw    : [4096, Q] BF16
//   v_raw    : [4096, Q] BF16
//   pk       : [128, 32, P] BF16
//   pv       : [128, 32, P] BF16
//   qn_w     : [128] BF16
//   kn_w     : [128] BF16
//   pe_cs    : [128, Q] FP32 (0..63 = cos64, 64..127 = sin64)
// Outputs:
//   qh_out   : [128, Q, 32] BF16
//   kh_out   : [128, k_pad, 32] BF16
//   vh_q_out : [256, k_pad/2, 32] FP8 E4M3 (zero-copy view [128, k_pad, 32])
//   v_scales : [64, 32] FP32

static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

void main(tensor q_raw, tensor k_raw, tensor v_raw,
          tensor pk, tensor pv, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out, tensor vh_q_out, tensor v_scales,
          int Q, int P, int k_pad, float eps, float q_scale, float k_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_128 = 1.0f / 128.0f;
    const float inv_240 = 1.0f / 240.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const bfloat128 ksc_bf = (bfloat128)(bfloat)k_scale;
    const int kv_len = P + Q;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale;
    float64 kw0 = kwf.v1 * k_scale, kw1 = kwf.v2 * k_scale;

    for (int h = begin[0]; h < end[0] && h < 32; ++h) {
        const int col = h * 128;
        bfloat128 vmax0 = zero_bf, vmax1 = zero_bf;

        // 1. Copy prefix K (with k_scale if != 1.0) and scan prefix V for amax
        int p = 0;
        for (; p + 1 < P; p += 2) {
            bfloat128 pk0 = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
            bfloat128 pk1 = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk);
            if (k_scale != 1.0f) {
                pk0 = v_bf16_mul_b(pk0, ksc_bf, 0, pk0, 1, 0);
                pk1 = v_bf16_mul_b(pk1, ksc_bf, 0, pk1, 1, 0);
            }
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, pk0);
            v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, pk1);
            bfloat128 pv0 = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            bfloat128 pv1 = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(pv0, 0, pv0, 1, 0), 0, vmax0, 1, 0);
            vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(pv1, 0, pv1, 1, 0), 0, vmax1, 1, 0);
        }
        if (p < P) {
            bfloat128 pk0 = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
            if (k_scale != 1.0f) pk0 = v_bf16_mul_b(pk0, ksc_bf, 0, pk0, 1, 0);
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, pk0);
            bfloat128 pv0 = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(pv0, 0, pv0, 1, 0), 0, vmax0, 1, 0);
        }

        // 2. Target Q/K RMSNorm + interleaved RoPE + HND store + target V amax scan (2 rows unrolled)
        int r = 0;
        for (; r + 1 < Q; r += 2) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
            float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);

            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 qB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float128 kB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            bfloat128 vA = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, v_raw);
            bfloat128 vB = v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, v_raw);

            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eps);
            float64 qrB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qB.v1 * qB.v1 + qB.v2 * qB.v2, m32) * inv_128 + eps);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + eps);
            float64 krB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kB.v1 * kB.v1 + kB.v2 * kB.v2, m32) * inv_128 + eps);

            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 q0B = qB.v1 * qrB * qw0, q1B = qB.v2 * qrB * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            float64 k0B = kB.v1 * krB * kw0, k1B = kB.v2 * krB * kw1;

            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0B * cB - q1B * sB, q1B * cB + q0B * sB}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r + 1, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0B * cB - k1B * sB, k1B * cB + k0B * sB}, SW_RHNE, zero_bf, 1, 0));

            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(vA, 0, vA, 1, 0), 0, vmax0, 1, 0);
            vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(vB, 0, vB, 1, 0), 0, vmax1, 1, 0);
        }
        if (r < Q) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            bfloat128 vA = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, v_raw);
            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eps);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + eps);
            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(vA, 0, vA, 1, 0), 0, vmax0, 1, 0);
        }
        for (int rp = kv_len; rp < k_pad; ++rp) {
            v_bf16_st_tnsr((int5){0, rp, h, 0, 0}, kh_out, zero_bf);
        }

        // 3. Per-head V scale + paired 256B coalesced all_lanes V_fp8 quant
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
                // Hot branchless fast path: purely inside v_raw!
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
                // Purely inside pv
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
                // Boundary block (straddles P or kv_len)
                for (int j = 0; j < 128; ++j) {
                    const int sl = src_base + j;
                    const int sh = src_base + 128 + j;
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

HND_SCALE_SUM_Q_C = r"""
// Fused Qwen-Image 2.1 attention output scaling (v_scale[h] / sum[h, r]) + HND->NHD (32 heads -> 4096)
// + per-row dynamic FP8 E4M3 quantization.
// VLM: 32*256B + 8*256B + 8*256B = 12 KiB <= 16 KiB small VLM (0 spills).
__local__ bfloat128 row0_vlm[32];
__local__ float64 hs_vlm[8];
__local__ float64 eff_vlm[8];

#define APPLY_HEAD(H_IDX, DG_IDX)                                                                    \
    do {                                                                                             \
        float64 e0 = v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFF, DG_IDX, DG_IDX, DG_IDX, DG_IDX,      \
                                                SW_MDG_ALL, s0, 1, 0);                               \
        bfloat128 hs0 = v_convert_f32_to_bf16_all_b((float128){e0, e0}, SW_RHNE, (bfloat128){0}, 1, 0); \
        bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, (H_IDX), 0, 0}, attn_in), hs0, 0, hs0, 1, 0); \
        row0_vlm[(H_IDX)] = v0;                                                                      \
        amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);                  \
    } while (0)

void main(tensor attn_in, tensor head_scales, tensor sum_in, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int dg_all = SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int g = 0; g < 8; ++g) {
        const int h0 = g << 2;
        float64 v = (float64)s_f32_ld_g(gen_addr((int5){0, h0, 0, 0, 0}, head_scales));
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g(gen_addr((int5){0, h0 + 1, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g(gen_addr((int5){0, h0 + 2, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g(gen_addr((int5){0, h0 + 3, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        hs_vlm[g] = v;
    }

    for (int r_blk = r0; r_blk < r1; r_blk += 8) {
        const int r_end = (r_blk + 8 < r1) ? (r_blk + 8) : r1;
        for (int g = 0; g < 8; ++g) {
            const int h0 = g << 2;
            float64 sm = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, sum_in);
            sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, sum_in),
                                        0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
            sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, sum_in),
                                        0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
            sm = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, sum_in),
                                        0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, sm, 1, 0);
            eff_vlm[g] = hs_vlm[g] / v_f32_max_b(sm, 1e-12f, 0, sm, 1, 0);
        }

        for (int k = 0; r_blk + k < r_end; ++k) {
            const int r = r_blk + k;
            const uchar256 lut0 = (uchar256)(uint64)(0x80808080u + (unsigned)k * 0x01010101u);
            bfloat128 amax0 = (bfloat128)0.0f;
            for (int g = 0; g < 8; ++g) {
                const int h0 = g << 2;
                float64 ef = eff_vlm[g];
                float64 s0 = v_f32_shuffle_b(ef, lut0, 0, ef, 1, 0);
                s0 = v_f32_mov_group_b(s0, 0xFFFFFFFF, dg_all, s0, 1, 0);
                APPLY_HEAD(h0, 0);
                APPLY_HEAD(h0 + 1, 1);
                APPLY_HEAD(h0 + 2, 2);
                APPLY_HEAD(h0 + 3, 3);
            }
            float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
            float64 sc0 = v_f32_max_b(v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32), 1e-12f, 0, af0.v1, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
            float64 is0 = (float64)1.0f / sc0;
            bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, (bfloat128){0}, 1, 0);
            for (int h = 0; h < 32; h += 2) {
                bfloat128 a0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
                bfloat128 a1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
                v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q,
                    v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

RES_ADALN_Q_C = r"""
// Fused Qwen-Image 2.1 optional gated residual (mid = x + res * gate) + exact FP32 LayerNorm (no affine)
// + *(1 + scale) + per-row dynamic FP8 E4M3 quantization.
// Supports dim % 256 == 0, dim <= 4096 (row_vlm[32] = 8 KiB <= 16 KiB small VLM, 0 spills).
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
        float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (has_res) {
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
                bfloat128 x0 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p0, res), v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p0, x), 0, 1, 0);
                bfloat128 x1 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p1, res), v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p1, x), 0, 1, 0);
                v_bf16_st_tnsr(p0, out_x, x0);
                v_bf16_st_tnsr(p1, out_x, x1);
                row_vlm[j] = x0;
                row_vlm[j + 1] = x1;
                float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
                s0 = s0 + f0.v1; s1 = s1 + f0.v2; s2 = s2 + f1.v1; s3 = s3 + f1.v2;
            }
        } else {
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x);
                row_vlm[j] = x0;
                row_vlm[j + 1] = x1;
                float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
                s0 = s0 + f0.v1; s1 = s1 + f0.v2; s2 = s2 + f1.v1; s3 = s3 + f1.v2;
            }
        }
        float64 mean = v_f32_reduce_nolut_noshuffle_add((s0 + s1) + (s2 + s3), m32) * inv_dim;

        // Pass 1b over VLM (0 HBM reads) for exact centered variance
        float64 v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int j = 0; j < n128; j += 2) {
            float128 f0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            float64 d0 = f0.v1 - mean, d1 = f0.v2 - mean, d2 = f1.v1 - mean, d3 = f1.v2 - mean;
            v0 = v_f32_mac_b(d0, d0, v0, 0, 1, 0);
            v1 = v_f32_mac_b(d1, d1, v1, 0, 1, 0);
            v2 = v_f32_mac_b(d2, d2, v2, 0, 1, 0);
            v3 = v_f32_mac_b(d3, d3, v3, 0, 1, 0);
        }
        float64 var = v_f32_reduce_nolut_noshuffle_add((v0 + v1) + (v2 + v3), m32) * inv_dim;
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
            row_vlm[j] = y0;
            row_vlm[j + 1] = y1;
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
            bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

SWIGLU_Q_HYBRID_C = r"""
// Fused Qwen-Image 2.1 SwiGLU(gate, up) + per-row dynamic FP8 E4M3 quantization for dim=12288.
// Input y_in: [2*dim, rows] BF16 (gate = 0..dim-1, up = dim..2*dim-1).
// Hybrid 15 KiB VLM (row_vlm[60]) caches first 7680 elems; last 4608 elems recomputed from L1 cache.
__local__ bfloat128 row_vlm[60];

static inline bfloat128 swiglu_vec(bfloat128 gb, bfloat128 ub) {
    float128 gf = v_convert_bf16_to_f32_all_b(gb, 0, (float128){0}, 1, 0);
    float64 h0 = 0.5f * gf.v1;
    float64 h1 = 0.5f * gf.v2;
    float64 s0 = h0 * (1.0f + v_tanh_fast_f32(h0));
    float64 s1 = h1 * (1.0f + v_tanh_fast_f32(h1));
    bfloat128 sg = v_convert_f32_to_bf16_all_b((float128){s0, s1}, SW_RHNE, (bfloat128){0}, 1, 0);
    return v_bf16_mul_b(sg, ub, 0, sg, 1, 0);
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const int cached = (n128 < 60) ? n128 : 60;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax0 = (bfloat128)0.0f, amax1 = (bfloat128)0.0f;
        int j = 0;
        for (; j < cached; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 p0 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in));
            bfloat128 p1 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in));
            row_vlm[j] = p0;
            row_vlm[j + 1] = p1;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_bf16_max_b(amax1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax1, 1, 0);
        }
        for (; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 p0 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in));
            bfloat128 p1 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in));
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_bf16_max_b(amax1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax0, amax1, 0, amax0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = (float64)1.0f / sc;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

        j = 0;
        for (; j < cached; j += 2) {
            bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, inv_sb, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
        for (; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 p0 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in));
            bfloat128 p1 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in));
            bfloat128 q0 = v_bf16_mul_b(p0, inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(p1, inv_sb, 0, inv_sb, 1, 0);
            v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

SWIGLU_Q_0VLM_C = r"""
// 0-VLM 2-pass SwiGLU + FP8 quant for comparison against hybrid VLM.
static inline bfloat128 swiglu_vec(bfloat128 gb, bfloat128 ub) {
    float128 gf = v_convert_bf16_to_f32_all_b(gb, 0, (float128){0}, 1, 0);
    float64 h0 = 0.5f * gf.v1;
    float64 h1 = 0.5f * gf.v2;
    float64 s0 = h0 * (1.0f + v_tanh_fast_f32(h0));
    float64 s1 = h1 * (1.0f + v_tanh_fast_f32(h1));
    bfloat128 sg = v_convert_f32_to_bf16_all_b((float128){s0, s1}, SW_RHNE, (bfloat128){0}, 1, 0);
    return v_bf16_mul_b(sg, ub, 0, sg, 1, 0);
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax0 = (bfloat128)0.0f, amax1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 p0 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in));
            bfloat128 p1 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in));
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_bf16_max_b(amax1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax0, amax1, 0, amax0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = (float64)1.0f / sc;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 p0 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in));
            bfloat128 p1 = swiglu_vec(v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in),
                                      v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in));
            bfloat128 q0 = v_bf16_mul_b(p0, inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(p1, inv_sb, 0, inv_sb, 1, 0);
            v_f8_st_tnsr((int5){c0, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

PARAMS_H = r"""
#pragma once
#include <cstdint>
struct QkvPrepParams { float eps; float q_scale; float k_scale; };
struct ResAdalnParams { int32_t has_res; float eps; };
"""

GLUE_CPP = r"""
#include <cstring>
#include <cstdint>
#include <tpc_kernel_lib_interface.h>
#include "scr2_params.h"

using namespace tpc_lib_api;

extern "C" {
extern const unsigned char qkv_prep_start[], qkv_prep_end[];
extern const unsigned char hnd_q_start[], hnd_q_end[];
extern const unsigned char res_adaln_start[], res_adaln_end[];
extern const unsigned char swiglu_hyb_start[], swiglu_hyb_end[];
extern const unsigned char swiglu_0v_start[], swiglu_0v_end[];
}

static const char* const kGuids[] = {
    "scr2_qkv_prep", "scr2_hnd_sum_q", "scr2_res_adaln_q", "scr2_swiglu_hyb", "scr2_swiglu_0v"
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
    if (!std::strcmp(name, "scr2_qkv_prep")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[3]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511) / 512) * 512;
        auto set3 = [&](int idx, synDataType_placeholder dt, uint64_t s0, uint64_t s1, uint64_t s2) {
            auto& g = out->outputTensors[idx]->geometry;
            std::memset(&g, 0, sizeof(TensorGeometry));
            g.dims = 3; g.dataType = dt;
            g.maxSizes[0] = g.minSizes[0] = s0;
            g.maxSizes[1] = g.minSizes[1] = s1;
            g.maxSizes[2] = g.minSizes[2] = s2;
        };
        (void)set3;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 3; g0.dataType = DATA_BF16; g0.maxSizes[0]=g0.minSizes[0]=128; g0.maxSizes[1]=g0.minSizes[1]=Q; g0.maxSizes[2]=g0.minSizes[2]=32;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims = 3; g1.dataType = DATA_BF16; g1.maxSizes[0]=g1.minSizes[0]=128; g1.maxSizes[1]=g1.minSizes[1]=k_pad; g1.maxSizes[2]=g1.minSizes[2]=32;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims = 3; g2.dataType = DATA_F8_143; g2.maxSizes[0]=g2.minSizes[0]=256; g2.maxSizes[1]=g2.minSizes[1]=k_pad/2; g2.maxSizes[2]=g2.minSizes[2]=32;
        auto& g3 = out->outputTensors[3]->geometry; std::memset(&g3, 0, sizeof(g3));
        g3.dims = 2; g3.dataType = DATA_F32; g3.maxSizes[0]=g3.minSizes[0]=64; g3.maxSizes[1]=g3.minSizes[1]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr2_hnd_sum_q")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 2; g0.dataType = DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=4096; g0.maxSizes[1]=g0.minSizes[1]=rows;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims = 1; g1.dataType = DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr2_res_adaln_q")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        auto& g0 = out->outputTensors[0]->geometry; g0 = xg;
        if (!prm->has_res) { g0.maxSizes[0]=g0.minSizes[0]=1; g0.maxSizes[1]=g0.minSizes[1]=1; }
        auto& g1 = out->outputTensors[1]->geometry; g1 = xg; g1.dataType = DATA_F8_143;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims = 1; g2.dataType = DATA_F32; g2.maxSizes[0]=g2.minSizes[0]=xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "scr2_swiglu_hyb") || !std::strcmp(name, "scr2_swiglu_0v")) {
        const auto& yg = p->inputTensors[0]->geometry;
        auto& g0 = out->outputTensors[0]->geometry; g0 = yg; g0.dataType = DATA_F8_143;
        g0.maxSizes[0]=g0.minSizes[0]=yg.maxSizes[0]/2;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims = 1; g1.dataType = DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=yg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "scr2_qkv_prep")) {
        const auto* prm = static_cast<const QkvPrepParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t P = p->inputTensors[3].geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = 32;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        for (uint32_t i = 0; i < 8; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        uint64_t d0s[3] = {128ULL, 128ULL, 256ULL};
        uint64_t d1s[3] = {Q, k_pad, k_pad / 2};
        for (uint32_t i = 0; i < 3; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(d0s[i] - 1), true};
            oa.mapping[1] = {0, 0.0f, 0.0f, float(d1s[i] - 1), true};
            oa.mapping[2] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& os = out->outputTensorAccessPattern[3];
        std::memset(&os, 0, sizeof(TensorAccessPattern));
        os.noRmwAccess = 1; os.fullyWritten = 1;
        os.mapping[0] = {0, 0.0f, 0.0f, 63.0f, true};
        os.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), f2u(prm->eps), f2u(prm->q_scale), f2u(prm->k_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 6;
        return copy_elf(out, qkv_prep_start, qkv_prep_end);
    }
    if (!std::strcmp(name, "scr2_hnd_sum_q")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        for (int i = 1; i <= 2; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_q_start, hnd_q_end);
    }
    if (!std::strcmp(name, "scr2_res_adaln_q")) {
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0];
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        if (prm->has_res) {
            ia1.fullyAccessedOnce = 1;
            ia1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            ia1.allRequired = 1;
        }
        for (int i = 2; i < 4; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1;
        if (prm->has_res) {
            o0.fullyWritten = 1;
            o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            o0.allRequired = 1;
        }
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o1.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.noRmwAccess = 1; o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 5;
        return copy_elf(out, res_adaln_start, res_adaln_end);
    }
    if (!std::strcmp(name, "scr2_swiglu_hyb") || !std::strcmp(name, "scr2_swiglu_0v")) {
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0] / 2;
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.mapping[0] = {0, 0.0f, 0.0f, float(2 * dim - 1), true};
        ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 2;
        return !std::strcmp(name, "scr2_swiglu_hyb") ? copy_elf(out, swiglu_hyb_start, swiglu_hyb_end)
                                                     : copy_elf(out, swiglu_0v_start, swiglu_0v_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include "scr2_params.h"

static habana::PartialOutputMetaDataVector meta_qkv(const at::Stack& s) {
    auto q = s.at(0).toTensor();
    auto pk = s.at(3).toTensor();
    int64_t Q = q.size(0);
    int64_t P = pk.size(0);
    int64_t k_pad = ((P + Q + 511) / 512) * 512;
    return {
        {at::kBFloat16, {32, Q, 128}},
        {at::kBFloat16, {32, k_pad, 128}},
        {at::kFloat8_e4m3fn, {32, k_pad / 2, 256}},
        {at::kFloat, {32, 64}},
    };
}
static std::shared_ptr<void> fill_qkv(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkvPrepParams);
    params->eps = static_cast<float>(s.at(8).toDouble());
    params->q_scale = static_cast<float>(s.at(9).toDouble());
    params->k_scale = static_cast<float>(s.at(10).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> exec_qkv(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& pk, const at::Tensor& pv, const at::Tensor& qnw, const at::Tensor& knw, const at::Tensor& pe,
    double eps, double qs, double ks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr2_op::qkv_prep");
    auto r = op.execute({q, k, v, pk, pv, qnw, knw, pe, eps, qs, ks});
    return {r[0], r[1], r[2], r[3]};
}

static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 4096}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& a, const at::Tensor& hs, const at::Tensor& sm) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr2_op::hnd_sum_q");
    auto r = op.execute({a, hs, sm});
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
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr2_op::res_adaln_q");
    auto r = op.execute({x, res, gate, sp1, hr, eps});
    return {r[0], r[1], r[2]};
}

static habana::PartialOutputMetaDataVector meta_sw(const at::Stack& s) {
    auto y = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {y.size(0), y.size(1) / 2}}, {at::kFloat, {y.size(0)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_sw_hyb(const at::Tensor& y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr2_op::swiglu_hyb");
    auto r = op.execute({y});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor> exec_sw_0v(const at::Tensor& y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("scr2_op::swiglu_0v");
    auto r = op.execute({y});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(scr2_op, lib) {
    lib.def("qkv_prep(Tensor q, Tensor k, Tensor v, Tensor pk, Tensor pv, Tensor qnw, Tensor knw, Tensor pe, float eps, float qs, float ks) -> (Tensor, Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr2_op::qkv_prep", "scr2_qkv_prep", meta_qkv, fill_qkv);
    lib.def("hnd_sum_q(Tensor a, Tensor hs, Tensor sm) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr2_op::hnd_sum_q", "scr2_hnd_sum_q", meta_hnd, nullptr);
    lib.def("res_adaln_q(Tensor x, Tensor res, Tensor gate, Tensor sp1, int hr, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr2_op::res_adaln_q", "scr2_res_adaln_q", meta_res, fill_res);
    lib.def("swiglu_hyb(Tensor y) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr2_op::swiglu_hyb", "scr2_swiglu_hyb", meta_sw, nullptr);
    lib.def("swiglu_0v(Tensor y) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("scr2_op::swiglu_0v", "scr2_swiglu_0v", meta_sw, nullptr);
}
TORCH_LIBRARY_IMPL(scr2_op, HPU, lib) {
    lib.impl("qkv_prep", exec_qkv);
    lib.impl("hnd_sum_q", exec_hnd);
    lib.impl("res_adaln_q", exec_res);
    lib.impl("swiglu_hyb", exec_sw_hyb);
    lib.impl("swiglu_0v", exec_sw_0v);
}
"""


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "qkv_prep.c").write_text(QKV_PREP_C)
    (BUILD_DIR / "hnd_q.c").write_text(HND_SCALE_SUM_Q_C)
    (BUILD_DIR / "res_adaln.c").write_text(RES_ADALN_Q_C)
    (BUILD_DIR / "swiglu_hyb.c").write_text(SWIGLU_Q_HYBRID_C)
    (BUILD_DIR / "swiglu_0v.c").write_text(SWIGLU_Q_0VLM_C)
    (BUILD_DIR / "scr2_params.h").write_text(PARAMS_H)
    (BUILD_DIR / "glue.cpp").write_text(GLUE_CPP.replace("synDataType_placeholder", "TensorDataType"))
    (BUILD_DIR / "bridge.cpp").write_text(BRIDGE_CPP)

    tpc = "/opt/habanalabs/bin/tpc-clang" if os.path.isfile("/opt/habanalabs/bin/tpc-clang") else "tpc-clang"
    specs = [
        ("qkv_prep", "qkv_prep.c"),
        ("hnd_q", "hnd_q.c"),
        ("res_adaln", "res_adaln.c"),
        ("swiglu_hyb", "swiglu_hyb.c"),
        ("swiglu_0v", "swiglu_0v.c"),
    ]
    asm_stats = {}
    blobs = [".section .rodata"]
    for sym, fn in specs:
        obj = BUILD_DIR / f"{sym}.o"
        asm = BUILD_DIR / f"{sym}.s"
        subprocess.run([tpc, "-march=gaudi2", "-O2", "-c", str(BUILD_DIR / fn), "-o", str(obj)], check=True)
        subprocess.run([tpc, "-march=gaudi2", "-O2", "-S", str(BUILD_DIR / fn), "-o", str(asm)], check=True)
        s_txt = asm.read_text()
        asm_stats[sym] = {
            "st_l_v": sum(1 for ln in s_txt.splitlines() if "st_l_v" in ln),
            "ld_l_v": sum(1 for ln in s_txt.splitlines() if "ld_l_v" in ln),
        }
        blobs.extend([f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{obj}"', f"{sym}_end:"])
    blobs.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(blobs))
    subprocess.run(["g++", "-fPIC", "-c", str(BUILD_DIR / "blobs.S"), "-o", str(BUILD_DIR / "blobs.o")], check=True)
    klib = BUILD_DIR / "libscr2_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs", f"-I{BUILD_DIR}",
                    str(BUILD_DIR / "glue.cpp"), str(BUILD_DIR / "blobs.o"), "-o", str(klib)], check=True)

    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load
    pkg = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "scr2_bridge.so"):
        (BUILD_DIR / stale).unlink(missing_ok=True)
    load(
        name="scr2_bridge",
        sources=[str(BUILD_DIR / "bridge.cpp")],
        build_directory=str(BUILD_DIR),
        extra_include_paths=[str(pkg / "include"), str(BUILD_DIR)],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    print("Built Screen 2 libs. ASM stats:", json.dumps(asm_stats), flush=True)
    return klib, BUILD_DIR / "scr2_bridge.so"


def run_screen(klib: Path, blib: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import torch.nn.functional as F
    import habana_frameworks.torch  # noqa: F401
    import comfy.sd
    import comfy.ops
    import comfy.quant_ops
    import comfy.model_management
    from comfy.ldm.qwen_image21 import hpu as q21_hpu
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    torch.ops.load_library(str(blib))

    @torch.library.register_fake("scr2_op::qkv_prep")
    def _fk_qkv(q, k, v, pk, pv, qnw, knw, pe, eps, qs, ks):
        Q, P = q.shape[0], pk.shape[0]
        kp = ((P + Q + 511) // 512) * 512
        return (q.new_empty((32, Q, 128)), q.new_empty((32, kp, 128)),
                q.new_empty((32, kp // 2, 256), dtype=torch.float8_e4m3fn), q.new_empty((32, 64), dtype=torch.float32))

    @torch.library.register_fake("scr2_op::hnd_sum_q")
    def _fk_hnd(a, hs, sm):
        return a.new_empty((a.shape[1], 4096), dtype=torch.float8_e4m3fn), a.new_empty((a.shape[1],), dtype=torch.float32)

    @torch.library.register_fake("scr2_op::res_adaln_q")
    def _fk_res(x, res, gate, sp1, hr, eps):
        ox = torch.empty_like(x) if hr else x.new_empty((1, 1))
        return ox, x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("scr2_op::swiglu_hyb")
    def _fk_swh(y):
        return y.new_empty((y.shape[0], y.shape[1] // 2), dtype=torch.float8_e4m3fn), y.new_empty((y.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("scr2_op::swiglu_0v")
    def _fk_sw0(y):
        return y.new_empty((y.shape[0], y.shape[1] // 2), dtype=torch.float8_e4m3fn), y.new_empty((y.shape[0],), dtype=torch.float32)

    def bench(fn, warmup=3, iters=12):
        for _ in range(warmup): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            fn()
            torch.hpu.synchronize()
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
        k_pad = ((KV + 511) // 512) * 512
        pe_cs_128 = torch.cat((lpe[0, :, 0, :, 0, 0], lpe[0, :, 0, :, 1, 0]), dim=-1).contiguous()
        q_scale = (128.0 * math.log2(math.e)) / math.sqrt(128.0)

        # Grab weights
        wq, sq = blk.attn.to_q.weight._qdata, blk.attn.to_q.weight._params.scale
        wk, sk = blk.attn.to_k.weight._qdata, blk.attn.to_k.weight._params.scale
        wv, sv = blk.attn.to_v.weight._qdata, blk.attn.to_v.weight._params.scale
        wo, so = blk.attn.to_out[0].weight._qdata, blk.attn.to_out[0].weight._params.scale
        wgu, sgu = blk.img_mlp.gate_up.weight._qdata, blk.img_mlp.gate_up.weight._params.scale
        wout, sout = blk.img_mlp.out.weight._qdata, blk.img_mlp.out.weight._params.scale
        nq, nk = blk.attn.norm_q.weight.contiguous(), blk.attn.norm_k.weight.contiguous()

        # 1. Verify qwen_qkv_prep_fp8 accuracy against PyTorch reference!
        h_ref = comfy.quant_ops.ck.adaln(lx, scale1[1], zero, blk.img_norm1.eps)
        q_raw = blk.attn.to_q(h_ref)[0].contiguous()
        k_raw = blk.attn.to_k(h_ref)[0].contiguous()
        v_raw = blk.attn.to_v(h_ref)[0].contiguous()
        cos_r, sin_r = q21_hpu.pack_pe_cs(lpe)
        q_ref = torch.ops.hpu.rotary_pos_embedding(F.rms_norm(q_raw.view(1, Q, 32, 128), (128,), nq, 1e-6).float(), sin_r, cos_r, None, 0, 1).to(torch.bfloat16)
        k_ref = torch.ops.hpu.rotary_pos_embedding(F.rms_norm(k_raw.view(1, Q, 32, 128), (128,), nk, 1e-6).float(), sin_r, cos_r, None, 0, 1).to(torch.bfloat16)
        qh_ref = (q_ref[0].transpose(0, 1).float() * q_scale).to(torch.bfloat16)
        kh_ref = torch.cat((lpk[0], k_ref[0]), dim=0).transpose(0, 1)
        vh_ref = torch.cat((lpv[0], v_raw.view(Q, 32, 128)), dim=0).transpose(0, 1)
        vs_ref = vh_ref.abs().amax(dim=(-2, -1)).float().clamp_min(1e-12) / 240.0

        qh, kh, vh_q_256, vs = torch.ops.scr2_op.qkv_prep(
            q_raw, k_raw, v_raw, lpk[0].contiguous(), lpv[0].contiguous(), nq, nk, pe_cs_128, 1e-6, q_scale, 1.0
        )
        torch.hpu.synchronize()
        print(f"[ACC qkv_prep] qh={rrmse(qh, qh_ref):.4f}% kh={rrmse(kh[:, :KV], kh_ref):.4f}% "
              f"kh_pad_max={kh[:, KV:].abs().max().item()} vs={rrmse(vs[:, 0], vs_ref):.4f}%", flush=True)
        # Verify vh_q_256 unpermuted matches vh_ref
        vq_view = vh_q_256.view(32, k_pad // 256, 128, 2, 128).permute(0, 1, 3, 2, 4).reshape(32, k_pad, 128)
        v_deq = vq_view[:, :KV].float() * vs[:, 0].view(32, 1, 1)
        print(f"[ACC qkv_prep V_deq] {rrmse(v_deq, vh_ref):.4f}% pad_nonzero={(vq_view[:, KV:].view(torch.uint8) != 0).sum().item()}", flush=True)

        # 2. Verify res_adaln_q accuracy (has_res=0 and has_res=1)
        res_t = (torch.randn_like(lx[0]) * 0.5).contiguous()
        sp1_1 = (1.0 + scale1[1][0, 0]).contiguous()
        sp1_2 = (1.0 + scale2[1][0, 0]).contiguous()
        g1_v = gate1[1][0, 0].contiguous()
        _, q1_t, s1_t = torch.ops.scr2_op.res_adaln_q(lx[0].contiguous(), res_t, g1_v, sp1_1, 0, 1e-6)
        q1_ref = h_ref[0]
        print(f"[ACC adaln_q hr=0] deq={rrmse(q1_t.float() * s1_t.unsqueeze(-1), q1_ref):.4f}%", flush=True)
        mid_t, q2_t, s2_t = torch.ops.scr2_op.res_adaln_q(lx[0].contiguous(), res_t, g1_v, sp1_2, 1, 1e-6)
        mid_ref = lx[0] + res_t * g1_v
        h2_ref = comfy.quant_ops.ck.adaln(mid_ref.unsqueeze(0), scale2[1], zero, 1e-6)[0]
        print(f"[ACC res_adaln_q hr=1] mid={rrmse(mid_t, mid_ref):.4f}% deq={rrmse(q2_t.float() * s2_t.unsqueeze(-1), h2_ref):.4f}%", flush=True)

        # 3. Verify swiglu_hyb and swiglu_0v accuracy
        gu_in = (torch.randn((Q, 24576), dtype=torch.bfloat16, device="hpu") * 0.8).contiguous()
        g_r, u_r = gu_in.chunk(2, dim=-1)
        sw_ref = F.silu(g_r) * u_r
        sq_h, ss_h = torch.ops.scr2_op.swiglu_hyb(gu_in)
        sq_0, ss_0 = torch.ops.scr2_op.swiglu_0v(gu_in)
        print(f"[ACC swiglu_hyb] deq={rrmse(sq_h.float() * ss_h.unsqueeze(-1), sw_ref):.4f}% "
              f"vs_0v_exact={torch.equal(sq_h.view(torch.uint8).cpu(), sq_0.view(torch.uint8).cpu())}", flush=True)

        # 4. Verify hnd_sum_q accuracy
        attn_t = (torch.randn((32, Q, 128), dtype=torch.bfloat16, device="hpu") * 50.0).contiguous()
        sum_t = (torch.rand((32, ((Q + 31)//32)*32), dtype=torch.float32, device="hpu") * 50.0 + 1.0).contiguous()
        oq_t, os_t = torch.ops.scr2_op.hnd_sum_q(attn_t, vs, sum_t)
        hnd_ref = (attn_t.float() * (vs[:, 0:1] / sum_t[:, :Q]).unsqueeze(-1)).transpose(0, 1).reshape(Q, 4096)
        print(f"[ACC hnd_sum_q] deq={rrmse(oq_t.float() * os_t.unsqueeze(-1), hnd_ref):.4f}%", flush=True)

        # 5. Isolated kernel microbenchmarks + Compiled pre_attn & post_attn_ffn A/B!
        print("\n=== ISOLATED KERNEL MICROBENCHMARKS (2MP pos Q=8160, P=1150, KV=9310) ===", flush=True)
        print(f"  qkv_prep   : {bench(lambda: torch.ops.scr2_op.qkv_prep(q_raw, k_raw, v_raw, lpk[0], lpv[0], nq, nk, pe_cs_128, 1e-6, q_scale, 1.0)):.3f} ms", flush=True)
        print(f"  hnd_sum_q  : {bench(lambda: torch.ops.scr2_op.hnd_sum_q(attn_t, vs, sum_t)):.3f} ms", flush=True)
        print(f"  res_adaln_1: {bench(lambda: torch.ops.scr2_op.res_adaln_q(lx[0], res_t, g1_v, sp1_2, 1, 1e-6)):.3f} ms", flush=True)
        print(f"  adaln_0    : {bench(lambda: torch.ops.scr2_op.res_adaln_q(lx[0], res_t, g1_v, sp1_1, 0, 1e-6)):.3f} ms", flush=True)
        print(f"  swiglu_hyb : {bench(lambda: torch.ops.scr2_op.swiglu_hyb(gu_in)):.3f} ms", flush=True)
        print(f"  swiglu_0v  : {bench(lambda: torch.ops.scr2_op.swiglu_0v(gu_in)):.3f} ms", flush=True)

        # Compiled pre_attn comparison: PyTorch adaln+quant vs TPC adaln_0
        opts = {"force_static_compile": True}
        def pre_pt(x, sc1, z, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pecs):
            h = comfy.quant_ops.ck.adaln(x, sc1, z, 1e-6)[0]
            sc = h.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            qh_in = torch.ops.hpu.cast_to_fp8_v2(h, sc.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            qr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wq, True, None, torch.bfloat16, sc, sq, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wk, True, None, torch.bfloat16, sc, sk, None, False)
            vr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wv, True, None, torch.bfloat16, sc, sv, None, False)
            return torch.ops.scr2_op.qkv_prep(qr, kr, vr, pk, pv, nq, nk, pecs, 1e-6, q_scale, 1.0)

        def pre_tpc(x, sp1, dummy_g, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pecs):
            _, qh_in, sc = torch.ops.scr2_op.res_adaln_q(x[0], x[0], dummy_g, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wq, True, None, torch.bfloat16, sc2, sq, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wk, True, None, torch.bfloat16, sc2, sk, None, False)
            vr = torch.ops.hpu.fp8_gemm_v2(qh_in, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            return torch.ops.scr2_op.qkv_prep(qr, kr, vr, pk, pv, nq, nk, pecs, 1e-6, q_scale, 1.0)

        c_pre_pt = torch.compile(pre_pt, backend="hpu_backend", dynamic=None, options=opts)
        c_pre_tpc = torch.compile(pre_tpc, backend="hpu_backend", dynamic=None, options=opts)

        # Compiled post_attn_ffn comparison: SwiGLU hybrid vs 0-VLM vs PyTorch!
        def make_post(sw_mode):
            def post_fn(x, attn_o, vs_, sm_, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
                oq, os_ = torch.ops.scr2_op.hnd_sum_q(attn_o, vs_, sm_)
                po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
                mid, q2, s2 = torch.ops.scr2_op.res_adaln_q(x[0], po, g1, sp2, 1, 1e-6)
                gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
                if sw_mode == "hyb":
                    q3, s3 = torch.ops.scr2_op.swiglu_hyb(gu)
                    fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3.unsqueeze(-1), sout, None, False)
                elif sw_mode == "0v":
                    q3, s3 = torch.ops.scr2_op.swiglu_0v(gu)
                    fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3.unsqueeze(-1), sout, None, False)
                else:
                    g_, u_ = gu.chunk(2, dim=-1)
                    act = F.silu(g_) * u_
                    s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
                    q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
                    fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3, sout, None, False)
                return torch.addcmul(mid, fo, g2).unsqueeze(0)
            return torch.compile(post_fn, backend="hpu_backend", dynamic=None, options=opts)

        c_post_hyb = make_post("hyb")
        c_post_0v = make_post("0v")
        c_post_pt = make_post("pt")
        g2_v = gate2[1][0, 0].contiguous()

        print("\n=== COMPILED REGION BENCHMARKS (L15 2MP pos, Q=8160, KV=9310) ===", flush=True)
        pk0, pv0 = lpk[0].contiguous(), lpv[0].contiguous()
        t_pre_pt = bench(lambda: c_pre_pt(lx, scale1[1], zero, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        t_pre_tpc = bench(lambda: c_pre_tpc(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        t_post_hyb = bench(lambda: c_post_hyb(lx, attn_t, vs, sum_t, g1_v, sp1_2, g2_v, wo, so, wgu, sgu, wout, sout))
        t_post_0v = bench(lambda: c_post_0v(lx, attn_t, vs, sum_t, g1_v, sp1_2, g2_v, wo, so, wgu, sgu, wout, sout))
        t_post_pt = bench(lambda: c_post_pt(lx, attn_t, vs, sum_t, g1_v, sp1_2, g2_v, wo, so, wgu, sgu, wout, sout))
        print(f"  pre_pt    : {t_pre_pt:.3f} ms (x32={t_pre_pt*32:.1f} ms)", flush=True)
        print(f"  pre_tpc   : {t_pre_tpc:.3f} ms (x32={t_pre_tpc*32:.1f} ms)", flush=True)
        print(f"  post_hyb  : {t_post_hyb:.3f} ms (x32={t_post_hyb*32:.1f} ms)", flush=True)
        print(f"  post_0v   : {t_post_0v:.3f} ms (x32={t_post_0v*32:.1f} ms)", flush=True)
        print(f"  post_pt   : {t_post_pt:.3f} ms (x32={t_post_pt*32:.1f} ms)", flush=True)

        # Compare also PyTorch post_res_adaln inside post_fn (check if Synapse bundles PyTorch res+adaln better or TPC better!)
        def post_pt_adaln(x, attn_o, vs_, sm_, g1, sc2, z, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = torch.ops.scr2_op.hnd_sum_q(attn_o, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid = torch.addcmul(x, po.unsqueeze(0), g1)
            h2 = comfy.quant_ops.ck.adaln(mid, sc2, z, 1e-6)[0]
            s2 = h2.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q2 = torch.ops.hpu.cast_to_fp8_v2(h2, s2.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2, sgu, None, False)
            q3, s3 = torch.ops.scr2_op.swiglu_hyb(gu)
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3.unsqueeze(-1), sout, None, False)
            return torch.addcmul(mid[0], fo, g2).unsqueeze(0)
        c_post_pt_ad = torch.compile(post_pt_adaln, backend="hpu_backend", dynamic=None, options=opts)
        t_post_pt_ad = bench(lambda: c_post_pt_ad(lx, attn_t, vs, sum_t, gate1[1], scale2[1], zero, g2_v, wo, so, wgu, sgu, wout, sout))
        print(f"  post_pt_ad: {t_post_pt_ad:.3f} ms (x32={t_post_pt_ad*32:.1f} ms)", flush=True)

        # Estimate full block (best pre + RMW direct 6.651 + best post):
        best_pre = min(t_pre_pt, t_pre_tpc)
        best_post = min(t_post_hyb, t_post_0v, t_post_pt, t_post_pt_ad)
        est_pos = (best_pre + 6.651 + best_post) * 32
        est_neg = (best_pre + 5.485 + best_post) * 32
        print(f"\n>>> ESTIMATED FULL 32-LAYER FWD: pos={est_pos:.1f} ms (base 553 ms), neg={est_neg:.1f} ms (base 537 ms) <<<", flush=True)
        print(f">>> ESTIMATED 8-STEP DIT (16 fwd + 0.25s step0): {(est_pos + est_neg)*8/1000 + 0.25:.2f} s (base 8.98 s) <<<", flush=True)

        # 6. Dynamic prefix length stress test (10 distinct P values with mark_dynamic!)
        print("\n=== DYNAMIC PREFIX LENGTH TEST (10 distinct P values) ===", flush=True)
        c_pre_dyn = torch.compile(pre_tpc, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        for p_test in (64, 128, 300, 447, 512, 777, 1024, 1150, 1500, 2048):
            pk_d = torch.randn((p_test, 32, 128), dtype=torch.bfloat16, device="hpu").contiguous()
            pv_d = torch.randn((p_test, 32, 128), dtype=torch.bfloat16, device="hpu").contiguous()
            torch._dynamo.mark_dynamic(pk_d, 0)
            torch._dynamo.mark_dynamic(pv_d, 0)
            t0 = time.perf_counter()
            qh_d, kh_d, vq_d, vs_d = c_pre_dyn(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk_d, pv_d, nq, nk, pe_cs_128)
            torch.hpu.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            exp_kp = ((p_test + Q + 511) // 512) * 512
            assert kh_d.shape == (32, exp_kp, 128), f"bad kh shape {kh_d.shape} vs {exp_kp}"
            assert vq_d.shape == (32, exp_kp // 2, 256), f"bad vq shape {vq_d.shape} vs {exp_kp//2}"
            print(f"  P={p_test:4d} -> k_pad={exp_kp:5d}: {dt:.1f} ms OK", flush=True)


if __name__ == "__main__":
    if os.environ.get("SCR2_CHILD") != "1":
        klib, blib = build_all()
        env = os.environ.copy()
        env["SCR2_CHILD"] = "1"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"{klib}:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:/usr/lib/habanalabs/libtpc_kernels.so"
        subprocess.run([sys.executable, __file__, str(klib), str(blib)], env=env, check=True)
    else:
        run_screen(Path(sys.argv[1]), Path(sys.argv[2]))
