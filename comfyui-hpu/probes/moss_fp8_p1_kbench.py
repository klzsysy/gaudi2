"""Phase-2 P1 kernel microbenchmark:
Tests exact speedup & accuracy on Gaudi2 (Q=8506, H=24) of:
  1. moss_qkv_prep v2 (qk_dim=128 always, hoisted m32, paired 256B V_fp8 permute+SW_CLIP_FP, SW_RHNE Q/K) vs P0!
  2. moss_hnd_scale_quant v2 (SLM-batched 64-row head_scale/sum + hoisted m32) vs P0!
  3. moss_situ_quant v2 & moss_res_adaln_quant v2 (hoisted m32) vs P0!
  4. rmw_fp8_attention S2_psec4 (av[i-2]->qk[i]) vs S2_psec4_em2 (em[i-2]->qk[i] + av[i-4]->em[i])!
"""
import ctypes as C
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
sys.path.insert(0, os.path.expanduser("~/gaudi2/comfyui-hpu/probes"))
import moss_fp8_p1_screen8 as s8

QKV_V2_C = r"""
static inline float64 ld_bf16_lin(int5 p, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(p, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

void main(tensor qkv, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out, tensor vh_q_out, tensor out_scales,
          int rows, int k_pad, float eps, float q_scale, float k_scale, int linear_qk) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_128 = 1.0f / 128.0f;
    const float inv_240 = 1.0f / 240.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();

    float64 qw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 qw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 kw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, kn_w) * (float64)k_scale;
    float64 kw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, kn_w) * (float64)k_scale;

    for (int h = begin[0]; h < end[0] && h < 24; ++h) {
        const int q_col = h * 128;
        const int k_col = 3072 + q_col;
        const int v_col = 6144 + q_col;

        bfloat128 vmax_b0 = (bfloat128)0.0f;
        bfloat128 vmax_b1 = (bfloat128)0.0f;
        int r = 0;
        if (linear_qk) {
            for (; r + 1 < rows; r += 2) {
                float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
                float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
                float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
                float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);
                float64 q0A = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
                float64 q1A = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
                float64 q0B = ld_bf16_lin((int5){q_col, r + 1, 0, 0, 0}, qkv);
                float64 q1B = ld_bf16_lin((int5){q_col + 64, r + 1, 0, 0, 0}, qkv);
                float64 k0A = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
                float64 k1A = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
                float64 k0B = ld_bf16_lin((int5){k_col, r + 1, 0, 0, 0}, qkv);
                float64 k1B = ld_bf16_lin((int5){k_col + 64, r + 1, 0, 0, 0}, qkv);
                bfloat128 vbA = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
                bfloat128 vbB = v_bf16_ld_tnsr_b((int5){v_col, r + 1, 0, 0, 0}, qkv);
                float64 qrA = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(q0A * q0A + q1A * q1A, m32) * inv_128 + eps);
                float64 qrB = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(q0B * q0B + q1B * q1B, m32) * inv_128 + eps);
                float64 krA = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(k0A * k0A + k1A * k1A, m32) * inv_128 + eps);
                float64 krB = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(k0B * k0B + k1B * k1B, m32) * inv_128 + eps);
                float64 qf0A = q0A * qrA * qw0, qf1A = q1A * qrA * qw1;
                float64 qf0B = q0B * qrB * qw0, qf1B = q1B * qrB * qw1;
                float64 kf0A = k0A * krA * kw0, kf1A = k1A * krA * kw1;
                float64 kf0B = k0B * krB * kw0, kf1B = k1B * krB * kw1;
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0A * cA - qf1A * sA, qf1A * cA + qf0A * sA}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0B * cB - qf1B * sB, qf1B * cB + qf0B * sB}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0A * cA - kf1A * sA, kf1A * cA + kf0A * sA}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0B * cB - kf1B * sB, kf1B * cB + kf0B * sB}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                vmax_b0 = v_bf16_max_b(vmax_b0, v_bf16_abs_b(vbA, 0, vbA, 1, 0), 0, vmax_b0, 1, 0);
                vmax_b1 = v_bf16_max_b(vmax_b1, v_bf16_abs_b(vbB, 0, vbB, 1, 0), 0, vmax_b1, 1, 0);
            }
        } else {
            for (; r + 1 < rows; r += 2) {
                float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
                float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
                float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
                float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);
                float64 q0A = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
                float64 q1A = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
                float64 q0B = ld_bf16_lin((int5){q_col, r + 1, 0, 0, 0}, qkv);
                float64 q1B = ld_bf16_lin((int5){q_col + 64, r + 1, 0, 0, 0}, qkv);
                float64 k0A = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
                float64 k1A = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
                float64 k0B = ld_bf16_lin((int5){k_col, r + 1, 0, 0, 0}, qkv);
                float64 k1B = ld_bf16_lin((int5){k_col + 64, r + 1, 0, 0, 0}, qkv);
                bfloat128 vbA = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
                bfloat128 vbB = v_bf16_ld_tnsr_b((int5){v_col, r + 1, 0, 0, 0}, qkv);
                float64 qrA = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(q0A * q0A + q1A * q1A, m32) * inv_128 + eps);
                float64 qrB = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(q0B * q0B + q1B * q1B, m32) * inv_128 + eps);
                float64 krA = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(k0A * k0A + k1A * k1A, m32) * inv_128 + eps);
                float64 krB = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(k0B * k0B + k1B * k1B, m32) * inv_128 + eps);
                float64 qf0A = q0A * qrA * qw0, qf1A = q1A * qrA * qw1;
                float64 qf0B = q0B * qrB * qw0, qf1B = q1B * qrB * qw1;
                float64 kf0A = k0A * krA * kw0, kf1A = k1A * krA * kw1;
                float64 kf0B = k0B * krB * kw0, kf1B = k1B * krB * kw1;
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0A * cA - qf1A * sA, qf1A * cA + qf0A * sA}, SW_RHNE, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0B * cB - qf1B * sB, qf1B * cB + qf0B * sB}, SW_RHNE, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0A * cA - kf1A * sA, kf1A * cA + kf0A * sA}, SW_RHNE, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0B * cB - kf1B * sB, kf1B * cB + kf0B * sB}, SW_RHNE, (bfloat128){0}, 1, 0));
                vmax_b0 = v_bf16_max_b(vmax_b0, v_bf16_abs_b(vbA, 0, vbA, 1, 0), 0, vmax_b0, 1, 0);
                vmax_b1 = v_bf16_max_b(vmax_b1, v_bf16_abs_b(vbB, 0, vbB, 1, 0), 0, vmax_b1, 1, 0);
            }
        }
        for (; r < rows; ++r) {
            float64 c64 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 s64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 q0 = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1 = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 qr = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(q0 * q0 + q1 * q1, m32) * inv_128 + eps);
            float64 qf0 = q0 * qr * qw0, qf1 = q1 * qr * qw1;
            float64 k0 = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1 = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 kr = rsqrt_f32(v_f32_reduce_nolut_noshuffle_add(k0 * k0 + k1 * k1, m32) * inv_128 + eps);
            float64 kf0 = k0 * kr * kw0, kf1 = k1 * kr * kw1;
            if (linear_qk) {
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0 * c64 - qf1 * s64, qf1 * c64 + qf0 * s64}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0 * c64 - kf1 * s64, kf1 * c64 + kf0 * s64}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            } else {
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){qf0 * c64 - qf1 * s64, qf1 * c64 + qf0 * s64}, SW_RHNE, (bfloat128){0}, 1, 0));
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){kf0 * c64 - kf1 * s64, kf1 * c64 + kf0 * s64}, SW_RHNE, (bfloat128){0}, 1, 0));
            }
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            vmax_b0 = v_bf16_max_b(vmax_b0, v_bf16_abs_b(vb, 0, vb, 1, 0), 0, vmax_b0, 1, 0);
        }
        for (int rp = rows; rp < k_pad; ++rp) {
            v_bf16_st_tnsr((int5){0, rp, h, 0, 0}, kh_out, zero_bf);
        }

        bfloat128 vmax_b = v_bf16_max_b(vmax_b0, vmax_b1, 0, vmax_b0, 1, 0);
        float128 vmax_f = v_convert_bf16_to_f32_all_b(vmax_b, 0, (float128){0}, 1, 0);
        float64 vamax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(vmax_f.v1, vmax_f.v2, 0, vmax_f.v1, 1, 0), m32);
        float64 vscale = v_f32_max_b(vamax, 1e-12f, 0, vamax, 1, 0) * inv_240;
        v_f32_st_tnsr((int5){0, h, 0, 0, 0}, out_scales, vscale);
        float64 inv_vs = (float64)1.0f / vscale;
        bfloat128 inv_vsb = v_convert_f32_to_bf16_all_b((float128){inv_vs, inv_vs}, SW_RHNE, (bfloat128){0}, 1, 0);

        // Paired 256B coalesced V_fp8 quant + all_lanes permute!
        // vh_q_out has TPC geometry [256, k_pad/2, 24] -> row pair (blk*128 + j) writes dst rows (blk*256+2j, blk*256+2j+1)
        // from src rows (blk*256+j, blk*256+128+j) with SW_CLIP_FP!
        const int full_blks = rows >> 8;
        int blk = 0;
        for (; blk < full_blks; ++blk) {
            const int src_base = blk << 8;
            const int dst_base = blk << 7;
            for (int j = 0; j < 128; j += 2) {
                bfloat128 lo0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, src_base + j, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0);
                bfloat128 hi0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, src_base + 128 + j, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0);
                bfloat128 lo1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, src_base + j + 1, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0);
                bfloat128 hi1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, src_base + 129 + j, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0);
                v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                    v_convert_bf16_to_f8_all_b((bfloat256){lo0, hi0}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                v_f8_st_tnsr((int5){0, dst_base + j + 1, h, 0, 0}, vh_q_out,
                    v_convert_bf16_to_f8_all_b((bfloat256){lo1, hi1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
            }
        }
        const int total_blks = k_pad >> 8;
        for (; blk < total_blks; ++blk) {
            const int src_base = blk << 8;
            const int dst_base = blk << 7;
            for (int j = 0; j < 128; ++j) {
                const int sl = src_base + j;
                const int sh = src_base + 128 + j;
                bfloat128 lo = (sl < rows) ? v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, sl, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0) : zero_bf;
                bfloat128 hi = (sh < rows) ? v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){v_col, sh, 0, 0, 0}, qkv), inv_vsb, 0, inv_vsb, 1, 0) : zero_bf;
                v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                    v_convert_bf16_to_f8_all_b((bfloat256){lo, hi}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
            }
        }
    }
}
"""

# Fused HND scale / sum_in + transpose + FP8 quant!
# Hoists head_scales[0..23] into 96B SLM via scalar ld_g, hoists m32 shuffle map,
# computes BOTH row r and row r+1 eff_scale = head_scale[h] / sum_in[h, r:r+2] in ONE vector div,
# and broadcasts lanes 0 & 1 via 3-cycle shuffle+mov_g+mov_dg! Total VLM = 12 KiB (<= 16 KiB small VLM!).
HND_SUM_C = r"""
__local__ bfloat128 row0_vlm[24];
__local__ bfloat128 row1_vlm[24];
__local__ float hs_slm[24];

static inline float64 bcast_lane(float64 v, uchar256 sh_lut) {
    float64 s = v_f32_shuffle_b(v, sh_lut, 0, v, 1, 0);
    s = v_f32_mov_group_b(s, 0xFFFFFFFF, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, s, 1, 0);
    return v_f32_mov_dual_group_all_b(s, 0xFFFFFFFF, 0, 0, 0, 0, SW_MDG_ALL, s, 1, 0);
}

void main(tensor attn_in, tensor head_scales, tensor sum_in, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const uchar256 lut_l0 = (uchar256)(uint64)0x80808080u;
    const uchar256 lut_l1 = (uchar256)(uint64)0x81818181u;

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    // Hoist head_scales[0..23] ONCE into SLM (96 bytes, 0 VLM)!
    for (int h = 0; h < 24; ++h) {
        hs_slm[h] = s_f32_ld_g(gen_addr((int5){0, h, 0, 0, 0}, head_scales));
    }

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        bfloat128 amax0 = (bfloat128)0.0f;
        bfloat128 amax1 = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            float64 sm = v_f32_ld_tnsr_b((int5){r, h, 0, 0, 0}, sum_in);
            float64 ef = (float64)hs_slm[h] / v_f32_max_b(sm, 1e-12f, 0, sm, 1, 0);
            float64 e0 = bcast_lane(ef, lut_l0);
            float64 e1 = bcast_lane(ef, lut_l1);
            bfloat128 hs0 = v_convert_f32_to_bf16_all_b((float128){e0, e0}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 hs1 = v_convert_f32_to_bf16_all_b((float128){e1, e1}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hs0, 0, hs0, 1, 0);
            bfloat128 v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, attn_in), hs1, 0, hs1, 1, 0);
            row0_vlm[h] = v0;
            row1_vlm[h] = v1;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_bf16_max_b(amax1, v_bf16_abs_b(v1, 0, v1, 1, 0), 0, amax1, 1, 0);
        }
        float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
        float128 af1 = v_convert_bf16_to_f32_all_b(amax1, 0, (float128){0}, 1, 0);
        float64 sc0 = v_f32_max_b(v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32), 1e-12f, 0, af0.v1, 1, 0) * inv_240;
        float64 sc1 = v_f32_max_b(v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af1.v1, af1.v2, 0, af1.v1, 1, 0), m32), 1e-12f, 0, af1.v1, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
        v_f32_st_tnsr_partial((int5){r + 1, 0, 0, 0, 0}, out_scale, sc1, 0, 0);
        float64 is0 = (float64)1.0f / sc0;
        float64 is1 = (float64)1.0f / sc1;
        bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, (bfloat128){0}, 1, 0);
        bfloat128 isb1 = v_convert_f32_to_bf16_all_b((float128){is1, is1}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 24; h += 2) {
            bfloat128 a0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
            bfloat128 a1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
            bfloat128 b0 = v_bf16_mul_b(row1_vlm[h], isb1, 0, isb1, 1, 0);
            bfloat128 b1 = v_bf16_mul_b(row1_vlm[h + 1], isb1, 0, isb1, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){h * 128, r + 1, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){b0, b1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
    if (r < r1) {
        bfloat128 amax0 = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            float64 sm = v_f32_ld_tnsr_b((int5){r, h, 0, 0, 0}, sum_in);
            float64 ef = (float64)hs_slm[h] / v_f32_max_b(sm, 1e-12f, 0, sm, 1, 0);
            float64 e0 = bcast_lane(ef, lut_l0);
            bfloat128 hs0 = v_convert_f32_to_bf16_all_b((float128){e0, e0}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hs0, 0, hs0, 1, 0);
            row0_vlm[h] = v0;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);
        }
        float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
        float64 sc0 = v_f32_max_b(v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32), 1e-12f, 0, af0.v1, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
        float64 is0 = (float64)1.0f / sc0;
        bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 24; h += 2) {
            bfloat128 a0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
            bfloat128 a1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

# Even simpler HND_SUM v2b: 2 rows at a time, load 1 float64 per head via ld_tnsr? No, check SLM extraction cost!
# What if we keep row0_vlm[24] (6 KiB) + eff_vlm[24] (6 KiB) = 12 KiB VLM (1-row loop, ZERO SLM extract!), OR
# store 24 head scales for 2 rows in 1 float64 vector (24*2 = 48 <= 64 lanes!) -> ONE single v_f32_div PER 2 ROWS!
# WAIT: check how fast HND_SUM_C compiles & runs!

SITU_V2_C = r"""
__local__ bfloat128 row_vlm[64];

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c004 = (bfloat)0.04f, c025 = (bfloat)0.25f, c500 = (bfloat)50.0f;
    const bfloat p0_c = (bfloat)1.996534f, p1_c = (bfloat)-1.885615f, p2_c = (bfloat)1.331023f, p3_c = (bfloat)-0.443674f;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in);
            bfloat128 g0 = v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in);
            bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in);
            bfloat128 g1 = v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in);
            bfloat128 th0 = tanh_bf16(v_bf16_mul_b(h0, c004, 0, h0, 1, 0));
            bfloat128 th1 = tanh_bf16(v_bf16_mul_b(h1, c004, 0, h1, 1, 0));
            bfloat128 t0 = tanh_bf16(v_bf16_mul_b(g0, c025, 0, g0, 1, 0));
            bfloat128 t1 = tanh_bf16(v_bf16_mul_b(g1, c025, 0, g1, 1, 0));
            bfloat128 s0 = v_bf16_mul_b(t0, t0, 0, t0, 1, 0);
            bfloat128 s1 = v_bf16_mul_b(t1, t1, 0, t1, 1, 0);
            bfloat128 q0 = v_bf16_mac_b(s0, p3_c, p2_c, 0, 1, 0);
            bfloat128 q1 = v_bf16_mac_b(s1, p3_c, p2_c, 0, 1, 0);
            q0 = v_bf16_mac_b(s0, q0, p1_c, 0, 1, 0);
            q1 = v_bf16_mac_b(s1, q1, p1_c, 0, 1, 0);
            q0 = v_bf16_mac_b(s0, q0, p0_c, 0, 1, 0);
            q1 = v_bf16_mac_b(s1, q1, p0_c, 0, 1, 0);
            bfloat128 fg0 = v_bf16_mac_b(s0, q0, t0, 0, 1, 0);
            bfloat128 fg1 = v_bf16_mac_b(s1, q1, t1, 0, 1, 0);
            bfloat128 p0 = v_bf16_mul_b(v_bf16_mul_b(fg0, c500, 0, fg0, 1, 0), th0, 0, th0, 1, 0);
            bfloat128 p1 = v_bf16_mul_b(v_bf16_mul_b(fg1, c500, 0, fg1, 1, 0), th1, 0, th1, 1, 0);
            row_vlm[j] = p0; row_vlm[j + 1] = p1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int j = 0; j < n128; j += 2) {
            bfloat128 y0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 y1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

RES_V2_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 scale_vlm[24];

void main(tensor x, tensor res, tensor gate, tensor eff_scale, tensor shift,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, float inv_dim, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int j = 0; j < n128; ++j) scale_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, eff_scale);

    for (int r = r0; r < r1; ++r) {
        float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
            bfloat128 x0 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p0, res), v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p0, x), 0, 1, 0);
            bfloat128 x1 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p1, res), v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate), v_bf16_ld_tnsr_b(p1, x), 0, 1, 0);
            v_bf16_st_tnsr(p0, out_x, x0); v_bf16_st_tnsr(p1, out_x, x1);
            row_vlm[j] = x0; row_vlm[j + 1] = x1;
            float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
            sq0 = v_f32_mac_b(f0.v1, f0.v1, sq0, 0, 1, 0); sq1 = v_f32_mac_b(f0.v2, f0.v2, sq1, 0, 1, 0);
            sq2 = v_f32_mac_b(f1.v1, f1.v1, sq2, 0, 1, 0); sq3 = v_f32_mac_b(f1.v2, f1.v2, sq3, 0, 1, 0);
        }
        float64 sum_sq = v_f32_reduce_nolut_noshuffle_add((sq0 + sq1) + (sq2 + sq3), m32);
        float64 rstd = rsqrt_f32(sum_sq * inv_dim + eps);
        bfloat128 rstd_b = v_convert_f32_to_bf16_all_b((float128){rstd, rstd}, SW_RHNE, (bfloat128){0}, 1, 0);

        bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, rstd_b, 1, 0);
            bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, rstd_b, 1, 0);
            bfloat128 y0 = v_bf16_mac_b(n0, scale_vlm[j], v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, shift), 0, 1, 0);
            bfloat128 y1 = v_bf16_mac_b(n1, scale_vlm[j + 1], v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, shift), 0, 1, 0);
            row_vlm[j] = y0; row_vlm[j + 1] = y1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;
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

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct QkvV2P { int32_t k_pad; float eps; float q_scale; float k_scale; int32_t linear_qk; };
struct ResP { float eps; };
struct ExpMaxP { int32_t valid_keys; };
static uint32_t f2u(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }

#define DECL(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL(qkv_v2); DECL(hnd_sum); DECL(situ_v2); DECL(res_v2); DECL(u16_s);

static const char* kNames[] = {"kb_qkv_v2", "kb_hnd_sum", "kb_situ_v2", "kb_res_v2", "kb_u16_s"};
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize; out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize); return GLUE_SUCCESS;
}
extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count; *count = (device == DEVICE_ID_GAUDI2) ? 5 : 0;
    if (guids && cap >= 5 && *count) for (int i = 0; i < 5; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
    if (!std::strcmp(name, "kb_qkv_v2")) {
        const auto* prm = static_cast<const QkvV2P*>(p->nodeParams.nodeParams);
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1], kp = prm->k_pad;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 24;
        for (int i = 0; i < 4; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        uint64_t d0s[3] = {128, 128, 256}, d1s[3] = {rows, kp, kp / 2};
        for (int i = 0; i < 3; ++i) {
            auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(d0s[i]-1), true}; oa.mapping[1] = {0, 0.0f, 0.0f, float(d1s[i]-1), true}; oa.mapping[2] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& os = out->outputTensorAccessPattern[3]; std::memset(&os, 0, sizeof(TensorAccessPattern));
        os.noRmwAccess = 1; os.fullyWritten = 1; os.mapping[0] = {0, 0.0f, 0.0f, 63.0f, true}; os.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows), uint32_t(kp), f2u(prm->eps), f2u(prm->q_scale), f2u(prm->k_scale), uint32_t(prm->linear_qk)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 6;
        return copy_elf(out, _binary_qkv_v2_elf_start, _binary_qkv_v2_elf_end);
    }
    if (!std::strcmp(name, "kb_hnd_sum")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.fullyAccessedOnce = 1; ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true}; ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false}; ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[1].allRequired = 1;
        auto& ia2 = out->inputTensorAccessPattern[2]; std::memset(&ia2, 0, sizeof(TensorAccessPattern));
        ia2.allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1; o0.fullyWritten = 1; o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)}; std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, _binary_hnd_sum_elf_start, _binary_hnd_sum_elf_end);
    }
    if (!std::strcmp(name, "kb_situ_v2")) {
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0] / 2, rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.fullyAccessedOnce = 1; ia.mapping[0] = {0, 0.0f, 0.0f, float(dim*2-1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1; o0.fullyWritten = 1; o0.mapping[0] = {0, 0.0f, 0.0f, float(dim-1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows)}; std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 2;
        return copy_elf(out, _binary_situ_v2_elf_start, _binary_situ_v2_elf_end);
    }
    if (!std::strcmp(name, "kb_res_v2")) {
        const auto* prm = static_cast<const ResP*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0], rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        for (int i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.fullyAccessedOnce = 1; ia.mapping[0] = {0, 0.0f, 0.0f, float(dim-1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (int i = 2; i < 5; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.noRmwAccess = 1; oa.fullyWritten = 1; oa.mapping[0] = {0, 0.0f, 0.0f, float(dim-1), true}; oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.noRmwAccess = 1; o2.fullyWritten = 1; o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), f2u(1.0f/float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 4;
        return copy_elf(out, _binary_res_v2_elf_start, _binary_res_v2_elf_end);
    }
    if (!std::strcmp(name, "kb_u16_s")) {
        const auto* prm = static_cast<const ExpMaxP*>(p->nodeParams.nodeParams);
        uint64_t kp = p->inputTensors[0].geometry.maxSizes[0], rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.fullyAccessedOnce = 1; ia.mapping[0] = {0, 0.0f, 0.0f, float(kp-1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.noRmwAccess = 1; o0.fullyWritten = 1; o0.mapping[0] = {0, 0.0f, 0.0f, float(kp-1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(kp), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, _binary_u16_s_elf_start, _binary_u16_s_elf_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

RUNNER_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <perf_lib_layer_params.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct QkvV2P { int32_t k_pad; float eps; float q_scale; float k_scale; int32_t linear_qk; };
struct ResP { float eps; };
struct ExpMaxP { int32_t valid_keys; };
struct Binding { std::string name; unsigned buf; uint64_t off; uint64_t id = 0; unsigned dims; uint64_t sz[3]; };
struct Plan {
    synGraphHandle g = nullptr; synRecipeHandle r = nullptr;
    std::vector<synSectionHandle> secs; std::vector<Binding> b; std::vector<synLaunchTensorInfo> li;
    uint64_t ws = 0; unsigned gh = 1; uint64_t hs[8] = {};
    ~Plan() { if (r) synRecipeDestroy(r); if (g) synGraphDestroy(g); for (auto s : secs) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) { if (st != synSuccess) { fprintf(stderr, "[KB] %s: %d\n", op, int(st)); throw std::runtime_error(op); } }
static synSectionHandle mk_s(Plan& p, bool pers, bool rmw) {
    synSectionHandle s = nullptr; chk(synSectionCreate(&s, 0, p.g), "s"); p.secs.push_back(s);
    chk(synSectionSetPersistent(s, pers), "p"); if (rmw) chk(synSectionSetRMW(s, true), "r"); return s;
}
static synTensor mk_t(Plan& p, const std::string& n, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr; chk(synTensorHandleCreate(&t, p.g, DATA_TENSOR, n.c_str()), "t");
    synTensorGeometry g{}; g.dims = d; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    chk(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "g"); chk(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) chk(synTensorAssignToSection(t, sec, off), "a"); return t;
}
static synTensor mk_p(Plan& p, const std::string& n, unsigned buf, uint64_t off, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mk_t(p, n, d, s0, s1, s2, dt, sec, off); p.b.push_back({n, buf, off, 0, d, {s0, s1, s2}}); return t;
}
static void fin(Plan& p, const char* rn) {
    chk(synGraphCompile(&p.r, p.g, rn, nullptr), "c"); chk(synWorkspaceGetSize(&p.ws, p.r), "w");
    std::vector<const char*> nm; std::vector<uint64_t> ids(p.b.size());
    for (auto& x : p.b) nm.push_back(x.name.c_str());
    chk(synTensorRetrieveIds(p.r, nm.data(), ids.data(), ids.size()), "ids");
    p.li.resize(p.b.size());
    for (size_t i = 0; i < p.b.size(); ++i) {
        p.b[i].id = ids[i]; synLaunchTensorInfo info{}; info.tensorName = p.b[i].name.c_str(); info.tensorId = ids[i]; info.tensorType = DATA_TENSOR;
        for (unsigned d = 0; d < p.b[i].dims; ++d) info.tensorSize[d] = p.b[i].sz[d]; p.li[i] = info;
    }
}

extern "C" void* build_single_qkv(unsigned rows, unsigned k_pad, float q_scale, float k_scale, int linear_qk, const char* rn) {
    try {
        auto p = std::make_unique<Plan>(); chk(synGraphCreate(&p->g, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 8; ++i) io.push_back(mk_s(*p, true, false));
        synTensor in[4] = {
            mk_p(*p, "qkv", 0, 0, 2, 9216, rows, 1, syn_type_bf16, io[0]),
            mk_p(*p, "qw",  1, 0, 1, 128,  1,    1, syn_type_bf16, io[1]),
            mk_p(*p, "kw",  2, 0, 1, 128,  1,    1, syn_type_bf16, io[2]),
            mk_p(*p, "pe",  3, 0, 2, 128,  rows, 1, syn_type_float, io[3]),
        };
        synTensor out[4] = {
            mk_p(*p, "qh",  4, 0, 3, 128, rows,    24, syn_type_bf16, io[4]),
            mk_p(*p, "kh",  5, 0, 3, 128, k_pad,   24, syn_type_bf16, io[5]),
            mk_p(*p, "vh",  6, 0, 3, 256, k_pad/2, 24, syn_type_fp8_143, io[6]),
            mk_p(*p, "sc",  7, 0, 2, 64,  24,      1,  syn_type_float, io[7]),
        };
        QkvV2P prm{int32_t(k_pad), 1e-6f, q_scale, k_scale, linear_qk};
        chk(synNodeCreate(p->g, in, out, 4, 4, &prm, sizeof(prm), "kb_qkv_v2", "qkv", nullptr, nullptr), "n");
        fin(*p, rn); return p.release();
    } catch (...) { return nullptr; }
}
extern "C" void* build_single_hnd(unsigned rows, unsigned stat_stride, const char* rn) {
    try {
        auto p = std::make_unique<Plan>(); chk(synGraphCreate(&p->g, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 5; ++i) io.push_back(mk_s(*p, true, false));
        synTensor in[3] = {
            mk_p(*p, "a",  0, 0, 3, 128, rows, 24, syn_type_bf16, io[0]),
            mk_p(*p, "hs", 1, 0, 2, 64,  24,   1,  syn_type_float, io[1]),
            mk_p(*p, "sm", 2, 0, 2, stat_stride, 24, 1, syn_type_float, io[2]),
        };
        synTensor out[2] = {
            mk_p(*p, "oq", 3, 0, 2, 3072, rows, 1, syn_type_fp8_143, io[3]),
            mk_p(*p, "os", 4, 0, 1, rows, 1,    1, syn_type_float, io[4]),
        };
        chk(synNodeCreate(p->g, in, out, 3, 2, nullptr, 0, "kb_hnd_sum", "hnd", nullptr, nullptr), "n");
        fin(*p, rn); return p.release();
    } catch (...) { return nullptr; }
}
extern "C" void* build_single_situ(unsigned rows, unsigned dim, const char* rn) {
    try {
        auto p = std::make_unique<Plan>(); chk(synGraphCreate(&p->g, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 3; ++i) io.push_back(mk_s(*p, true, false));
        synTensor in = mk_p(*p, "y", 0, 0, 2, dim*2, rows, 1, syn_type_bf16, io[0]);
        synTensor out[2] = { mk_p(*p, "q", 1, 0, 2, dim, rows, 1, syn_type_fp8_143, io[1]), mk_p(*p, "s", 2, 0, 1, rows, 1, 1, syn_type_float, io[2]) };
        chk(synNodeCreate(p->g, &in, out, 1, 2, nullptr, 0, "kb_situ_v2", "situ", nullptr, nullptr), "n");
        fin(*p, rn); return p.release();
    } catch (...) { return nullptr; }
}
extern "C" void* build_single_res(unsigned rows, unsigned dim, const char* rn) {
    try {
        auto p = std::make_unique<Plan>(); chk(synGraphCreate(&p->g, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 8; ++i) io.push_back(mk_s(*p, true, false));
        synTensor in[5] = {
            mk_p(*p, "x", 0, 0, 2, dim, rows, 1, syn_type_bf16, io[0]),
            mk_p(*p, "r", 1, 0, 2, dim, rows, 1, syn_type_bf16, io[1]),
            mk_p(*p, "g", 2, 0, 1, dim, 1, 1, syn_type_bf16, io[2]),
            mk_p(*p, "e", 3, 0, 1, dim, 1, 1, syn_type_bf16, io[3]),
            mk_p(*p, "s", 4, 0, 1, dim, 1, 1, syn_type_bf16, io[4]),
        };
        synTensor out[3] = {
            mk_p(*p, "ox", 5, 0, 2, dim, rows, 1, syn_type_bf16, io[5]),
            mk_p(*p, "oq", 6, 0, 2, dim, rows, 1, syn_type_fp8_143, io[6]),
            mk_p(*p, "os", 7, 0, 1, rows, 1, 1, syn_type_float, io[7]),
        };
        ResP prm{1e-6f};
        chk(synNodeCreate(p->g, in, out, 5, 3, &prm, sizeof(prm), "kb_res_v2", "res", nullptr, nullptr), "n");
        fin(*p, rn); return p.release();
    } catch (...) { return nullptr; }
}
extern "C" void* build_rmw_psec4(unsigned queries, unsigned keys, unsigned valid_keys, unsigned gh, unsigned tile, int relax_dep, const char* rn) {
    try {
        uint64_t sb = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t ss = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;
        auto p = std::make_unique<Plan>(); p->gh = gh;
        p->hs[0] = (uint64_t)queries * 128 * 2; p->hs[1] = (uint64_t)keys * 128 * 2;
        p->hs[2] = (uint64_t)keys * 128 * 1; p->hs[3] = (uint64_t)queries * 128 * 2; p->hs[4] = ss;
        chk(synGraphCreate(&p->g, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 5; ++i) io.push_back(mk_s(*p, true, false));
        synSectionHandle rmw_s = mk_s(*p, false, true);
        synSectionHandle psec[4]; for (int k = 0; k < 4; ++k) psec[k] = mk_s(*p, false, false);
        unsigned tph = (queries + tile - 1) / tile, nops = gh * tph, ax1 = 1, ax0 = 0;
        synTensor qf = mk_p(*p, "q", 0, 0, 2, 128, queries*gh, 1, syn_type_bf16, io[0]);
        synTensor kf = mk_p(*p, "k", 1, 0, 2, 128, keys*gh, 1, syn_type_bf16, io[1]);
        synTensor vf = mk_p(*p, "v", 2, 0, 2, 128, keys*gh, 1, syn_type_fp8_143, io[2]);
        synTensor of = mk_p(*p, "o", 3, 0, 2, 128, queries*gh, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> sh(gh), kh(gh), vh(gh);
        for (unsigned h = 0; h < gh; ++h) {
            sh[h] = mk_p(*p, "sh"+std::to_string(h), 4, h*ss, 1, queries, 1, 1, syn_type_float, io[4]);
            kh[h] = mk_t(*p, "k"+std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
            vh[h] = mk_t(*p, "v"+std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(p->g, &kf, kh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(p->g, &vf, vh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sv", nullptr, nullptr), "sv");
        std::vector<synTensor> qt(nops), ot(nops), smt(nops), st(nops), pt(nops);
        std::vector<unsigned> oh(nops), orw(nops); unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h)
            for (unsigned s = 0; s < queries; s += tile, ++op) {
                unsigned r = std::min(tile, queries - s);
                qt[op] = mk_t(*p, "q"+std::to_string(op), 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*p, "o"+std::to_string(op), 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                smt[op] = mk_t(*p, "sm"+std::to_string(op), 1, r, 1, 1, syn_type_float, nullptr, 0);
                st[op] = mk_t(*p, "s"+std::to_string(op), 2, keys, r, 1, syn_type_bf16, rmw_s, (op%2)*sb);
                pt[op] = mk_t(*p, "p"+std::to_string(op), 2, keys, r, 1, syn_type_fp8_143, psec[op%4], 0);
                oh[op] = h; orw[op] = r;
            }
        chk(synNodeCreate(p->g, &qf, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(p->g, ot.data(), &of, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
        for (unsigned h = 0; h < gh; ++h) chk(synNodeCreate(p->g, &smt[h*tph], &sh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cs"+std::to_string(h)).c_str(), nullptr, nullptr), "cs");
        synGEMMParams qkp(false, true), avp(false, false); ExpMaxP emp{int32_t(valid_keys)};
        std::vector<synNodeId> qkid(nops), emid(nops), avid(nops);
        auto eqk = [&](unsigned i) { synTensor in[] = {qt[i], kh[oh[i]]}; chk(synNodeCreateWithId(p->g, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk"+std::to_string(i)).c_str(), &qkid[i], nullptr, nullptr), "qk"); };
        auto esp = [&](unsigned i) {
            synTensor outs[] = {pt[i], smt[i]};
            chk(synNodeCreateWithId(p->g, &st[i], outs, 1, 2, &emp, sizeof(emp), "kb_u16_s", ("em"+std::to_string(i)).c_str(), &emid[i], nullptr, nullptr), "em");
            synTensor ain[] = {pt[i], vh[oh[i]]};
            chk(synNodeCreateWithId(p->g, ain, &ot[i], 2, 1, &avp, sizeof(avp), "gemm", ("av"+std::to_string(i)).c_str(), &avid[i], nullptr, nullptr), "av");
        };
        eqk(0); for (unsigned i = 1; i < nops; ++i) { eqk(i); esp(i-1); } esp(nops-1);
        for (unsigned i = 0; i < nops; ++i) {
            if (relax_dep) {
                if (i >= 2) chk(synNodeDependencySet(p->g, &emid[i-2], &qkid[i], 1, 1), "s_slot");
                if (i >= 4) chk(synNodeDependencySet(p->g, &avid[i-4], &emid[i], 1, 1), "p_slot");
                if (i >= 1) {
                    chk(synNodeDependencySet(p->g, &qkid[i-1], &qkid[i], 1, 1), "qko");
                    chk(synNodeDependencySet(p->g, &avid[i-1], &avid[i], 1, 1), "avo");
                    if (relax_dep == 1) chk(synNodeDependencySet(p->g, &qkid[i], &avid[i-1], 1, 1), "qka");
                }
            } else {
                if (i >= 2) chk(synNodeDependencySet(p->g, &avid[i-2], &qkid[i], 1, 1), "slot");
                if (i >= 1) {
                    chk(synNodeDependencySet(p->g, &qkid[i-1], &qkid[i], 1, 1), "qko");
                    chk(synNodeDependencySet(p->g, &qkid[i], &avid[i-1], 1, 1), "qka");
                    chk(synNodeDependencySet(p->g, &avid[i-1], &avid[i], 1, 1), "avo");
                }
            }
        }
        fin(*p, rn); return p.release();
    } catch (...) { return nullptr; }
}
extern "C" uint64_t r_ws(void* h) { return static_cast<Plan*>(h)->ws; }
extern "C" int r_launch(void* h, void* st, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h); auto* info = p.li.data();
    for (unsigned hi = 0; hi < heads; hi += p.gh) {
        for (size_t i = 0; i < p.b.size(); ++i) info[i].pTensorAddress = base[p.b[i].buf] + p.b[i].off + (uint64_t)hi * p.hs[p.b[i].buf];
        synStatus rc = synLaunch(static_cast<synStreamHandle>(st), info, p.b.size(), ws, p.r, 0);
        if (rc != synSuccess) return int(rc);
    }
    return 0;
}
extern "C" void r_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def build_and_exec():
    tmp = Path(tempfile.mkdtemp(prefix="p1_kb_"))
    try:
        tpc_cc = "/opt/habanalabs/bin/tpc-clang"; objs = []
        for k, code in [("qkv_v2", QKV_V2_C), ("hnd_sum", HND_SUM_C), ("situ_v2", SITU_V2_C), ("res_v2", RES_V2_C), ("u16_s", s8.make_ultra_kernel("u16", False))]:
            (tmp / f"{k}.c").write_text(code)
            subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
            subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
            objs.append(str(tmp / f"{k}_bin.o"))
        (tmp / "glue.cpp").write_text(GLUE_CPP)
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "glue.cpp"), *objs, "-o", str(tmp / "libkb.so")], check=True)
        (tmp / "runner.cpp").write_text(RUNNER_CPP)
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "runner.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(tmp / "runner.so")], check=True)
        env = os.environ.copy()
        prod_tpc = os.path.expanduser("~/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so")
        env["GC_KERNEL_PATH"] = f"/usr/lib/habanalabs/libtpc_kernels.so:{prod_tpc}:{tmp / 'libkb.so'}"
        env["KB_DIR"] = str(tmp)
        subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_child():
    import torch, habana_frameworks.torch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from comfy.text_encoders import hpu_qwen35_tpc as prod_tpc
    from comfy.ldm.moss_image import hpu as moss_hpu
    _init = torch.empty(1, device="hpu")

    tmp = Path(os.environ["KB_DIR"])
    lib = C.CDLL(str(tmp / "runner.so"))
    for fn, args in [
        ("build_single_qkv", [C.c_uint, C.c_uint, C.c_float, C.c_float, C.c_int, C.c_char_p]),
        ("build_single_hnd", [C.c_uint, C.c_uint, C.c_char_p]),
        ("build_single_situ", [C.c_uint, C.c_uint, C.c_char_p]),
        ("build_single_res", [C.c_uint, C.c_uint, C.c_char_p]),
        ("build_rmw_psec4", [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]),
    ]:
        getattr(lib, fn).argtypes = args; getattr(lib, fn).restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    def bench_plan(pl, ptrs, heads=1):
        ws_b = max(256, int(lib.r_ws(pl))); ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        _debug_eager_C.join_pending_pipeline_threads()
        for _ in range(4): assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), heads) == 0
        torch.hpu.synchronize()
        ts = []
        for _ in range(15):
            t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), heads); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts), ws_b

    def bench_fn(fn):
        for _ in range(4): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(15):
            t0 = time.perf_counter(); fn(); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    Q, K, H = 8506, 8704, 24
    stat_stride = ((Q + 31) // 32) * 32
    torch.manual_seed(7)

    # 1. moss_qkv_prep: P0 (qk_dim=192) vs V2 linear_qk=1 vs V2 linear_qk=0 (d=128 + permuted V_fp8!)
    qkv = torch.randn((Q, 9216), dtype=torch.bfloat16, device="hpu") * 0.5
    qw = (torch.randn(128, dtype=torch.bfloat16, device="hpu") * 0.1 + 1.0).contiguous()
    kw = (torch.randn(128, dtype=torch.bfloat16, device="hpu") * 0.1 + 1.0).contiguous()
    angle = torch.randn(1, Q, 1, 64)
    pe = torch.stack((angle.cos(), -angle.sin(), angle.sin(), angle.cos()), dim=-1).reshape(1, Q, 1, 64, 2, 2).to("hpu")
    pe_cs = moss_hpu.pack_blockwise_pe_cs(pe)
    sc25 = 128.0 ** -0.25
    q_sc = 128.0 * math.log2(math.e) / math.sqrt(128.0)

    c_qkv_p0 = torch.compile(lambda a, b, c, d: prod_tpc.moss_qkv_prep(a, b, c, d, 0, 1e-6, sc25, sc25), backend="hpu_backend", dynamic=False)
    qh0, kh0, vh0, osc0 = c_qkv_p0(qkv, qw, kw, pe_cs)
    t_qkv_p0 = bench_fn(lambda: c_qkv_p0(qkv, qw, kw, pe_cs))

    qh2 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    kh2 = torch.empty((H, K, 128), dtype=torch.bfloat16, device="hpu")
    vh2 = torch.empty((H, K // 2, 256), dtype=torch.float8_e4m3fn, device="hpu")
    osc2 = torch.empty((H, 64), dtype=torch.float32, device="hpu")
    ptrs_qkv = (C.c_uint64 * 8)(_data_ptr(qkv), _data_ptr(qw), _data_ptr(kw), _data_ptr(pe_cs), _data_ptr(qh2), _data_ptr(kh2), _data_ptr(vh2), _data_ptr(osc2))

    pl_qkv_lin = lib.build_single_qkv(Q, K, q_sc, 1.0, 1, b"qkv_lin")
    t_qkv_lin, _ = bench_plan(pl_qkv_lin, ptrs_qkv)
    s_lin = torch.matmul(qh2[0, :64].cpu().float(), kh2[0, :256].cpu().float().T)
    lib.r_destroy(pl_qkv_lin)

    pl_qkv_fast = lib.build_single_qkv(Q, K, q_sc, 1.0, 0, b"qkv_fast")
    t_qkv_fast, _ = bench_plan(pl_qkv_fast, ptrs_qkv)
    s_fast = torch.matmul(qh2[0, :64].cpu().float(), kh2[0, :256].cpu().float().T)
    qk_perm_err = float((s_fast - s_lin).norm() / s_lin.norm())
    # Verify V_fp8 permutation matches expected_perm!
    expected_perm = [(j >> 1) + (128 if (j & 1) else 0) for j in range(256)]
    perm_idx = torch.tensor([blk * 256 + p for blk in range(K // 256) for p in expected_perm], dtype=torch.long)
    vh2_view = vh2.view(H, K, 128).cpu().float() * osc2[:, 0].cpu().view(H, 1, 1)
    v_ref_pad = torch.zeros((H, K, 128), dtype=torch.float32)
    v_ref_pad[:, :Q, :] = qkv[:, 6144:].cpu().float().view(Q, H, 128).transpose(0, 1)
    v_ref_perm = v_ref_pad.index_select(1, perm_idx)
    v_err = float((vh2_view - v_ref_perm).norm() / v_ref_perm.norm())
    lib.r_destroy(pl_qkv_fast)
    print(f"1. moss_qkv_prep: P0={t_qkv_p0:.3f} ms ({t_qkv_p0*42:.1f}) -> V2_lin={t_qkv_lin:.3f} ms ({t_qkv_lin*42:.1f}) | V2_fast={t_qkv_fast:.3f} ms ({t_qkv_fast*42:.1f}) | qk_err={qk_perm_err:.6f} v_perm_err={v_err:.4f}", flush=True)

    # 2. moss_hnd_scale_quant: P0 vs V2 (with fused sum_in division!)
    attn = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    hscales = (torch.rand((H, 1), dtype=torch.float32, device="hpu") * 0.5 + 0.1).expand(H, 64).contiguous()
    sum_in = (torch.rand((H, stat_stride), dtype=torch.float32, device="hpu") * 500.0 + 240.0).contiguous()
    oq = torch.empty((Q, 3072), dtype=torch.float8_e4m3fn, device="hpu")
    os_ = torch.empty((Q,), dtype=torch.float32, device="hpu")
    c_hnd_p0 = torch.compile(prod_tpc.moss_hnd_scale_quant, backend="hpu_backend", dynamic=False)
    t_hnd_p0 = bench_fn(lambda: c_hnd_p0(attn, hscales))
    pl_hnd = lib.build_single_hnd(Q, stat_stride, b"hnd_sum")
    ptrs_hnd = (C.c_uint64 * 8)(_data_ptr(attn), _data_ptr(hscales), _data_ptr(sum_in), _data_ptr(oq), _data_ptr(os_), 0, 0, 0)
    t_hnd_v2, _ = bench_plan(pl_hnd, ptrs_hnd)
    o_ref = (attn.cpu().float() * (hscales[:, 0].cpu().view(H, 1, 1) / sum_in[:, :Q].cpu().unsqueeze(-1))).transpose(0, 1).reshape(Q, 3072)
    hnd_err = float((oq.cpu().float() * os_.cpu().unsqueeze(-1) - o_ref).norm() / o_ref.norm())
    lib.r_destroy(pl_hnd)
    print(f"2. moss_hnd_scale_quant: P0={t_hnd_p0:.3f} ms ({t_hnd_p0*42:.1f}) -> V2+sum={t_hnd_v2:.3f} ms ({t_hnd_v2*42:.1f}) | err={hnd_err:.4f}", flush=True)

    # 3. moss_situ_quant: P0 vs V2 (hoisted m32)
    y_situ = torch.randn((Q, 16384), dtype=torch.bfloat16, device="hpu") * 2.0
    sq = torch.empty((Q, 8192), dtype=torch.float8_e4m3fn, device="hpu")
    ss_ = torch.empty((Q,), dtype=torch.float32, device="hpu")
    c_situ_p0 = torch.compile(prod_tpc.moss_situ_quant, backend="hpu_backend", dynamic=False)
    t_situ_p0 = bench_fn(lambda: c_situ_p0(y_situ))
    pl_situ = lib.build_single_situ(Q, 8192, b"situ_v2")
    ptrs_situ = (C.c_uint64 * 8)(_data_ptr(y_situ), _data_ptr(sq), _data_ptr(ss_), 0, 0, 0, 0, 0)
    t_situ_v2, _ = bench_plan(pl_situ, ptrs_situ)
    lib.r_destroy(pl_situ)
    print(f"3. moss_situ_quant: P0={t_situ_p0:.3f} ms ({t_situ_p0*42:.1f}) -> V2_m32={t_situ_v2:.3f} ms ({t_situ_v2*42:.1f})", flush=True)

    # 4. moss_res_adaln_quant: P0 vs V2 (hoisted m32 + bf16 rstd mul)
    xr = torch.randn((Q, 3072), dtype=torch.bfloat16, device="hpu")
    rr = torch.randn((Q, 3072), dtype=torch.bfloat16, device="hpu") * 0.5
    gr = torch.randn(3072, dtype=torch.bfloat16, device="hpu") * 0.2
    ef = (torch.randn(3072, dtype=torch.bfloat16, device="hpu") * 0.1 + 1.0).contiguous()
    sh = torch.randn(3072, dtype=torch.bfloat16, device="hpu") * 0.1
    ox = torch.empty_like(xr); rq = torch.empty((Q, 3072), dtype=torch.float8_e4m3fn, device="hpu"); rsc = torch.empty((Q,), dtype=torch.float32, device="hpu")
    c_res_p0 = torch.compile(lambda a, b, c, d, e: prod_tpc.moss_res_adaln_quant(a, b, c, d, e, 1e-6), backend="hpu_backend", dynamic=False)
    t_res_p0 = bench_fn(lambda: c_res_p0(xr, rr, gr, ef, sh))
    pl_res = lib.build_single_res(Q, 3072, b"res_v2")
    ptrs_res = (C.c_uint64 * 8)(_data_ptr(xr), _data_ptr(rr), _data_ptr(gr), _data_ptr(ef), _data_ptr(sh), _data_ptr(ox), _data_ptr(rq), _data_ptr(rsc))
    t_res_v2, _ = bench_plan(pl_res, ptrs_res)
    xm_ref = xr.cpu().float() + rr.cpu().float() * gr.cpu().float()
    yn_ref = xm_ref * torch.rsqrt(xm_ref.pow(2).mean(-1, keepdim=True) + 1e-6) * ef.cpu().float() + sh.cpu().float()
    res_err = float((rq.cpu().float() * rsc.cpu().unsqueeze(-1) - yn_ref).norm() / yn_ref.norm())
    lib.r_destroy(pl_res)
    print(f"4. moss_res_adaln_quant: P0={t_res_p0:.3f} ms ({t_res_p0*42:.1f}) -> V2_m32={t_res_v2:.3f} ms ({t_res_v2*42:.1f}) | err={res_err:.4f}", flush=True)

    # 5. rmw_fp8_attention psec4 dependency relaxation check!
    o_att = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    ptrs_att = (C.c_uint64 * 8)(_data_ptr(qh2), _data_ptr(kh2), _data_ptr(vh2), _data_ptr(o_att), _data_ptr(sum_in), 0, 0, 0)
    for tag, rel in [("psec4_std(av2->qk)", 0), ("psec4_em2_qka", 1), ("psec4_em2_noqka", 2)]:
        pl_a = lib.build_rmw_psec4(Q, K, Q, 6, 480, rel, tag.encode())
        ta, ws_a = bench_plan(pl_a, ptrs_att, H)
        print(f"5. rmw_attn {tag:20s} (ws={ws_a}): {ta:.3f} ms/L (x42={ta*42:.1f} ms)", flush=True)
        lib.r_destroy(pl_a)


if __name__ == "__main__":
    if "--child" in sys.argv:
        run_child()
    else:
        build_and_exec()
