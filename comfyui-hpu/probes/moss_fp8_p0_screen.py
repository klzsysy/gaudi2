"""Screen P0 MOSS FP8 DiT TPC-C optimizations on real Gaudi2 hardware & real Layer 20 shapes (N=8506).

Compares:
  1. P0-1 moss_situ_quant:
     - v0: current stride=64, tanh_bf16, NR rcp (baseline)
     - v1: stride=1, tanh_bf16, Chebyshev deg-3 F(t)=50*(t+s*P3(s)), SW_CLIP_FP
     - v2: stride=8, tanh_bf16, Chebyshev deg-3 F(t), SW_CLIP_FP
     - v3: stride=1, fast_tanh_lut (no fclass/calc_fp_special), Chebyshev deg-3 F(t), SW_CLIP_FP
     Measured BOTH standalone AND inside compiled (ffn_up_gate -> situ_quant -> ffn_down) to catch bundle_4 behavior!
  2. P0-2 moss_res_adaln_quant:
     - Fused x_new = x + res*gate (optional), FP32 RMSNorm * eff_scale + shift, per-row FP8 quant
     - Measured standalone + inside compiled (o_proj -> res_adaln_quant -> ffn_up_gate) & (norm1_adaln_quant -> qkv)!
  3. P0-3 moss_hnd_scale_quant:
     - Fused attn_out [24, N, 128] * out_scales [24, 64] -> HND->NHD transpose + per-row FP8 quant
     - Measured standalone + inside compiled (attn_out -> hnd_scale_quant -> o_proj)!
  4. Full end-to-end single-block timing: baseline P0-off vs P0-on (pre_attn + rmw_attn + post_attn_ffn).
"""
import ctypes
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BUILD_DIR = Path("/tmp/moss_p0_screen_build")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

SITU_V1_C = r"""
// P0-1 v1: stride=1 (or block-sized by glue), tanh_bf16, Chebyshev deg-3 2s/(1+s), SW_CLIP_FP.
__local__ bfloat128 row_vlm[64];

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows, int row_stride) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c004 = (bfloat)0.04f;
    const bfloat c025 = (bfloat)0.25f;
    const bfloat c500 = (bfloat)50.0f;
    const bfloat p0_c = (bfloat)1.996534f;
    const bfloat p1_c = (bfloat)-1.885615f;
    const bfloat p2_c = (bfloat)1.331023f;
    const bfloat p3_c = (bfloat)-0.443674f;
    const float inv_240 = 1.0f / 240.0f;

    const int r0 = begin[0] * row_stride;
    const int r1_raw = end[0] * row_stride;
    const int r1 = (r1_raw < rows) ? r1_raw : rows;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f;
        bfloat128 amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128;
            const int c1 = c0 + 128;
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

            row_vlm[j] = p0;
            row_vlm[j + 1] = p1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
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

SITU_V3_C = r"""
// P0-1 v3: fast hardware tanh LUT without fclass/calc_fp_special + Chebyshev deg-3 + SW_CLIP_FP.
__local__ bfloat128 row_vlm[64];

static inline bfloat128 fast_tanh_bf16(bfloat128 x) {
    bfloat128 ax = v_bf16_abs_b(x, 0, x, 1, 0);
    short128 exp_x = v_bf16_extract_exp_b(x, 0, (short128){0}, 1, 0);
    ushort128_bfloat128_pair_t lut = v_bf16_get_lut_entry_and_interval_start_b(ax, 4, SW_TANH, (ushort128_bfloat128_pair_t){0}, 1, 0);
    bfloat128 dx = v_bf16_sub_b(ax, lut.v2, 0, ax, 1, 0);
    bfloat256 c21 = v_bf16_lookup_2c(lut.v1, 0x1a6, SW_BV16, (bfloat256){0}, 1, 0);
    bfloat128 c0 = v_bf16_lookup_1c(lut.v1, 0x1a9, SW_BV16, (bfloat128){0}, 1, 0);
    bfloat128 p = v_bf16_mac_b(c21.v2, dx, c21.v1, 0, 1, 0);
    p = v_bf16_mac_b(p, dx, c0, 0, 1, 0);
    bool128 lt0 = v_i16_cmp_less_b(exp_x, (short)0, 0, (bool128){0}, 1, 0);
    p = v_bf16_mul_vb(p, ax, 0, p, lt0, 0);
    p = v_bf16_sel_grt_i16_b(exp_x, (short)1, (bfloat128)1.0f, p, 0, p, 1, 0);
    return v_bf16_form_fp_num_b(p, x, p, 0, p, 1, 0);
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows, int row_stride) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c004 = (bfloat)0.04f;
    const bfloat c025 = (bfloat)0.25f;
    const bfloat c500 = (bfloat)50.0f;
    const bfloat p0_c = (bfloat)1.996534f;
    const bfloat p1_c = (bfloat)-1.885615f;
    const bfloat p2_c = (bfloat)1.331023f;
    const bfloat p3_c = (bfloat)-0.443674f;
    const float inv_240 = 1.0f / 240.0f;

    const int r0 = begin[0] * row_stride;
    const int r1_raw = end[0] * row_stride;
    const int r1 = (r1_raw < rows) ? r1_raw : rows;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f;
        bfloat128 amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128;
            const int c1 = c0 + 128;
            bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in);
            bfloat128 g0 = v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in);
            bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in);
            bfloat128 g1 = v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in);

            bfloat128 th0 = fast_tanh_bf16(v_bf16_mul_b(h0, c004, 0, h0, 1, 0));
            bfloat128 th1 = fast_tanh_bf16(v_bf16_mul_b(h1, c004, 0, h1, 1, 0));
            bfloat128 t0 = fast_tanh_bf16(v_bf16_mul_b(g0, c025, 0, g0, 1, 0));
            bfloat128 t1 = fast_tanh_bf16(v_bf16_mul_b(g1, c025, 0, g1, 1, 0));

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

            row_vlm[j] = p0;
            row_vlm[j + 1] = p1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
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

RES_ADALN_QUANT_C = r"""
// P0-2: Fused optional gated residual (x_new = x + res*gate) + FP32-accumulated RMSNorm + AdaLN (*eff_scale + shift)
//       + per-row dynamic FP8 E4M3 quantization.
// Supports dim % 256 == 0, dim <= 3072 (24 bfloat128 = 6 KiB row + 6 KiB scale = 12 KiB <= 16 KiB VLM).
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 scale_vlm[24];

void main(tensor x, tensor res, tensor gate, tensor eff_scale, tensor shift,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, int has_res, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_dim = 1.0f / (float)dim;
    const float inv_240 = 1.0f / 240.0f;

    for (int j = 0; j < n128; ++j) {
        scale_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, eff_scale);
    }

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;

    for (int r = r0; r < r1; ++r) {
        float64 sq0 = 0.0f, sq1 = 0.0f;
        float64 sq2 = 0.0f, sq3 = 0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128;
            const int c1 = c0 + 128;
            int5 p0 = {c0, r, 0, 0, 0};
            int5 p1 = {c1, r, 0, 0, 0};
            bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x);
            bfloat128 x1 = v_bf16_ld_tnsr_b(p1, x);
            if (has_res) {
                bfloat128 r0_v = v_bf16_ld_tnsr_b(p0, res);
                bfloat128 r1_v = v_bf16_ld_tnsr_b(p1, res);
                bfloat128 g0 = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate);
                bfloat128 g1 = v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate);
                x0 = v_bf16_mac_b(r0_v, g0, x0, 0, 1, 0);
                x1 = v_bf16_mac_b(r1_v, g1, x1, 0, 1, 0);
                v_bf16_st_tnsr(p0, out_x, x0);
                v_bf16_st_tnsr(p1, out_x, x1);
            }
            row_vlm[j] = x0;
            row_vlm[j + 1] = x1;
            float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
            sq0 = v_f32_mac_b(f0.v1, f0.v1, sq0, 0, 1, 0);
            sq1 = v_f32_mac_b(f0.v2, f0.v2, sq1, 0, 1, 0);
            sq2 = v_f32_mac_b(f1.v1, f1.v1, sq2, 0, 1, 0);
            sq3 = v_f32_mac_b(f1.v2, f1.v2, sq3, 0, 1, 0);
        }
        float64 sum_sq = v_f32_reduce_nolut_add((sq0 + sq1) + (sq2 + sq3));
        float64 rstd = rsqrt_f32(sum_sq * inv_dim + eps);

        bfloat128 amax_b0 = (bfloat128)0.0f;
        bfloat128 amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128;
            const int c1 = c0 + 128;
            float128 f0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 n0 = v_convert_f32_to_bf16_all_b((float128){f0.v1 * rstd, f0.v2 * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 n1 = v_convert_f32_to_bf16_all_b((float128){f1.v1 * rstd, f1.v2 * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 sh0 = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, shift);
            bfloat128 sh1 = v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, shift);
            bfloat128 y0 = v_bf16_mac_b(n0, scale_vlm[j], sh0, 0, 1, 0);
            bfloat128 y1 = v_bf16_mac_b(n1, scale_vlm[j + 1], sh1, 0, 1, 0);
            row_vlm[j] = y0;
            row_vlm[j + 1] = y1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

        for (int j = 0; j < n128; j += 2) {
            bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

HND_SCALE_QUANT_C = r"""
// P0-3: Fused attn_out [24, rows, 128] BF16 * out_scales [24, 64] FP32 -> transpose [rows, 3072] + per-row FP8 quant.
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 hsc_vlm[24];

void main(tensor attn_in, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;

    for (int h = 0; h < 24; ++h) {
        float64 sv = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, head_scales);
        hsc_vlm[h] = v_convert_f32_to_bf16_all_b((float128){sv, sv}, SW_RHNE, (bfloat128){0}, 1, 0);
    }

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f;
        bfloat128 amax_b1 = (bfloat128)0.0f;
        for (int h = 0; h < 24; h += 2) {
            bfloat128 v0 = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in);
            bfloat128 v1 = v_bf16_ld_tnsr_b((int5){0, r, h + 1, 0, 0}, attn_in);
            v0 = v_bf16_mul_b(v0, hsc_vlm[h], 0, v0, 1, 0);
            v1 = v_bf16_mul_b(v1, hsc_vlm[h + 1], 0, v1, 1, 0);
            row_vlm[h] = v0;
            row_vlm[h + 1] = v1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(v1, 0, v1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

        for (int h = 0; h < 24; h += 2) {
            bfloat128 q0 = v_bf16_mul_b(row_vlm[h], inv_sb, 0, row_vlm[h], 1, 0);
            bfloat128 q1 = v_bf16_mul_b(row_vlm[h + 1], inv_sb, 0, row_vlm[h + 1], 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

GLUE_CPP = r"""
#include <cstdint>
#include <cstring>
#include "tpc_kernel_lib_interface.h"

using namespace tpc_lib_api;

extern "C" const unsigned char situ_v1_start[], situ_v1_end[];
extern "C" const unsigned char situ_v3_start[], situ_v3_end[];
extern "C" const unsigned char res_adaln_start[], res_adaln_end[];
extern "C" const unsigned char hnd_sq_start[], hnd_sq_end[];

struct SituP0Params { int32_t row_stride; };
struct ResAdalnParams { int32_t has_res; float eps; };

static inline uint32_t f2u(float v) { uint32_t u; std::memcpy(&u, &v, 4); return u; }

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

extern "C" uint64_t GetLibVersion() { return 1; }

extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    static const char* const kNames[] = {
        "p0_situ_v1", "p0_situ_v3", "p0_res_adaln_quant", "p0_hnd_scale_quant"
    };
    const uint32_t n = 4;
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? n : 0;
    if (guids && cap >= n && *count) {
        for (uint32_t i = 0; i < n; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, kNames[i]);
        }
    }
    return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetShapeInference(DeviceId deviceId, ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p0_situ_v1") || !std::strcmp(name, "p0_situ_v3")) {
        const auto& yg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = yg; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = yg.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = yg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p0_res_adaln_quant")) {
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32; o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p0_hnd_scale_quant")) {
        const auto& ag = p->inputTensors[0]->geometry; // [128, rows, 24]
        uint64_t rows = ag.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 3072;
        o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p0_situ_v1") || !std::strcmp(name, "p0_situ_v3")) {
        const auto* prm = static_cast<const SituP0Params*>(p->nodeParams.nodeParams);
        const auto& yg = p->inputTensors[0].geometry;
        uint64_t width = yg.maxSizes[0], dim = width / 2, rows = yg.maxSizes[1];
        int rs = prm->row_stride > 0 ? prm->row_stride : 1;
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = (rows + rs - 1) / rs;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0; ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(width - 1), true};
        ia.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
        o0.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, float(rs), 0.0f, float(rs - 1), false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(rs)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 3;
        return copy_elf(out, !std::strcmp(name, "p0_situ_v1") ? situ_v1_start : situ_v3_start,
                             !std::strcmp(name, "p0_situ_v1") ? situ_v1_end : situ_v3_end);
    }
    if (!std::strcmp(name, "p0_res_adaln_quant")) {
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0], rows = xg.maxSizes[1];
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i];
            std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 0; ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (int i = 2; i < 5; ++i) {
            auto& ia = out->inputTensorAccessPattern[i];
            std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 1;
        }
        for (int i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.allRequired = 0; oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
            oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0; o2.noRmwAccess = 1; o2.fullyWritten = 1;
        o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 4;
        return copy_elf(out, res_adaln_start, res_adaln_end);
    }
    if (!std::strcmp(name, "p0_hnd_scale_quant")) {
        const auto& ag = p->inputTensors[0].geometry; // [128, rows, 24]
        uint64_t rows = ag.maxSizes[1];
        out->indexSpaceRank = 1;
        out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0];
        std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0; ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
        ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        auto& ia1 = out->inputTensorAccessPattern[1];
        std::memset(&ia1, 0, sizeof(TensorAccessPattern));
        ia1.allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true};
        o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
        out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_sq_start, hnd_sq_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>

struct SituP0Params { int32_t row_stride; };
struct ResAdalnParams { int32_t has_res; float eps; };

static habana::PartialOutputMetaDataVector meta_situ(const at::Stack& s) {
    auto y = s.at(0).toTensor();
    return {
        {at::kFloat8_e4m3fn, {y.size(0), y.size(1) / 2}},
        {at::kFloat, {y.size(0)}},
    };
}
static std::shared_ptr<void> fill_situ(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(SituP0Params);
    params->row_stride = static_cast<int32_t>(s.at(1).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_situ_v1(const at::Tensor& y, int64_t rs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p0_situ_v1");
    auto r = op.execute({y, rs});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor> exec_situ_v3(const at::Tensor& y, int64_t rs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p0_situ_v3");
    auto r = op.execute({y, rs});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_res_adaln(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {
        {at::kBFloat16, {x.size(0), x.size(1)}},
        {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}},
        {at::kFloat, {x.size(0)}},
    };
}
static std::shared_ptr<void> fill_res_adaln(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResAdalnParams);
    params->has_res = static_cast<int32_t>(s.at(5).toInt());
    params->eps = static_cast<float>(s.at(6).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res_adaln(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate,
    const at::Tensor& eff_scale, const at::Tensor& shift, int64_t has_res, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p0_res_adaln_quant");
    auto r = op.execute({x, res, gate, eff_scale, shift, has_res, eps});
    return {r[0], r[1], r[2]};
}

static habana::PartialOutputMetaDataVector meta_hnd_sq(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {
        {at::kFloat8_e4m3fn, {a.size(1), 3072}},
        {at::kFloat, {a.size(1)}},
    };
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd_sq(const at::Tensor& attn, const at::Tensor& scales) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p0_hnd_scale_quant");
    auto r = op.execute({attn, scales});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(custom_op, lib) {
    lib.def("p0_situ_v1(Tensor y, int row_stride) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p0_situ_v1", "p0_situ_v1", meta_situ, fill_situ);

    lib.def("p0_situ_v3(Tensor y, int row_stride) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p0_situ_v3", "p0_situ_v3", meta_situ, fill_situ);

    lib.def("p0_res_adaln_quant(Tensor x, Tensor res, Tensor gate, Tensor eff_scale, Tensor shift, int has_res, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p0_res_adaln_quant", "p0_res_adaln_quant", meta_res_adaln, fill_res_adaln);

    lib.def("p0_hnd_scale_quant(Tensor attn, Tensor scales) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p0_hnd_scale_quant", "p0_hnd_scale_quant", meta_hnd_sq, nullptr);
}

TORCH_LIBRARY_IMPL(custom_op, HPU, lib) {
    lib.impl("p0_situ_v1", exec_situ_v1);
    lib.impl("p0_situ_v3", exec_situ_v3);
    lib.impl("p0_res_adaln_quant", exec_res_adaln);
    lib.impl("p0_hnd_scale_quant", exec_hnd_sq);
}
"""


def build_p0_libs():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        "situ_v1.c": SITU_V1_C,
        "situ_v3.c": SITU_V3_C,
        "res_adaln.c": RES_ADALN_QUANT_C,
        "hnd_sq.c": HND_SCALE_QUANT_C,
        "glue.cpp": GLUE_CPP,
        "bridge.cpp": BRIDGE_CPP,
    }
    for fn, src in files.items():
        (BUILD_DIR / fn).write_text(src)

    asm_lines = [".section .rodata"]
    for base in ("situ_v1", "situ_v3", "res_adaln", "hnd_sq"):
        subprocess.run([TPC_CLANG, "-march=gaudi2", "-O2", "-c", f"{base}.c", "-o", f"{base}.o"], cwd=BUILD_DIR, check=True)
        asm_lines.append(f".global {base}_start, {base}_end")
        asm_lines.append(f"{base}_start:")
        asm_lines.append(f'.incbin "{BUILD_DIR / (base + ".o")}"')
        asm_lines.append(f"{base}_end:")
    asm_lines.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(asm_lines))
    subprocess.run(["g++", "-fPIC", "-c", "blobs.S", "-o", "blobs.o"], cwd=BUILD_DIR, check=True)

    tpc_inc = "/usr/include/habanalabs"
    if not Path(tpc_inc, "tpc_kernel_lib_interface.h").exists():
        tpc_inc = "/opt/habanalabs/include"
    tpc_so = BUILD_DIR / "libp0_screen_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", f"-I{tpc_inc}", "glue.cpp", "blobs.o", "-o", str(tpc_so)], cwd=BUILD_DIR, check=True)

    import habana_frameworks.torch  # noqa
    from torch.utils.cpp_extension import load
    package = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "p0_screen_bridge.so"):
        p = BUILD_DIR / stale
        if p.exists():
            p.unlink()
    os.environ.setdefault("MAX_JOBS", "2")
    load(
        name="p0_screen_bridge",
        sources=[str(BUILD_DIR / "bridge.cpp")],
        build_directory=str(BUILD_DIR),
        extra_include_paths=[str(package / "include")],
        extra_ldflags=[f'-L{package / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{package / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    return tpc_so, BUILD_DIR / "p0_screen_bridge.so"


def main():
    if os.environ.get("P0_PHASE") != "run":
        tpc_so, bridge_so = build_p0_libs()
        print("BUILT:", tpc_so, bridge_so, flush=True)
        env = os.environ.copy()
        env["P0_PHASE"] = "run"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"/usr/lib/habanalabs/libtpc_kernels.so:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:{tpc_so}"
        subprocess.run([sys.executable, __file__], env=env, check=True)
        return

    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import habana_frameworks.torch  # noqa

    torch.ops.load_library(str(BUILD_DIR / "p0_screen_bridge.so"))

    @torch.library.register_fake("custom_op::p0_situ_v1")
    def _fake_sv1(y, rs):
        return (torch.empty((y.shape[0], y.shape[1] // 2), device=y.device, dtype=torch.float8_e4m3fn),
                torch.empty((y.shape[0],), device=y.device, dtype=torch.float32))

    @torch.library.register_fake("custom_op::p0_situ_v3")
    def _fake_sv3(y, rs):
        return (torch.empty((y.shape[0], y.shape[1] // 2), device=y.device, dtype=torch.float8_e4m3fn),
                torch.empty((y.shape[0],), device=y.device, dtype=torch.float32))

    @torch.library.register_fake("custom_op::p0_res_adaln_quant")
    def _fake_raq(x, res, gate, eff_scale, shift, has_res, eps):
        return (torch.empty_like(x),
                torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float8_e4m3fn),
                torch.empty((x.shape[0],), device=x.device, dtype=torch.float32))

    @torch.library.register_fake("custom_op::p0_hnd_scale_quant")
    def _fake_hnd(attn, scales):
        return (torch.empty((attn.shape[1], 3072), device=attn.device, dtype=torch.float8_e4m3fn),
                torch.empty((attn.shape[1],), device=attn.device, dtype=torch.float32))

    from comfy.cli_args import args as comfy_args
    comfy_args.disable_dynamic_vram = True
    comfy_args.disable_pinned_memory = True
    comfy_args.disable_async_offload = True
    comfy_args.disable_xformers = True
    comfy_args.use_pytorch_cross_attention = True
    import comfy.model_management, comfy.sd
    from comfy.ldm.moss_image import model as moss_mod
    from comfy.ldm.modules import hpu_attention
    from comfy.text_encoders import hpu_qwen35_tpc as tpc

    def bench(fn, warmup=3, iters=15):
        for _ in range(warmup):
            fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    def rrmse(a, b):
        af, bf = a.float(), b.float()
        return float(((af - bf).pow(2).mean().sqrt() / bf.pow(2).mean().sqrt().clamp_min(1e-12)).item())

    # Load real MOSS FP8 model & Layer 20 inputs from cached audit snapshots
    wl_path = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-opt-2026-11-22/workload.json"))
    import json
    wl = json.loads(wl_path.read_text())
    snaps = torch.load(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-opt-2026-11-22/snapshots.pt"), map_location="cpu", weights_only=False)
    snap = snaps["pos"]

    model = comfy.sd.load_diffusion_model(wl["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model

    with torch.inference_mode():
        x_lat = snap["x"].to("hpu")
        ts_h = snap["timestep"].to("hpu")
        pc_h = snap["prepared_context"].to("hpu")
        pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"))
        pe_cs = pr_h["pe_cs"].to("hpu")
        vec = dm.time_embedding(moss_mod.timestep_embedding(ts_h, 256).to(x_lat.dtype))
        mod_t = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        x_seq = torch.cat([dm.video_embedder(x_lat.flatten(2).transpose(1, 2)), pc_h], dim=1)
        # Run 20 real blocks to get realistic Layer 20 activations!
        t_opts = {"fp8_attention": True, "_moss_hpu_blockwise_rope": True, "_moss_hpu_pe_cs": pe_cs, "total_blocks": 42, "block_type": "single"}
        for i in range(20):
            t_opts["block_index"] = i
            x_seq = dm.layers[i](x_seq, mod_t, pr_h["pe"], t_opts)
        torch.hpu.synchronize()

        blk = dm.layers[20]
        N = x_seq.shape[1]
        print(f"Real Layer 20 activation ready: x_seq={list(x_seq.shape)}, N={N}", flush=True)

        # Prepare realistic intermediates for Layer 20
        aligned = 1 if (N % 128) == 0 else 0
        qh, kh, vh, out_scales = moss_mod._compiled_block_pre_attn()(blk, x_seq, mod_t, pe_cs, aligned)
        attn_out = hpu_attention.rmw_fp8_attention_prepared(qh, kh, vh)
        scaled = attn_out * out_scales[:, 0].view(24, 1, 1).to(attn_out.dtype)
        o_out = blk.proj["o"](scaled.transpose(0, 1).reshape(1, N, 3072))
        x_mid_ref = torch.addcmul(x_seq, o_out, mod_t[2])
        y_norm2_ref = moss_mod.modulate(x_mid_ref, blk.norm2, mod_t, 3, None)
        ug_out = blk.proj["ffn_up_gate"](y_norm2_ref)
        ug_flat = ug_out.reshape(N, 16384).contiguous()
        w_down = blk.proj["ffn_down"].weight
        w_up = blk.proj["ffn_up_gate"].weight
        w_o = blk.proj["o"].weight
        w_qkv = blk.proj["qkv"].weight
        torch.hpu.synchronize()

        # ======================== 1. P0-1: moss_situ_quant ========================
        print("\n=== [P0-1] moss_situ_quant (standalone & inside compiled up_gate -> situ -> down) ===", flush=True)
        h64, g64 = ug_flat.cpu().double().chunk(2, dim=-1)
        situ_fp64_ref = ((4.0 * torch.tanh(g64 / 4.0) * torch.sigmoid(g64)) * (25.0 * torch.tanh(h64 / 25.0))).float()

        def check_situ(name, fn_s, fn_full):
            c_s = torch.compile(fn_s, backend="hpu_backend", dynamic=False)
            q, sc = c_s(ug_flat)
            deq = q.cpu().float() * sc.cpu().unsqueeze(-1)
            err = rrmse(deq, situ_fp64_ref)
            t_s = bench(lambda: c_s(ug_flat))
            c_full = torch.compile(fn_full, backend="hpu_backend", dynamic=False)
            t_full = bench(lambda: c_full(y_norm2_ref))
            print(f"  {name:34s}: standalone={t_s:6.3f}ms | up_gate+situ+down={t_full:6.3f}ms | deq_vs_fp64={100*err:.4f}%", flush=True)

        def make_full(fn_s):
            def _f(y):
                ug = blk.proj["ffn_up_gate"](y)
                q, sc = fn_s(ug.reshape(-1, 16384))
                out = torch.ops.hpu.fp8_gemm_v2(q, False, w_down._qdata, True, None, y.dtype, sc.unsqueeze(-1), w_down._params.scale, None, False)
                return out.reshape(1, -1, 3072)
            return _f

        check_situ("v0_cur (stride=64, tanh_bf16, NR)", lambda u: tpc.moss_situ_quant(u), make_full(lambda u: tpc.moss_situ_quant(u)))
        for rs in (1, 4, 8, 16):
            check_situ(f"v1 (stride={rs:2d}, tanh_bf16, poly3)", (lambda s: (lambda u: torch.ops.custom_op.p0_situ_v1(u, s)))(rs),
                       make_full((lambda s: (lambda u: torch.ops.custom_op.p0_situ_v1(u, s)))(rs)))
        for rs in (1, 8):
            check_situ(f"v3 (stride={rs:2d}, fast_lut, poly3)", (lambda s: (lambda u: torch.ops.custom_op.p0_situ_v3(u, s)))(rs),
                       make_full((lambda s: (lambda u: torch.ops.custom_op.p0_situ_v3(u, s)))(rs)))

        # ======================== 2. P0-2: moss_res_adaln_quant ========================
        print("\n=== [P0-2] moss_res_adaln_quant (has_res=1 post-O & has_res=0 pre-QKV) ===", flush=True)
        eff_scale2 = (blk.norm2.weight * (1 + mod_t[4])).reshape(3072).contiguous()
        shift2 = mod_t[3].reshape(3072).contiguous()
        gate2 = mod_t[2].reshape(3072).contiguous()
        eff_scale1 = (blk.norm1.weight * (1 + mod_t[1])).reshape(3072).contiguous()
        shift1 = mod_t[0].reshape(3072).contiguous()
        zero_g = torch.zeros(3072, dtype=torch.bfloat16, device="hpu")

        c_res_adaln_1 = torch.compile(
            lambda xx, rr: torch.ops.custom_op.p0_res_adaln_quant(xx.reshape(-1, 3072), rr.reshape(-1, 3072), gate2, eff_scale2, shift2, 1, blk.norm2.eps),
            backend="hpu_backend", dynamic=False,
        )
        x_mid_tpc, q2_tpc, s2_tpc = c_res_adaln_1(x_seq, o_out)
        err_x = rrmse(x_mid_tpc.cpu(), x_mid_ref.reshape(-1, 3072).cpu())
        err_y = rrmse(q2_tpc.cpu().float() * s2_tpc.cpu().unsqueeze(-1), y_norm2_ref.reshape(-1, 3072).cpu().float())
        t_ra1 = bench(lambda: c_res_adaln_1(x_seq, o_out))

        # Compare full compiled (o_out + x_seq -> res + norm2 + ffn_up_gate)
        c_pt_mid = torch.compile(
            lambda xx, oo: blk.proj["ffn_up_gate"](moss_mod.modulate(torch.addcmul(xx, oo, mod_t[2]), blk.norm2, mod_t, 3, None)),
            backend="hpu_backend", dynamic=False,
        )
        def _tpc_mid(xx, oo):
            xm, q2, s2 = torch.ops.custom_op.p0_res_adaln_quant(xx.reshape(-1, 3072), oo.reshape(-1, 3072), gate2, eff_scale2, shift2, 1, blk.norm2.eps)
            ug = torch.ops.hpu.fp8_gemm_v2(q2, False, w_up._qdata, True, None, xx.dtype, s2.unsqueeze(-1), w_up._params.scale, None, False)
            return xm.reshape(1, -1, 3072), ug.reshape(1, -1, 16384)
        c_tpc_mid = torch.compile(_tpc_mid, backend="hpu_backend", dynamic=False)
        ug_pt = c_pt_mid(x_seq, o_out)
        _, ug_tpc = c_tpc_mid(x_seq, o_out)
        t_pt_mid = bench(lambda: c_pt_mid(x_seq, o_out))
        t_tpc_mid = bench(lambda: c_tpc_mid(x_seq, o_out))
        print(f"  has_res=1 standalone: {t_ra1:.3f}ms | err_x={100*err_x:.5f}% | err_deq_y={100*err_y:.4f}%", flush=True)
        print(f"  res+norm2+up_gate   : PyTorch={t_pt_mid:.3f}ms -> TPC={t_tpc_mid:.3f}ms (save {t_pt_mid-t_tpc_mid:.3f}ms/L = {(t_pt_mid-t_tpc_mid)*42:.1f}ms/fwd) | ug_rrmse={100*rrmse(ug_tpc.cpu(), ug_pt.cpu()):.4f}%", flush=True)

        # has_res=0 for norm1 + qkv
        c_pt_n1 = torch.compile(lambda xx: blk.proj["qkv"](moss_mod.modulate(xx, blk.norm1, mod_t, 0, None)), backend="hpu_backend", dynamic=False)
        def _tpc_n1(xx):
            _, q1, s1 = torch.ops.custom_op.p0_res_adaln_quant(xx.reshape(-1, 3072), xx.reshape(-1, 3072), zero_g, eff_scale1, shift1, 0, blk.norm1.eps)
            return torch.ops.hpu.fp8_gemm_v2(q1, False, w_qkv._qdata, True, None, xx.dtype, s1.unsqueeze(-1), w_qkv._params.scale, None, False).reshape(1, -1, 9216)
        c_tpc_n1 = torch.compile(_tpc_n1, backend="hpu_backend", dynamic=False)
        qkv_pt = c_pt_n1(x_seq)
        qkv_tpc = c_tpc_n1(x_seq)
        t_pt_n1 = bench(lambda: c_pt_n1(x_seq))
        t_tpc_n1 = bench(lambda: c_tpc_n1(x_seq))
        print(f"  norm1+qkv           : PyTorch={t_pt_n1:.3f}ms -> TPC={t_tpc_n1:.3f}ms (save {t_pt_n1-t_tpc_n1:.3f}ms/L = {(t_pt_n1-t_tpc_n1)*42:.1f}ms/fwd) | qkv_rrmse={100*rrmse(qkv_tpc.cpu(), qkv_pt.cpu()):.4f}%", flush=True)

        # ======================== 3. P0-3: moss_hnd_scale_quant ========================
        print("\n=== [P0-3] moss_hnd_scale_quant (attn_out -> o_proj) ===", flush=True)
        c_pt_o = torch.compile(
            lambda ao, sc: blk.proj["o"]((ao * sc[:, 0].view(24, 1, 1).to(ao.dtype)).transpose(0, 1).reshape(1, -1, 3072)),
            backend="hpu_backend", dynamic=False,
        )
        def _tpc_o(ao, sc):
            oq, os_ = torch.ops.custom_op.p0_hnd_scale_quant(ao, sc)
            return torch.ops.hpu.fp8_gemm_v2(oq, False, w_o._qdata, True, None, ao.dtype, os_.unsqueeze(-1), w_o._params.scale, None, False).reshape(1, -1, 3072)
        c_tpc_o = torch.compile(_tpc_o, backend="hpu_backend", dynamic=False)
        o_pt = c_pt_o(attn_out, out_scales)
        o_tpc = c_tpc_o(attn_out, out_scales)
        t_pt_o = bench(lambda: c_pt_o(attn_out, out_scales))
        t_tpc_o = bench(lambda: c_tpc_o(attn_out, out_scales))
        print(f"  o_prep+o_proj       : PyTorch={t_pt_o:.3f}ms -> TPC={t_tpc_o:.3f}ms (save {t_pt_o-t_tpc_o:.3f}ms/L = {(t_pt_o-t_tpc_o)*42:.1f}ms/fwd) | o_rrmse={100*rrmse(o_tpc.cpu(), o_pt.cpu()):.4f}%", flush=True)

        # ======================== 4. FULL post_attn_ffn + pre_attn comparison ========================
        print("\n=== [FULL STAGE] pre_attn & post_attn_ffn BEFORE vs AFTER P0 ===", flush=True)
        t_pre_cur = bench(lambda: moss_mod._compiled_block_pre_attn()(blk, x_seq, mod_t, pe_cs, aligned))
        t_post_cur = bench(lambda: moss_mod._compiled_block_post_attn_ffn()(blk, x_seq.clone(), attn_out, out_scales, mod_t))

        def _pre_p0(xx, mm, pecs):
            ef1 = (blk.norm1.weight * (1 + mm[1])).reshape(3072).contiguous()
            sh1 = mm[0].reshape(3072).contiguous()
            _, q1, s1 = torch.ops.custom_op.p0_res_adaln_quant(xx.reshape(-1, 3072), xx.reshape(-1, 3072), zero_g, ef1, sh1, 0, blk.norm1.eps)
            qkv = torch.ops.hpu.fp8_gemm_v2(q1, False, w_qkv._qdata, True, None, xx.dtype, s1.unsqueeze(-1), w_qkv._params.scale, None, False)
            sc25 = 128.0 ** -0.25
            return tpc.moss_qkv_prep(qkv, blk.q_norm.weight.contiguous(), blk.k_norm.weight.contiguous(), pecs, aligned, blk.q_norm.eps, sc25, sc25)

        def make_post_p0(situ_fn, use_hnd_tpc):
            def _post(xx, ao, osc, mm):
                if use_hnd_tpc:
                    oq, os_ = torch.ops.custom_op.p0_hnd_scale_quant(ao, osc)
                    oo = torch.ops.hpu.fp8_gemm_v2(oq, False, w_o._qdata, True, None, xx.dtype, os_.unsqueeze(-1), w_o._params.scale, None, False)
                else:
                    oo = blk.proj["o"]((ao * osc[:, 0].view(24, 1, 1).to(ao.dtype)).transpose(0, 1).reshape(1, -1, 3072)).reshape(-1, 3072)
                ef2 = (blk.norm2.weight * (1 + mm[4])).reshape(3072).contiguous()
                sh2 = mm[3].reshape(3072).contiguous()
                g2 = mm[2].reshape(3072).contiguous()
                xm, q2, s2 = torch.ops.custom_op.p0_res_adaln_quant(xx.reshape(-1, 3072), oo, g2, ef2, sh2, 1, blk.norm2.eps)
                ug = torch.ops.hpu.fp8_gemm_v2(q2, False, w_up._qdata, True, None, xx.dtype, s2.unsqueeze(-1), w_up._params.scale, None, False)
                sq, ss = situ_fn(ug)
                fout = torch.ops.hpu.fp8_gemm_v2(sq, False, w_down._qdata, True, None, xx.dtype, ss.unsqueeze(-1), w_down._params.scale, None, False)
                res_out = torch.addcmul(xm.reshape(1, -1, 3072), fout.reshape(1, -1, 3072), mm[5])
                return xx.copy_(res_out)
            return _post

        c_pre_p0 = torch.compile(_pre_p0, backend="hpu_backend", dynamic=False)
        t_pre_p0 = bench(lambda: c_pre_p0(x_seq, mod_t, pe_cs))

        ref_post = moss_mod._compiled_block_post_attn_ffn()(blk, x_seq.clone(), attn_out, out_scales, mod_t).cpu()
        print(f"  pre_attn  : cur={t_pre_cur:.3f}ms -> P0={t_pre_p0:.3f}ms (save {t_pre_cur-t_pre_p0:.3f}ms/L = {(t_pre_cur-t_pre_p0)*42:.1f}ms/fwd)", flush=True)
        for label, sfn, uhnd in [
            ("post_P0 (situ_v1_s1 + res_adaln + pt_o)", lambda u: torch.ops.custom_op.p0_situ_v1(u, 1), False),
            ("post_P0 (situ_v1_s1 + res_adaln + tpc_o)", lambda u: torch.ops.custom_op.p0_situ_v1(u, 1), True),
            ("post_P0 (situ_v3_s1 + res_adaln + tpc_o)", lambda u: torch.ops.custom_op.p0_situ_v3(u, 1), True),
            ("post_P0 (situ_v3_s8 + res_adaln + tpc_o)", lambda u: torch.ops.custom_op.p0_situ_v3(u, 8), True),
        ]:
            c_post = torch.compile(make_post_p0(sfn, uhnd), backend="hpu_backend", dynamic=False)
            xc = x_seq.clone()
            out_p0 = c_post(xc, attn_out, out_scales, mod_t)
            same_ptr = (out_p0.data_ptr() == xc.data_ptr())
            err = rrmse(out_p0.cpu(), ref_post)
            t_p = bench(lambda: c_post(x_seq.clone(), attn_out, out_scales, mod_t))
            print(f"  {label:42s}: cur={t_post_cur:.3f}ms -> P0={t_p:.3f}ms (save {t_post_cur-t_p:.3f}ms/L = {(t_post_cur-t_p)*42:.1f}ms/fwd) | ptr_same={same_ptr} | rrmse={100*err:.4f}%", flush=True)


if __name__ == "__main__":
    main()
