"""Screen tuned P0-1/P0-2/P0-3 TPC-C kernels on real Layer 20 tensors (N=8506):
  - Hoist if(has_res) completely outside loops (separate branch-free loops -> enables VLIW modulo scheduling!)
  - Test bf16 vs fp32 rstd multiply in Pass 2 of res_adaln_quant
  - Test 2-row batched hnd_scale_quant (better DRAM row-buffer locality across [24, N, 128])
  - Test situ_v1 with -O2 vs -O3 and 4-way unroll (j += 4)
"""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

BUILD_DIR = Path("/tmp/moss_p0_screen2_build")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

SITU_V1_U4_C = r"""
// P0-1: stride=1, tanh_bf16, Chebyshev deg-3 F(t)=50*(t+s*P3(s)), SW_CLIP_FP, 4-way unrolled Pass 2.
__local__ bfloat128 row_vlm[64];

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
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

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;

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

        for (int j = 0; j < n128; j += 4) {
            bfloat128 y0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 y1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            bfloat128 y2 = v_bf16_mul_b(row_vlm[j + 2], inv_sb, 0, row_vlm[j + 2], 1, 0);
            bfloat128 y3 = v_bf16_mul_b(row_vlm[j + 3], inv_sb, 0, row_vlm[j + 3], 1, 0);
            minifloat256 q0 = v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
            minifloat256 q1 = v_convert_bf16_to_f8_all_b((bfloat256){y2, y3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q0);
            v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, q1);
        }
    }
}
"""

# P0-2A: Branch-free res_adaln_quant (has_res hoisted outside row loop!) + FP32 rstd mul
RES_ADALN_HOIST_C = r"""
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

    if (has_res) {
        for (int r = r0; r < r1; ++r) {
            float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
                bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b(p1, x);
                bfloat128 r0_v = v_bf16_ld_tnsr_b(p0, res);
                bfloat128 r1_v = v_bf16_ld_tnsr_b(p1, res);
                bfloat128 g0 = v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate);
                bfloat128 g1 = v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate);
                x0 = v_bf16_mac_b(r0_v, g0, x0, 0, 1, 0);
                x1 = v_bf16_mac_b(r1_v, g1, x1, 0, 1, 0);
                v_bf16_st_tnsr(p0, out_x, x0);
                v_bf16_st_tnsr(p1, out_x, x1);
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
            bfloat128 rstd_b = v_convert_f32_to_bf16_all_b((float128){rstd, rstd}, SW_RHNE, (bfloat128){0}, 1, 0);

            bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, row_vlm[j], 1, 0);
                bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, row_vlm[j + 1], 1, 0);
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

            for (int j = 0; j < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
                bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
                bfloat128 q2 = v_bf16_mul_b(row_vlm[j + 2], inv_sb, 0, row_vlm[j + 2], 1, 0);
                bfloat128 q3 = v_bf16_mul_b(row_vlm[j + 3], inv_sb, 0, row_vlm[j + 3], 1, 0);
                minifloat256 p80 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
                minifloat256 p81 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, p80);
                v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, p81);
            }
        }
    } else {
        for (int r = r0; r < r1; ++r) {
            float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, x);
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
            bfloat128 rstd_b = v_convert_f32_to_bf16_all_b((float128){rstd, rstd}, SW_RHNE, (bfloat128){0}, 1, 0);

            bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, row_vlm[j], 1, 0);
                bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, row_vlm[j + 1], 1, 0);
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

            for (int j = 0; j < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
                bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
                bfloat128 q2 = v_bf16_mul_b(row_vlm[j + 2], inv_sb, 0, row_vlm[j + 2], 1, 0);
                bfloat128 q3 = v_bf16_mul_b(row_vlm[j + 3], inv_sb, 0, row_vlm[j + 3], 1, 0);
                minifloat256 p80 = v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
                minifloat256 p81 = v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, p80);
                v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, p81);
            }
        }
    }
}
"""

# P0-2B: Also test preloading BOTH scale_vlm[24] AND shift_vlm[24] using NO row_vlm?
# Wait: if we have 64 VLM slots (16 KiB) and dim=3072 (24 slots):
# row_vlm[24] + scale_vlm[24] + 16 slots left... OR wait: what if we compute Pass 2 -> Pass 3 directly if we do
# Pass 1: store x_new to out_x AND row_vlm[24], compute rstd.
# Wait: why NOT preload gate/scale/shift when has_res=0? For has_res=0 we ONLY need x (24) + scale (24) = 48 slots,
# AND wait: what if we test 24-core STATIC grid (indexSpaceGeometry[0] = 24, each core loops rows [r0..r1)) vs indexSpaceGeometry[0] = rows?!
# AHA!! WAIT A SECOND!! COULD indexSpaceGeometry[0] = rows with out_scale[r] partial store cause Synapse to emit slow per-row or tiny-chunk dispatch?!
# Let's test BOTH indexSpaceGeometry[0] = rows (dynamic/bundleable) AND (rows+7)/8 AND 24 (fixed 24 cores)!

HND_SQ2_C = r"""
// P0-3 v2: 2-row batched HND scale+transpose+quant (reads 2 contiguous rows per head -> 2x DRAM locality, 48 VLM slots = 12 KiB).
__local__ bfloat128 row0_vlm[24];
__local__ bfloat128 row1_vlm[24];

void main(tensor attn_in, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        bfloat128 amax0 = (bfloat128)0.0f;
        bfloat128 amax1 = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            float64 sv = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, head_scales);
            bfloat128 hs = v_convert_f32_to_bf16_all_b((float128){sv, sv}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            bfloat128 v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            row0_vlm[h] = v0;
            row1_vlm[h] = v1;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_bf16_max_b(amax1, v_bf16_abs_b(v1, 0, v1, 1, 0), 0, amax1, 1, 0);
        }
        float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
        float128 af1 = v_convert_bf16_to_f32_all_b(amax1, 0, (float128){0}, 1, 0);
        float64 sc0 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0)), 1e-12f, 0, af0.v1, 1, 0) * inv_240;
        float64 sc1 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(af1.v1, af1.v2, 0, af1.v1, 1, 0)), 1e-12f, 0, af1.v1, 1, 0) * inv_240;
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
            float64 sv = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, head_scales);
            bfloat128 hs = v_convert_f32_to_bf16_all_b((float128){sv, sv}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            row0_vlm[h] = v0;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax0, 1, 0);
        }
        float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
        float64 sc0 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0)), 1e-12f, 0, af0.v1, 1, 0) * inv_240;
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

GLUE_CPP = r"""
#include <cstdint>
#include <cstring>
#include "tpc_kernel_lib_interface.h"

using namespace tpc_lib_api;

extern "C" const unsigned char situ_u4_start[], situ_u4_end[];
extern "C" const unsigned char res_hoist_start[], res_hoist_end[];
extern "C" const unsigned char hnd_sq2_start[], hnd_sq2_end[];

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
    static const char* const kNames[] = {"p02_situ_u4", "p02_res_hoist", "p02_hnd_sq2"};
    const uint32_t n = 3;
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

extern "C" GlueCodeReturn GetShapeInference(DeviceId device, ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p02_situ_u4")) {
        const auto& yg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = yg; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = yg.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = yg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p02_res_hoist")) {
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32; o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p02_hnd_sq2")) {
        const auto& ag = p->inputTensors[0]->geometry;
        uint64_t rows = ag.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = 3072; o0.maxSizes[1] = o0.minSizes[1] = rows;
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
    if (!std::strcmp(name, "p02_situ_u4")) {
        const auto& yg = p->inputTensors[0].geometry;
        uint64_t width = yg.maxSizes[0], dim = width / 2, rows = yg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
        ia.allRequired = 0; ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(width - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 2;
        return copy_elf(out, situ_u4_start, situ_u4_end);
    }
    if (!std::strcmp(name, "p02_res_hoist")) {
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0], rows = xg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 0; ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (int i = 2; i < 5; ++i) {
            auto& ia = out->inputTensorAccessPattern[i]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 1;
        }
        for (int i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.allRequired = 0; oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0; o2.noRmwAccess = 1; o2.fullyWritten = 1; o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 4;
        return copy_elf(out, res_hoist_start, res_hoist_end);
    }
    if (!std::strcmp(name, "p02_hnd_sq2")) {
        const auto& ag = p->inputTensors[0].geometry;
        uint64_t rows = ag.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0; ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true}; ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false}; ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        auto& ia1 = out->inputTensorAccessPattern[1]; std::memset(&ia1, 0, sizeof(TensorAccessPattern)); ia1.allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_sq2_start, hnd_sq2_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>

struct ResAdalnParams { int32_t has_res; float eps; };

static habana::PartialOutputMetaDataVector meta_situ(const at::Stack& s) {
    auto y = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {y.size(0), y.size(1) / 2}}, {at::kFloat, {y.size(0)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_situ(const at::Tensor& y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p02_situ_u4");
    auto r = op.execute({y});
    return {r[0], r[1]};
}
static habana::PartialOutputMetaDataVector meta_res(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {{at::kBFloat16, {x.size(0), x.size(1)}}, {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}}, {at::kFloat, {x.size(0)}}};
}
static std::shared_ptr<void> fill_res(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResAdalnParams);
    params->has_res = static_cast<int32_t>(s.at(5).toInt());
    params->eps = static_cast<float>(s.at(6).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate,
    const at::Tensor& eff_scale, const at::Tensor& shift, int64_t has_res, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p02_res_hoist");
    auto r = op.execute({x, res, gate, eff_scale, shift, has_res, eps});
    return {r[0], r[1], r[2]};
}
static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 3072}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& attn, const at::Tensor& scales) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p02_hnd_sq2");
    auto r = op.execute({attn, scales});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(custom_op, lib) {
    lib.def("p02_situ_u4(Tensor y) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p02_situ_u4", "p02_situ_u4", meta_situ, nullptr);
    lib.def("p02_res_hoist(Tensor x, Tensor res, Tensor gate, Tensor eff_scale, Tensor shift, int has_res, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p02_res_hoist", "p02_res_hoist", meta_res, fill_res);
    lib.def("p02_hnd_sq2(Tensor attn, Tensor scales) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p02_hnd_sq2", "p02_hnd_sq2", meta_hnd, nullptr);
}
TORCH_LIBRARY_IMPL(custom_op, HPU, lib) {
    lib.impl("p02_situ_u4", exec_situ);
    lib.impl("p02_res_hoist", exec_res);
    lib.impl("p02_hnd_sq2", exec_hnd);
}
"""


def build():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for fn, src in [("situ_u4.c", SITU_V1_U4_C), ("res_hoist.c", RES_ADALN_HOIST_C), ("hnd_sq2.c", HND_SQ2_C), ("glue.cpp", GLUE_CPP), ("bridge.cpp", BRIDGE_CPP)]:
        (BUILD_DIR / fn).write_text(src)
    asm = [".section .rodata"]
    for b in ("situ_u4", "res_hoist", "hnd_sq2"):
        subprocess.run([TPC_CLANG, "-march=gaudi2", "-O2", "-c", f"{b}.c", "-o", f"{b}.o"], cwd=BUILD_DIR, check=True)
        asm += [f".global {b}_start, {b}_end", f"{b}_start:", f'.incbin "{BUILD_DIR / (b + ".o")}"', f"{b}_end:"]
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", "blobs.S", "-o", "blobs.o"], cwd=BUILD_DIR, check=True)
    tpc_inc = "/usr/include/habanalabs" if Path("/usr/include/habanalabs/tpc_kernel_lib_interface.h").exists() else "/opt/habanalabs/include"
    tpc_so = BUILD_DIR / "libp02_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", f"-I{tpc_inc}", "glue.cpp", "blobs.o", "-o", str(tpc_so)], cwd=BUILD_DIR, check=True)

    import habana_frameworks.torch  # noqa
    from torch.utils.cpp_extension import load
    package = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "p02_bridge.so"):
        p = BUILD_DIR / stale
        if p.exists(): p.unlink()
    load(name="p02_bridge", sources=[str(BUILD_DIR / "bridge.cpp")], build_directory=str(BUILD_DIR),
         extra_include_paths=[str(package / "include")],
         extra_ldflags=[f'-L{package / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{package / "lib"}'],
         is_python_module=False, verbose=False)
    return tpc_so, BUILD_DIR / "p02_bridge.so"


def main():
    if os.environ.get("P02_PHASE") != "run":
        tpc_so, _ = build()
        env = os.environ.copy()
        env["P02_PHASE"] = "run"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"/usr/lib/habanalabs/libtpc_kernels.so:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:{tpc_so}"
        subprocess.run([sys.executable, __file__], env=env, check=True)
        return

    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch, habana_frameworks.torch  # noqa
    torch.ops.load_library(str(BUILD_DIR / "p02_bridge.so"))

    @torch.library.register_fake("custom_op::p02_situ_u4")
    def _f1(y): return (torch.empty((y.shape[0], y.shape[1] // 2), device=y.device, dtype=torch.float8_e4m3fn), torch.empty((y.shape[0],), device=y.device, dtype=torch.float32))
    @torch.library.register_fake("custom_op::p02_res_hoist")
    def _f2(x, res, gate, eff_scale, shift, has_res, eps): return (torch.empty_like(x), torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float8_e4m3fn), torch.empty((x.shape[0],), device=x.device, dtype=torch.float32))
    @torch.library.register_fake("custom_op::p02_hnd_sq2")
    def _f3(a, s): return (torch.empty((a.shape[1], 3072), device=a.device, dtype=torch.float8_e4m3fn), torch.empty((a.shape[1],), device=a.device, dtype=torch.float32))

    from comfy.cli_args import args as comfy_args
    comfy_args.disable_dynamic_vram = True; comfy_args.disable_pinned_memory = True; comfy_args.disable_async_offload = True
    comfy_args.disable_xformers = True; comfy_args.use_pytorch_cross_attention = True
    import comfy.model_management, comfy.sd
    from comfy.ldm.moss_image import model as moss_mod
    from comfy.ldm.modules import hpu_attention
    from comfy.text_encoders import hpu_qwen35_tpc as tpc

    def bench(fn, warmup=3, iters=15):
        for _ in range(warmup): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            torch.hpu.synchronize(); t0 = time.perf_counter(); fn(); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    def rrmse(a, b):
        af, bf = a.float(), b.float()
        return float(((af - bf).pow(2).mean().sqrt() / bf.pow(2).mean().sqrt().clamp_min(1e-12)).item())

    wl = json.loads(Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-opt-2026-11-22/workload.json")).read_text())
    snap = torch.load(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-opt-2026-11-22/snapshots.pt"), map_location="cpu", weights_only=False)["pos"]
    model = comfy.sd.load_diffusion_model(wl["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model

    with torch.inference_mode():
        x_lat, ts_h, pc_h = snap["x"].to("hpu"), snap["timestep"].to("hpu"), snap["prepared_context"].to("hpu")
        pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"))
        pe_cs = pr_h["pe_cs"].to("hpu")
        vec = dm.time_embedding(moss_mod.timestep_embedding(ts_h, 256).to(x_lat.dtype))
        mod_t = dm.shared_block_modulation(vec).unflatten(-1, (6, -1)).unsqueeze(2).unbind(1)
        x_seq = torch.cat([dm.video_embedder(x_lat.flatten(2).transpose(1, 2)), pc_h], dim=1)
        t_opts = {"fp8_attention": True, "_moss_hpu_blockwise_rope": True, "_moss_hpu_pe_cs": pe_cs, "total_blocks": 42, "block_type": "single"}
        for i in range(20):
            t_opts["block_index"] = i
            x_seq = dm.layers[i](x_seq, mod_t, pr_h["pe"], t_opts)
        torch.hpu.synchronize()

        blk = dm.layers[20]
        N = x_seq.shape[1]
        aligned = 1 if (N % 128) == 0 else 0
        qh, kh, vh, out_scales = moss_mod._compiled_block_pre_attn()(blk, x_seq, mod_t, pe_cs, aligned)
        attn_out = hpu_attention.rmw_fp8_attention_prepared(qh, kh, vh)
        scaled = attn_out * out_scales[:, 0].view(24, 1, 1).to(attn_out.dtype)
        o_out = blk.proj["o"](scaled.transpose(0, 1).reshape(1, N, 3072))
        x_mid_ref = torch.addcmul(x_seq, o_out, mod_t[2])
        y_norm2_ref = moss_mod.modulate(x_mid_ref, blk.norm2, mod_t, 3, None)
        ug_flat = blk.proj["ffn_up_gate"](y_norm2_ref).reshape(N, 16384).contiguous()
        w_down, w_up, w_o, w_qkv = blk.proj["ffn_down"].weight, blk.proj["ffn_up_gate"].weight, blk.proj["o"].weight, blk.proj["qkv"].weight
        eff_scale2 = (blk.norm2.weight * (1 + mod_t[4])).reshape(3072).contiguous()
        shift2, gate2 = mod_t[3].reshape(3072).contiguous(), mod_t[2].reshape(3072).contiguous()
        eff_scale1 = (blk.norm1.weight * (1 + mod_t[1])).reshape(3072).contiguous()
        shift1 = mod_t[0].reshape(3072).contiguous()
        zero_g = torch.zeros(3072, dtype=torch.bfloat16, device="hpu")

        # 1. situ_u4 standalone
        c_su4 = torch.compile(lambda u: torch.ops.custom_op.p02_situ_u4(u), backend="hpu_backend", dynamic=False)
        print(f"situ_u4 standalone     : {bench(lambda: c_su4(ug_flat)):.3f}ms", flush=True)

        # 2. res_hoist has_res=1 and has_res=0 standalone
        c_rh1 = torch.compile(lambda xx, rr: torch.ops.custom_op.p02_res_hoist(xx.reshape(-1, 3072), rr.reshape(-1, 3072), gate2, eff_scale2, shift2, 1, blk.norm2.eps), backend="hpu_backend", dynamic=False)
        c_rh0 = torch.compile(lambda xx: torch.ops.custom_op.p02_res_hoist(xx.reshape(-1, 3072), xx.reshape(-1, 3072), zero_g, eff_scale1, shift1, 0, blk.norm1.eps), backend="hpu_backend", dynamic=False)
        xm, q2, s2 = c_rh1(x_seq, o_out)
        print(f"res_hoist has_res=1    : {bench(lambda: c_rh1(x_seq, o_out)):.3f}ms | err_x={100*rrmse(xm.cpu(), x_mid_ref.reshape(-1,3072).cpu()):.5f}% | err_y={100*rrmse(q2.cpu().float()*s2.cpu().unsqueeze(-1), y_norm2_ref.reshape(-1,3072).cpu()):.4f}%", flush=True)
        print(f"res_hoist has_res=0    : {bench(lambda: c_rh0(x_seq)):.3f}ms", flush=True)

        # 3. hnd_sq2 standalone & with o_proj
        c_hnd2 = torch.compile(lambda ao, sc: torch.ops.custom_op.p02_hnd_sq2(ao, sc), backend="hpu_backend", dynamic=False)
        print(f"hnd_sq2 standalone     : {bench(lambda: c_hnd2(attn_out, out_scales)):.3f}ms", flush=True)

        # 4. Full pre_attn & post_attn_ffn!
        t_pre_cur = bench(lambda: moss_mod._compiled_block_pre_attn()(blk, x_seq, mod_t, pe_cs, aligned))
        t_post_cur = bench(lambda: moss_mod._compiled_block_post_attn_ffn()(blk, x_seq.clone(), attn_out, out_scales, mod_t))
        ref_post = moss_mod._compiled_block_post_attn_ffn()(blk, x_seq.clone(), attn_out, out_scales, mod_t).cpu()

        def _pre_p02(xx, mm, pecs):
            ef1 = (blk.norm1.weight * (1 + mm[1])).reshape(3072).contiguous()
            sh1 = mm[0].reshape(3072).contiguous()
            _, q1, s1 = torch.ops.custom_op.p02_res_hoist(xx.reshape(-1, 3072), xx.reshape(-1, 3072), zero_g, ef1, sh1, 0, blk.norm1.eps)
            qkv = torch.ops.hpu.fp8_gemm_v2(q1, False, w_qkv._qdata, True, None, xx.dtype, s1.unsqueeze(-1), w_qkv._params.scale, None, False)
            sc25 = 128.0 ** -0.25
            return tpc.moss_qkv_prep(qkv, blk.q_norm.weight.contiguous(), blk.k_norm.weight.contiguous(), pecs, aligned, blk.q_norm.eps, sc25, sc25)

        def _post_p02(xx, ao, osc, mm):
            oq, os_ = torch.ops.custom_op.p02_hnd_sq2(ao, osc)
            oo = torch.ops.hpu.fp8_gemm_v2(oq, False, w_o._qdata, True, None, xx.dtype, os_.unsqueeze(-1), w_o._params.scale, None, False)
            ef2 = (blk.norm2.weight * (1 + mm[4])).reshape(3072).contiguous()
            sh2 = mm[3].reshape(3072).contiguous()
            g2 = mm[2].reshape(3072).contiguous()
            xm, q2, s2 = torch.ops.custom_op.p02_res_hoist(xx.reshape(-1, 3072), oo, g2, ef2, sh2, 1, blk.norm2.eps)
            ug = torch.ops.hpu.fp8_gemm_v2(q2, False, w_up._qdata, True, None, xx.dtype, s2.unsqueeze(-1), w_up._params.scale, None, False)
            sq, ss = torch.ops.custom_op.p02_situ_u4(ug)
            fout = torch.ops.hpu.fp8_gemm_v2(sq, False, w_down._qdata, True, None, xx.dtype, ss.unsqueeze(-1), w_down._params.scale, None, False)
            return xx.copy_(torch.addcmul(xm.reshape(1, -1, 3072), fout.reshape(1, -1, 3072), mm[5]))

        c_pre = torch.compile(_pre_p02, backend="hpu_backend", dynamic=False)
        c_post = torch.compile(_post_p02, backend="hpu_backend", dynamic=False)
        out_p02 = c_post(x_seq.clone(), attn_out, out_scales, mod_t)
        t_pre = bench(lambda: c_pre(x_seq, mod_t, pe_cs))
        t_post = bench(lambda: c_post(x_seq.clone(), attn_out, out_scales, mod_t))
        print(f"\nFULL pre_attn  : cur={t_pre_cur:.3f}ms -> P02={t_pre:.3f}ms (save {t_pre_cur-t_pre:.3f}ms/L = {(t_pre_cur-t_pre)*42:.1f}ms/fwd)", flush=True)
        print(f"FULL post_attn : cur={t_post_cur:.3f}ms -> P02={t_post:.3f}ms (save {t_post_cur-t_post:.3f}ms/L = {(t_post_cur-t_post)*42:.1f}ms/fwd) | rrmse={100*rrmse(out_p02.cpu(), ref_post):.4f}%", flush=True)


if __name__ == "__main__":
    main()
