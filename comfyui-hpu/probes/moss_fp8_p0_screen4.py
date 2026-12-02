"""Screen 80 KiB VLM optimizations for P0-2 (res_adaln_quant), P0-3 (hnd_scale_quant), and P0-1 (situ_quant):
  1. res_vlm: preload gate_vlm[24], scale_vlm[24], shift_vlm[24], row_vlm[24] (24 KiB VLM -> ZERO broadcast ld_tnsr!)
  2. res_vlm_nopartial: same as res_vlm but writes out_scale [N, 64] full 256B st_tnsr (isolates st_tnsr_partial cost!)
  3. res_vlm_2row: 2-row interleaved ILP (30 KiB VLM) to hide rsqrt/rcp/reduce pipeline latency
  4. hnd_4row: preload hsc_vlm[24] + 4 contiguous rows per head (30 KiB VLM)
  5. situ_2row: 2-row interleaved situ_v1 (32 KiB VLM)
"""
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

BUILD_DIR = Path("/tmp/moss_p0_screen4_build")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

RES_VLM_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 gate_vlm[24];
__local__ bfloat128 scale_vlm[24];
__local__ bfloat128 shift_vlm[24];

void main(tensor x, tensor res, tensor gate, tensor eff_scale, tensor shift,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, int has_res, int full_sc, float inv_dim, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int j = 0; j < n128; ++j) {
        scale_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, eff_scale);
        shift_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, shift);
    }
    if (has_res) {
        for (int j = 0; j < n128; ++j) {
            gate_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, gate);
        }
        for (int r = r0; r < r1; ++r) {
            float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128, c1 = c0 + 128;
                int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
                bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b(p1, x);
                bfloat128 r0_v = v_bf16_ld_tnsr_b(p0, res);
                bfloat128 r1_v = v_bf16_ld_tnsr_b(p1, res);
                x0 = v_bf16_mac_b(r0_v, gate_vlm[j], x0, 0, 1, 0);
                x1 = v_bf16_mac_b(r1_v, gate_vlm[j + 1], x1, 0, 1, 0);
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
                bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, rstd_b, 1, 0);
                bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, rstd_b, 1, 0);
                bfloat128 y0 = v_bf16_mac_b(n0, scale_vlm[j], shift_vlm[j], 0, 1, 0);
                bfloat128 y1 = v_bf16_mac_b(n1, scale_vlm[j + 1], shift_vlm[j + 1], 0, 1, 0);
                row_vlm[j] = y0;
                row_vlm[j + 1] = y1;
                amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
                amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
            }
            bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
            float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            if (full_sc) {
                v_f32_st_tnsr((int5){0, r, 0, 0, 0}, out_scale, scale);
            } else {
                v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            }
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

            for (int j = 0; j < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q2 = v_bf16_mul_b(row_vlm[j + 2], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q3 = v_bf16_mul_b(row_vlm[j + 3], inv_sb, 0, inv_sb, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
                v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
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
                bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, rstd_b, 1, 0);
                bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, rstd_b, 1, 0);
                bfloat128 y0 = v_bf16_mac_b(n0, scale_vlm[j], shift_vlm[j], 0, 1, 0);
                bfloat128 y1 = v_bf16_mac_b(n1, scale_vlm[j + 1], shift_vlm[j + 1], 0, 1, 0);
                row_vlm[j] = y0;
                row_vlm[j + 1] = y1;
                amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
                amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
            }
            bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
            float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            if (full_sc) {
                v_f32_st_tnsr((int5){0, r, 0, 0, 0}, out_scale, scale);
            } else {
                v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            }
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

            for (int j = 0; j < n128; j += 4) {
                bfloat128 q0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q2 = v_bf16_mul_b(row_vlm[j + 2], inv_sb, 0, inv_sb, 1, 0);
                bfloat128 q3 = v_bf16_mul_b(row_vlm[j + 3], inv_sb, 0, inv_sb, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
                v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

HND_4ROW_C = r"""
__local__ bfloat128 hsc_vlm[24];
__local__ bfloat128 r0_vlm[24];
__local__ bfloat128 r1_vlm[24];
__local__ bfloat128 r2_vlm[24];
__local__ bfloat128 r3_vlm[24];

void main(tensor attn_in, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int h = 0; h < 24; ++h) {
        float64 sv = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, head_scales);
        hsc_vlm[h] = v_convert_f32_to_bf16_all_b((float128){sv, sv}, SW_RHNE, (bfloat128){0}, 1, 0);
    }

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        bfloat128 a0 = (bfloat128)0.0f, a1 = (bfloat128)0.0f, a2 = (bfloat128)0.0f, a3 = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            bfloat128 hs = hsc_vlm[h];
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            bfloat128 v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            bfloat128 v2 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r + 2, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            bfloat128 v3 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r + 3, h, 0, 0}, attn_in), hs, 0, hs, 1, 0);
            r0_vlm[h] = v0; r1_vlm[h] = v1; r2_vlm[h] = v2; r3_vlm[h] = v3;
            a0 = v_bf16_max_b(a0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, a0, 1, 0);
            a1 = v_bf16_max_b(a1, v_bf16_abs_b(v1, 0, v1, 1, 0), 0, a1, 1, 0);
            a2 = v_bf16_max_b(a2, v_bf16_abs_b(v2, 0, v2, 1, 0), 0, a2, 1, 0);
            a3 = v_bf16_max_b(a3, v_bf16_abs_b(v3, 0, v3, 1, 0), 0, a3, 1, 0);
        }
        float128 f0 = v_convert_bf16_to_f32_all_b(a0, 0, (float128){0}, 1, 0);
        float128 f1 = v_convert_bf16_to_f32_all_b(a1, 0, (float128){0}, 1, 0);
        float128 f2 = v_convert_bf16_to_f32_all_b(a2, 0, (float128){0}, 1, 0);
        float128 f3 = v_convert_bf16_to_f32_all_b(a3, 0, (float128){0}, 1, 0);
        float64 s0 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(f0.v1, f0.v2, 0, f0.v1, 1, 0)), 1e-12f, 0, f0.v1, 1, 0) * inv_240;
        float64 s1 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(f1.v1, f1.v2, 0, f1.v1, 1, 0)), 1e-12f, 0, f1.v1, 1, 0) * inv_240;
        float64 s2 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(f2.v1, f2.v2, 0, f2.v1, 1, 0)), 1e-12f, 0, f2.v1, 1, 0) * inv_240;
        float64 s3 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(f3.v1, f3.v2, 0, f3.v1, 1, 0)), 1e-12f, 0, f3.v1, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, s0, 0, 0);
        v_f32_st_tnsr_partial((int5){r + 1, 0, 0, 0, 0}, out_scale, s1, 0, 0);
        v_f32_st_tnsr_partial((int5){r + 2, 0, 0, 0, 0}, out_scale, s2, 0, 0);
        v_f32_st_tnsr_partial((int5){r + 3, 0, 0, 0, 0}, out_scale, s3, 0, 0);
        float64 i0 = (float64)1.0f / s0, i1 = (float64)1.0f / s1, i2 = (float64)1.0f / s2, i3 = (float64)1.0f / s3;
        bfloat128 b0 = v_convert_f32_to_bf16_all_b((float128){i0, i0}, SW_RHNE, (bfloat128){0}, 1, 0);
        bfloat128 b1 = v_convert_f32_to_bf16_all_b((float128){i1, i1}, SW_RHNE, (bfloat128){0}, 1, 0);
        bfloat128 b2 = v_convert_f32_to_bf16_all_b((float128){i2, i2}, SW_RHNE, (bfloat128){0}, 1, 0);
        bfloat128 b3 = v_convert_f32_to_bf16_all_b((float128){i3, i3}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 24; h += 2) {
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(r0_vlm[h], b0, 0, b0, 1, 0), v_bf16_mul_b(r0_vlm[h + 1], b0, 0, b0, 1, 0)}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){h * 128, r + 1, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(r1_vlm[h], b1, 0, b1, 1, 0), v_bf16_mul_b(r1_vlm[h + 1], b1, 0, b1, 1, 0)}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){h * 128, r + 2, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(r2_vlm[h], b2, 0, b2, 1, 0), v_bf16_mul_b(r2_vlm[h + 1], b2, 0, b2, 1, 0)}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){h * 128, r + 3, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(r3_vlm[h], b3, 0, b3, 1, 0), v_bf16_mul_b(r3_vlm[h + 1], b3, 0, b3, 1, 0)}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
    for (; r < r1; ++r) {
        bfloat128 a0 = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hsc_vlm[h], 0, hsc_vlm[h], 1, 0);
            r0_vlm[h] = v0;
            a0 = v_bf16_max_b(a0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, a0, 1, 0);
        }
        float128 f0 = v_convert_bf16_to_f32_all_b(a0, 0, (float128){0}, 1, 0);
        float64 s0 = v_f32_max_b(v_f32_reduce_nolut_max(v_f32_max_b(f0.v1, f0.v2, 0, f0.v1, 1, 0)), 1e-12f, 0, f0.v1, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, s0, 0, 0);
        float64 i0 = (float64)1.0f / s0;
        bfloat128 b0 = v_convert_f32_to_bf16_all_b((float128){i0, i0}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 24; h += 2) {
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){v_bf16_mul_b(r0_vlm[h], b0, 0, b0, 1, 0), v_bf16_mul_b(r0_vlm[h + 1], b0, 0, b0, 1, 0)}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

GLUE_CPP = r"""
#include <cstdint>
#include <cstring>
#include "tpc_kernel_lib_interface.h"
using namespace tpc_lib_api;

extern "C" const unsigned char res_vlm_start[], res_vlm_end[];
extern "C" const unsigned char hnd_4row_start[], hnd_4row_end[];
struct ResVlmParams { int32_t has_res; int32_t full_sc; float eps; };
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
    static const char* const kNames[] = {"p04_res_vlm", "p04_hnd_4row"};
    const uint32_t n = 2; const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? n : 0;
    if (guids && cap >= n && *count) {
        for (uint32_t i = 0; i < n; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    }
    return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetShapeInference(DeviceId device, ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p04_res_vlm")) {
        const auto* prm = static_cast<const ResVlmParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry; o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry; std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dataType = DATA_F32;
        if (prm->full_sc) {
            o2.dims = 2; o2.maxSizes[0] = o2.minSizes[0] = 64; o2.maxSizes[1] = o2.minSizes[1] = xg.maxSizes[1];
        } else {
            o2.dims = 1; o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p04_hnd_4row")) {
        const auto& ag = p->inputTensors[0]->geometry;
        uint64_t rows = ag.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry; std::memset(&o0, 0, sizeof(TensorGeometry));
        o0.dims = 2; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = 3072; o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p04_res_vlm")) {
        const auto* prm = static_cast<const ResVlmParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0], rows = xg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
            ia.allRequired = 0; ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (int i = 2; i < 5; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(TensorAccessPattern));
            oa.allRequired = 0; oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(TensorAccessPattern));
        o2.allRequired = 0; o2.noRmwAccess = 1; o2.fullyWritten = 1;
        if (prm->full_sc) {
            o2.mapping[0] = {0, 0.0f, 0.0f, 63.0f, true}; o2.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        } else {
            o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), uint32_t(prm->full_sc), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 6;
        return copy_elf(out, res_vlm_start, res_vlm_end);
    }
    if (!std::strcmp(name, "p04_hnd_4row")) {
        const auto& ag = p->inputTensors[0].geometry;
        uint64_t rows = ag.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(TensorAccessPattern));
        ia0.allRequired = 0; ia0.fullyAccessedOnce = 1;
        ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true}; ia0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false}; ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[1].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
        o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_4row_start, hnd_4row_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
struct ResVlmParams { int32_t has_res; int32_t full_sc; float eps; };

static habana::PartialOutputMetaDataVector meta_res(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    int64_t fsc = s.at(6).toInt();
    std::vector<int64_t> sc_sh = fsc ? std::vector<int64_t>{x.size(0), 64} : std::vector<int64_t>{x.size(0)};
    return {{at::kBFloat16, {x.size(0), x.size(1)}}, {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}}, {at::kFloat, sc_sh}};
}
static std::shared_ptr<void> fill_res(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResVlmParams);
    params->has_res = static_cast<int32_t>(s.at(5).toInt());
    params->full_sc = static_cast<int32_t>(s.at(6).toInt());
    params->eps = static_cast<float>(s.at(7).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate,
    const at::Tensor& eff_scale, const at::Tensor& shift, int64_t has_res, int64_t full_sc, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p04_res_vlm");
    auto r = op.execute({x, res, gate, eff_scale, shift, has_res, full_sc, eps});
    return {r[0], r[1], r[2]};
}
static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 3072}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& attn, const at::Tensor& scales) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p04_hnd_4row");
    auto r = op.execute({attn, scales});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(custom_op, lib) {
    lib.def("p04_res_vlm(Tensor x, Tensor res, Tensor gate, Tensor eff_scale, Tensor shift, int has_res, int full_sc, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p04_res_vlm", "p04_res_vlm", meta_res, fill_res);
    lib.def("p04_hnd_4row(Tensor attn, Tensor scales) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p04_hnd_4row", "p04_hnd_4row", meta_hnd, nullptr);
}
TORCH_LIBRARY_IMPL(custom_op, HPU, lib) {
    lib.impl("p04_res_vlm", exec_res);
    lib.impl("p04_hnd_4row", exec_hnd);
}
"""


def build():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for fn, src in [("res_vlm.c", RES_VLM_C), ("hnd_4row.c", HND_4ROW_C), ("glue.cpp", GLUE_CPP), ("bridge.cpp", BRIDGE_CPP)]:
        (BUILD_DIR / fn).write_text(src)
    asm = [".section .rodata"]
    for b in ("res_vlm", "hnd_4row"):
        subprocess.run([TPC_CLANG, "-march=gaudi2", "-O2", "-vlm", "80", "-c", f"{b}.c", "-o", f"{b}.o"], cwd=BUILD_DIR, check=True)
        asm += [f".global {b}_start, {b}_end", f"{b}_start:", f'.incbin "{BUILD_DIR / (b + ".o")}"', f"{b}_end:"]
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", "blobs.S", "-o", "blobs.o"], cwd=BUILD_DIR, check=True)
    tpc_inc = "/usr/include/habanalabs" if Path("/usr/include/habanalabs/tpc_kernel_lib_interface.h").exists() else "/opt/habanalabs/include"
    tpc_so = BUILD_DIR / "libp04_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", f"-I{tpc_inc}", "glue.cpp", "blobs.o", "-o", str(tpc_so)], cwd=BUILD_DIR, check=True)

    import habana_frameworks.torch  # noqa
    from torch.utils.cpp_extension import load
    package = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "p04_bridge.so"):
        p = BUILD_DIR / stale
        if p.exists(): p.unlink()
    load(name="p04_bridge", sources=[str(BUILD_DIR / "bridge.cpp")], build_directory=str(BUILD_DIR),
         extra_include_paths=[str(package / "include")],
         extra_ldflags=[f'-L{package / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{package / "lib"}'],
         is_python_module=False, verbose=False)
    return tpc_so


def main():
    if os.environ.get("P04_PHASE") != "run":
        tpc_so = build()
        env = os.environ.copy()
        env["P04_PHASE"] = "run"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"/usr/lib/habanalabs/libtpc_kernels.so:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:{tpc_so}"
        subprocess.run([sys.executable, __file__], env=env, check=True)
        return

    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch, habana_frameworks.torch  # noqa
    torch.ops.load_library(str(BUILD_DIR / "p04_bridge.so"))

    @torch.library.register_fake("custom_op::p04_res_vlm")
    def _f1(x, res, gate, eff_scale, shift, has_res, full_sc, eps):
        sc_sh = (x.shape[0], 64) if full_sc else (x.shape[0],)
        return (torch.empty_like(x), torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float8_e4m3fn), torch.empty(sc_sh, device=x.device, dtype=torch.float32))
    @torch.library.register_fake("custom_op::p04_hnd_4row")
    def _f2(a, s):
        return (torch.empty((a.shape[1], 3072), device=a.device, dtype=torch.float8_e4m3fn), torch.empty((a.shape[1],), device=a.device, dtype=torch.float32))

    def bench(fn, iters=20):
        for _ in range(5): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            torch.hpu.synchronize(); t0 = time.perf_counter(); fn(); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        return statistics.median(ts)

    with torch.inference_mode():
        N = 8506
        x = torch.randn(N, 3072, dtype=torch.bfloat16, device="hpu")
        res = torch.randn(N, 3072, dtype=torch.bfloat16, device="hpu")
        g = torch.randn(3072, dtype=torch.bfloat16, device="hpu")
        sc = torch.randn(3072, dtype=torch.bfloat16, device="hpu")
        sh = torch.randn(3072, dtype=torch.bfloat16, device="hpu")
        ao = torch.randn(24, N, 128, dtype=torch.bfloat16, device="hpu")
        osc = torch.ones(24, 64, dtype=torch.float32, device="hpu")

        for has_res in (0, 1):
            for full_sc in (0, 1):
                c = torch.compile((lambda hr, fs: (lambda a, b: torch.ops.custom_op.p04_res_vlm(a, b, g, sc, sh, hr, fs, 1e-6)))(has_res, full_sc), backend="hpu_backend", dynamic=False)
                print(f"p04_res_vlm (has_res={has_res}, full_sc={full_sc}): {bench(lambda: c(x, res)):.3f} ms", flush=True)

        ch = torch.compile(lambda a, s: torch.ops.custom_op.p04_hnd_4row(a, s), backend="hpu_backend", dynamic=False)
        print(f"p04_hnd_4row                       : {bench(lambda: ch(ao, osc)):.3f} ms", flush=True)

        # Also check PyTorch hpu.rms_norm(x, eff_scale, eps) + shift vs old rms_adaln(x, ones, ...)
        def pt_old_n1(a, w, s_mod, sh_):
            ones = torch.ones(3072, dtype=a.dtype, device=a.device)
            n = torch.ops.hpu.rms_norm(a, ones, 1e-6)[0] * (w * (1 + s_mod)) + sh_
            s = n.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            return torch.ops.hpu.cast_to_fp8_v2(n, s.reciprocal(), False, False, torch.float8_e4m3fn)[0], s
        def pt_new_n1(a, ef, sh_):
            n = torch.ops.hpu.rms_norm(a, ef, 1e-6)[0] + sh_
            s = n.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            return torch.ops.hpu.cast_to_fp8_v2(n, s.reciprocal(), False, False, torch.float8_e4m3fn)[0], s
        c_old = torch.compile(pt_old_n1, backend="hpu_backend", dynamic=False)
        c_new = torch.compile(pt_new_n1, backend="hpu_backend", dynamic=False)
        print(f"PyTorch old rms_adaln+quant        : {bench(lambda: c_old(x, sc, g, sh)):.3f} ms", flush=True)
        print(f"PyTorch direct rms_norm(ef)+quant  : {bench(lambda: c_new(x, sc, sh)):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
