"""Screen 3b for Qwen-Image 2.1 FP8 DiT Phase-2:
1. Test 24-core-balanced head-contiguous rope_tiled ([32 heads x 3 row chunks = 96 tiles], 0 VRF spills)
   pipelined with to_q / to_k / to_v FP8 GEMMs vs 0-spill 32-head qkv_prep!
2. Test dynamic prefix lengths (10 distinct P) with rope_tiled + v_q32.
3. Run FULL 32-layer Qwen-Image 2.1 FP8 DiT (L0..L31) on real 2MP pos and neg snapshots to verify
   exact 32-layer RRMSE/cos vs exact BF16-SDPA reference and real 32-layer wall-clock time!
"""
import ctypes as C
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-fp8-base-2026-11-26"))
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3b-qwen21-fp8-2026-11-26"))

# Head-contiguous, 24-core balanced (96 tiles = 32 heads x 3 row chunks = 4 exact waves of 24 cores!), 0 VRF spills!
# Handles both Q (has_prefix=0: Q rows) and K+prefix+pad (has_prefix=1: k_pad rows).
# indexSpaceGeometry = [96], tile idx = h * 3 + chunk (chunk in 0..2).
ROPE_TILED_C = r"""
static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

void main(tensor x_raw, tensor px, tensor norm_w, tensor pe_cs, tensor out_hnd,
          int Q, int P, int k_pad, int has_prefix, int chunks, float eps, float scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0];
    const int t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    float128 wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, norm_w), 0, (float128){0}, 1, 0);
    float64 w0 = wf.v1 * scale;
    float64 w1 = wf.v2 * scale;
    const int total_rows = has_prefix ? k_pad : Q;
    const int chunk_rows = (total_rows + chunks - 1) / chunks;
    const int kv_len = P + Q;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks;
        const int ch = tid - h * chunks;
        const int r_start = ch * chunk_rows;
        int r_end = r_start + chunk_rows;
        if (r_end > total_rows) r_end = total_rows;
        if (r_start >= r_end) continue;
        const int col = h * 128;

        if (!has_prefix) {
            for (int r = r_start; r < r_end; ++r) {
                float64 cs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
                float64 sn = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
                float128 xf = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, x_raw), 0, (float128){0}, 1, 0);
                float64 ss = v_f32_reduce_nolut_noshuffle_add(xf.v1 * xf.v1 + xf.v2 * xf.v2, m32);
                float64 rs = rsqrt_nolut_f32(ss * inv_128 + eps);
                float64 a0 = xf.v1 * rs * w0;
                float64 a1 = xf.v2 * rs * w1;
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, out_hnd,
                    v_convert_f32_to_bf16_all_b((float128){a0 * cs - a1 * sn, a1 * cs + a0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
        } else {
            // Segment 1: prefix rows [r_start .. min(r_end, P))
            const int p_end = (r_end < P) ? r_end : P;
            int row = r_start;
            for (; row + 1 < p_end; row += 2) {
                bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, row, 0, 0}, px);
                bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, row + 1, 0, 0}, px);
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd, a);
                v_bf16_st_tnsr((int5){0, row + 1, h, 0, 0}, out_hnd, b);
            }
            if (row < p_end) {
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd, v_bf16_ld_tnsr_b((int5){0, h, row, 0, 0}, px));
                ++row;
            }
            // Segment 2: target rows [max(r_start, P) .. min(r_end, kv_len))
            const int q_end = (r_end < kv_len) ? r_end : kv_len;
            for (; row < q_end; ++row) {
                const int r = row - P;
                float64 cs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
                float64 sn = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
                float128 xf = v_convert_bf16_to_f32_all_b(
                    v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, x_raw), 0, (float128){0}, 1, 0);
                float64 ss = v_f32_reduce_nolut_noshuffle_add(xf.v1 * xf.v1 + xf.v2 * xf.v2, m32);
                float64 rs = rsqrt_nolut_f32(ss * inv_128 + eps);
                float64 a0 = xf.v1 * rs * w0;
                float64 a1 = xf.v2 * rs * w1;
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd,
                    v_convert_f32_to_bf16_all_b((float128){a0 * cs - a1 * sn, a1 * cs + a0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
            // Segment 3: pad rows [max(r_start, kv_len) .. r_end)
            for (; row < r_end; ++row) {
                v_bf16_st_tnsr((int5){0, row, h, 0, 0}, out_hnd, zero_bf);
            }
        }
    }
}
"""

# Also 24-core balanced V_quant: split into 2 tiny 0-spill steps OR test tiled V_quant taking v_scales!
# Let's test v_quant_tiled (96 tiles = 32 heads x 3 block-chunks) taking precomputed v_scales from PyTorch vs v_q32!
V_QUANT_TILED_C = r"""
void main(tensor v_raw, tensor pv, tensor v_scales, tensor vh_q_out, int Q, int P, int k_pad, int chunks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0];
    const int t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const int kv_len = P + Q;
    const int total_blks = k_pad >> 8;
    const int blks_per_ch = (total_blks + chunks - 1) / chunks;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks;
        const int ch = tid - h * chunks;
        const int b_start = ch * blks_per_ch;
        int b_end = b_start + blks_per_ch;
        if (b_end > total_blks) b_end = total_blks;
        if (b_start >= b_end) continue;
        const int col = h * 128;

        float vsc = s_f32_ld_g(gen_addr((int5){0, h, 0, 0, 0}, v_scales));
        float64 inv_vs = (float64)1.0f / (float64)vsc;
        bfloat128 inv_vsb = v_convert_f32_to_bf16_all_b((float128){inv_vs, inv_vs}, SW_RHNE, zero_bf, 1, 0);

        for (int blk = b_start; blk < b_end; ++blk) {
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

# Also 0-spill 32-head monolithic qkv_prep (1-row loop so 0 spills!) for fair head-to-head comparison
QKV_0SPILL_C = r"""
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
          int Q, int P, int k_pad, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_128 = 1.0f / 128.0f;
    const float inv_240 = 1.0f / 240.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int kv_len = P + Q;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale;
    float64 kw0 = kwf.v1, kw1 = kwf.v2;

    for (int h = begin[0]; h < end[0] && h < 32; ++h) {
        const int col = h * 128;
        bfloat128 vmax0 = zero_bf, vmax1 = zero_bf;
        int p = 0;
        for (; p + 1 < P; p += 2) {
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));
            v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk));
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
            vmax1 = v_bf16_max_b(vmax1, v_bf16_abs_b(b, 0, b, 1, 0), 0, vmax1, 1, 0);
        }
        if (p < P) {
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pv);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(a, 0, a, 1, 0), 0, vmax0, 1, 0);
        }
        for (int r = 0; r < Q; ++r) {
            float64 cs = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sn = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            {
                float128 qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
                float64 qr = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qf.v1 * qf.v1 + qf.v2 * qf.v2, m32) * inv_128 + eps);
                float64 q0 = qf.v1 * qr * qw0, q1 = qf.v2 * qr * qw1;
                v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                    v_convert_f32_to_bf16_all_b((float128){q0 * cs - q1 * sn, q1 * cs + q0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
            {
                float128 kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
                float64 kr = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kf.v1 * kf.v1 + kf.v2 * kf.v2, m32) * inv_128 + eps);
                float64 k0 = kf.v1 * kr * kw0, k1 = kf.v2 * kr * kw1;
                v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                    v_convert_f32_to_bf16_all_b((float128){k0 * cs - k1 * sn, k1 * cs + k0 * sn}, SW_RHNE, zero_bf, 1, 0));
            }
            bfloat128 va = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, v_raw);
            vmax0 = v_bf16_max_b(vmax0, v_bf16_abs_b(va, 0, va, 1, 0), 0, vmax0, 1, 0);
        }
        for (int rp = kv_len; rp < k_pad; ++rp) v_bf16_st_tnsr((int5){0, rp, h, 0, 0}, kh_out, zero_bf);

        bfloat128 vmax_b = v_bf16_max_b(vmax0, vmax1, 0, vmax0, 1, 0);
        float128 vmax_f = v_convert_bf16_to_f32_all_b(vmax_b, 0, (float128){0}, 1, 0);
        float64 vamax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(vmax_f.v1, vmax_f.v2, 0, vmax_f.v1, 1, 0), m32);
        float64 vscale = v_f32_max_b(vamax, 1e-12f, 0, vamax, 1, 0) * inv_240;
        v_f32_st_tnsr((int5){0, h, 0, 0, 0}, v_scales, vscale);
        float64 inv_vs = (float64)1.0f / vscale;
        bfloat128 inv_vsb = v_convert_f32_to_bf16_all_b((float128){inv_vs, inv_vs}, SW_RHNE, zero_bf, 1, 0);

        const int total_blks = k_pad >> 8;
        for (int blk = 0; blk < total_blks; ++blk) {
            const int src_base = blk << 8, dst_base = blk << 7;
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

PARAMS_H = r"""
#pragma once
#include <cstdint>
struct RopeTiledParams { int32_t has_prefix; int32_t chunks; float eps; float scale; };
struct VQuantTiledParams { int32_t chunks; };
struct Qkv0Params { float eps; float q_scale; };
struct ResAdalnParams { int32_t has_res; float eps; };
struct ExpMaxParams { int32_t valid_keys; };
"""

GLUE_CPP = r"""
#include <cstring>
#include <cstdint>
#include <tpc_kernel_lib_interface.h>
#include "scr3b_params.h"

using namespace tpc_lib_api;

extern "C" {
extern const unsigned char rope_tiled_start[], rope_tiled_end[];
extern const unsigned char v_qtiled_start[], v_qtiled_end[];
extern const unsigned char v_q32_start[], v_q32_end[];
extern const unsigned char qkv0_start[], qkv0_end[];
extern const unsigned char res_1p_start[], res_1p_end[];
extern const unsigned char hnd_q_start[], hnd_q_end[];
extern const unsigned char em_direct_start[], em_direct_end[];
}

static const char* const kGuids[] = {
    "s3b_rope_tiled", "s3b_v_qtiled", "s3b_v_q32", "s3b_qkv0", "s3b_res_1p", "s3b_hnd_q", "s3b_em_direct"
};
static constexpr uint32_t kNumGuids = 7;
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
        for (uint32_t i = 0; i < kNumGuids; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kGuids[i]); }
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strcmp(name, "s3b_rope_tiled")) {
        const auto* prm = static_cast<const RopeTiledParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t rows = prm->has_prefix ? (((P + Q + 511) / 512) * 512) : Q;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 3; g0.dataType = DATA_BF16; g0.maxSizes[0]=g0.minSizes[0]=128; g0.maxSizes[1]=g0.minSizes[1]=rows; g0.maxSizes[2]=g0.minSizes[2]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_v_qtiled")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims = 3; g0.dataType = DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=256; g0.maxSizes[1]=g0.minSizes[1]=kp/2; g0.maxSizes[2]=g0.minSizes[2]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_v_q32")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=3; g0.dataType=DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=256; g0.maxSizes[1]=g0.minSizes[1]=kp/2; g0.maxSizes[2]=g0.minSizes[2]=32;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims=2; g1.dataType=DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=64; g1.maxSizes[1]=g1.minSizes[1]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_qkv0")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[3]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=3; g0.dataType=DATA_BF16; g0.maxSizes[0]=g0.minSizes[0]=128; g0.maxSizes[1]=g0.minSizes[1]=Q; g0.maxSizes[2]=g0.minSizes[2]=32;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims=3; g1.dataType=DATA_BF16; g1.maxSizes[0]=g1.minSizes[0]=128; g1.maxSizes[1]=g1.minSizes[1]=kp; g1.maxSizes[2]=g1.minSizes[2]=32;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims=3; g2.dataType=DATA_F8_143; g2.maxSizes[0]=g2.minSizes[0]=256; g2.maxSizes[1]=g2.minSizes[1]=kp/2; g2.maxSizes[2]=g2.minSizes[2]=32;
        auto& g3 = out->outputTensors[3]->geometry; std::memset(&g3, 0, sizeof(g3));
        g3.dims=2; g3.dataType=DATA_F32; g3.maxSizes[0]=g3.minSizes[0]=64; g3.maxSizes[1]=g3.minSizes[1]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_res_1p")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        auto& g0 = out->outputTensors[0]->geometry; g0 = xg;
        if (!prm->has_res) { g0.maxSizes[0]=g0.minSizes[0]=1; g0.maxSizes[1]=g0.minSizes[1]=1; }
        auto& g1 = out->outputTensors[1]->geometry; g1 = xg; g1.dataType = DATA_F8_143;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims=1; g2.dataType=DATA_F32; g2.maxSizes[0]=g2.minSizes[0]=xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_hnd_q")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=2; g0.dataType=DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=4096; g0.maxSizes[1]=g0.minSizes[1]=rows;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims=1; g1.dataType=DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3b_em_direct")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& g0 = out->outputTensors[0]->geometry; g0 = sg; g0.dataType = DATA_F8_143;
        for (int oi = 1; oi <= 2; ++oi) {
            auto& gx = out->outputTensors[oi]->geometry; std::memset(&gx, 0, sizeof(gx));
            gx.dims=1; gx.dataType=DATA_F32; gx.maxSizes[0]=gx.minSizes[0]=sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}
GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "s3b_rope_tiled")) {
        const auto* prm = static_cast<const RopeTiledParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * uint64_t(prm->chunks);
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 4; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.allRequired = 1; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->has_prefix), uint32_t(prm->chunks), f2u(prm->eps), f2u(prm->scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 7;
        return copy_elf(out, rope_tiled_start, rope_tiled_end);
    }
    if (!std::strcmp(name, "s3b_v_qtiled")) {
        const auto* prm = static_cast<const VQuantTiledParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * uint64_t(prm->chunks);
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 3; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.allRequired = 1; o0.noRmwAccess = 1; o0.fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->chunks)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 4;
        return copy_elf(out, v_qtiled_start, v_qtiled_end);
    }
    if (!std::strcmp(name, "s3b_v_q32")) {
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess=1; o0.fullyWritten=1; o0.mapping[0]={0,0,0,255.0f,true}; o0.mapping[1]={0,0,0,float(kp/2-1),true}; o0.mapping[2]={0,1,0,0,false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess=1; o1.fullyWritten=1; o1.mapping[0]={0,0,0,63.0f,true}; o1.mapping[1]={0,1,0,0,false};
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, v_q32_start, v_q32_end);
    }
    if (!std::strcmp(name, "s3b_qkv0")) {
        const auto* prm = static_cast<const Qkv0Params*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[3].geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 8; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        uint64_t d0s[3] = {128, 128, 256}, d1s[3] = {Q, kp, kp/2};
        for (int i = 0; i < 3; ++i) {
            auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(oa));
            oa.noRmwAccess=1; oa.fullyWritten=1; oa.mapping[0]={0,0,0,float(d0s[i]-1),true}; oa.mapping[1]={0,0,0,float(d1s[i]-1),true}; oa.mapping[2]={0,1,0,0,false};
        }
        auto& os = out->outputTensorAccessPattern[3]; std::memset(&os, 0, sizeof(os));
        os.noRmwAccess=1; os.fullyWritten=1; os.mapping[0]={0,0,0,63.0f,true}; os.mapping[1]={0,1,0,0,false};
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), f2u(prm->eps), f2u(prm->q_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 5;
        return copy_elf(out, qkv0_start, qkv0_end);
    }
    if (!std::strcmp(name, "s3b_res_1p")) {
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0], rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(ia0));
        ia0.fullyAccessedOnce=1; ia0.mapping[0]={0,0,0,float(dim-1),true}; ia0.mapping[1]={0,1,0,0,false};
        auto& ia1 = out->inputTensorAccessPattern[1]; std::memset(&ia1, 0, sizeof(ia1));
        if (prm->has_res) { ia1.fullyAccessedOnce=1; ia1.mapping[0]={0,0,0,float(dim-1),true}; ia1.mapping[1]={0,1,0,0,false}; }
        else ia1.allRequired = 1;
        for (int i = 2; i < 4; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess=1;
        if (prm->has_res) { o0.fullyWritten=1; o0.mapping[0]={0,0,0,float(dim-1),true}; o0.mapping[1]={0,1,0,0,false}; }
        else o0.allRequired = 1;
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess=1; o1.fullyWritten=1; o1.mapping[0]={0,0,0,float(dim-1),true}; o1.mapping[1]={0,1,0,0,false};
        auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(o2));
        o2.noRmwAccess=1; o2.fullyWritten=1; o2.mapping[0]={0,1,0,0,false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), f2u(1.0f/float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 5;
        return copy_elf(out, res_1p_start, res_1p_end);
    }
    if (!std::strcmp(name, "s3b_hnd_q")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(ia0));
        ia0.fullyAccessedOnce=1; ia0.mapping[0]={0,0,0,127.0f,true}; ia0.mapping[1]={0,1,0,0,false}; ia0.mapping[2]={0,0,0,31.0f,true};
        for (int i = 1; i <= 2; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess=1; o0.fullyWritten=1; o0.mapping[0]={0,0,0,4095.0f,true}; o0.mapping[1]={0,1,0,0,false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1));
        o1.noRmwAccess=1; o1.fullyWritten=1; o1.mapping[0]={0,1,0,0,false};
        uint32_t sp[] = {uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_q_start, hnd_q_end);
    }
    if (!std::strcmp(name, "s3b_em_direct")) {
        const auto* prm = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams);
        uint64_t kp = p->inputTensors[0].geometry.maxSizes[0], rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(ia));
        ia.fullyAccessedOnce = (kp <= 8704) ? 1 : 0; ia.mapping[0]={0,0,0,float(kp-1),true}; ia.mapping[1]={0,1,0,0,false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0));
        o0.noRmwAccess=1; o0.fullyWritten=1; o0.mapping[0]={0,0,0,float(kp-1),true}; o0.mapping[1]={0,1,0,0,false};
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi]; std::memset(&ox, 0, sizeof(ox));
            ox.noRmwAccess=1; ox.fullyWritten=1; ox.mapping[0]={0,1,0,0,false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(kp), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, em_direct_start, em_direct_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include "scr3b_params.h"

static habana::PartialOutputMetaDataVector meta_rt(const at::Stack& s) {
    auto x = s.at(0).toTensor(); auto px = s.at(1).toTensor();
    int64_t hp = s.at(4).toInt();
    int64_t rows = hp ? (((px.size(0) + x.size(0) + 511) / 512) * 512) : x.size(0);
    return {{at::kBFloat16, {32, rows, 128}}};
}
static std::shared_ptr<void> fill_rt(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(RopeTiledParams);
    params->has_prefix = static_cast<int32_t>(s.at(4).toInt());
    params->chunks = static_cast<int32_t>(s.at(5).toInt());
    params->eps = static_cast<float>(s.at(6).toDouble());
    params->scale = static_cast<float>(s.at(7).toDouble());
    return params;
}
static at::Tensor exec_rt(const at::Tensor& x, const at::Tensor& px, const at::Tensor& nw, const at::Tensor& pe, int64_t hp, int64_t ch, double eps, double sc) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::rope_tiled");
    return op.execute({x, px, nw, pe, hp, ch, eps, sc})[0];
}

static habana::PartialOutputMetaDataVector meta_vqt(const at::Stack& s) {
    auto v = s.at(0).toTensor(); auto pv = s.at(1).toTensor();
    int64_t kp = ((pv.size(0) + v.size(0) + 511) / 512) * 512;
    return {{at::kFloat8_e4m3fn, {32, kp / 2, 256}}};
}
static std::shared_ptr<void> fill_vqt(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VQuantTiledParams);
    params->chunks = static_cast<int32_t>(s.at(3).toInt());
    return params;
}
static at::Tensor exec_vqt(const at::Tensor& v, const at::Tensor& pv, const at::Tensor& vs, int64_t ch) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::v_qtiled");
    return op.execute({v, pv, vs, ch})[0];
}

static habana::PartialOutputMetaDataVector meta_vq32(const at::Stack& s) {
    auto v = s.at(0).toTensor(); auto pv = s.at(1).toTensor();
    int64_t kp = ((pv.size(0) + v.size(0) + 511) / 512) * 512;
    return {{at::kFloat8_e4m3fn, {32, kp / 2, 256}}, {at::kFloat, {32, 64}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_vq32(const at::Tensor& v, const at::Tensor& pv) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::v_q32");
    auto r = op.execute({v, pv});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_qkv0(const at::Stack& s) {
    auto q = s.at(0).toTensor(); auto pk = s.at(3).toTensor();
    int64_t Q = q.size(0), P = pk.size(0), kp = ((P + Q + 511) / 512) * 512;
    return {{at::kBFloat16, {32, Q, 128}}, {at::kBFloat16, {32, kp, 128}}, {at::kFloat8_e4m3fn, {32, kp/2, 256}}, {at::kFloat, {32, 64}}};
}
static std::shared_ptr<void> fill_qkv0(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(Qkv0Params);
    params->eps = static_cast<float>(s.at(8).toDouble());
    params->q_scale = static_cast<float>(s.at(9).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> exec_qkv0(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& pk, const at::Tensor& pv,
    const at::Tensor& qn, const at::Tensor& kn, const at::Tensor& pe, double eps, double qs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::qkv0");
    auto r = op.execute({q,k,v,pk,pv,qn,kn,pe,eps,qs});
    return {r[0], r[1], r[2], r[3]};
}

static habana::PartialOutputMetaDataVector meta_res(const at::Stack& s) {
    auto x = s.at(0).toTensor(); int64_t hr = s.at(4).toInt();
    return {{at::kBFloat16, hr ? std::vector<int64_t>{x.size(0), x.size(1)} : std::vector<int64_t>{1, 1}},
            {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}}, {at::kFloat, {x.size(0)}}};
}
static std::shared_ptr<void> fill_res(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResAdalnParams);
    params->has_res = static_cast<int32_t>(s.at(4).toInt());
    params->eps = static_cast<float>(s.at(5).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res(
    const at::Tensor& x, const at::Tensor& r, const at::Tensor& g, const at::Tensor& sp1, int64_t hr, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::res_1p");
    auto o = op.execute({x,r,g,sp1,hr,eps});
    return {o[0], o[1], o[2]};
}

static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 4096}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& a, const at::Tensor& hs, const at::Tensor& sm) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3b_op::hnd_q");
    auto o = op.execute({a,hs,sm});
    return {o[0], o[1]};
}

TORCH_LIBRARY_FRAGMENT(s3b_op, lib) {
    lib.def("rope_tiled(Tensor x, Tensor px, Tensor nw, Tensor pe, int hp, int ch, float eps, float sc) -> Tensor");
    habana::custom_op::registerUserCustomOp("s3b_op::rope_tiled", "s3b_rope_tiled", meta_rt, fill_rt);
    lib.def("v_qtiled(Tensor v, Tensor pv, Tensor vs, int ch) -> Tensor");
    habana::custom_op::registerUserCustomOp("s3b_op::v_qtiled", "s3b_v_qtiled", meta_vqt, fill_vqt);
    lib.def("v_q32(Tensor v, Tensor pv) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3b_op::v_q32", "s3b_v_q32", meta_vq32, nullptr);
    lib.def("qkv0(Tensor q, Tensor k, Tensor v, Tensor pk, Tensor pv, Tensor qn, Tensor kn, Tensor pe, float eps, float qs) -> (Tensor, Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3b_op::qkv0", "s3b_qkv0", meta_qkv0, fill_qkv0);
    lib.def("res_1p(Tensor x, Tensor r, Tensor g, Tensor sp1, int hr, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3b_op::res_1p", "s3b_res_1p", meta_res, fill_res);
    lib.def("hnd_q(Tensor a, Tensor hs, Tensor sm) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3b_op::hnd_q", "s3b_hnd_q", meta_hnd, nullptr);
}
TORCH_LIBRARY_IMPL(s3b_op, HPU, lib) {
    lib.impl("rope_tiled", exec_rt);
    lib.impl("v_qtiled", exec_vqt);
    lib.impl("v_q32", exec_vq32);
    lib.impl("qkv0", exec_qkv0);
    lib.impl("res_1p", exec_res);
    lib.impl("hnd_q", exec_hnd);
}
"""


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    scr1 = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-fp8-2026-11-26"))
    scr3 = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3-qwen21-fp8-2026-11-26"))
    (BUILD_DIR / "rope_tiled.c").write_text(ROPE_TILED_C)
    (BUILD_DIR / "v_qtiled.c").write_text(V_QUANT_TILED_C)
    (BUILD_DIR / "v_q32.c").write_text((scr3 / "v_q32.c").read_text())
    (BUILD_DIR / "qkv0.c").write_text(QKV_0SPILL_C)
    (BUILD_DIR / "res_1p.c").write_text((scr3 / "res_1p.c").read_text())
    (BUILD_DIR / "hnd_q.c").write_text((scr3 / "hnd_q.c").read_text())
    (BUILD_DIR / "em_direct.c").write_text((scr1 / "expmax.c").read_text())
    (BUILD_DIR / "scr3b_params.h").write_text(PARAMS_H)
    (BUILD_DIR / "glue.cpp").write_text(GLUE_CPP)
    (BUILD_DIR / "bridge.cpp").write_text(BRIDGE_CPP)

    tpc = "/opt/habanalabs/bin/tpc-clang" if os.path.isfile("/opt/habanalabs/bin/tpc-clang") else "tpc-clang"
    specs = [
        ("rope_tiled", "rope_tiled.c", []),
        ("v_qtiled", "v_qtiled.c", []),
        ("v_q32", "v_q32.c", []),
        ("qkv0", "qkv0.c", []),
        ("res_1p", "res_1p.c", []),
        ("hnd_q", "hnd_q.c", []),
        ("em_direct", "em_direct.c", ["-DMODE_DIRECT"]),
    ]
    asm_stats = {}
    blobs = [".section .rodata"]
    for sym, fn, extra in specs:
        obj, asm = BUILD_DIR / f"{sym}.o", BUILD_DIR / f"{sym}.s"
        subprocess.run([tpc, "-march=gaudi2", "-O2", *extra, "-c", str(BUILD_DIR / fn), "-o", str(obj)], check=True)
        subprocess.run([tpc, "-march=gaudi2", "-O2", *extra, "-S", str(BUILD_DIR / fn), "-o", str(asm)], check=True)
        txt = asm.read_text()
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
    klib = BUILD_DIR / "libscr3b_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs", f"-I{BUILD_DIR}",
                    str(BUILD_DIR / "glue.cpp"), str(BUILD_DIR / "blobs.o"), "-o", str(klib)], check=True)

    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load
    pkg = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "scr3b_bridge.so"):
        (BUILD_DIR / stale).unlink(missing_ok=True)
    load(
        name="scr3b_bridge",
        sources=[str(BUILD_DIR / "bridge.cpp")],
        build_directory=str(BUILD_DIR),
        extra_include_paths=[str(pkg / "include"), str(BUILD_DIR)],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    print("Built Screen 3b libs. ASM stats:", json.dumps(asm_stats), flush=True)
    return klib, BUILD_DIR / "scr3b_bridge.so", scr3 / "libscr3_rmw.so"


def run_screen(klib: Path, blib: Path, hlib: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import torch.nn.functional as F
    import habana_frameworks.torch  # noqa: F401
    import comfy.sd
    import comfy.model_management
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    torch.ops.load_library(str(blib))

    @torch.library.register_fake("s3b_op::rope_tiled")
    def _fk_rt(x, px, nw, pe, hp, ch, eps, sc):
        rows = (((px.shape[0] + x.shape[0] + 511) // 512) * 512) if hp else x.shape[0]
        return x.new_empty((32, rows, 128))

    @torch.library.register_fake("s3b_op::v_qtiled")
    def _fk_vqt(v, pv, vs, ch):
        kp = ((pv.shape[0] + v.shape[0] + 511) // 512) * 512
        return v.new_empty((32, kp // 2, 256), dtype=torch.float8_e4m3fn)

    @torch.library.register_fake("s3b_op::v_q32")
    def _fk_vq32(v, pv):
        kp = ((pv.shape[0] + v.shape[0] + 511) // 512) * 512
        return v.new_empty((32, kp // 2, 256), dtype=torch.float8_e4m3fn), v.new_empty((32, 64), dtype=torch.float32)

    @torch.library.register_fake("s3b_op::qkv0")
    def _fk_qkv0(q, k, v, pk, pv, qn, kn, pe, eps, qs):
        Q, P = q.shape[0], pk.shape[0]
        kp = ((P + Q + 511) // 512) * 512
        return (q.new_empty((32, Q, 128)), q.new_empty((32, kp, 128)),
                q.new_empty((32, kp // 2, 256), dtype=torch.float8_e4m3fn), q.new_empty((32, 64), dtype=torch.float32))

    @torch.library.register_fake("s3b_op::res_1p")
    def _fk_res(x, r, g, sp1, hr, eps):
        ox = torch.empty_like(x) if hr else x.new_empty((1, 1))
        return ox, x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("s3b_op::hnd_q")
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
        nq, nk = blk.attn.norm_q.weight.contiguous(), blk.attn.norm_k.weight.contiguous()
        sp1_1 = (1.0 + scale1[1][0, 0]).contiguous()
        g1_v = gate1[1][0, 0].contiguous()
        pk0, pv0 = lpk[0].contiguous(), lpv[0].contiguous()

        _, q_in, sc_ = torch.ops.s3b_op.res_1p(lx[0].contiguous(), lx[0].contiguous(), g1_v, sp1_1, 0, 1e-6)
        sc2 = sc_.unsqueeze(-1)
        q_raw = torch.ops.hpu.fp8_gemm_v2(q_in, False, wq, True, None, torch.bfloat16, sc2, sq, None, False)
        k_raw = torch.ops.hpu.fp8_gemm_v2(q_in, False, wk, True, None, torch.bfloat16, sc2, sk, None, False)
        v_raw = torch.ops.hpu.fp8_gemm_v2(q_in, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)

        # Verify exact match between rope_tiled / v_qtiled / qkv0!
        qh0, kh0, vq0, vs0 = torch.ops.s3b_op.qkv0(q_raw, k_raw, v_raw, pk0, pv0, nq, nk, pe_cs_128, 1e-6, q_scale)
        qht = torch.ops.s3b_op.rope_tiled(q_raw, pk0, nq, pe_cs_128, 0, 3, 1e-6, q_scale)
        kht = torch.ops.s3b_op.rope_tiled(k_raw, pk0, nk, pe_cs_128, 1, 3, 1e-6, 1.0)
        vqt = torch.ops.s3b_op.v_qtiled(v_raw, pv0, vs0, 3)
        torch.hpu.synchronize()
        print(f"[ACC exact] qh={torch.equal(qh0.cpu(), qht.cpu())} kh={torch.equal(kh0.cpu(), kht.cpu())} vq={torch.equal(vq0.view(torch.uint8).cpu(), vqt.view(torch.uint8).cpu())}", flush=True)

        print("\n=== ISOLATED 24-CORE TILED KERNELS (2MP pos Q=8160, KV=9310) ===", flush=True)
        for ch in (3, 6):
            print(f"  rope_tiled(Q, ch={ch}): {bench(lambda ch=ch: torch.ops.s3b_op.rope_tiled(q_raw, pk0, nq, pe_cs_128, 0, ch, 1e-6, q_scale)):.3f} ms", flush=True)
            print(f"  rope_tiled(K, ch={ch}): {bench(lambda ch=ch: torch.ops.s3b_op.rope_tiled(k_raw, pk0, nk, pe_cs_128, 1, ch, 1e-6, 1.0)):.3f} ms", flush=True)
            print(f"  v_qtiled(ch={ch})     : {bench(lambda ch=ch: torch.ops.s3b_op.v_qtiled(v_raw, pv0, vs0, ch)):.3f} ms", flush=True)
        print(f"  v_q32                 : {bench(lambda: torch.ops.s3b_op.v_q32(v_raw, pv0)):.3f} ms", flush=True)
        print(f"  qkv0 (0-spill 32H)    : {bench(lambda: torch.ops.s3b_op.qkv0(q_raw, k_raw, v_raw, pk0, pv0, nq, nk, pe_cs_128, 1e-6, q_scale)):.3f} ms", flush=True)

        opts = {"force_static_compile": True}
        def pre_tiled_vq32(x, sp1, dg, wq_, sq_, wk_, sk_, wv_, sv_, pk_, pv_, nq_, nk_, pecs):
            _, qi, sc = torch.ops.s3b_op.res_1p(x[0], x[0], dg, sp1, 0, 1e-6)
            s2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq_, True, None, torch.bfloat16, s2, sq_, None, False)
            qh_ = torch.ops.s3b_op.rope_tiled(qr, pk_, nq_, pecs, 0, 3, 1e-6, q_scale)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk_, True, None, torch.bfloat16, s2, sk_, None, False)
            kh_ = torch.ops.s3b_op.rope_tiled(kr, pk_, nk_, pecs, 1, 3, 1e-6, 1.0)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv_, True, None, torch.bfloat16, s2, sv_, None, False)
            vq_, vs_ = torch.ops.s3b_op.v_q32(vr, pv_)
            return qh_, kh_, vq_, vs_

        def pre_tiled_vqt(x, sp1, dg, wq_, sq_, wk_, sk_, wv_, sv_, pk_, pv_, nq_, nk_, pecs):
            _, qi, sc = torch.ops.s3b_op.res_1p(x[0], x[0], dg, sp1, 0, 1e-6)
            s2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq_, True, None, torch.bfloat16, s2, sq_, None, False)
            qh_ = torch.ops.s3b_op.rope_tiled(qr, pk_, nq_, pecs, 0, 3, 1e-6, q_scale)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk_, True, None, torch.bfloat16, s2, sk_, None, False)
            kh_ = torch.ops.s3b_op.rope_tiled(kr, pk_, nk_, pecs, 1, 3, 1e-6, 1.0)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv_, True, None, torch.bfloat16, s2, sv_, None, False)
            vm_p = pv_.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs1 = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vq_ = torch.ops.s3b_op.v_qtiled(vr, pv_, vs1, 3)
            return qh_, kh_, vq_, vs1

        def pre_qkv0(x, sp1, dg, wq_, sq_, wk_, sk_, wv_, sv_, pk_, pv_, nq_, nk_, pecs):
            _, qi, sc = torch.ops.s3b_op.res_1p(x[0], x[0], dg, sp1, 0, 1e-6)
            s2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq_, True, None, torch.bfloat16, s2, sq_, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk_, True, None, torch.bfloat16, s2, sk_, None, False)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv_, True, None, torch.bfloat16, s2, sv_, None, False)
            return torch.ops.s3b_op.qkv0(qr, kr, vr, pk_, pv_, nq_, nk_, pecs, 1e-6, q_scale)

        c_p1 = torch.compile(pre_tiled_vq32, backend="hpu_backend", dynamic=None, options=opts)
        c_p2 = torch.compile(pre_tiled_vqt, backend="hpu_backend", dynamic=None, options=opts)
        c_p3 = torch.compile(pre_qkv0, backend="hpu_backend", dynamic=None, options=opts)

        print("\n=== COMPILED PRE A/B (Screen 2 baseline: 3.295 ms) ===", flush=True)
        t1 = bench(lambda: c_p1(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        t2 = bench(lambda: c_p2(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        t3 = bench(lambda: c_p3(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        print(f"  pre_tiled_vq32: {t1:.3f} ms (x32={t1*32:.1f} ms)", flush=True)
        print(f"  pre_tiled_vqt : {t2:.3f} ms (x32={t2*32:.1f} ms)", flush=True)
        print(f"  pre_qkv0      : {t3:.3f} ms (x32={t3*32:.1f} ms)", flush=True)

        # --- FULL 32-LAYER END-TO-END ACCURACY & TIMING ON REAL 2MP POS & NEG! ---
        from comfy.ldm.qwen_image21 import model as q21_mod
        def post_1p_pt(x, ao, vs_, sm_, g1, sp2, g2, wo_, so_, wgu_, sgu_, wout_, sout_):
            oq, os_ = torch.ops.s3b_op.hnd_q(ao, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo_, True, None, torch.bfloat16, os_.unsqueeze(-1), so_, None, False)
            mid, q2, s2 = torch.ops.s3b_op.res_1p(x[0], po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu_, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu_, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout_, True, None, torch.bfloat16, s3, sout_, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        c_post = torch.compile(post_1p_pt, backend="hpu_backend", dynamic=None, options=opts)
        best_pre_fn = c_p1 if t1 <= min(t2, t3) else (c_p2 if t2 <= t3 else c_p3)
        best_pre_name = "pre_tiled_vq32" if t1 <= min(t2, t3) else ("pre_tiled_vqt" if t2 <= t3 else "pre_qkv0")
        print(f"\n=== FULL 32-LAYER CHAINED RUN ({best_pre_name} + s3b_em_direct + post_1p_pt) ===", flush=True)

        plan_cache = {}
        ws_cache = [None]
        pe_cache = {}
        def get_plan(Q_, KV_):
            kb_ = ((KV_ + 511) // 512) * 512
            key = (Q_, KV_, kb_)
            if key not in plan_cache:
                tile_ = 480 if kb_ <= 8704 else 408
                pl = rmw.build_scr3_plan(Q_, kb_, kb_, KV_, 4, tile_, 2, 0, b"s3b_em_direct", f"s3b_{Q_}_{KV_}".encode())
                ws_b = int(rmw.scr3_ws(pl))
                if ws_cache[0] is None or ws_cache[0].numel() < max(256, ws_b):
                    ws_cache[0] = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
                plan_cache[key] = (pl, kb_)
            return plan_cache[key]

        orig_fwd = q21_mod.QwenImage21TransformerBlock._forward_with_prefix
        def opt_fwd(bself, x_in, mod_in, pe_in, pk_in, pv_in, opts_in, pending_in):
            Q_ = x_in.shape[1]
            pk_l, pv_l = pk_in[0].contiguous(), pv_in[0].contiguous()
            P_ = pk_l.shape[0]
            KV_ = P_ + Q_
            pe_key = id(pe_in)
            if pe_key not in pe_cache:
                pe_cache[pe_key] = torch.cat((pe_in[0, :, 0, :, 0, 0], pe_in[0, :, 0, :, 1, 0]), dim=-1).contiguous()
            pe_cs_ = pe_cache[pe_key]
            sp1_a = (1.0 + mod_in[0][1][0, 0]).contiguous()
            g1_a = mod_in[1][1][0, 0].contiguous()
            sp1_b = (1.0 + mod_in[2][1][0, 0]).contiguous()
            g2_a = mod_in[3][1][0, 0].contiguous()
            torch._dynamo.mark_dynamic(pk_l, 0)
            torch._dynamo.mark_dynamic(pv_l, 0)
            qh_, kh_, vq256_, vs_ = best_pre_fn(
                x_in, sp1_a, g1_a,
                bself.attn.to_q.weight._qdata, bself.attn.to_q.weight._params.scale,
                bself.attn.to_k.weight._qdata, bself.attn.to_k.weight._params.scale,
                bself.attn.to_v.weight._qdata, bself.attn.to_v.weight._params.scale,
                pk_l, pv_l, bself.attn.norm_q.weight, bself.attn.norm_k.weight, pe_cs_,
            )
            pl, kb_ = get_plan(Q_, KV_)
            vq_ = vq256_.view(32, kb_, 128)
            stat_s = ((Q_ + 31) // 32) * 32
            out_b = torch.empty((32, Q_, 128), dtype=torch.bfloat16, device="hpu")
            sum_b = torch.empty((32, stat_s), dtype=torch.float32, device="hpu")
            max_b = torch.empty((32, stat_s), dtype=torch.float32, device="hpu")
            _debug_eager_C.join_pending_pipeline_threads()
            strm = _compute_stream()
            ptrs = (C.c_uint64 * 6)(addr(qh_), addr(kh_), addr(vq_), addr(out_b), addr(sum_b), addr(max_b))
            st = rmw.scr3_launch(pl, strm, ptrs, addr(ws_cache[0]), 32)
            if st != 0: raise RuntimeError(f"launch st={st}")
            return c_post(
                x_in, out_b, vs_, sum_b, g1_a, sp1_b, g2_a,
                bself.attn.to_out[0].weight._qdata, bself.attn.to_out[0].weight._params.scale,
                bself.img_mlp.gate_up.weight._qdata, bself.img_mlp.gate_up.weight._params.scale,
                bself.img_mlp.out.weight._qdata, bself.img_mlp.out.weight._params.scale,
            )

        q21_mod.QwenImage21TransformerBlock._forward_with_prefix = opt_fwd
        try:
            dm.current_patcher = model
            t_opts = {"qwen_image21_cache": workload["cache_cfg"]}
            for tag in ("neg", "pos"):
                s = snaps2[tag]
                dm.reset_prefix_cache(True)
                x_h = s["x"].to("hpu")
                ts_h = s["timestep"].to("hpu")
                ctx_h = s["context"].to("hpu")
                _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                # Warmup cached step
                y_opt = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                torch.hpu.synchronize()
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter()
                    y_opt = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                    torch.hpu.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                ms32 = statistics.median(ts)
                y_cpu = y_opt.cpu().float()
                r_ref = rrmse(y_cpu, s["sdpa_ref_out"])
                cos_ref = float(F.cosine_similarity(y_cpu.flatten(), s["sdpa_ref_out"].float().flatten(), dim=0))
                r_base = rrmse(y_cpu, s["ref_out"])
                cos_base = float(F.cosine_similarity(y_cpu.flatten(), s["ref_out"].float().flatten(), dim=0))
                print(f"  2MP {tag:3s}: 32L={ms32:6.2f} ms | vs BF16-SDPA RRMSE={r_ref:.3f}% cos={cos_ref:.6f} | vs base RRMSE={r_base:.3f}% cos={cos_base:.6f}", flush=True)
        finally:
            q21_mod.QwenImage21TransformerBlock._forward_with_prefix = orig_fwd
            for pl, _ in plan_cache.values():
                rmw.scr3_destroy(pl)


if __name__ == "__main__":
    if os.environ.get("SCR3B_CHILD") != "1":
        klib, blib, hlib = build_all()
        env = os.environ.copy()
        env["SCR3B_CHILD"] = "1"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"{klib}:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:/usr/lib/habanalabs/libtpc_kernels.so"
        subprocess.run([sys.executable, __file__, str(klib), str(blib), str(hlib)], env=env, check=True)
    else:
        run_screen(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
