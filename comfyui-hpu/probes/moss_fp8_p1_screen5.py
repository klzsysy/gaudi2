"""Phase-2 P1 screening #5:
1. Isolate exact SRAM Pass-1 read time (8-way vs 16-way), 1-pass read+write floor,
   and 1-read VLM-cached kernels (<=16 KiB small VLM 60-vec cache vs -vlm 80 72-vec cache).
2. Fix u8_direct_fp8 bias to Gaudi2 f8_143 max=240 (0x77 = 119, NOT 126!).
3. Test p_t with sec=nullptr (outside 16 MiB rmw_sec!) to unlock tile=480 (18 tiles/head!)
   in 24-head RMW Attention for BOTH BF16 QK d=128 and FP8 QK d=128!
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

NOOP_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    if (get_index_space_offset()[0] == 0)
        v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, inv_sum_out, (float64)1.0f, 0, 0);
}
"""

# A: Pass 1 only, 8-way double-buffered
PASS1_8_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 b = get_index_space_offset(), e = b + get_index_space_size();
    const int r0 = b[0], r1 = (e[0] < rows) ? e[0] : rows;
    const int n1024 = valid_keys & ~1023;
    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = (bfloat128)neg_inf, m1 = m0, m2 = m0, m3 = m0;
        int5 c0 = {0, r, 0, 0, 0}, c1 = {128, r, 0, 0, 0}, c2 = {256, r, 0, 0, 0}, c3 = {384, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        for (int k = 1024; k < n1024; k += 1024) {
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0); a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0); a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, b0, 0, m0, 1, 0); b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, b1, 0, m1, 1, 0); b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, b2, 0, m2, 1, 0); b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, b3, 0, m3, 1, 0); b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        }
        m0 = v_bf16_max_b(v_bf16_max_b(m0, a0, 0, m0, 1, 0), v_bf16_max_b(m1, a1, 0, m1, 1, 0), 0, m0, 1, 0);
        m2 = v_bf16_max_b(v_bf16_max_b(m2, a2, 0, m2, 1, 0), v_bf16_max_b(m3, a3, 0, m3, 1, 0), 0, m2, 1, 0);
        m0 = v_bf16_max_b(v_bf16_max_b(m0, b0, 0, m0, 1, 0), v_bf16_max_b(b1, b2, 0, b1, 1, 0), 0, m0, 1, 0);
        m0 = v_bf16_max_b(m0, v_bf16_max_b(m2, b3, 0, m2, 1, 0), 0, m0, 1, 0);
        float128 f = v_convert_bf16_to_f32_all_b(v_bf16_reduce_nolut_max(m0), 0, (float128){0}, 1, 0);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, f.v1, 0, 0);
    }
}
"""

# B: Pass 1 only, 16-way (16 loads in flight -> hides ~16+ cycles)
PASS1_16_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 b = get_index_space_offset(), e = b + get_index_space_size();
    const int r0 = b[0], r1 = (e[0] < rows) ? e[0] : rows;
    const int n2048 = valid_keys & ~2047;
    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = (bfloat128)neg_inf, m1 = m0, m2 = m0, m3 = m0;
        int5 c0 = {0, r, 0, 0, 0}, c1 = {128, r, 0, 0, 0}, c2 = {256, r, 0, 0, 0}, c3 = {384, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        bfloat128 d0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 d1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 d2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 d3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        bfloat128 e0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 e1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 e2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 e3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        for (int k = 2048; k < n2048; k += 2048) {
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0); a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0); a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, b0, 0, m0, 1, 0); b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, b1, 0, m1, 1, 0); b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, b2, 0, m2, 1, 0); b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, b3, 0, m3, 1, 0); b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, d0, 0, m0, 1, 0); d0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, d1, 0, m1, 1, 0); d1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, d2, 0, m2, 1, 0); d2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, d3, 0, m3, 1, 0); d3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, e0, 0, m0, 1, 0); e0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            m1 = v_bf16_max_b(m1, e1, 0, m1, 1, 0); e1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            m2 = v_bf16_max_b(m2, e2, 0, m2, 1, 0); e2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            m3 = v_bf16_max_b(m3, e3, 0, m3, 1, 0); e3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        }
        m0 = v_bf16_max_b(m0, v_bf16_max_b(a0, v_bf16_max_b(b0, v_bf16_max_b(d0, e0, 0, d0, 1, 0), 0, b0, 1, 0), 0, a0, 1, 0), 0, m0, 1, 0);
        m1 = v_bf16_max_b(m1, v_bf16_max_b(a1, v_bf16_max_b(b1, v_bf16_max_b(d1, e1, 0, d1, 1, 0), 0, b1, 1, 0), 0, a1, 1, 0), 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, v_bf16_max_b(a2, v_bf16_max_b(b2, v_bf16_max_b(d2, e2, 0, d2, 1, 0), 0, b2, 1, 0), 0, a2, 1, 0), 0, m2, 1, 0);
        m3 = v_bf16_max_b(m3, v_bf16_max_b(a3, v_bf16_max_b(b3, v_bf16_max_b(d3, e3, 0, d3, 1, 0), 0, b3, 1, 0), 0, a3, 1, 0), 0, m3, 1, 0);
        m0 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        float128 f = v_convert_bf16_to_f32_all_b(v_bf16_reduce_nolut_max(m0), 0, (float128){0}, 1, 0);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, f.v1, 0, 0);
    }
}
"""

# C: 1-pass only (NO Pass 1: 1 SRAM read + u8_fp8(bias=119) + 1 SRAM write)
ONEPASS_U8_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 b = get_index_space_offset(), e = b + get_index_space_size();
    const int r0 = b[0], r1 = (e[0] < rows) ? e[0] : rows;
    const int n1024 = valid_keys & ~1023;
    const uchar256 c_bias_u8 = (uchar256)(unsigned char)119;
    const bfloat128 m_vec = (bfloat128)10.0f;
    for (int r = r0; r < r1; ++r) {
        bfloat128 acc0 = (bfloat128)0.0f, acc1 = acc0, acc2 = acc0, acc3 = acc0;
        int5 c0 = {0, r, 0, 0, 0}, c1 = {128, r, 0, 0, 0}, c2 = {256, r, 0, 0, 0}, c3 = {384, r, 0, 0, 0};
        int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        for (int k = 1024; k < n1024; k += 1024) {
            bfloat128 d0 = v_bf16_sub_b(m_vec, a0, 0, a0, 1, 0); a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 d1 = v_bf16_sub_b(m_vec, a1, 0, a1, 1, 0); a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 d2 = v_bf16_sub_b(m_vec, a2, 0, a2, 1, 0); a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 d3 = v_bf16_sub_b(m_vec, a3, 0, a3, 1, 0); a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            minifloat256 q0 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d0, d1}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            minifloat256 q1 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d2, d3}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            v_f8_st_tnsr(p0, p_out, q0); p0[0] += 512; v_f8_st_tnsr(p1, p_out, q1); p1[0] += 512;
            bfloat256 f0 = v_convert_f8_to_bf16_all_b(q0, 0, (bfloat256){0}, 1, 0);
            bfloat256 f1 = v_convert_f8_to_bf16_all_b(q1, 0, (bfloat256){0}, 1, 0);
            acc0 = v_bf16_add_b(acc0, f0.v1, 0, acc0, 1, 0); acc1 = v_bf16_add_b(acc1, f0.v2, 0, acc1, 1, 0);
            acc2 = v_bf16_add_b(acc2, f1.v1, 0, acc2, 1, 0); acc3 = v_bf16_add_b(acc3, f1.v2, 0, acc3, 1, 0);

            d0 = v_bf16_sub_b(m_vec, b0, 0, b0, 1, 0); b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            d1 = v_bf16_sub_b(m_vec, b1, 0, b1, 1, 0); b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            d2 = v_bf16_sub_b(m_vec, b2, 0, b2, 1, 0); b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            d3 = v_bf16_sub_b(m_vec, b3, 0, b3, 1, 0); b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            q0 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d0, d1}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            q1 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d2, d3}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            v_f8_st_tnsr(p0, p_out, q0); p0[0] += 512; v_f8_st_tnsr(p1, p_out, q1); p1[0] += 512;
            f0 = v_convert_f8_to_bf16_all_b(q0, 0, (bfloat256){0}, 1, 0);
            f1 = v_convert_f8_to_bf16_all_b(q1, 0, (bfloat256){0}, 1, 0);
            acc0 = v_bf16_add_b(acc0, f0.v1, 0, acc0, 1, 0); acc1 = v_bf16_add_b(acc1, f0.v2, 0, acc1, 1, 0);
            acc2 = v_bf16_add_b(acc2, f1.v1, 0, acc2, 1, 0); acc3 = v_bf16_add_b(acc3, f1.v2, 0, acc3, 1, 0);
        }
        float128 f = v_convert_bf16_to_f32_all_b(acc0 + acc1 + acc2 + acc3, 0, (float128){0}, 1, 0);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, f.v1, 0, 0);
    }
}
"""


def make_vlm_kernel(vlm_vecs: int, mode: str) -> str:
    """mode in ('u16', 'u8'); vlm_vecs = 60 (15 KiB small VLM) or 72 (18 KiB -vlm 80)."""
    assert vlm_vecs % 8 == 0 or vlm_vecs % 4 == 0
    vlm_elems = vlm_vecs * 128
    # Use 4-way blocks for VLM caching; pass 1 caches min(n512, vlm_elems) into VLM!
    if mode == "u16":
        p2_body = r"""
            bfloat128 d0 = v_bf16_sub_b(m_vec, x0, 0, x0, 1, 0);
            bfloat128 d1 = v_bf16_sub_b(m_vec, x1, 0, x1, 1, 0);
            bfloat128 d2 = v_bf16_sub_b(m_vec, x2, 0, x2, 1, 0);
            bfloat128 d3 = v_bf16_sub_b(m_vec, x3, 0, x3, 1, 0);
            ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);
            ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);
            ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);
            ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);
            bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);
            bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);
            bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);
            bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);
            acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);
            v_f8_st_tnsr(p0, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); p0[0] += 512;
            v_f8_st_tnsr(p1, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); p1[0] += 512;
        """
        tail_body = r"""
        for (int k = n512; k < k_pad; k += 256) {
            bfloat128 e0 = zero_bf, e1 = zero_bf;
            if (k < valid_keys) {
                bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in);
                ushort128 u0 = v_convert_bf16_to_u16_b(v_bf16_sub_b(m_vec, s0, 0, s0, 1, 0), SW_RHNE, (ushort128){0}, 1, 0);
                e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);
                if (k + 128 > valid_keys) e0 = v_bf16_mov_vb(zero_bf, 0, e0, tail_valid, 1);
                acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            }
            if (k + 128 < valid_keys) {
                bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k + 128, r, 0, 0, 0}, s_in);
                ushort128 u1 = v_convert_bf16_to_u16_b(v_bf16_sub_b(m_vec, s1, 0, s1, 1, 0), SW_RHNE, (ushort128){0}, 1, 0);
                e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);
                if (k + 256 > valid_keys) e1 = v_bf16_mov_vb(zero_bf, 0, e1, tail_valid, 1);
                acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            }
            v_f8_st_tnsr((int5){k, r, 0, 0, 0}, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0));
        }
        """
    else:
        p2_body = r"""
            bfloat128 d0 = v_bf16_sub_b(m_vec, x0, 0, x0, 1, 0);
            bfloat128 d1 = v_bf16_sub_b(m_vec, x1, 0, x1, 1, 0);
            bfloat128 d2 = v_bf16_sub_b(m_vec, x2, 0, x2, 1, 0);
            bfloat128 d3 = v_bf16_sub_b(m_vec, x3, 0, x3, 1, 0);
            minifloat256 q0 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d0, d1}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            minifloat256 q1 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d2, d3}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            v_f8_st_tnsr(p0, p_out, q0); p0[0] += 512;
            v_f8_st_tnsr(p1, p_out, q1); p1[0] += 512;
            bfloat256 f0 = v_convert_f8_to_bf16_all_b(q0, 0, (bfloat256){0}, 1, 0);
            bfloat256 f1 = v_convert_f8_to_bf16_all_b(q1, 0, (bfloat256){0}, 1, 0);
            acc0 = v_bf16_add_b(acc0, f0.v1, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, f0.v2, 0, acc1, 1, 0);
            acc2 = v_bf16_add_b(acc2, f1.v1, 0, acc2, 1, 0);
            acc3 = v_bf16_add_b(acc3, f1.v2, 0, acc3, 1, 0);
        """
        tail_body = r"""
        const bfloat128 big_d = (bfloat128)255.0f;
        for (int k = n512; k < k_pad; k += 256) {
            bfloat128 d0 = big_d, d1 = big_d;
            if (k < valid_keys) {
                bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in);
                d0 = v_bf16_sub_b(m_vec, s0, 0, s0, 1, 0);
                if (k + 128 > valid_keys) d0 = v_bf16_mov_vb(big_d, 0, d0, tail_valid, 1);
            }
            if (k + 128 < valid_keys) {
                bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k + 128, r, 0, 0, 0}, s_in);
                d1 = v_bf16_sub_b(m_vec, s1, 0, s1, 1, 0);
                if (k + 256 > valid_keys) d1 = v_bf16_mov_vb(big_d, 0, d1, tail_valid, 1);
            }
            minifloat256 q8 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){d0, d1}, SW_RHNE, (uchar256){0}, 1, 0), SW_SAT, (uchar256){0}, 1, 0);
            v_f8_st_tnsr((int5){k, r, 0, 0, 0}, p_out, q8);
            bfloat256 f8 = v_convert_f8_to_bf16_all_b(q8, 0, (bfloat256){0}, 1, 0);
            acc0 = v_bf16_add_b(acc0, f8.v1, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, f8.v2, 0, acc1, 1, 0);
        }
        """
    return f"""
__local__ bfloat128 row_vlm[{vlm_vecs}];
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const int n512 = valid_keys & ~511;
    const int vlm_lim = (n512 < {vlm_elems}) ? n512 : {vlm_elems};
    const int n_full128 = valid_keys & ~127;
    const int rem128 = valid_keys - n_full128;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tail_valid = v_i16_cmp_less_b(lane_id, (short)rem128, 0, (bool128){{0}}, 1, 0);

    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const uchar256 c_bias_u8 = (uchar256)(unsigned char)119;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int r = r0; r < r1; ++r) {{
        bfloat128 m0 = (bfloat128)neg_inf, m1 = m0, m2 = m0, m3 = m0;
        int5 c0 = {{0, r, 0, 0, 0}}, c1 = {{128, r, 0, 0, 0}}, c2 = {{256, r, 0, 0, 0}}, c3 = {{384, r, 0, 0, 0}};
        // Pass 1a: read [0 .. vlm_lim) ONCE from SRAM -> max + store in VLM (software-pipelined 8 loads ahead!)
        if (vlm_lim >= 1024) {{
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            int vi = 0;
            for (int k = 512; k < vlm_lim; k += 512, vi += 4) {{
                bfloat128 b0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
                bfloat128 b1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
                bfloat128 b2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
                bfloat128 b3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
                m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
                a0 = b0; a1 = b1; a2 = b2; a3 = b3;
            }}
            row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
        }} else {{
            for (int k = 0, vi = 0; k < vlm_lim; k += 512, vi += 4) {{
                bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
                bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
                bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
                bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
                m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
            }}
        }}
        // Pass 1b: remaining [vlm_lim .. n512)
        for (int k = vlm_lim; k < n512; k += 512) {{
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
        }}
        for (int k = n512; k < n_full128; k += 128) {{
            m0 = v_bf16_max_b(m0, v_bf16_ld_tnsr_b((int5){{k, r, 0, 0, 0}}, s_in), 0, m0, 1, 0);
        }}
        if (rem128 > 0) {{
            bfloat128 st = v_bf16_ld_tnsr_b((int5){{n_full128, r, 0, 0, 0}}, s_in);
            st = v_bf16_mov_vb((bfloat128)neg_inf, 0, st, tail_valid, 1);
            m0 = v_bf16_max_b(m0, st, 0, m0, 1, 0);
        }}
        m0 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        bfloat128 m_vec = v_bf16_reduce_nolut_max(m0);

        // Pass 2a: read [0 .. vlm_lim) from VLM (ZERO SRAM READS!)
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 p0 = {{0, r, 0, 0, 0}}, p1 = {{256, r, 0, 0, 0}};
        int vlim_v = vlm_lim >> 7;
        for (int vi = 0; vi < vlim_v; vi += 4) {{
            bfloat128 x0 = row_vlm[vi];
            bfloat128 x1 = row_vlm[vi + 1];
            bfloat128 x2 = row_vlm[vi + 2];
            bfloat128 x3 = row_vlm[vi + 3];
            {p2_body}
        }}
        // Pass 2b: remaining [vlm_lim .. n512) from SRAM (only 12% for 16 KiB VLM, 0% for -vlm 80!)
        c0[0] = vlm_lim; c1[0] = vlm_lim + 128; c2[0] = vlm_lim + 256; c3[0] = vlm_lim + 384;
        for (int k = vlm_lim; k < n512; k += 512) {{
            bfloat128 x0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 x1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 x2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 x3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            {p2_body}
        }}
        {tail_body}
        bfloat128 a01 = v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0);
        bfloat128 a23 = v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(a01, 0, (float128){{0}}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(a23, 0, (float128){{0}}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){{r, 0, 0, 0, 0}}, inv_sum_out, (float64)1.0f / tot, 0, 0);
    }}
}}
"""


GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
#define DECL_ELF(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL_ELF(noop); DECL_ELF(p1_8); DECL_ELF(p1_16); DECL_ELF(oneu8);
DECL_ELF(sv_u16); DECL_ELF(sv_u8); DECL_ELF(bv_u16); DECL_ELF(bv_u8);

static const char* kNames[] = {
    "p5_noop", "p5_p1_8", "p5_p1_16", "p5_oneu8",
    "p5_sv_u16", "p5_sv_u8", "p5_bv_u16", "p5_bv_u8"
};
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? 8 : 0;
    if (guids && cap >= 8 && *count) {
        for (int i = 0; i < 8; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
    auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(TensorGeometry));
    o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = sg.maxSizes[1];
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    const unsigned char *es = nullptr, *ee = nullptr;
    if      (!std::strcmp(name, "p5_noop"))   { es = _binary_noop_elf_start;   ee = _binary_noop_elf_end; }
    else if (!std::strcmp(name, "p5_p1_8"))   { es = _binary_p1_8_elf_start;   ee = _binary_p1_8_elf_end; }
    else if (!std::strcmp(name, "p5_p1_16"))  { es = _binary_p1_16_elf_start;  ee = _binary_p1_16_elf_end; }
    else if (!std::strcmp(name, "p5_oneu8"))  { es = _binary_oneu8_elf_start;  ee = _binary_oneu8_elf_end; }
    else if (!std::strcmp(name, "p5_sv_u16")) { es = _binary_sv_u16_elf_start; ee = _binary_sv_u16_elf_end; }
    else if (!std::strcmp(name, "p5_sv_u8"))  { es = _binary_sv_u8_elf_start;  ee = _binary_sv_u8_elf_end; }
    else if (!std::strcmp(name, "p5_bv_u16")) { es = _binary_bv_u16_elf_start; ee = _binary_bv_u16_elf_end; }
    else if (!std::strcmp(name, "p5_bv_u8"))  { es = _binary_bv_u8_elf_start;  ee = _binary_bv_u8_elf_end; }
    else return GLUE_NODE_NOT_FOUND;

    const auto* prm = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams);
    const auto& sg = p->inputTensors[0].geometry;
    uint64_t k_pad = sg.maxSizes[0], rows = sg.maxSizes[1];
    out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows;
    out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
    auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
    ia.allRequired = 0; ia.fullyAccessedOnce = 1;
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
    o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
    o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    return copy_elf(out, es, ee);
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

struct ExpMaxParams { int32_t valid_keys; };
struct Binding { std::string name; unsigned buffer; uint64_t offset; uint64_t id = 0; unsigned dims; uint64_t sizes[3]; };
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0;
    unsigned group_heads = 1;
    uint64_t head_strides[6] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : sections) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) {
    if (st != synSuccess) { fprintf(stderr, "[P1_S5] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); }
}
static synSectionHandle mk_sec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s = nullptr; chk(synSectionCreate(&s, 0, p.graph), "sec"); p.sections.push_back(s);
    chk(synSectionSetPersistent(s, pers), "pers"); if (rmw) chk(synSectionSetRMW(s, true), "rmw"); return s;
}
static synTensor mk_t(Plan& p, const std::string& n, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr; chk(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, n.c_str()), "t");
    synTensorGeometry g{}; g.dims = d; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    chk(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "g"); chk(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) chk(synTensorAssignToSection(t, sec, off), "a"); return t;
}
static synTensor mk_p(Plan& p, const std::string& n, unsigned buf, uint64_t off, unsigned d, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mk_t(p, n, d, s0, s1, s2, dt, sec, off); p.bindings.push_back({n, buf, off, 0, d, {s0, s1, s2}}); return t;
}
static void finalize(Plan& p, const char* rname) {
    chk(synGraphCompile(&p.recipe, p.graph, rname, nullptr), "compile");
    chk(synWorkspaceGetSize(&p.workspace, p.recipe), "ws");
    std::vector<const char*> names; std::vector<uint64_t> ids(p.bindings.size());
    for (auto& b : p.bindings) names.push_back(b.name.c_str());
    chk(synTensorRetrieveIds(p.recipe, names.data(), ids.data(), ids.size()), "ids");
    p.launch_info.resize(p.bindings.size());
    for (size_t i = 0; i < p.bindings.size(); ++i) {
        p.bindings[i].id = ids[i];
        synLaunchTensorInfo info{}; info.tensorName = p.bindings[i].name.c_str(); info.tensorId = ids[i]; info.tensorType = DATA_TENSOR;
        for (unsigned d = 0; d < p.bindings[i].dims; ++d) info.tensorSize[d] = p.bindings[i].sizes[d];
        p.launch_info[i] = info;
    }
}

extern "C" void* build_sram_tpc_only(unsigned keys, unsigned valid_keys, unsigned tile, unsigned n_tiles, const char* guid, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        auto plan = std::make_unique<Plan>();
        plan->group_heads = 1;
        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        auto s_in_sec = mk_sec(*plan, true, false);
        auto inv_sec = mk_sec(*plan, true, false);
        auto rmw_s = mk_sec(*plan, false, true);
        auto s_hbm = mk_p(*plan, "s_hbm", 0, 0, 2, keys, tile, 1, syn_type_bf16, s_in_sec);
        auto inv_out = mk_p(*plan, "inv", 1, 0, 1, tile, 1, 1, syn_type_float, inv_sec);
        auto s_sram = mk_t(*plan, "s_sram", 2, keys, tile, 1, syn_type_bf16, rmw_s, 0);
        chk(synNodeCreate(plan->graph, &s_hbm, &s_sram, 1, 1, nullptr, 0, "memcpy", "cp0", nullptr, nullptr), "cp0");
        ExpMaxParams em_p{int32_t(valid_keys)};
        std::vector<synNodeId> ids(n_tiles);
        std::vector<synTensor> p_outs(n_tiles), invs(n_tiles);
        for (unsigned i = 0; i < n_tiles; ++i) {
            p_outs[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, tile, 1, syn_type_fp8_143, rmw_s, score_bytes);
            invs[i] = (i == n_tiles - 1) ? inv_out : mk_t(*plan, "inv" + std::to_string(i), 1, tile, 1, 1, syn_type_float, rmw_s, score_bytes + prob_bytes);
            synTensor outs[] = {p_outs[i], invs[i]};
            chk(synNodeCreateWithId(plan->graph, &s_sram, outs, 1, 2, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &ids[i], nullptr, nullptr), "em");
            if (i > 0) chk(synNodeDependencySet(plan->graph, &ids[i-1], &ids[i], 1, 1), "dep");
        }
        finalize(*plan, rname);
        return plan.release();
    } catch (...) { return nullptr; }
}

// p_mode: 0 = p in rmw_s non-overlapping, 1 = p has sec=nullptr (Synapse allocates p in free 32 MB SRAM!)
extern "C" void* build_rmw_p5(unsigned queries, unsigned keys, unsigned valid_keys, unsigned qk_dim,
                              unsigned group_heads, unsigned tile, unsigned slots,
                              int qk_fp8, int p_mode, const char* guid, const char* rname) {
    try {
        synDataType qk_dt = qk_fp8 ? syn_type_fp8_143 : syn_type_bf16;
        uint64_t qk_elem = qk_fp8 ? 1 : 2;
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t inv_head_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * qk_dim * qk_elem;
        plan->head_strides[1] = (uint64_t)keys * qk_dim * qk_elem;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = inv_head_stride;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 5; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);

        unsigned tiles_per_head = (queries + tile - 1) / tile;
        unsigned nops = group_heads * tiles_per_head;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, qk_dim, queries * group_heads, 1, qk_dt, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, qk_dim, keys * group_heads, 1, qk_dt, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, 128, keys * group_heads, 1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> inv_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h)
            inv_h[h] = mk_p(*plan, "inv_h" + std::to_string(h), 4, h * inv_head_stride, 1, queries, 1, 1, syn_type_float, io[4]);

        std::vector<synTensor> k_h(group_heads), v_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, qk_dim, keys, 1, qk_dt, nullptr, 0);
            v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");

        std::vector<synTensor> q_t(nops), o_t(nops), inv_t(nops);
        std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, qk_dim, rows, 1, qk_dt, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                inv_t[op] = mk_t(*plan, "inv" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        for (unsigned h = 0; h < group_heads; ++h)
            chk(synNodeCreate(plan->graph, &inv_t[h * tiles_per_head], &inv_h[h], tiles_per_head, 1, &axis0, sizeof(axis0), "concat", ("ci" + std::to_string(h)).c_str(), nullptr, nullptr), "ci");

        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            if (p_mode == 0) {
                uint64_t soff = sl * (score_bytes + prob_bytes);
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, soff + score_bytes);
            } else {
                uint64_t soff = sl * score_bytes;
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
            }
        }
        synGEMMParams qk_p(false, true), av_p(false, false);
        ExpMaxParams em_p{int32_t(valid_keys)};
        std::vector<synNodeId> qk_id(nops), em_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            synTensor in[] = {q_t[i], k_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + std::to_string(i)).c_str(), &qk_id[i], nullptr, nullptr), "qk");
        };
        auto emit_sp = [&](unsigned i) {
            synTensor outs[] = {p_t[i], inv_t[i]};
            chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 2, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            synTensor ain[] = {p_t[i], v_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &o_t[i], 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + std::to_string(i)).c_str(), &av_id[i], nullptr, nullptr), "av");
        };
        emit_qk(0);
        for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
        emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) chk(synNodeDependencySet(plan->graph, &av_id[i - slots], &qk_id[i], 1, 1), "slot");
            if (i >= 1) {
                chk(synNodeDependencySet(plan->graph, &qk_id[i - 1], &qk_id[i], 1, 1), "qko");
                chk(synNodeDependencySet(plan->graph, &qk_id[i], &av_id[i - 1], 1, 1), "qka");
                chk(synNodeDependencySet(plan->graph, &av_id[i - 1], &av_id[i], 1, 1), "avo");
            }
        }
        finalize(*plan, rname);
        return plan.release();
    } catch (...) { return nullptr; }
}
extern "C" uint64_t r_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int r_launch(void* h, void* st, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h); auto* info = p.launch_info.data();
    for (unsigned hi = 0; hi < heads; hi += p.group_heads) {
        for (size_t i = 0; i < p.bindings.size(); ++i) {
            const auto& b = p.bindings[i];
            info[i].pTensorAddress = base[b.buffer] + b.offset + (uint64_t)hi * p.head_strides[b.buffer];
        }
        synStatus rc = synLaunch(static_cast<synStreamHandle>(st), info, p.bindings.size(), ws, p.recipe, 0);
        if (rc != synSuccess) return int(rc);
    }
    return 0;
}
extern "C" void r_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def build_and_exec():
    tmp = Path(tempfile.mkdtemp(prefix="p1_s5_"))
    try:
        kernels = [
            ("noop",   NOOP_C, []),
            ("p1_8",   PASS1_8_C, []),
            ("p1_16",  PASS1_16_C, []),
            ("oneu8",  ONEPASS_U8_C, []),
            ("sv_u16", make_vlm_kernel(60, "u16"), []),
            ("sv_u8",  make_vlm_kernel(60, "u8"), []),
            ("bv_u16", make_vlm_kernel(72, "u16"), ["-vlm", "80"]),
            ("bv_u8",  make_vlm_kernel(72, "u8"), ["-vlm", "80"]),
        ]
        tpc_cc = "/opt/habanalabs/bin/tpc-clang"
        objs = []
        for k, code, extra in kernels:
            (tmp / f"{k}.c").write_text(code)
            subprocess.run([tpc_cc, "-march=gaudi2", "-O2", *extra, "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
            subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
            objs.append(str(tmp / f"{k}_bin.o"))
        (tmp / "glue.cpp").write_text(GLUE_CPP)
        glue_so = tmp / "libprobe_s5.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                        str(tmp / "glue.cpp"), *objs, "-o", str(glue_so)], check=True)
        env = os.environ.copy()
        env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(glue_so)
        env["P1_S5_DIR"] = str(tmp)
        subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_child(tmp: Path):
    import torch
    import habana_frameworks.torch  # noqa: E402
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    _init = torch.empty(1, device="hpu")

    cpp = tmp / "runner.cpp"; so = tmp / "runner.so"
    cpp.write_text(RUNNER_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_sram_tpc_only.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p, C.c_char_p]
    lib.build_sram_tpc_only.restype = C.c_void_p
    lib.build_rmw_p5.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p, C.c_char_p]
    lib.build_rmw_p5.restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    Q, H = 8506, 24
    K = ((Q + 255) // 256) * 256  # 8704
    tile_sram, n_tiles_sram = 312, 60
    s_tile = torch.randn((tile_sram, K), dtype=torch.bfloat16, device="hpu") * 20.0
    inv_tile = torch.empty(tile_sram, dtype=torch.float32, device="hpu")
    print(f"=== PART 1: Standalone SRAM TPC Anatomy (equiv 24*{Q}x{K}) ===", flush=True)
    for name, guid in [
        ("A_pass1_8way",     b"p5_p1_8"),
        ("B_pass1_16way",    b"p5_p1_16"),
        ("C_1pass_u8_rw",    b"p5_oneu8"),
        ("D_smallvlm_u16",   b"p5_sv_u16"),
        ("E_smallvlm_u8",    b"p5_sv_u8"),
        ("F_bigvlm80_u16",   b"p5_bv_u16"),
        ("G_bigvlm80_u8",    b"p5_bv_u8"),
    ]:
        pl = lib.build_sram_tpc_only(K, Q, tile_sram, n_tiles_sram, guid, name.encode())
        if not pl:
            print(f"  {name:18s}: COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(s_tile), _data_ptr(inv_tile), 0, 0, 0, 0)
        for _ in range(3):
            assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), 1) == 0
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), 1)
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        scaled = med * (H * Q) / (n_tiles_sram * tile_sram)
        print(f"  {name:18s} (ws={ws_b:7d}): {med:6.3f} ms -> equiv 24-head = {scaled:6.3f} ms/L", flush=True)
        lib.r_destroy(pl)

    # PART 2: 24-head RMW Attention with p_t nullptr (tile=480!) vs non-overlap (tile=312)
    inv_stride_elems = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    inv_sum = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    out = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    q_base = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128[:, Q:, :] = 50.0
    v_bf = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.5
    v_bf[:, Q:, :] = 100.0
    v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(v_bf, None, False, False, torch.float8_e4m3fn)[0]
    expected_perm = [(j >> 1) + (128 if (j & 1) else 0) for j in range(256)]
    perm_idx = torch.tensor([blk * 256 + p for blk in range(K // 256) for p in expected_perm], dtype=torch.long, device="hpu")
    v_fp8_perm = v_fp8_lin.index_select(1, perm_idx).contiguous()

    q_u16 = (q_base * (128.0 * math.log2(math.e))).to(torch.bfloat16)
    q_u8 = (q_base * (8.0 * math.log2(math.e))).to(torch.bfloat16)
    q_fp8 = torch.ops.hpu.cast_to_fp8_v2(q_base, None, False, False, torch.float8_e4m3fn)[0]
    k_fp8 = torch.ops.hpu.cast_to_fp8_v2(k_bf128, None, False, False, torch.float8_e4m3fn)[0]

    with torch.inference_mode():
        refs = {}
        for hi in (0, 11, 23):
            s_ref = torch.matmul(q_base[hi, :960].float(), k_bf128[hi, :Q].float().T)
            p_ref = torch.softmax(s_ref, dim=-1)
            refs[hi] = torch.matmul(p_ref, v_fp8_lin[hi, :Q].float()).cpu()

    configs = [
        # (name, qk_fp8, tile, p_mode, guid, acc_mode)
        ("MME_bf16_t480_pnull",   0, 480, 1, b"p5_noop",   None),
        ("MME_fp8_t480_pnull",    1, 480, 1, b"p5_noop",   None),
        ("sv_u16_bf16_t312_nov",  0, 312, 0, b"p5_sv_u16", "u16"),
        ("sv_u8_bf16_t312_nov",   0, 312, 0, b"p5_sv_u8",  "u8"),
        ("sv_u16_bf16_t480_pnull",0, 480, 1, b"p5_sv_u16", "u16"),
        ("sv_u8_bf16_t480_pnull", 0, 480, 1, b"p5_sv_u8",  "u8"),
        ("bv_u16_bf16_t480_pnull",0, 480, 1, b"p5_bv_u16", "u16"),
        ("bv_u8_bf16_t480_pnull", 0, 480, 1, b"p5_bv_u8",  "u8"),
        ("sv_u8_fp8_t480_pnull",  1, 480, 1, b"p5_sv_u8",  None),
        ("bv_u8_fp8_t480_pnull",  1, 480, 1, b"p5_bv_u8",  None),
    ]
    print(f"\n=== PART 2: 24-head RMW Attention (VLM 1-read + p_null tile=480!) ===", flush=True)
    for name, qk_fp8, tile, p_mode, guid, acc_mode in configs:
        pl = lib.build_rmw_p5(Q, K, Q, 128, 4, tile, 2, qk_fp8, p_mode, guid, name.encode())
        if not pl:
            print(f"  {name:24s}: COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_fp8 if qk_fp8 else (q_u8 if acc_mode == "u8" else q_u16)
        kt = k_fp8 if qk_fp8 else k_bf128
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(qt), _data_ptr(kt), _data_ptr(v_fp8_perm), _data_ptr(out), _data_ptr(inv_sum), 0)
        st = lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        if st != 0:
            print(f"  {name:24s}: LAUNCH FAILED st={st}", flush=True)
            lib.r_destroy(pl)
            continue
        acc_str = ""
        if acc_mode is not None:
            errs = []
            for hi in (0, 11, 23):
                oa = out[hi, :960].cpu().float() * inv_sum[hi, :960].cpu().unsqueeze(-1)
                er = 100.0 * float((oa - refs[hi]).pow(2).mean().sqrt() / refs[hi].pow(2).mean().sqrt())
                errs.append(f"h{hi}={er:.2f}%")
            acc_str = " | " + " ".join(errs)
        for _ in range(3):
            lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:24s} (ws={ws_b:10d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms){acc_str}", flush=True)
        lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        run_child(Path(os.environ["P1_S5_DIR"]))
    else:
        build_and_exec()
