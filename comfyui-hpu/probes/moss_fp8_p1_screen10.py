"""Phase-2 P1 screening #10:
Tests the TWO exact fixes discovered from screen9 assembly audit:
  1. ELIMINATE per-row `v_f32_st_tnsr_partial` false-sharing / RMW stalls:
     pack sum & max into float64 vectors (flushed in 1 coalesced vector store per 64 rows / tile end!).
  2. For 2-block K (K <= 4608, body_v <= 32 -> 2 FULL ROWS fit in 16 KiB small VLM `row_vlm[64]`!):
     2-ROW LOCKSTEP PIPELINE + 4-WAY INTERLEAVED REDUCTION (m_next_A, m_next_B, sum_A, sum_B -> ~0 NOPs!)
     + coalesced stat store ONCE per tile!
Benchmarks standalone SRAM TPC + 1-block t480_psec + 2-block t600/t576/t384(slots=3) (ws=256B!).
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
void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    if (get_index_space_offset()[0] == 0) {
        v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, sum_out, (float64)1.0f, 0, 0);
        v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, max_out, (float64)0.0f, 0, 0);
    }
}
"""


def _c4(mode: str, m_var: str, acc: str, p0: str, p1: str, inc_p: bool = True) -> str:
    inc = f"{p0}[0] += 512; {p1}[0] += 512;" if inc_p else ""
    if mode == "u16":
        return f"""
            bfloat128 d0 = v_bf16_sub_b({m_var}, x0, 0, x0, 1, 0);
            bfloat128 d1 = v_bf16_sub_b({m_var}, x1, 0, x1, 1, 0);
            bfloat128 d2 = v_bf16_sub_b({m_var}, x2, 0, x2, 1, 0);
            bfloat128 d3 = v_bf16_sub_b({m_var}, x3, 0, x3, 1, 0);
            ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){{0}}, 1, 0);
            ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){{0}}, 1, 0);
            ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){{0}}, 1, 0);
            ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){{0}}, 1, 0);
            bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);
            bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);
            bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);
            bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);
            {acc}0 = v_bf16_add_b({acc}0, e0, 0, {acc}0, 1, 0); {acc}1 = v_bf16_add_b({acc}1, e1, 0, {acc}1, 1, 0);
            {acc}2 = v_bf16_add_b({acc}2, e2, 0, {acc}2, 1, 0); {acc}3 = v_bf16_add_b({acc}3, e3, 0, {acc}3, 1, 0);
            v_f8_st_tnsr({p0}, p_out, v_convert_bf16_to_f8_all_b((bfloat256){{e0, e1}}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0));
            v_f8_st_tnsr({p1}, p_out, v_convert_bf16_to_f8_all_b((bfloat256){{e2, e3}}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0));
            {inc}"""
    return f"""
            bfloat128 d0 = v_bf16_sub_b({m_var}, x0, 0, x0, 1, 0);
            bfloat128 d1 = v_bf16_sub_b({m_var}, x1, 0, x1, 1, 0);
            bfloat128 d2 = v_bf16_sub_b({m_var}, x2, 0, x2, 1, 0);
            bfloat128 d3 = v_bf16_sub_b({m_var}, x3, 0, x3, 1, 0);
            minifloat256 q0 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){{d0, d1}}, SW_RHNE, (uchar256){{0}}, 1, 0), SW_SAT, (uchar256){{0}}, 1, 0);
            minifloat256 q1 = (minifloat256)v_u8_sub_b(c_bias_u8, v_convert_bf16_to_u8_all_b((bfloat256){{d2, d3}}, SW_RHNE, (uchar256){{0}}, 1, 0), SW_SAT, (uchar256){{0}}, 1, 0);
            v_f8_st_tnsr({p0}, p_out, q0);
            v_f8_st_tnsr({p1}, p_out, q1);
            bfloat256 f0 = v_convert_f8_to_bf16_all_b(q0, 0, (bfloat256){{0}}, 1, 0);
            bfloat256 f1 = v_convert_f8_to_bf16_all_b(q1, 0, (bfloat256){{0}}, 1, 0);
            {acc}0 = v_bf16_add_b({acc}0, f0.v1, 0, {acc}0, 1, 0); {acc}1 = v_bf16_add_b({acc}1, f0.v2, 0, {acc}1, 1, 0);
            {acc}2 = v_bf16_add_b({acc}2, f1.v1, 0, {acc}2, 1, 0); {acc}3 = v_bf16_add_b({acc}3, f1.v2, 0, {acc}3, 1, 0);
            {inc}"""


# 1-row pipeline (supports K <= 8704) + ZERO per-row st_tnsr_partial (coalesced vector store at tile end!)
def make_pack1_kernel(mode: str) -> str:
    c4_inc = _c4(mode, "m_cur", "acc", "p0", "p1", True)
    c4_no = _c4(mode, "m_cur", "acc", "p0", "p1", False)
    return f"""
__local__ bfloat128 row_vlm[64];

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const shuffle_mask_results_t m16 = gen_shuffle_map_16bit_nolut();
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int64 lid32 = (int64)read_lane_id_4b_b();

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int body_v8 = body_v & ~7;
    const int has_odd4 = body_v & 4;
    const int rem512 = valid_keys - n_body;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){{0}}, 1, 0);
    const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){{0}}, 1, 0);
    const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){{0}}, 1, 0);
    const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){{0}}, 1, 0);

    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const uchar256 c_bias_u8 = (uchar256)(unsigned char)119;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    float64 sum_pack = (float64)0.0f;
    float64 max_pack = (float64)0.0f;
    int pack_base = r0;
    int pack_k = 0;

    // Prologue: row r0
    bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
    int5 c0 = {{0, r0, 0, 0, 0}}, c1 = {{128, r0, 0, 0, 0}}, c2 = {{256, r0, 0, 0, 0}}, c3 = {{384, r0, 0, 0, 0}};
    for (int vi = 0; vi < body_v; vi += 4) {{
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
        m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
    }}
    bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
    bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
    bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
    bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
    m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
    m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
    bfloat128 m_cur = v_bf16_reduce_nolut_noshuffle_max(v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0), m16);

    for (int r = r0; r < r1 - 1; ++r) {{
        const int rn = r + 1;
        bfloat128 nm0 = neg_inf_v, nm1 = neg_inf_v, nm2 = neg_inf_v, nm3 = neg_inf_v;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 nc0 = {{0, rn, 0, 0, 0}}, nc1 = {{128, rn, 0, 0, 0}}, nc2 = {{256, rn, 0, 0, 0}}, nc3 = {{384, rn, 0, 0, 0}};
        int5 p0 = {{0, r, 0, 0, 0}}, p1 = {{256, r, 0, 0, 0}};

        bfloat128 a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;

        for (int vi = 0; vi < body_v8 - 8; vi += 8) {{
            {{
                bfloat128 x0 = row_vlm[vi];     bfloat128 x1 = row_vlm[vi + 1];
                bfloat128 x2 = row_vlm[vi + 2]; bfloat128 x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                {c4_inc}
            }}
            {{
                bfloat128 x0 = row_vlm[vi + 4]; bfloat128 x1 = row_vlm[vi + 5];
                bfloat128 x2 = row_vlm[vi + 6]; bfloat128 x3 = row_vlm[vi + 7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                {c4_inc}
            }}
        }}
        int vi = body_v8 - 8;
        if (has_odd4) {{
            {{
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                {c4_inc}
            }}
            {{
                bfloat128 x0 = row_vlm[vi+4], x1 = row_vlm[vi+5], x2 = row_vlm[vi+6], x3 = row_vlm[vi+7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in);
                b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in);
                b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                {c4_inc}
            }}
            {{
                bfloat128 x0 = row_vlm[vi+8], x1 = row_vlm[vi+9], x2 = row_vlm[vi+10], x3 = row_vlm[vi+11];
                row_vlm[vi+8] = a0; row_vlm[vi+9] = a1; row_vlm[vi+10] = a2; row_vlm[vi+11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = b0; a1 = b1; a2 = b2; a3 = b3;
                {c4_inc}
            }}
        }} else {{
            {{
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in);
                a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in);
                a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                {c4_inc}
            }}
            {{
                bfloat128 x0 = row_vlm[vi+4], x1 = row_vlm[vi+5], x2 = row_vlm[vi+6], x3 = row_vlm[vi+7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                {c4_inc}
            }}
        }}
        {{
            bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
            {c4_no}
        }}
        t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1);
        t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
        t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1);
        t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);

        bfloat128 a01 = v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0);
        bfloat128 mv01 = v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0);
        bfloat128 a23 = v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0);
        bfloat128 mv23 = v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(a01, 0, (float128){{0}}, 1, 0);
        bfloat128 mv = v_bf16_max_b(mv01, mv23, 0, mv01, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(a23, 0, (float128){{0}}, 1, 0);
        float64 sv0 = v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0);
        float64 sv1 = v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0);
        float64 sv = v_f32_add_b(sv0, sv1, 0, sv0, 1, 0);

        float128 mcur_f = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){{0}}, 1, 0);
        m_cur = v_bf16_reduce_nolut_noshuffle_max(mv, m16);
        sv = v_f32_reduce_nolut_noshuffle_add(sv, m32);
        bool64 eq = v_i32_cmp_eq_b(lid32, pack_k, 0, (bool64){{0}}, 1, 0);
        sum_pack = v_f32_mov_vb(sv, 0, sum_pack, eq, 0);
        max_pack = v_f32_mov_vb(mcur_f.v1, 0, max_pack, eq, 0);
        pack_k += 1;
        if (pack_k == 64) {{
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, sum_out, sum_pack);
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, max_out, max_pack);
            pack_base += 64;
            pack_k = 0;
        }}
    }}
    // Epilogue: last row rl = r1 - 1
    const int rl = r1 - 1;
    bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
    int5 p0 = {{0, rl, 0, 0, 0}}, p1 = {{256, rl, 0, 0, 0}};
    for (int vi = 0; vi < body_v; vi += 4) {{
        bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
        {c4_inc}
    }}
    {{
        bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3;
        {c4_no}
    }}
    float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){{0}}, 1, 0);
    float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){{0}}, 1, 0);
    float64 tot = v_f32_reduce_nolut_noshuffle_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0), m32);
    float128 mcur_f = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){{0}}, 1, 0);
    bool64 eq = v_i32_cmp_eq_b(lid32, pack_k, 0, (bool64){{0}}, 1, 0);
    sum_pack = v_f32_mov_vb(tot, 0, sum_pack, eq, 0);
    max_pack = v_f32_mov_vb(mcur_f.v1, 0, max_pack, eq, 0);
    pack_k += 1;
    v_f32_st_tnsr_partial((int5){{pack_base, 0, 0, 0, 0}}, sum_out, sum_pack, pack_k - 1, 0);
    v_f32_st_tnsr_partial((int5){{pack_base, 0, 0, 0, 0}}, max_out, max_pack, pack_k - 1, 0);
}}
"""


# 2-ROW LOCKSTEP PIPELINE for K <= 4608 (body_v <= 32 -> 2 full rows fit in 16 KiB small VLM!):
# Processes 2 rows (r, r+1) overlapped with Pass-1 of (r+2, r+3), then runs 4-WAY INTERLEAVED REDUCTION
# (m_next_A, m_next_B, sum_A, sum_B -> ZERO NOPs!) + coalesced stat store ONCE at tile end!
def make_tworow_kernel(mode: str) -> str:
    c4A_inc = _c4(mode, "m_curA", "accA", "pA0", "pA1", True)
    c4A_no  = _c4(mode, "m_curA", "accA", "pA0", "pA1", False)
    c4B_inc = _c4(mode, "m_curB", "accB", "pB0", "pB1", True)
    c4B_no  = _c4(mode, "m_curB", "accB", "pB0", "pB1", False)
    return f"""
__local__ bfloat128 vlmA[32];
__local__ bfloat128 vlmB[32];

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const shuffle_mask_results_t m16 = gen_shuffle_map_16bit_nolut();
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int64 lid32 = (int64)read_lane_id_4b_b();

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;  // <= 32, multiple of 4 (e.g., 32 for 4608, 28 for 4096)
    const int rem512 = valid_keys - n_body;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){{0}}, 1, 0);
    const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){{0}}, 1, 0);
    const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){{0}}, 1, 0);
    const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){{0}}, 1, 0);

    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const uchar256 c_bias_u8 = (uchar256)(unsigned char)119;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    float64 sum_pack = (float64)0.0f;
    float64 max_pack = (float64)0.0f;
    int pack_base = r0;
    int pack_k = 0;

    // Handle single-row case (r1 - r0 == 1)
    if (r1 - r0 == 1) {{
        bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
        int5 c0 = {{0, r0, 0, 0, 0}}, c1 = {{128, r0, 0, 0, 0}}, c2 = {{256, r0, 0, 0, 0}}, c3 = {{384, r0, 0, 0, 0}};
        for (int vi = 0; vi < body_v; vi += 4) {{
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            vlmA[vi] = a0; vlmA[vi+1] = a1; vlmA[vi+2] = a2; vlmA[vi+3] = a3;
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
        }}
        bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
        bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
        bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
        bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
        m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
        bfloat128 m_curA = v_bf16_reduce_nolut_noshuffle_max(v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0), m16);
        bfloat128 accA0 = zero_bf, accA1 = zero_bf, accA2 = zero_bf, accA3 = zero_bf;
        int5 pA0 = {{0, r0, 0, 0, 0}}, pA1 = {{256, r0, 0, 0, 0}};
        for (int vi = 0; vi < body_v; vi += 4) {{
            bfloat128 x0 = vlmA[vi], x1 = vlmA[vi+1], x2 = vlmA[vi+2], x3 = vlmA[vi+3];
            {c4A_inc}
        }}
        {{ bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; {c4A_no} }}
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA0, accA1, 0, accA0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA2, accA3, 0, accA2, 1, 0), 0, (float128){{0}}, 1, 0);
        float64 tot = v_f32_reduce_nolut_noshuffle_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0), m32);
        float128 mf = v_convert_bf16_to_f32_all_b(m_curA, 0, (float128){{0}}, 1, 0);
        v_f32_st_tnsr_partial((int5){{r0, 0, 0, 0, 0}}, sum_out, tot, 0, 0);
        v_f32_st_tnsr_partial((int5){{r0, 0, 0, 0, 0}}, max_out, mf.v1, 0, 0);
        return;
    }}

    // Prologue: load first PAIR (r0, r0+1) into vlmA, vlmB + tA0..3, tB0..3
    bfloat128 mA0 = neg_inf_v, mA1 = neg_inf_v, mA2 = neg_inf_v, mA3 = neg_inf_v;
    bfloat128 mB0 = neg_inf_v, mB1 = neg_inf_v, mB2 = neg_inf_v, mB3 = neg_inf_v;
    int5 cA0 = {{0, r0, 0, 0, 0}}, cA1 = {{128, r0, 0, 0, 0}}, cA2 = {{256, r0, 0, 0, 0}}, cA3 = {{384, r0, 0, 0, 0}};
    int5 cB0 = {{0, r0+1, 0, 0, 0}}, cB1 = {{128, r0+1, 0, 0, 0}}, cB2 = {{256, r0+1, 0, 0, 0}}, cB3 = {{384, r0+1, 0, 0, 0}};
    for (int vi = 0; vi < body_v; vi += 4) {{
        bfloat128 a0 = v_bf16_ld_tnsr_b(cA0, s_in); cA0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(cA1, s_in); cA1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(cA2, s_in); cA2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(cA3, s_in); cA3[0] += 512;
        vlmA[vi] = a0; vlmA[vi+1] = a1; vlmA[vi+2] = a2; vlmA[vi+3] = a3;
        mA0 = v_bf16_max_b(mA0, a0, 0, mA0, 1, 0); mA1 = v_bf16_max_b(mA1, a1, 0, mA1, 1, 0);
        mA2 = v_bf16_max_b(mA2, a2, 0, mA2, 1, 0); mA3 = v_bf16_max_b(mA3, a3, 0, mA3, 1, 0);
        bfloat128 b0 = v_bf16_ld_tnsr_b(cB0, s_in); cB0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(cB1, s_in); cB1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(cB2, s_in); cB2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(cB3, s_in); cB3[0] += 512;
        vlmB[vi] = b0; vlmB[vi+1] = b1; vlmB[vi+2] = b2; vlmB[vi+3] = b3;
        mB0 = v_bf16_max_b(mB0, b0, 0, mB0, 1, 0); mB1 = v_bf16_max_b(mB1, b1, 0, mB1, 1, 0);
        mB2 = v_bf16_max_b(mB2, b2, 0, mB2, 1, 0); mB3 = v_bf16_max_b(mB3, b3, 0, mB3, 1, 0);
    }}
    bfloat128 tA0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cA0, s_in), tm0, 1);
    bfloat128 tA1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cA1, s_in), tm1, 1);
    bfloat128 tA2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cA2, s_in), tm2, 1);
    bfloat128 tA3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cA3, s_in), tm3, 1);
    bfloat128 tB0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cB0, s_in), tm0, 1);
    bfloat128 tB1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cB1, s_in), tm1, 1);
    bfloat128 tB2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cB2, s_in), tm2, 1);
    bfloat128 tB3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(cB3, s_in), tm3, 1);
    mA0 = v_bf16_max_b(mA0, tA0, 0, mA0, 1, 0); mA1 = v_bf16_max_b(mA1, tA1, 0, mA1, 1, 0);
    mA2 = v_bf16_max_b(mA2, tA2, 0, mA2, 1, 0); mA3 = v_bf16_max_b(mA3, tA3, 0, mA3, 1, 0);
    mB0 = v_bf16_max_b(mB0, tB0, 0, mB0, 1, 0); mB1 = v_bf16_max_b(mB1, tB1, 0, mB1, 1, 0);
    mB2 = v_bf16_max_b(mB2, tB2, 0, mB2, 1, 0); mB3 = v_bf16_max_b(mB3, tB3, 0, mB3, 1, 0);
    bfloat128 m_curA = v_bf16_reduce_nolut_noshuffle_max(v_bf16_max_b(v_bf16_max_b(mA0, mA1, 0, mA0, 1, 0), v_bf16_max_b(mA2, mA3, 0, mA2, 1, 0), 0, mA0, 1, 0), m16);
    bfloat128 m_curB = v_bf16_reduce_nolut_noshuffle_max(v_bf16_max_b(v_bf16_max_b(mB0, mB1, 0, mB0, 1, 0), v_bf16_max_b(mB2, mB3, 0, mB2, 1, 0), 0, mB0, 1, 0), m16);

    int r = r0;
    for (; r + 3 < r1; r += 2) {{
        const int rA_n = r + 2, rB_n = r + 3;
        bfloat128 nmA0 = neg_inf_v, nmA1 = neg_inf_v, nmA2 = neg_inf_v, nmA3 = neg_inf_v;
        bfloat128 nmB0 = neg_inf_v, nmB1 = neg_inf_v, nmB2 = neg_inf_v, nmB3 = neg_inf_v;
        bfloat128 accA0 = zero_bf, accA1 = zero_bf, accA2 = zero_bf, accA3 = zero_bf;
        bfloat128 accB0 = zero_bf, accB1 = zero_bf, accB2 = zero_bf, accB3 = zero_bf;
        int5 nA0 = {{0, rA_n, 0, 0, 0}}, nA1 = {{128, rA_n, 0, 0, 0}}, nA2 = {{256, rA_n, 0, 0, 0}}, nA3 = {{384, rA_n, 0, 0, 0}};
        int5 nB0 = {{0, rB_n, 0, 0, 0}}, nB1 = {{128, rB_n, 0, 0, 0}}, nB2 = {{256, rB_n, 0, 0, 0}}, nB3 = {{384, rB_n, 0, 0, 0}};
        int5 pA0 = {{0, r, 0, 0, 0}},   pA1 = {{256, r, 0, 0, 0}};
        int5 pB0 = {{0, r+1, 0, 0, 0}}, pB1 = {{256, r+1, 0, 0, 0}};

        // Prefetch 512 elems of row r+2 into a0..3 and 512 elems of row r+3 into b0..3
        bfloat128 a0 = v_bf16_ld_tnsr_b(nA0, s_in); nA0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(nA1, s_in); nA1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(nA2, s_in); nA2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(nA3, s_in); nA3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(nB0, s_in); nB0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(nB1, s_in); nB1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(nB2, s_in); nB2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(nB3, s_in); nB3[0] += 512;

        // Main loop: vi = 0..body_v-8 (step 4 -> handles BOTH even & odd multiples of 4 like 28 and 32 with ZERO branch!)
        for (int vi = 0; vi < body_v - 4; vi += 4) {{
            {{
                bfloat128 x0 = vlmA[vi], x1 = vlmA[vi+1], x2 = vlmA[vi+2], x3 = vlmA[vi+3];
                vlmA[vi] = a0; vlmA[vi+1] = a1; vlmA[vi+2] = a2; vlmA[vi+3] = a3;
                nmA0 = v_bf16_max_b(nmA0, a0, 0, nmA0, 1, 0); nmA1 = v_bf16_max_b(nmA1, a1, 0, nmA1, 1, 0);
                nmA2 = v_bf16_max_b(nmA2, a2, 0, nmA2, 1, 0); nmA3 = v_bf16_max_b(nmA3, a3, 0, nmA3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nA0, s_in); nA0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nA1, s_in); nA1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nA2, s_in); nA2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nA3, s_in); nA3[0] += 512;
                {c4A_inc}
            }}
            {{
                bfloat128 x0 = vlmB[vi], x1 = vlmB[vi+1], x2 = vlmB[vi+2], x3 = vlmB[vi+3];
                vlmB[vi] = b0; vlmB[vi+1] = b1; vlmB[vi+2] = b2; vlmB[vi+3] = b3;
                nmB0 = v_bf16_max_b(nmB0, b0, 0, nmB0, 1, 0); nmB1 = v_bf16_max_b(nmB1, b1, 0, nmB1, 1, 0);
                nmB2 = v_bf16_max_b(nmB2, b2, 0, nmB2, 1, 0); nmB3 = v_bf16_max_b(nmB3, b3, 0, nmB3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nB0, s_in); nB0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nB1, s_in); nB1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nB2, s_in); nB2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nB3, s_in); nB3[0] += 512;
                {c4B_inc}
            }}
        }}
        // Final body_v - 4 chunk: prefetch tail of r+2 into a0..3 and tail of r+3 into b0..3!
        int vl = body_v - 4;
        {{
            bfloat128 x0 = vlmA[vl], x1 = vlmA[vl+1], x2 = vlmA[vl+2], x3 = vlmA[vl+3];
            vlmA[vl] = a0; vlmA[vl+1] = a1; vlmA[vl+2] = a2; vlmA[vl+3] = a3;
            nmA0 = v_bf16_max_b(nmA0, a0, 0, nmA0, 1, 0); nmA1 = v_bf16_max_b(nmA1, a1, 0, nmA1, 1, 0);
            nmA2 = v_bf16_max_b(nmA2, a2, 0, nmA2, 1, 0); nmA3 = v_bf16_max_b(nmA3, a3, 0, nmA3, 1, 0);
            a0 = v_bf16_ld_tnsr_b(nA0, s_in); a1 = v_bf16_ld_tnsr_b(nA1, s_in);
            a2 = v_bf16_ld_tnsr_b(nA2, s_in); a3 = v_bf16_ld_tnsr_b(nA3, s_in);
            {c4A_inc}
        }}
        {{
            bfloat128 x0 = vlmB[vl], x1 = vlmB[vl+1], x2 = vlmB[vl+2], x3 = vlmB[vl+3];
            vlmB[vl] = b0; vlmB[vl+1] = b1; vlmB[vl+2] = b2; vlmB[vl+3] = b3;
            nmB0 = v_bf16_max_b(nmB0, b0, 0, nmB0, 1, 0); nmB1 = v_bf16_max_b(nmB1, b1, 0, nmB1, 1, 0);
            nmB2 = v_bf16_max_b(nmB2, b2, 0, nmB2, 1, 0); nmB3 = v_bf16_max_b(nmB3, b3, 0, nmB3, 1, 0);
            b0 = v_bf16_ld_tnsr_b(nB0, s_in); b1 = v_bf16_ld_tnsr_b(nB1, s_in);
            b2 = v_bf16_ld_tnsr_b(nB2, s_in); b3 = v_bf16_ld_tnsr_b(nB3, s_in);
            {c4B_inc}
        }}
        // Tail Pass-2 of (r, r+1) + mask tail of (r+2, r+3)
        {{ bfloat128 x0 = tA0, x1 = tA1, x2 = tA2, x3 = tA3; {c4A_no} }}
        {{ bfloat128 x0 = tB0, x1 = tB1, x2 = tB2, x3 = tB3; {c4B_no} }}
        tA0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); tA1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
        tA2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); tA3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        tB0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); tB1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
        tB2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); tB3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
        nmA0 = v_bf16_max_b(nmA0, tA0, 0, nmA0, 1, 0); nmA1 = v_bf16_max_b(nmA1, tA1, 0, nmA1, 1, 0);
        nmA2 = v_bf16_max_b(nmA2, tA2, 0, nmA2, 1, 0); nmA3 = v_bf16_max_b(nmA3, tA3, 0, nmA3, 1, 0);
        nmB0 = v_bf16_max_b(nmB0, tB0, 0, nmB0, 1, 0); nmB1 = v_bf16_max_b(nmB1, tB1, 0, nmB1, 1, 0);
        nmB2 = v_bf16_max_b(nmB2, tB2, 0, nmB2, 1, 0); nmB3 = v_bf16_max_b(nmB3, tB3, 0, nmB3, 1, 0);

        // 4-WAY INTERLEAVED REDUCTION (m_nextA, m_nextB, sumA, sumB -> ~ZERO NOPs!)
        bfloat128 mvA = v_bf16_max_b(v_bf16_max_b(nmA0, nmA1, 0, nmA0, 1, 0), v_bf16_max_b(nmA2, nmA3, 0, nmA2, 1, 0), 0, nmA0, 1, 0);
        bfloat128 mvB = v_bf16_max_b(v_bf16_max_b(nmB0, nmB1, 0, nmB0, 1, 0), v_bf16_max_b(nmB2, nmB3, 0, nmB2, 1, 0), 0, nmB0, 1, 0);
        float128 fA01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA0, accA1, 0, accA0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fA23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA2, accA3, 0, accA2, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fB01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accB0, accB1, 0, accB0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fB23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accB2, accB3, 0, accB2, 1, 0), 0, (float128){{0}}, 1, 0);
        float64 svA = v_f32_add_b(v_f32_add_b(fA01.v1, fA01.v2, 0, fA01.v1, 1, 0), v_f32_add_b(fA23.v1, fA23.v2, 0, fA23.v1, 1, 0), 0, fA01.v1, 1, 0);
        float64 svB = v_f32_add_b(v_f32_add_b(fB01.v1, fB01.v2, 0, fB01.v1, 1, 0), v_f32_add_b(fB23.v1, fB23.v2, 0, fB23.v1, 1, 0), 0, fB01.v1, 1, 0);

        float128 mAf = v_convert_bf16_to_f32_all_b(m_curA, 0, (float128){{0}}, 1, 0);
        float128 mBf = v_convert_bf16_to_f32_all_b(m_curB, 0, (float128){{0}}, 1, 0);
        m_curA = v_bf16_reduce_nolut_noshuffle_max(mvA, m16);
        m_curB = v_bf16_reduce_nolut_noshuffle_max(mvB, m16);
        svA    = v_f32_reduce_nolut_noshuffle_add(svA, m32);
        svB    = v_f32_reduce_nolut_noshuffle_add(svB, m32);

        bool64 eqA = v_i32_cmp_eq_b(lid32, pack_k, 0, (bool64){{0}}, 1, 0);
        bool64 eqB = v_i32_cmp_eq_b(lid32, pack_k + 1, 0, (bool64){{0}}, 1, 0);
        sum_pack = v_f32_mov_vb(svA, 0, sum_pack, eqA, 0);
        sum_pack = v_f32_mov_vb(svB, 0, sum_pack, eqB, 0);
        max_pack = v_f32_mov_vb(mAf.v1, 0, max_pack, eqA, 0);
        max_pack = v_f32_mov_vb(mBf.v1, 0, max_pack, eqB, 0);
        pack_k += 2;
        if (pack_k == 64) {{
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, sum_out, sum_pack);
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, max_out, max_pack);
            pack_base += 64;
            pack_k = 0;
        }}
    }}

    // Epilogue for buffered pair (r, r+1)
    {{
        bfloat128 accA0 = zero_bf, accA1 = zero_bf, accA2 = zero_bf, accA3 = zero_bf;
        bfloat128 accB0 = zero_bf, accB1 = zero_bf, accB2 = zero_bf, accB3 = zero_bf;
        int5 pA0 = {{0, r, 0, 0, 0}},   pA1 = {{256, r, 0, 0, 0}};
        int5 pB0 = {{0, r+1, 0, 0, 0}}, pB1 = {{256, r+1, 0, 0, 0}};
        for (int vi = 0; vi < body_v; vi += 4) {{
            {{ bfloat128 x0 = vlmA[vi], x1 = vlmA[vi+1], x2 = vlmA[vi+2], x3 = vlmA[vi+3]; {c4A_inc} }}
            {{ bfloat128 x0 = vlmB[vi], x1 = vlmB[vi+1], x2 = vlmB[vi+2], x3 = vlmB[vi+3]; {c4B_inc} }}
        }}
        {{ bfloat128 x0 = tA0, x1 = tA1, x2 = tA2, x3 = tA3; {c4A_no} }}
        {{ bfloat128 x0 = tB0, x1 = tB1, x2 = tB2, x3 = tB3; {c4B_no} }}
        float128 fA01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA0, accA1, 0, accA0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fA23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA2, accA3, 0, accA2, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fB01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accB0, accB1, 0, accB0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 fB23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accB2, accB3, 0, accB2, 1, 0), 0, (float128){{0}}, 1, 0);
        float64 svA = v_f32_reduce_nolut_noshuffle_add(v_f32_add_b(v_f32_add_b(fA01.v1, fA01.v2, 0, fA01.v1, 1, 0), v_f32_add_b(fA23.v1, fA23.v2, 0, fA23.v1, 1, 0), 0, fA01.v1, 1, 0), m32);
        float64 svB = v_f32_reduce_nolut_noshuffle_add(v_f32_add_b(v_f32_add_b(fB01.v1, fB01.v2, 0, fB01.v1, 1, 0), v_f32_add_b(fB23.v1, fB23.v2, 0, fB23.v1, 1, 0), 0, fB01.v1, 1, 0), m32);
        float128 mAf = v_convert_bf16_to_f32_all_b(m_curA, 0, (float128){{0}}, 1, 0);
        float128 mBf = v_convert_bf16_to_f32_all_b(m_curB, 0, (float128){{0}}, 1, 0);
        bool64 eqA = v_i32_cmp_eq_b(lid32, pack_k, 0, (bool64){{0}}, 1, 0);
        bool64 eqB = v_i32_cmp_eq_b(lid32, pack_k + 1, 0, (bool64){{0}}, 1, 0);
        sum_pack = v_f32_mov_vb(svA, 0, sum_pack, eqA, 0);
        sum_pack = v_f32_mov_vb(svB, 0, sum_pack, eqB, 0);
        max_pack = v_f32_mov_vb(mAf.v1, 0, max_pack, eqA, 0);
        max_pack = v_f32_mov_vb(mBf.v1, 0, max_pack, eqB, 0);
        pack_k += 2;
        if (pack_k == 64) {{
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, sum_out, sum_pack);
            v_f32_st_tnsr((int5){{pack_base, 0, 0, 0, 0}}, max_out, max_pack);
            pack_base += 64;
            pack_k = 0;
        }}
        r += 2;
    }}
    // Optional trailing odd row (e.g., 25th row of t600!)
    if (r < r1) {{
        bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
        int5 c0 = {{0, r, 0, 0, 0}}, c1 = {{128, r, 0, 0, 0}}, c2 = {{256, r, 0, 0, 0}}, c3 = {{384, r, 0, 0, 0}};
        for (int vi = 0; vi < body_v; vi += 4) {{
            bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            vlmA[vi] = a0; vlmA[vi+1] = a1; vlmA[vi+2] = a2; vlmA[vi+3] = a3;
            m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
        }}
        bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
        bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
        bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
        bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
        m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
        m_curA = v_bf16_reduce_nolut_noshuffle_max(v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0), m16);
        bfloat128 accA0 = zero_bf, accA1 = zero_bf, accA2 = zero_bf, accA3 = zero_bf;
        int5 pA0 = {{0, r, 0, 0, 0}}, pA1 = {{256, r, 0, 0, 0}};
        for (int vi = 0; vi < body_v; vi += 4) {{
            bfloat128 x0 = vlmA[vi], x1 = vlmA[vi+1], x2 = vlmA[vi+2], x3 = vlmA[vi+3];
            {c4A_inc}
        }}
        {{ bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; {c4A_no} }}
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA0, accA1, 0, accA0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(accA2, accA3, 0, accA2, 1, 0), 0, (float128){{0}}, 1, 0);
        float64 tot = v_f32_reduce_nolut_noshuffle_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0), m32);
        float128 mf = v_convert_bf16_to_f32_all_b(m_curA, 0, (float128){{0}}, 1, 0);
        bool64 eq = v_i32_cmp_eq_b(lid32, pack_k, 0, (bool64){{0}}, 1, 0);
        sum_pack = v_f32_mov_vb(tot, 0, sum_pack, eq, 0);
        max_pack = v_f32_mov_vb(mf.v1, 0, max_pack, eq, 0);
        pack_k += 1;
    }}
    if (pack_k > 0) {{
        v_f32_st_tnsr_partial((int5){{pack_base, 0, 0, 0, 0}}, sum_out, sum_pack, pack_k - 1, 0);
        v_f32_st_tnsr_partial((int5){{pack_base, 0, 0, 0, 0}}, max_out, max_pack, pack_k - 1, 0);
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
DECL_ELF(noop); DECL_ELF(p1_u16); DECL_ELF(p1_u8); DECL_ELF(tr_u16); DECL_ELF(tr_u8);

static const char* kNames[] = {"p10_noop", "p10_p1_u16", "p10_p1_u8", "p10_tr_u16", "p10_tr_u8"};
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
    *count = (device == DEVICE_ID_GAUDI2) ? 5 : 0;
    if (guids && cap >= 5 && *count) {
        for (int i = 0; i < 5; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
    for (int i = 1; i <= 2; ++i) {
        auto& oi = out->outputTensors[i]->geometry; std::memset(&oi, 0, sizeof(TensorGeometry));
        oi.dims = 1; oi.dataType = DATA_F32; oi.maxSizes[0] = oi.minSizes[0] = sg.maxSizes[1];
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    const unsigned char *es = nullptr, *ee = nullptr;
    if      (!std::strcmp(name, "p10_noop"))   { es = _binary_noop_elf_start;   ee = _binary_noop_elf_end; }
    else if (!std::strcmp(name, "p10_p1_u16")) { es = _binary_p1_u16_elf_start; ee = _binary_p1_u16_elf_end; }
    else if (!std::strcmp(name, "p10_p1_u8"))  { es = _binary_p1_u8_elf_start;  ee = _binary_p1_u8_elf_end; }
    else if (!std::strcmp(name, "p10_tr_u16")) { es = _binary_tr_u16_elf_start; ee = _binary_tr_u16_elf_end; }
    else if (!std::strcmp(name, "p10_tr_u8"))  { es = _binary_tr_u8_elf_start;  ee = _binary_tr_u8_elf_end; }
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
    for (int i = 1; i <= 2; ++i) {
        auto& oi = out->outputTensorAccessPattern[i]; std::memset(&oi, 0, sizeof(TensorAccessPattern));
        oi.allRequired = 0; oi.noRmwAccess = 1; oi.fullyWritten = 1;
        oi.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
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
    uint64_t head_strides[10] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : sections) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) {
    if (st != synSuccess) { fprintf(stderr, "[P1_S10] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); }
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
        auto s_in_sec = mk_sec(*plan, true, false), sum_sec = mk_sec(*plan, true, false), max_sec = mk_sec(*plan, true, false);
        auto rmw_s = mk_sec(*plan, false, true);
        auto s_hbm = mk_p(*plan, "s_hbm", 0, 0, 2, keys, tile, 1, syn_type_bf16, s_in_sec);
        auto sum_out = mk_p(*plan, "sum", 1, 0, 1, tile, 1, 1, syn_type_float, sum_sec);
        auto max_out = mk_p(*plan, "max", 2, 0, 1, tile, 1, 1, syn_type_float, max_sec);
        auto s_sram = mk_t(*plan, "s_sram", 2, keys, tile, 1, syn_type_bf16, rmw_s, 0);
        chk(synNodeCreate(plan->graph, &s_hbm, &s_sram, 1, 1, nullptr, 0, "memcpy", "cp0", nullptr, nullptr), "cp0");
        ExpMaxParams em_p{int32_t(valid_keys)};
        std::vector<synNodeId> ids(n_tiles);
        std::vector<synTensor> p_outs(n_tiles), sums(n_tiles), maxs(n_tiles);
        for (unsigned i = 0; i < n_tiles; ++i) {
            p_outs[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, tile, 1, syn_type_fp8_143, rmw_s, score_bytes);
            sums[i] = (i == n_tiles - 1) ? sum_out : mk_t(*plan, "s" + std::to_string(i), 1, tile, 1, 1, syn_type_float, rmw_s, score_bytes + prob_bytes);
            maxs[i] = (i == n_tiles - 1) ? max_out : mk_t(*plan, "m" + std::to_string(i), 1, tile, 1, 1, syn_type_float, rmw_s, score_bytes + prob_bytes + 4096);
            synTensor outs[] = {p_outs[i], sums[i], maxs[i]};
            chk(synNodeCreateWithId(plan->graph, &s_sram, outs, 1, 3, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &ids[i], nullptr, nullptr), "em");
            if (i > 0) chk(synNodeDependencySet(plan->graph, &ids[i-1], &ids[i], 1, 1), "dep");
        }
        finalize(*plan, rname);
        return plan.release();
    } catch (...) { return nullptr; }
}

extern "C" void* build_rmw_1blk(unsigned queries, unsigned keys, unsigned valid_keys, unsigned qk_dim,
                                unsigned group_heads, unsigned tile, unsigned slots,
                                int p_mode, int use_qka, const char* guid, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * qk_dim * 2;
        plan->head_strides[1] = (uint64_t)keys * qk_dim * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = stat_stride;
        plan->head_strides[5] = stat_stride;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        synSectionHandle p_sec = (p_mode == 1) ? mk_sec(*plan, false, false) : nullptr;

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops = group_heads * tph;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, qk_dim, queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, qk_dim, keys * group_heads, 1, syn_type_bf16, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, 128, keys * group_heads, 1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> sum_h(group_heads), max_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            sum_h[h] = mk_p(*plan, "sum_h" + std::to_string(h), 4, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[4]);
            max_h[h] = mk_p(*plan, "max_h" + std::to_string(h), 5, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[5]);
        }
        std::vector<synTensor> k_h(group_heads), v_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, qk_dim, keys, 1, syn_type_bf16, nullptr, 0);
            v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");

        std::vector<synTensor> q_t(nops), o_t(nops), sum_t(nops), max_t(nops);
        std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, qk_dim, rows, 1, syn_type_bf16, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                sum_t[op] = mk_t(*plan, "sum" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                max_t[op] = mk_t(*plan, "max" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        for (unsigned h = 0; h < group_heads; ++h) {
            chk(synNodeCreate(plan->graph, &sum_t[h * tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
            chk(synNodeCreate(plan->graph, &max_t[h * tph], &max_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm" + std::to_string(h)).c_str(), nullptr, nullptr), "cm");
        }
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            if (p_mode == 0) {
                uint64_t soff = sl * (score_bytes + prob_bytes);
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, soff + score_bytes);
            } else {
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, sl * score_bytes);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, p_sec, sl * prob_bytes);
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
            synTensor outs[] = {p_t[i], sum_t[i], max_t[i]};
            chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 3, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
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
                if (use_qka) chk(synNodeDependencySet(plan->graph, &qk_id[i], &av_id[i - 1], 1, 1), "qka");
                chk(synNodeDependencySet(plan->graph, &av_id[i - 1], &av_id[i], 1, 1), "avo");
            }
        }
        finalize(*plan, rname);
        return plan.release();
    } catch (...) { return nullptr; }
}

extern "C" void* build_rmw_2blk(unsigned queries, unsigned k1, unsigned k2, unsigned valid_keys, unsigned qk_dim,
                                unsigned group_heads, unsigned tile, unsigned slots,
                                int use_qka, const char* guid, const char* rname) {
    try {
        unsigned keys = k1 + k2;
        unsigned max_kb = std::max(k1, k2);
        uint64_t score_bytes = ((uint64_t)max_kb * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)max_kb * tile * 1 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * qk_dim * 2;
        plan->head_strides[1] = (uint64_t)keys * qk_dim * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = (uint64_t)queries * 128 * 2;
        plan->head_strides[5] = stat_stride;
        plan->head_strides[6] = stat_stride;
        plan->head_strides[7] = stat_stride;
        plan->head_strides[8] = stat_stride;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 9; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops_half = group_heads * tph;
        unsigned nops = 2 * nops_half;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full  = mk_p(*plan, "q",  0, 0, 2, qk_dim, queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full  = mk_p(*plan, "k",  1, 0, 2, qk_dim, keys * group_heads, 1, syn_type_bf16, io[1]);
        synTensor v_full  = mk_p(*plan, "v",  2, 0, 2, 128, keys * group_heads, 1, syn_type_fp8_143, io[2]);
        synTensor o1_full = mk_p(*plan, "o1", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        synTensor o2_full = mk_p(*plan, "o2", 4, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[4]);

        std::vector<synTensor> sum1_h(group_heads), max1_h(group_heads), sum2_h(group_heads), max2_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            sum1_h[h] = mk_p(*plan, "s1h" + std::to_string(h), 5, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[5]);
            max1_h[h] = mk_p(*plan, "m1h" + std::to_string(h), 6, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[6]);
            sum2_h[h] = mk_p(*plan, "s2h" + std::to_string(h), 7, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[7]);
            max2_h[h] = mk_p(*plan, "m2h" + std::to_string(h), 8, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[8]);
        }

        std::vector<synTensor> k_blk(2 * group_heads), v_blk(2 * group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            k_blk[2*h]     = mk_t(*plan, "kb" + std::to_string(2*h),   2, qk_dim, k1, 1, syn_type_bf16, nullptr, 0);
            k_blk[2*h + 1] = mk_t(*plan, "kb" + std::to_string(2*h+1), 2, qk_dim, k2, 1, syn_type_bf16, nullptr, 0);
            v_blk[2*h]     = mk_t(*plan, "vb" + std::to_string(2*h),   2, 128, k1, 1, syn_type_fp8_143, nullptr, 0);
            v_blk[2*h + 1] = mk_t(*plan, "vb" + std::to_string(2*h+1), 2, 128, k2, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, k_blk.data(), 1, 2 * group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, v_blk.data(), 1, 2 * group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");

        std::vector<synTensor> q_t(nops_half), o1_t(nops_half), o2_t(nops_half);
        std::vector<synTensor> sum1_t(nops_half), max1_t(nops_half), sum2_t(nops_half), max2_t(nops_half);
        std::vector<unsigned> q_rows(nops_half);
        unsigned qop = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++qop) {
                unsigned rows = std::min(tile, queries - start);
                q_t[qop]    = mk_t(*plan, "q"  + std::to_string(qop), 2, qk_dim, rows, 1, syn_type_bf16, nullptr, 0);
                o1_t[qop]   = mk_t(*plan, "o1_" + std::to_string(qop), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                o2_t[qop]   = mk_t(*plan, "o2_" + std::to_string(qop), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                sum1_t[qop] = mk_t(*plan, "s1_" + std::to_string(qop), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                max1_t[qop] = mk_t(*plan, "m1_" + std::to_string(qop), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                sum2_t[qop] = mk_t(*plan, "s2_" + std::to_string(qop), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                max2_t[qop] = mk_t(*plan, "m2_" + std::to_string(qop), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                q_rows[qop] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops_half, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o1_t.data(), &o1_full, nops_half, 1, &axis1, sizeof(axis1), "concat", "co1", nullptr, nullptr), "co1");
        chk(synNodeCreate(plan->graph, o2_t.data(), &o2_full, nops_half, 1, &axis1, sizeof(axis1), "concat", "co2", nullptr, nullptr), "co2");
        for (unsigned h = 0; h < group_heads; ++h) {
            chk(synNodeCreate(plan->graph, &sum1_t[h*tph], &sum1_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs1_" + std::to_string(h)).c_str(), nullptr, nullptr), "cs1");
            chk(synNodeCreate(plan->graph, &max1_t[h*tph], &max1_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm1_" + std::to_string(h)).c_str(), nullptr, nullptr), "cm1");
            chk(synNodeCreate(plan->graph, &sum2_t[h*tph], &sum2_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs2_" + std::to_string(h)).c_str(), nullptr, nullptr), "cs2");
            chk(synNodeCreate(plan->graph, &max2_t[h*tph], &max2_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm2_" + std::to_string(h)).c_str(), nullptr, nullptr), "cm2");
        }

        struct OpDesc { unsigned qidx, h, blk, klen, valid_k; };
        std::vector<OpDesc> ops;
        ops.reserve(nops);
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned t = 0; t < tph; ++t) ops.push_back({h * tph + t, h, 0, k1, k1});
            for (unsigned t = 0; t < tph; ++t) ops.push_back({h * tph + t, h, 1, k2, valid_keys - k1});
        }
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            uint64_t soff = sl * (score_bytes + prob_bytes);
            s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, ops[i].klen, q_rows[ops[i].qidx], 1, syn_type_bf16, rmw_s, soff);
            p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, ops[i].klen, q_rows[ops[i].qidx], 1, syn_type_fp8_143, rmw_s, soff + score_bytes);
        }
        synGEMMParams qk_p(false, true), av_p(false, false);
        std::vector<synNodeId> qk_id(nops), em_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            const auto& d = ops[i];
            synTensor in[] = {q_t[d.qidx], k_blk[2*d.h + d.blk]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + std::to_string(i)).c_str(), &qk_id[i], nullptr, nullptr), "qk");
        };
        auto emit_sp = [&](unsigned i) {
            const auto& d = ops[i];
            ExpMaxParams em_p{int32_t(d.valid_k)};
            synTensor outs[] = {p_t[i], d.blk == 0 ? sum1_t[d.qidx] : sum2_t[d.qidx], d.blk == 0 ? max1_t[d.qidx] : max2_t[d.qidx]};
            chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 3, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            synTensor ain[] = {p_t[i], v_blk[2*d.h + d.blk]};
            synTensor oout = (d.blk == 0) ? o1_t[d.qidx] : o2_t[d.qidx];
            chk(synNodeCreateWithId(plan->graph, ain, &oout, 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + std::to_string(i)).c_str(), &av_id[i], nullptr, nullptr), "av");
        };
        emit_qk(0);
        for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
        emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) chk(synNodeDependencySet(plan->graph, &av_id[i - slots], &qk_id[i], 1, 1), "slot");
            if (i >= 1) {
                chk(synNodeDependencySet(plan->graph, &qk_id[i - 1], &qk_id[i], 1, 1), "qko");
                if (use_qka) chk(synNodeDependencySet(plan->graph, &qk_id[i], &av_id[i - 1], 1, 1), "qka");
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
    tmp = Path(tempfile.mkdtemp(prefix="p1_s10_"))
    try:
        kernels = [
            ("noop",   NOOP_C),
            ("p1_u16", make_pack1_kernel("u16")),
            ("p1_u8",  make_pack1_kernel("u8")),
            ("tr_u16", make_tworow_kernel("u16")),
            ("tr_u8",  make_tworow_kernel("u8")),
        ]
        tpc_cc = "/opt/habanalabs/bin/tpc-clang"
        objs = []
        for k, code in kernels:
            (tmp / f"{k}.c").write_text(code)
            subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
            subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
            objs.append(str(tmp / f"{k}_bin.o"))
        (tmp / "glue.cpp").write_text(GLUE_CPP)
        glue_so = tmp / "libprobe_s10.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                        str(tmp / "glue.cpp"), *objs, "-o", str(glue_so)], check=True)
        env = os.environ.copy()
        env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(glue_so)
        env["P1_S10_DIR"] = str(tmp)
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
    lib.build_rmw_1blk.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p, C.c_char_p]
    lib.build_rmw_1blk.restype = C.c_void_p
    lib.build_rmw_2blk.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p, C.c_char_p]
    lib.build_rmw_2blk.restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    Q, H = 8506, 24
    K, K1, K2 = 8704, 4608, 4096

    print(f"=== PART 1: Standalone SRAM TPC (equiv 24*{Q}x{K}, ZERO per-row st_tnsr_partial!) ===", flush=True)
    for name, k_use, vk_use, tile_s, n_t, guid in [
        ("p1_u16_K8704", K,  Q,    480, 40, b"p10_p1_u16"),
        ("p1_u8_K8704",  K,  Q,    480, 40, b"p10_p1_u8"),
        ("p1_u8_K4608",  K1, K1,   576, 40, b"p10_p1_u8"),
        ("tr_u16_K4608", K1, K1,   576, 40, b"p10_tr_u16"),
        ("tr_u8_K4608",  K1, K1,   576, 40, b"p10_tr_u8"),
        ("tr_u8_K4096",  K2, Q-K1, 576, 40, b"p10_tr_u8"),
    ]:
        s_tile = torch.randn((tile_s, k_use), dtype=torch.bfloat16, device="hpu") * 20.0
        sum_tile = torch.empty(tile_s, dtype=torch.float32, device="hpu")
        max_tile = torch.empty(tile_s, dtype=torch.float32, device="hpu")
        pl = lib.build_sram_tpc_only(k_use, vk_use, tile_s, n_t, guid, name.encode())
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 10)(_data_ptr(s_tile), _data_ptr(sum_tile), _data_ptr(max_tile), 0, 0, 0, 0, 0, 0, 0)
        for _ in range(3): assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), 1) == 0
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), 1); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        # Scale to full 24*Q*(8704) total elements (so K=4608 is scaled by (8704/4608) to show 2-block combined equiv!)
        equiv_1blk = med * (H * Q) / (n_t * tile_s)
        equiv_fullK = equiv_1blk * (K / k_use)
        max_err = (max_tile.cpu() - s_tile[:, :vk_use].cpu().float().amax(dim=-1)).abs().max().item()
        print(f"  {name:16s} (ws={ws_b:5d}): {med:6.3f} ms | 1blk_equiv={equiv_1blk:5.3f} ms | full_K8704_equiv={equiv_fullK:5.3f} ms/L (max_err={max_err:.4f})", flush=True)
        lib.r_destroy(pl)

    # PART 2: Full 24-head RMW Attention (1blk vs 2blk!)
    inv_stride_elems = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    sum1 = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    max1 = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    sum2 = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    max2 = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    o1 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    o2 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")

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

    with torch.inference_mode():
        refs = {}
        for hi in (0, 11, 23):
            s_ref = torch.matmul(q_base[hi, :960].float(), k_bf128[hi, :Q].float().T)
            p_ref = torch.softmax(s_ref, dim=-1)
            refs[hi] = torch.matmul(p_ref, v_fp8_lin[hi, :Q].float()).cpu()

    print(f"\n=== PART 2: 1-Block vs 2-Block Flash-RMW (Q={Q}, K1={K1}, K2={K2}, d=128 vs P0=4.612 ms/L!) ===", flush=True)
    for name, tile, gh, p_mode, qka, guid, acc_mode in [
        ("1blk_p1_u16_t480_psec",   480, 6, 1, 1, b"p10_p1_u16", "u16"),
        ("1blk_p1_u8_t480_psec",    480, 6, 1, 1, b"p10_p1_u8",  "u8"),
        ("1blk_p1_u8_t480_noqka",   480, 6, 1, 0, b"p10_p1_u8",  "u8"),
        ("1blk_p1_u8_t320_nov",     320, 4, 0, 1, b"p10_p1_u8",  "u8"),
    ]:
        pl = lib.build_rmw_1blk(Q, K, Q, 128, gh, tile, 2, p_mode, qka, guid, name.encode())
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_u8 if acc_mode == "u8" else q_u16
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 10)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(v_fp8_perm), _data_ptr(o1), _data_ptr(sum1), _data_ptr(max1), 0, 0, 0, 0)
        assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H) == 0
        torch.hpu.synchronize()
        errs = [f"h{hi}={100.0 * float((o1[hi,:960].cpu().float()/sum1[hi,:960].cpu().unsqueeze(-1) - refs[hi]).pow(2).mean().sqrt() / refs[hi].pow(2).mean().sqrt()):.2f}%" for hi in (0, 11, 23)]
        for _ in range(3): lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:26s} (ws={ws_b:9d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms) | {' '.join(errs)}", flush=True)
        lib.r_destroy(pl)

    for name, tile, gh, slots, qka, guid, acc_mode in [
        ("2blk_tr_u16_t576_g4",     576, 4, 2, 1, b"p10_tr_u16", "u16"),
        ("2blk_tr_u8_t576_g4",      576, 4, 2, 1, b"p10_tr_u8",  "u8"),
        ("2blk_tr_u8_t576_g6",      576, 6, 2, 1, b"p10_tr_u8",  "u8"),
        ("2blk_tr_u8_t576_noqka",   576, 4, 2, 0, b"p10_tr_u8",  "u8"),
        ("2blk_tr_u16_t600_g4",     600, 4, 2, 1, b"p10_tr_u16", "u16"),
        ("2blk_tr_u8_t600_g4",      600, 4, 2, 1, b"p10_tr_u8",  "u8"),
        ("2blk_tr_u8_t384_s3",      384, 4, 3, 1, b"p10_tr_u8",  "u8"),
        ("2blk_p1_u8_t576_g4",      576, 4, 2, 1, b"p10_p1_u8",  "u8"),
    ]:
        pl = lib.build_rmw_2blk(Q, K1, K2, Q, 128, gh, tile, slots, qka, guid, name.encode())
        if not pl:
            print(f"  {name:26s}: COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_u8 if acc_mode == "u8" else q_u16
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 10)(
            _data_ptr(qt), _data_ptr(k_bf128), _data_ptr(v_fp8_perm),
            _data_ptr(o1), _data_ptr(o2), _data_ptr(sum1), _data_ptr(max1), _data_ptr(sum2), _data_ptr(max2), 0
        )
        assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H) == 0
        torch.hpu.synchronize()
        div_c = 128.0 if acc_mode == "u16" else 8.0
        errs = []
        for hi in (0, 11, 23):
            m_a = max1[hi, :960].cpu(); m_b = max2[hi, :960].cpu()
            m_hi = torch.maximum(m_a, m_b)
            w1 = torch.exp2((m_a - m_hi) / div_c).unsqueeze(-1)
            w2 = torch.exp2((m_b - m_hi) / div_c).unsqueeze(-1)
            s1 = sum1[hi, :960].cpu().unsqueeze(-1); s2 = sum2[hi, :960].cpu().unsqueeze(-1)
            oa = (w1 * o1[hi, :960].cpu().float() + w2 * o2[hi, :960].cpu().float()) / (w1 * s1 + w2 * s2)
            er = 100.0 * float((oa - refs[hi]).pow(2).mean().sqrt() / refs[hi].pow(2).mean().sqrt())
            errs.append(f"h{hi}={er:.2f}%")
        for _ in range(3): lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:26s} (ws={ws_b:9d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms) | {' '.join(errs)}", flush=True)
        lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        run_child(Path(os.environ["P1_S10_DIR"]))
    else:
        build_and_exec()
