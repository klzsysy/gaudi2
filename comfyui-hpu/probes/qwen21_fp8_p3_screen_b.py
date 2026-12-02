"""Phase-3 Screen B: Targeted follow-up on Gaudi2 to isolate every net winner.

1. ExpMax:
   - A0: baseline comfy_qwen_expmax_fp8 (16K VLM <=8704, u16)
   - A1_23K: u16 + 23K VLM (row_vlm[92], covers <=12288 = ALL 1MP..5MP!)
   - A2_23K: u8_add + 23K VLM (12 VPU ops/512)
   - A2b_sub119: u8_sub119 (d=m-x -> cvt_u8 -> u8_sub_sat(119, du) -> cvt_f8_to_bf16 sum,
                 14 VPU ops/512, ZERO BF16 ULP loss at peak, ZERO NaN risk!) + 23K VLM
   - Also tests 3MP 1-block (kb_pad=13824, 27K VLM row_vlm[108]) vs 3MP 2-block!
2. QK+RoPE (fixing Screen A's 128-strip wave quantization + st<32 imbalance):
   - Q0: baseline comfy_qwen_qk_rope_fp8 (96 tiles = 32h x 3ch, sequential rsqrt)
   - Q1: 96 tiles (32h x 3ch) + 4-way interleaved SUM64_QUAD & RSQRT_QUAD_2N (exact same layout!)
   - Q2: 96 balanced strips (exact 4 waves, balanced pk/pad, 64-row pe_cs VLM cache for all 32h, QUAD)
   - Q3: 96 tiles (16 head-pairs x 6ch, 2x less pe_cs loads, 0 VLM, 4-way QUAD)
   Tested BOTH isolated AND inside full compiled pre_fn!
3. Isolated fp8_gemm_v2 (scaled vs None,None) + isolated/fused silu_mul_quant_24k (dequant vs raw):
   - Isolates why F1 won -4.8ms at 2MP but lost +18.3ms at 4MP, and why F2 lost +17.7ms!
"""
import ctypes as C
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PT_HPU_LAZY_MODE"] = "0"
COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI-Gaudi"))
sys.path.insert(0, str(COMFY_ROOT))
SCRATCH = Path("/tmp/qwen21_fp8_p3_screen_b")
SCRATCH.mkdir(parents=True, exist_ok=True)


def make_exp_c(mode, vlm_vecs):
    # mode: "u16", "u8_add", "u8_sub119"
    if mode == "u16":
        body = r"""
#define EXP_STEP4(INC_P) do { \
    bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0); \
    bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0); \
    bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0); \
    bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0); \
    ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0); \
    ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0); \
    ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0); \
    ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0); \
    bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0); \
    bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0); \
    bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0); \
    bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0); \
    acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0); \
    acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0); \
    acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0); \
    acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0); \
    v_f8_st_tnsr(p0, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
    v_f8_st_tnsr(p1, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
    if (INC_P) { p0[0] += 512; p1[0] += 512; } \
} while (0)
#define ROW_PREP() float64 m_ln = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * 0.00541521235f;
"""
    elif mode == "u8_add":
        body = r"""
#define EXP_STEP4(INC_P) do { \
    bfloat128 u0 = v_bf16_add_b(x0, bb, 0, x0, 1, 0); \
    bfloat128 u1 = v_bf16_add_b(x1, bb, 0, x1, 1, 0); \
    bfloat128 u2 = v_bf16_add_b(x2, bb, 0, x2, 1, 0); \
    bfloat128 u3 = v_bf16_add_b(x3, bb, 0, x3, 1, 0); \
    uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u0, u1}, SW_RHNE); \
    uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u2, u3}, SW_RHNE); \
    minifloat256 pf0 = *(const minifloat256*)&pu0; \
    minifloat256 pf1 = *(const minifloat256*)&pu1; \
    v_f8_st_tnsr(p0, p_out, pf0); \
    v_f8_st_tnsr(p1, p_out, pf1); \
    bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0); \
    bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1); \
    acc0 = v_bf16_add_b(acc0, bp0.v1, 0, acc0, 1, 0); \
    acc1 = v_bf16_add_b(acc1, bp0.v2, 0, acc1, 1, 0); \
    acc2 = v_bf16_add_b(acc2, bp1.v1, 0, acc2, 1, 0); \
    acc3 = v_bf16_add_b(acc3, bp1.v2, 0, acc3, 1, 0); \
    if (INC_P) { p0[0] += 512; p1[0] += 512; } \
} while (0)
#define ROW_PREP() \
    float64 mf_ = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1; \
    float64 br_ = (float64)118.9057f - mf_; \
    float64 bsafe_ = br_ - v_f32_abs_b(br_, 0, br_, 1, 0) * (float64)0.004f; \
    bfloat128 bb = v_convert_f32_to_bf16_all_b((float128){bsafe_, bsafe_}, SW_RHNE, (bfloat128){0}, 1, 0); \
    float64 m_ln = ((float64)118.9057f - v_convert_bf16_to_f32_all_b(bb, 0, (float128){0}, 1, 0).v1) * (float64)0.08664339757f;
"""
    else:  # u8_sub119
        body = r"""
#define EXP_STEP4(INC_P) do { \
    bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0); \
    bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0); \
    bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0); \
    bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0); \
    uchar256 du0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){d0, d1}, SW_RHNE); \
    uchar256 du1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){d2, d3}, SW_RHNE); \
    uchar256 pu0 = v_u8_sub_b(c_119, du0, SW_SAT, du0, 1, 0); \
    uchar256 pu1 = v_u8_sub_b(c_119, du1, SW_SAT, du1, 1, 0); \
    minifloat256 pf0 = *(const minifloat256*)&pu0; \
    minifloat256 pf1 = *(const minifloat256*)&pu1; \
    v_f8_st_tnsr(p0, p_out, pf0); \
    v_f8_st_tnsr(p1, p_out, pf1); \
    bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0); \
    bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1); \
    acc0 = v_bf16_add_b(acc0, bp0.v1, 0, acc0, 1, 0); \
    acc1 = v_bf16_add_b(acc1, bp0.v2, 0, acc1, 1, 0); \
    acc2 = v_bf16_add_b(acc2, bp1.v1, 0, acc2, 1, 0); \
    acc3 = v_bf16_add_b(acc3, bp1.v2, 0, acc3, 1, 0); \
    if (INC_P) { p0[0] += 512; p1[0] += 512; } \
} while (0)
#define ROW_PREP() float64 m_ln = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * 0.08664339757f;
"""
    return body + f"""
void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {{
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 row_vlm[{vlm_vecs}];
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const uchar256 c_119 = (uchar256)(unsigned char)119;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int loop_end = (body_v - 8) & ~7;
    const int odd4 = body_v & 4;
    const int rem512 = valid_keys - n_body;
    const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){{0}}, 1, 0);
    const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){{0}}, 1, 0);
    const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){{0}}, 1, 0);
    const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){{0}}, 1, 0);

    bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
    int5 c0 = {{0, r0, 0, 0, 0}}, c1 = {{128, r0, 0, 0, 0}}, c2 = {{256, r0, 0, 0, 0}}, c3 = {{384, r0, 0, 0, 0}};
    for (int vi = 0; vi < body_v; vi += 4) {{
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
        m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
    }}
    bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
    bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
    bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
    bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
    m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
    m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
    bfloat128 m_cur = v_bf16_reduce_nolut_max(
        v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0));

    for (int r = r0; r < r1 - 1; ++r) {{
        ROW_PREP()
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
        for (int vi = 0; vi < loop_end; vi += 8) {{
            {{
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP_STEP4(1);
            }}
            {{
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP_STEP4(1);
            }}
        }}
        int vi = loop_end;
        if (odd4) {{
            {{
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP_STEP4(1);
            }}
            {{
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXP_STEP4(1);
            }}
            {{
                bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                EXP_STEP4(1);
            }}
            {{ bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP_STEP4(0); }}
            t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
        }} else {{
            {{
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXP_STEP4(1);
            }}
            {{
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                EXP_STEP4(1);
            }}
            {{ bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP_STEP4(0); }}
            t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        }}
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){{0}}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){{0}}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(
            v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                        v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){{r, 0, 0, 0, 0}}, sum_out, tot, 0, 0);
        v_f32_st_tnsr_partial((int5){{r, 0, 0, 0, 0}}, max_out, m_ln, 0, 0);
        m_cur = v_bf16_reduce_nolut_max(
            v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
    }}
    const int rl = r1 - 1;
    ROW_PREP()
    bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
    int5 p0 = {{0, rl, 0, 0, 0}}, p1 = {{256, rl, 0, 0, 0}};
    for (int vi = 0; vi < body_v; vi += 4) {{
        bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
        EXP_STEP4(1);
    }}
    {{ bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP_STEP4(0); }}
    float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){{0}}, 1, 0);
    float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){{0}}, 1, 0);
    float64 tot = v_f32_reduce_nolut_add(
        v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                    v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
    v_f32_st_tnsr_partial((int5){{rl, 0, 0, 0, 0}}, sum_out, tot, 0, 0);
    v_f32_st_tnsr_partial((int5){{rl, 0, 0, 0, 0}}, max_out, m_ln, 0, 0);
}}
"""


QUAD_MACROS = r"""
#define SUM64_QUAD(X0, X1, X2, X3) do { \
    const int all_ = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3; \
    const int grp_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | \
                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN; \
    (X0) = v_f32_add_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, all_, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, all_, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, all_, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, all_, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_mov_group_b((X0), 0xffffffff, grp_, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_mov_group_b((X1), 0xffffffff, grp_, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_mov_group_b((X2), 0xffffffff, grp_, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_mov_group_b((X3), 0xffffffff, grp_, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf4, 0, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf4, 0, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf4, 0, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf4, 0, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf2, 0, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf2, 0, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf2, 0, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf2, 0, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf1, 0, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf1, 0, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf1, 0, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf1, 0, (X3), 1, 0), 0, (X3), 1, 0); \
} while (0)
#define RSQRT_QUAD_2N(Y0, Y1, Y2, Y3, X0, X1, X2, X3) do { \
    const float64 h0_ = (X0) * 0.5f, h1_ = (X1) * 0.5f, h2_ = (X2) * 0.5f, h3_ = (X3) * 0.5f; \
    (Y0) = rsqrt_quake_f32(X0); (Y1) = rsqrt_quake_f32(X1); (Y2) = rsqrt_quake_f32(X2); (Y3) = rsqrt_quake_f32(X3); \
    (Y0) = (Y0) * (1.5f - h0_ * (Y0) * (Y0)); (Y1) = (Y1) * (1.5f - h1_ * (Y1) * (Y1)); \
    (Y2) = (Y2) * (1.5f - h2_ * (Y2) * (Y2)); (Y3) = (Y3) * (1.5f - h3_ * (Y3) * (Y3)); \
    (Y0) = (Y0) * (1.5f - h0_ * (Y0) * (Y0)); (Y1) = (Y1) * (1.5f - h1_ * (Y1) * (Y1)); \
    (Y2) = (Y2) * (1.5f - h2_ * (Y2) * (Y2)); (Y3) = (Y3) * (1.5f - h3_ * (Y3) * (Y3)); \
} while (0)
"""

# Q1: Exact same 96 tiles (32h x 3ch) as baseline, ONLY upgrading inner loop to 4-way interleaved SUM64_QUAD + RSQRT_QUAD_2N
QK_Q1_C = QUAD_MACROS + r"""
void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int chunks, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0], t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4_u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2_u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1_u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 shuf4 = *(const uchar256*)&c4_u, shuf2 = *(const uchar256*)&c2_u, shuf1 = *(const uchar256*)&c1_u;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    const float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale, kw0 = kwf.v1, kw1 = kwf.v2;

    const int q_per_ch = ((Q + chunks - 1) / chunks + 1) & ~1;
    const int p_per_ch = (P + chunks - 1) / chunks;
    const int kv_len = P + Q, pad_len = k_pad - kv_len, pad_per_ch = (pad_len + chunks - 1) / chunks;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks, ch = tid - h * chunks, col = h * 128;
        const int p0 = ch * p_per_ch; int p1 = p0 + p_per_ch; if (p1 > P) p1 = P;
        int p = p0;
        for (; p + 1 < p1; p += 2) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk);
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
            v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, b);
        }
        if (p < p1) v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));

        const int r0 = ch * q_per_ch; int r1 = r0 + q_per_ch; if (r1 > Q) r1 = Q;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
            float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);

            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 qB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float128 kB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);

            float64 sqA = v_f32_mac_b(qA.v2, qA.v2, qA.v1 * qA.v1, 0, 1, 0);
            float64 sqB = v_f32_mac_b(qB.v2, qB.v2, qB.v1 * qB.v1, 0, 1, 0);
            float64 skA = v_f32_mac_b(kA.v2, kA.v2, kA.v1 * kA.v1, 0, 1, 0);
            float64 skB = v_f32_mac_b(kB.v2, kB.v2, kB.v1 * kB.v1, 0, 1, 0);
            SUM64_QUAD(sqA, sqB, skA, skB);
            sqA = v_f32_mac_b(sqA, (float64)inv_128, (float64)eps, 0, 1, 0);
            sqB = v_f32_mac_b(sqB, (float64)inv_128, (float64)eps, 0, 1, 0);
            skA = v_f32_mac_b(skA, (float64)inv_128, (float64)eps, 0, 1, 0);
            skB = v_f32_mac_b(skB, (float64)inv_128, (float64)eps, 0, 1, 0);
            float64 qrA, qrB, krA, krB;
            RSQRT_QUAD_2N(qrA, qrB, krA, krB, sqA, sqB, skA, skB);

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
        }
        if (r < r1) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 sqA = v_f32_mac_b(qA.v2, qA.v2, qA.v1 * qA.v1, 0, 1, 0);
            float64 skA = v_f32_mac_b(kA.v2, kA.v2, kA.v1 * kA.v1, 0, 1, 0);
            float64 d0 = sqA, d1 = skA;
            SUM64_QUAD(sqA, skA, d0, d1);
            sqA = v_f32_mac_b(sqA, (float64)inv_128, (float64)eps, 0, 1, 0);
            skA = v_f32_mac_b(skA, (float64)inv_128, (float64)eps, 0, 1, 0);
            float64 qrA, krA, u0, u1;
            RSQRT_QUAD_2N(qrA, krA, u0, u1, sqA, skA, sqA, skA);
            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
        }
        if (pad_len > 0) {
            const int z0 = kv_len + ch * pad_per_ch; int z1 = z0 + pad_per_ch; if (z1 > k_pad) z1 = k_pad;
            for (int z = z0; z < z1; ++z) v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
        }
    }
}
"""

# Q2: 96 balanced tiles (exact 4 waves on 24 cores!), balanced pk+pad, 64-row pe_cs VLM cache across all 32 heads, 4-way QUAD
QK_Q2_C = QUAD_MACROS + r"""
void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int chunks, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;  // 96 = 4 exact waves
    const int t0 = begin[0], t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    float64 cos_vlm[64], sin_vlm[64];
    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4_u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2_u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1_u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 shuf4 = *(const uchar256*)&c4_u, shuf2 = *(const uchar256*)&c2_u, shuf1 = *(const uchar256*)&c1_u;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    const float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale, kw0 = kwf.v1, kw1 = kwf.v2;

    const int p_per_ch = (P + chunks - 1) / chunks;
    const int kv_len = P + Q, pad_len = k_pad - kv_len, pad_per_ch = (pad_len + chunks - 1) / chunks;
    const int q_per_tile = (Q + total_tiles - 1) / total_tiles;

    for (int tid = t0; tid < t1; ++tid) {
        // Balanced pk + pad across all 96 tiles!
        const int hp = tid / chunks, ch = tid - hp * chunks;
        const int p0 = ch * p_per_ch; int p1 = p0 + p_per_ch; if (p1 > P) p1 = P;
        int p = p0;
        for (; p + 1 < p1; p += 2) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, hp, p, 0, 0}, pk);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, hp, p + 1, 0, 0}, pk);
            v_bf16_st_tnsr((int5){0, p, hp, 0, 0}, kh_out, a);
            v_bf16_st_tnsr((int5){0, p + 1, hp, 0, 0}, kh_out, b);
        }
        if (p < p1) v_bf16_st_tnsr((int5){0, p, hp, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, hp, p, 0, 0}, pk));
        if (pad_len > 0) {
            const int z0 = kv_len + ch * pad_per_ch; int z1 = z0 + pad_per_ch; if (z1 > k_pad) z1 = k_pad;
            for (int z = z0; z < z1; ++z) v_bf16_st_tnsr((int5){0, z, hp, 0, 0}, kh_out, zero_bf);
        }

        // Balanced target Q/K strip in sub-strips of <=64 rows with pe_cs VLM cache across all 32 heads!
        const int qr0 = tid * q_per_tile;
        int qr1 = qr0 + q_per_tile; if (qr1 > Q) qr1 = Q;
        for (int sb = qr0; sb < qr1; sb += 64) {
            int r_lim = qr1 - sb; if (r_lim > 64) r_lim = 64;
            for (int k = 0; k < r_lim; ++k) {
                cos_vlm[k] = v_f32_ld_tnsr_b((int5){0, sb + k, 0, 0, 0}, pe_cs);
                sin_vlm[k] = v_f32_ld_tnsr_b((int5){64, sb + k, 0, 0, 0}, pe_cs);
            }
            for (int h = 0; h < 32; h += 2) {
                const int col0 = h * 128, col1 = col0 + 128;
                for (int k = 0; k < r_lim; ++k) {
                    const int r = sb + k;
                    float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
                    float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
                    float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
                    float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
                    float64 sq0 = v_f32_mac_b(q0.v2, q0.v2, q0.v1 * q0.v1, 0, 1, 0);
                    float64 sk0 = v_f32_mac_b(k0.v2, k0.v2, k0.v1 * k0.v1, 0, 1, 0);
                    float64 sq1 = v_f32_mac_b(q1.v2, q1.v2, q1.v1 * q1.v1, 0, 1, 0);
                    float64 sk1 = v_f32_mac_b(k1.v2, k1.v2, k1.v1 * k1.v1, 0, 1, 0);
                    SUM64_QUAD(sq0, sk0, sq1, sk1);
                    sq0 = v_f32_mac_b(sq0, (float64)inv_128, (float64)eps, 0, 1, 0);
                    sk0 = v_f32_mac_b(sk0, (float64)inv_128, (float64)eps, 0, 1, 0);
                    sq1 = v_f32_mac_b(sq1, (float64)inv_128, (float64)eps, 0, 1, 0);
                    sk1 = v_f32_mac_b(sk1, (float64)inv_128, (float64)eps, 0, 1, 0);
                    float64 iq0, ik0, iq1, ik1;
                    RSQRT_QUAD_2N(iq0, ik0, iq1, ik1, sq0, sk0, sq1, sk1);
                    const float64 c = cos_vlm[k], s = sin_vlm[k];
                    float64 qa0 = q0.v1 * iq0 * qw0, qb0 = q0.v2 * iq0 * qw1;
                    float64 ka0 = k0.v1 * ik0 * kw0, kb0 = k0.v2 * ik0 * kw1;
                    float64 qa1 = q1.v1 * iq1 * qw0, qb1 = q1.v2 * iq1 * qw1;
                    float64 ka1 = k1.v1 * ik1 * kw0, kb1 = k1.v2 * ik1 * kw1;
                    v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                        v_convert_f32_to_bf16_all_b((float128){qa0 * c - qb0 * s, qb0 * c + qa0 * s}, SW_RHNE, zero_bf, 1, 0));
                    v_bf16_st_tnsr((int5){0, r, h + 1, 0, 0}, qh_out,
                        v_convert_f32_to_bf16_all_b((float128){qa1 * c - qb1 * s, qb1 * c + qa1 * s}, SW_RHNE, zero_bf, 1, 0));
                    v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                        v_convert_f32_to_bf16_all_b((float128){ka0 * c - kb0 * s, kb0 * c + ka0 * s}, SW_RHNE, zero_bf, 1, 0));
                    v_bf16_st_tnsr((int5){0, P + r, h + 1, 0, 0}, kh_out,
                        v_convert_f32_to_bf16_all_b((float128){ka1 * c - kb1 * s, kb1 * c + ka1 * s}, SW_RHNE, zero_bf, 1, 0));
                }
            }
        }
    }
}
"""

# Q3: 96 tiles = 16 head-pairs x 6 chunks, 0 VLM, 2x fewer pe_cs loads, 4-way QUAD, 100% balanced!
QK_Q3_C = QUAD_MACROS + r"""
void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int chunks, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int chunks2 = chunks * 2;  // 6 chunks x 16 pairs = 96 tiles!
    const int total_tiles = 16 * chunks2;
    const int t0 = begin[0], t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4_u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2_u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1_u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 shuf4 = *(const uchar256*)&c4_u, shuf2 = *(const uchar256*)&c2_u, shuf1 = *(const uchar256*)&c1_u;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    const float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale, kw0 = kwf.v1, kw1 = kwf.v2;

    const int q_per_ch = (Q + chunks2 - 1) / chunks2;
    const int p_per_ch = (P + chunks2 - 1) / chunks2;
    const int kv_len = P + Q, pad_len = k_pad - kv_len, pad_per_ch = (pad_len + chunks2 - 1) / chunks2;

    for (int tid = t0; tid < t1; ++tid) {
        const int hp = tid / chunks2, ch = tid - hp * chunks2;
        const int h = hp * 2, col0 = h * 128, col1 = col0 + 128;

        const int p0 = ch * p_per_ch; int p1 = p0 + p_per_ch; if (p1 > P) p1 = P;
        for (int p = p0; p < p1; ++p) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h + 1, p, 0, 0}, pk);
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
            v_bf16_st_tnsr((int5){0, p, h + 1, 0, 0}, kh_out, b);
        }

        const int r0 = ch * q_per_ch; int r1 = r0 + q_per_ch; if (r1 > Q) r1 = Q;
        for (int r = r0; r < r1; ++r) {
            const float64 c = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            const float64 s = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 sq0 = v_f32_mac_b(q0.v2, q0.v2, q0.v1 * q0.v1, 0, 1, 0);
            float64 sk0 = v_f32_mac_b(k0.v2, k0.v2, k0.v1 * k0.v1, 0, 1, 0);
            float64 sq1 = v_f32_mac_b(q1.v2, q1.v2, q1.v1 * q1.v1, 0, 1, 0);
            float64 sk1 = v_f32_mac_b(k1.v2, k1.v2, k1.v1 * k1.v1, 0, 1, 0);
            SUM64_QUAD(sq0, sk0, sq1, sk1);
            sq0 = v_f32_mac_b(sq0, (float64)inv_128, (float64)eps, 0, 1, 0);
            sk0 = v_f32_mac_b(sk0, (float64)inv_128, (float64)eps, 0, 1, 0);
            sq1 = v_f32_mac_b(sq1, (float64)inv_128, (float64)eps, 0, 1, 0);
            sk1 = v_f32_mac_b(sk1, (float64)inv_128, (float64)eps, 0, 1, 0);
            float64 iq0, ik0, iq1, ik1;
            RSQRT_QUAD_2N(iq0, ik0, iq1, ik1, sq0, sk0, sq1, sk1);
            float64 qa0 = q0.v1 * iq0 * qw0, qb0 = q0.v2 * iq0 * qw1;
            float64 ka0 = k0.v1 * ik0 * kw0, kb0 = k0.v2 * ik0 * kw1;
            float64 qa1 = q1.v1 * iq1 * qw0, qb1 = q1.v2 * iq1 * qw1;
            float64 ka1 = k1.v1 * ik1 * kw0, kb1 = k1.v2 * ik1 * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qa0 * c - qb0 * s, qb0 * c + qa0 * s}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h + 1, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qa1 * c - qb1 * s, qb1 * c + qa1 * s}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){ka0 * c - kb0 * s, kb0 * c + ka0 * s}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h + 1, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){ka1 * c - kb1 * s, kb1 * c + ka1 * s}, SW_RHNE, zero_bf, 1, 0));
        }

        if (pad_len > 0) {
            const int z0 = kv_len + ch * pad_per_ch; int z1 = z0 + pad_per_ch; if (z1 > k_pad) z1 = k_pad;
            for (int z = z0; z < z1; ++z) {
                v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
                v_bf16_st_tnsr((int5){0, z, h + 1, 0, 0}, kh_out, zero_bf);
            }
        }
    }
}
"""

# Dequantized 128-lane BF16 0-LUT 4-way interleaved silu_mul_quant (24 KiB VLM, ZERO alpha mul, ZERO LUT!)
SILU_DEQ_24K_C = r"""
static inline float64 fast_rcp_f32(float64 x) {
    int64 yi = (int64)0x7EF311C2 - *(const int64*)&x;
    float64 y = *(const float64*)&yi;
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    return y;
}
#define SILU4_STEP(TIDX, M0, M1, M2, M3) do { \
    const int c0_ = (TIDX) * 128, c1_ = ((TIDX) + 1) * 128, c2_ = ((TIDX) + 2) * 128, c3_ = ((TIDX) + 3) * 128; \
    const bfloat128 g0_ = v_bf16_ld_tnsr_b((int5){c0_, row, 0, 0, 0}, gu_in); \
    const bfloat128 g1_ = v_bf16_ld_tnsr_b((int5){c1_, row, 0, 0, 0}, gu_in); \
    const bfloat128 g2_ = v_bf16_ld_tnsr_b((int5){c2_, row, 0, 0, 0}, gu_in); \
    const bfloat128 g3_ = v_bf16_ld_tnsr_b((int5){c3_, row, 0, 0, 0}, gu_in); \
    const bfloat128 u0_ = v_bf16_ld_tnsr_b((int5){c0_ + width, row, 0, 0, 0}, gu_in); \
    const bfloat128 u1_ = v_bf16_ld_tnsr_b((int5){c1_ + width, row, 0, 0, 0}, gu_in); \
    const bfloat128 u2_ = v_bf16_ld_tnsr_b((int5){c2_ + width, row, 0, 0, 0}, gu_in); \
    const bfloat128 u3_ = v_bf16_ld_tnsr_b((int5){c3_ + width, row, 0, 0, 0}, gu_in); \
    const bfloat128 xc0_ = v_bf16_min_b(v_bf16_max_b(g0_, (bfloat)-80.0f, 0, g0_, 1, 0), (bfloat)80.0f, 0, g0_, 1, 0); \
    const bfloat128 xc1_ = v_bf16_min_b(v_bf16_max_b(g1_, (bfloat)-80.0f, 0, g1_, 1, 0), (bfloat)80.0f, 0, g1_, 1, 0); \
    const bfloat128 xc2_ = v_bf16_min_b(v_bf16_max_b(g2_, (bfloat)-80.0f, 0, g2_, 1, 0), (bfloat)80.0f, 0, g2_, 1, 0); \
    const bfloat128 xc3_ = v_bf16_min_b(v_bf16_max_b(g3_, (bfloat)-80.0f, 0, g3_, 1, 0), (bfloat)80.0f, 0, g3_, 1, 0); \
    const bfloat128 t0_ = xc0_ * (bfloat)-1.44269504f, t1_ = xc1_ * (bfloat)-1.44269504f; \
    const bfloat128 t2_ = xc2_ * (bfloat)-1.44269504f, t3_ = xc3_ * (bfloat)-1.44269504f; \
    const short128 n0_ = v_convert_bf16_to_i16_b(t0_, SW_RHNE, (short128){0}, 1, 0); \
    const short128 n1_ = v_convert_bf16_to_i16_b(t1_, SW_RHNE, (short128){0}, 1, 0); \
    const short128 n2_ = v_convert_bf16_to_i16_b(t2_, SW_RHNE, (short128){0}, 1, 0); \
    const short128 n3_ = v_convert_bf16_to_i16_b(t3_, SW_RHNE, (short128){0}, 1, 0); \
    const bfloat128 f0_ = t0_ - v_convert_i16_to_bf16_b(n0_, 0, (bfloat128){0}, 1, 0); \
    const bfloat128 f1_ = t1_ - v_convert_i16_to_bf16_b(n1_, 0, (bfloat128){0}, 1, 0); \
    const bfloat128 f2_ = t2_ - v_convert_i16_to_bf16_b(n2_, 0, (bfloat128){0}, 1, 0); \
    const bfloat128 f3_ = t3_ - v_convert_i16_to_bf16_b(n3_, 0, (bfloat128){0}, 1, 0); \
    bfloat128 p0_ = v_bf16_mac_b((bfloat128)(bfloat)0.2402265f, f0_, (bfloat128)(bfloat)0.6931472f, 0, 1, 0); \
    bfloat128 p1_ = v_bf16_mac_b((bfloat128)(bfloat)0.2402265f, f1_, (bfloat128)(bfloat)0.6931472f, 0, 1, 0); \
    bfloat128 p2_ = v_bf16_mac_b((bfloat128)(bfloat)0.2402265f, f2_, (bfloat128)(bfloat)0.6931472f, 0, 1, 0); \
    bfloat128 p3_ = v_bf16_mac_b((bfloat128)(bfloat)0.2402265f, f3_, (bfloat128)(bfloat)0.6931472f, 0, 1, 0); \
    p0_ = v_bf16_mac_b(p0_, f0_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    p1_ = v_bf16_mac_b(p1_, f1_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    p2_ = v_bf16_mac_b(p2_, f2_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    p3_ = v_bf16_mac_b(p3_, f3_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    const short128 b0_ = (n0_ + (short128)127) << 7, b1_ = (n1_ + (short128)127) << 7; \
    const short128 b2_ = (n2_ + (short128)127) << 7, b3_ = (n3_ + (short128)127) << 7; \
    const bfloat128 d0_ = v_bf16_mac_b(p0_, *(const bfloat128*)&b0_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    const bfloat128 d1_ = v_bf16_mac_b(p1_, *(const bfloat128*)&b1_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    const bfloat128 d2_ = v_bf16_mac_b(p2_, *(const bfloat128*)&b2_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    const bfloat128 d3_ = v_bf16_mac_b(p3_, *(const bfloat128*)&b3_, (bfloat128)(bfloat)1.0f, 0, 1, 0); \
    const short128 ri0_ = (short128)0x7ef3 - *(const short128*)&d0_; \
    const short128 ri1_ = (short128)0x7ef3 - *(const short128*)&d1_; \
    const short128 ri2_ = (short128)0x7ef3 - *(const short128*)&d2_; \
    const short128 ri3_ = (short128)0x7ef3 - *(const short128*)&d3_; \
    bfloat128 r0_ = *(const bfloat128*)&ri0_, r1_ = *(const bfloat128*)&ri1_; \
    bfloat128 r2_ = *(const bfloat128*)&ri2_, r3_ = *(const bfloat128*)&ri3_; \
    r0_ = r0_ * ((bfloat128)(bfloat)2.0f - d0_ * r0_); r1_ = r1_ * ((bfloat128)(bfloat)2.0f - d1_ * r1_); \
    r2_ = r2_ * ((bfloat128)(bfloat)2.0f - d2_ * r2_); r3_ = r3_ * ((bfloat128)(bfloat)2.0f - d3_ * r3_); \
    r0_ = r0_ * ((bfloat128)(bfloat)2.0f - d0_ * r0_); r1_ = r1_ * ((bfloat128)(bfloat)2.0f - d1_ * r1_); \
    r2_ = r2_ * ((bfloat128)(bfloat)2.0f - d2_ * r2_); r3_ = r3_ * ((bfloat128)(bfloat)2.0f - d3_ * r3_); \
    const bfloat128 v0_ = (g0_ * r0_) * u0_, v1_ = (g1_ * r1_) * u1_; \
    const bfloat128 v2_ = (g2_ * r2_) * u2_, v3_ = (g3_ * r3_) * u3_; \
    activated[(TIDX)] = v0_; activated[(TIDX) + 1] = v1_; activated[(TIDX) + 2] = v2_; activated[(TIDX) + 3] = v3_; \
    (M0) = v_bf16_max_b((M0), v_bf16_abs_b(v0_, 0, v0_, 1, 0), 0, (M0), 1, 0); \
    (M1) = v_bf16_max_b((M1), v_bf16_abs_b(v1_, 0, v1_, 1, 0), 0, (M1), 1, 0); \
    (M2) = v_bf16_max_b((M2), v_bf16_abs_b(v2_, 0, v2_, 1, 0), 0, (M2), 1, 0); \
    (M3) = v_bf16_max_b((M3), v_bf16_abs_b(v3_, 0, v3_, 1, 0), 0, (M3), 1, 0); \
} while (0)

void main(tensor gu_in, tensor out_q, tensor out_scale, int width, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 activated[96];
    const int tiles = width >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int row = r0; row < r1; ++row) {
        bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f, m2 = (bfloat128)0.0f, m3 = (bfloat128)0.0f;
        for (int t = 0; t < tiles; t += 4) SILU4_STEP(t, m0, m1, m2, m3);
        bfloat128 mb = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        float128 mf = v_convert_bf16_to_f32_all_b(mb, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = fast_rcp_f32(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int t = 0; t < tiles; t += 4) {
            bfloat128 s0 = activated[t] * inv_b, s1 = activated[t + 1] * inv_b;
            bfloat128 s2 = activated[t + 2] * inv_b, s3 = activated[t + 3] * inv_b;
            v_f8_st_tnsr((int5){t * 128, row, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){s0, s1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
            v_f8_st_tnsr((int5){(t + 2) * 128, row, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){s2, s3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
        }
    }
}
"""

GLUE_B = r"""
#include <cstdint>
#include <cstring>
#include <tpc_kernel_lib_interface.h>
using namespace tpc_lib_api;

extern "C" {
extern const unsigned char exp_u16_23k_start[], exp_u16_23k_end[];
extern const unsigned char exp_u8_add_23k_start[], exp_u8_add_23k_end[];
extern const unsigned char exp_u8_sub119_23k_start[], exp_u8_sub119_23k_end[];
extern const unsigned char exp_u8_sub119_27k_start[], exp_u8_sub119_27k_end[];
extern const unsigned char qk_q1_start[], qk_q1_end[];
extern const unsigned char qk_q2_start[], qk_q2_end[];
extern const unsigned char qk_q3_start[], qk_q3_end[];
extern const unsigned char silu_deq_start[], silu_deq_end[];
}
struct ExpP { int32_t valid_keys; };
struct QkP { int32_t chunks; float eps; float q_scale; };
static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* a, const unsigned char* b) {
    unsigned cap = out->kernel.elfSize, sz = static_cast<unsigned>(b - a);
    out->kernel.elfSize = sz;
    if (!out->kernel.kernelElf || cap < sz) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, a, sz); return GLUE_SUCCESS;
}
extern "C" {
uint64_t GetLibVersion() { return 1; }
GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    static const char* names[] = {
        "p3b_exp_u16_23k", "p3b_exp_u8_add_23k", "p3b_exp_u8_sub119_23k", "p3b_exp_u8_sub119_27k",
        "p3b_qk_q1", "p3b_qk_q2", "p3b_qk_q3", "p3b_silu_deq",
    };
    const uint32_t n = sizeof(names) / sizeof(names[0]), cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? n : 0;
    if (guids && cap >= n && *count) {
        for (uint32_t i = 0; i < n; ++i) { std::memset(&guids[i], 0, sizeof(guids[i])); std::strcpy(guids[i].name, names[i]); }
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strncmp(name, "p3b_exp_", 8)) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
        for (int i = 1; i <= 2; ++i) {
            auto& ox = out->outputTensors[i]->geometry; std::memset(&ox, 0, sizeof(ox));
            ox.dims = 1; ox.dataType = DATA_F32; ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    if (!std::strncmp(name, "p3b_qk_", 7)) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[2]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511ULL) / 512ULL) * 512ULL;
        auto& o0 = out->outputTensors[0]->geometry; std::memset(&o0, 0, sizeof(o0)); o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128; o0.maxSizes[1] = o0.minSizes[1] = Q; o0.maxSizes[2] = o0.minSizes[2] = 32;
        auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(o1)); o1.dims = 3; o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = 128; o1.maxSizes[1] = o1.minSizes[1] = kp; o1.maxSizes[2] = o1.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3b_silu_deq")) {
        const auto& rg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry; std::memset(&o0, 0, sizeof(o0)); o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = rg.maxSizes[0] / 2; o0.maxSizes[1] = o0.minSizes[1] = rg.maxSizes[1];
        auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(o1)); o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}
GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    auto exp_i = [&](const unsigned char* a, const unsigned char* b) {
        const auto* prm = static_cast<const ExpP*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0], rows = sg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(ia)); ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int oi = 1; oi <= 2; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi]; std::memset(&ox, 0, sizeof(ox)); ox.noRmwAccess = 1; ox.fullyWritten = 1;
            ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, a, b);
    };
    if (!std::strcmp(name, "p3b_exp_u16_23k")) return exp_i(exp_u16_23k_start, exp_u16_23k_end);
    if (!std::strcmp(name, "p3b_exp_u8_add_23k")) return exp_i(exp_u8_add_23k_start, exp_u8_add_23k_end);
    if (!std::strcmp(name, "p3b_exp_u8_sub119_23k")) return exp_i(exp_u8_sub119_23k_start, exp_u8_sub119_23k_end);
    if (!std::strcmp(name, "p3b_exp_u8_sub119_27k")) return exp_i(exp_u8_sub119_27k_start, exp_u8_sub119_27k_end);
    if (!std::strncmp(name, "p3b_qk_", 7)) {
        const auto* prm = static_cast<const QkP*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[2].geometry.maxSizes[2];
        uint64_t kp = p->outputTensors[1].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * prm->chunks; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 6; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) { auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1; }
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->chunks), f2u(prm->eps), f2u(prm->q_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 6;
        if (!std::strcmp(name, "p3b_qk_q1")) return copy_elf(out, qk_q1_start, qk_q1_end);
        if (!std::strcmp(name, "p3b_qk_q2")) return copy_elf(out, qk_q2_start, qk_q2_end);
        return copy_elf(out, qk_q3_start, qk_q3_end);
    }
    if (!std::strcmp(name, "p3b_silu_deq")) {
        uint64_t width = p->outputTensors[0].geometry.maxSizes[0], rows = p->outputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& i0 = out->inputTensorAccessPattern[0]; std::memset(&i0, 0, sizeof(i0)); i0.fullyAccessedOnce = 1;
        i0.mapping[0] = {0, 0.0f, 0.0f, float(2 * width - 1), true}; i0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(width - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(o1)); o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(width), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 2;
        return copy_elf(out, silu_deq_start, silu_deq_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_B = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
struct QkP { int32_t chunks; float eps; float q_scale; };
static habana::PartialOutputMetaDataVector meta_qk(const at::Stack& s) {
    auto qr = s.at(0).toTensor(), pk = s.at(2).toTensor();
    int64_t Q = qr.size(0), P = pk.size(0), kp = ((P + Q + 511) / 512) * 512;
    return {{at::kBFloat16, {32, Q, 128}}, {at::kBFloat16, {32, kp, 128}}};
}
static std::shared_ptr<void> fill_qk(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkP);
    params->chunks = static_cast<int32_t>(s.at(6).toInt());
    params->eps = static_cast<float>(s.at(7).toDouble());
    params->q_scale = static_cast<float>(s.at(8).toDouble());
    return params;
}
#define DEF_QK(FN, OP) \
static std::tuple<at::Tensor, at::Tensor> FN(const at::Tensor& qr, const at::Tensor& kr, const at::Tensor& pk, \
    const at::Tensor& qw, const at::Tensor& kw, const at::Tensor& pe, int64_t ch, double eps, double qs) { \
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor(OP); \
    auto r = op.execute({qr, kr, pk, qw, kw, pe, ch, eps, qs}); return {r[0], r[1]}; }
DEF_QK(ex_q1, "p3b_op::qk_q1")
DEF_QK(ex_q2, "p3b_op::qk_q2")
DEF_QK(ex_q3, "p3b_op::qk_q3")
static habana::PartialOutputMetaDataVector meta_sd(const at::Stack& s) {
    auto g = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {g.size(0), g.size(1) / 2}}, {at::kFloat, {g.size(0)}}};
}
static std::tuple<at::Tensor, at::Tensor> ex_sd(const at::Tensor& g) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3b_op::silu_deq");
    auto r = op.execute({g}); return {r[0], r[1]};
}
TORCH_LIBRARY(p3b_op, m) {
    m.def("qk_q1(Tensor qr, Tensor kr, Tensor pk, Tensor qw, Tensor kw, Tensor pe, int ch, float eps, float qs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3b_op::qk_q1", "p3b_qk_q1", meta_qk, fill_qk);
    m.def("qk_q2(Tensor qr, Tensor kr, Tensor pk, Tensor qw, Tensor kw, Tensor pe, int ch, float eps, float qs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3b_op::qk_q2", "p3b_qk_q2", meta_qk, fill_qk);
    m.def("qk_q3(Tensor qr, Tensor kr, Tensor pk, Tensor qw, Tensor kw, Tensor pe, int ch, float eps, float qs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3b_op::qk_q3", "p3b_qk_q3", meta_qk, fill_qk);
    m.def("silu_deq(Tensor gu) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3b_op::silu_deq", "p3b_silu_deq", meta_sd, nullptr);
}
TORCH_LIBRARY_IMPL(p3b_op, HPU, m) {
    m.impl("qk_q1", ex_q1); m.impl("qk_q2", ex_q2); m.impl("qk_q3", ex_q3); m.impl("silu_deq", ex_sd);
}
"""


def build_b():
    kernels = [
        ("exp_u16_23k", make_exp_c("u16", 92)),
        ("exp_u8_add_23k", make_exp_c("u8_add", 92)),
        ("exp_u8_sub119_23k", make_exp_c("u8_sub119", 92)),
        ("exp_u8_sub119_27k", make_exp_c("u8_sub119", 108)),
        ("qk_q1", QK_Q1_C),
        ("qk_q2", QK_Q2_C),
        ("qk_q3", QK_Q3_C),
        ("silu_deq", SILU_DEQ_24K_C),
    ]
    asm = [".section .rodata"]
    print("=== SCREEN B SPILL AUDIT ===", flush=True)
    for sym, src in kernels:
        cp, op, sp = SCRATCH / f"{sym}.c", SCRATCH / f"{sym}.o", SCRATCH / f"{sym}.s"
        cp.write_text(src)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-S", str(cp), "-o", str(sp)], check=True)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-c", str(cp), "-o", str(op)], check=True)
        st = sp.read_text()
        print(f"  {sym:20s}: st_l_v={st.count('st_l_v')} ld_l_v={st.count('ld_l_v')}", flush=True)
        asm += [f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{op}"', f"{sym}_end:"]
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (SCRATCH / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", str(SCRATCH / "blobs.S"), "-o", str(SCRATCH / "blobs.o")], check=True)
    (SCRATCH / "glue.cpp").write_text(GLUE_B)
    lib_tpc = SCRATCH / "libp3b_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs",
                    str(SCRATCH / "glue.cpp"), str(SCRATCH / "blobs.o"), "-o", str(lib_tpc)], check=True)
    prod = COMFY_ROOT / "build" / "hpu" / "libcomfy_qwen35_tpc.so"
    os.environ["GC_KERNEL_PATH"] = f"{lib_tpc}:{prod}:/usr/lib/habanalabs/libtpc_kernels.so"
    return lib_tpc


def bench(fn, warmup=6, iters=20):
    import torch
    for _ in range(warmup):
        out = fn()
    torch.hpu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); out = fn(); torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return ts[len(ts) // 2], out


def rrmse_cos(a, b):
    af, bf = a.detach().float().cpu(), b.detach().float().cpu()
    return 100.0 * (af - bf).pow(2).sum().sqrt().item() / (bf.pow(2).sum().sqrt().item() + 1e-12), \
           (af * bf).sum().item() / (af.norm().item() * bf.norm().item() + 1e-12)


def main():
    build_b()
    import habana_frameworks.torch  # noqa
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    pkg = Path(habana_frameworks.torch.__file__).parent
    (SCRATCH / "bridge.cpp").write_text(BRIDGE_B)
    load(name="p3b_bridge", sources=[str(SCRATCH / "bridge.cpp")], build_directory=str(SCRATCH),
         extra_include_paths=[str(pkg / "include")],
         extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
         is_python_module=False, verbose=False)
    for qname in ("qk_q1", "qk_q2", "qk_q3"):
        @torch.library.register_fake(f"p3b_op::{qname}")
        def _fk(qr, kr, pk, qw, kw, pe, ch, eps, qs):
            Q, P = qr.shape[0], pk.shape[0]
            return qr.new_empty((32, Q, 128), dtype=torch.bfloat16), qr.new_empty((32, ((P + Q + 511) // 512) * 512, 128), dtype=torch.bfloat16)
    @torch.library.register_fake("p3b_op::silu_deq")
    def _fks(g):
        return g.new_empty((g.shape[0], g.shape[1] // 2), dtype=torch.float8_e4m3fn), g.new_empty((g.shape[0],), dtype=torch.float32)

    from comfy.text_encoders import hpu_qwen35_tpc as prod_tpc
    from comfy.ldm.modules import hpu_attention

    rmw = C.CDLL("/tmp/qwen21_fp8_p3_screen/libp3_rmw.so")
    rmw.build_p3_rmw_plan.argtypes = [C.c_char_p, C.c_int, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                      C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p]
    rmw.build_p3_rmw_plan.restype = C.c_void_p
    rmw.p3_plan_ws.argtypes = [C.c_void_p]; rmw.p3_plan_ws.restype = C.c_uint64
    rmw.p3_launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw.p3_launch_plan.restype = C.c_int
    rmw.p3_destroy_plan.argtypes = [C.c_void_p]

    dev = torch.device("hpu")
    addr = lambda t: _data_ptr(t) + t.storage_offset() * t.element_size()
    Q_U16 = hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE
    Q_U8 = (8.0 * math.log2(math.e)) / math.sqrt(128.0)

    print("\n=== B1: EXPMAX u16 vs u8_add vs u8_sub119 (23K VLM + 3MP 1blk 27K) ===", flush=True)
    for tag, Q, vk in [("2mp_neg", 8160, 8607), ("2mp_pos", 8160, 9310),
                       ("3mp_pos_1blk", 12240, 13390), ("4mp_pos_b0", 16320, 9216), ("5mp_pos_b0", 20400, 11264)]:
        kp = ((vk + 511) // 512) * 512
        tile = hpu_attention._rmw_qwen_fp8_expmax_tile(Q, kp, 2)
        gh = hpu_attention._RMWQwenFP8ExpMaxRuntime._group_heads(32, Q, tile)
        torch.manual_seed(42)
        qb = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 2.0
        kb = torch.randn((32, kp, 128), dtype=torch.bfloat16, device=dev) * 2.0
        kb[:, vk:, :] = 0.0
        vb = torch.randn((32, kp, 128), dtype=torch.bfloat16, device=dev) * 0.5
        vb[:, vk:, :] = 0.0
        vs = (vb.abs().amax(dim=(1, 2)).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
        q16 = (qb * Q_U16).contiguous(); q8 = (qb * Q_U8).contiguous()
        v128 = (vb.float() / vs[:, :1].unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        v128 = v128.view(32, kp // 256, 2, 128, 128).transpose(2, 3).reshape(32, kp, 128).contiguous()
        with torch.no_grad():
            o_ref = torch.matmul(torch.softmax(torch.matmul(qb[:2, :256].float(), kb[:2, :vk].float().transpose(-2, -1)) * (128.0 ** -0.5), dim=-1), vb[:2, :vk].float())
        print(f"\n--- {tag} (Q={Q}, valid={vk}, kp={kp}, tile={tile}, gh={gh}) ---", flush=True)
        ms0, r0 = bench(lambda: hpu_attention.rmw_qwen_fp8_expmax_attention_prepared(q16, kb, v128, vk))
        e0, c0 = rrmse_cos(r0[0][:2, :256].float() * vs[:2, :1].unsqueeze(-1) / r0[1][:2, :256].unsqueeze(-1), o_ref)
        print(f"  A0 base (16K u16)   : {ms0:6.3f} ms/L (x32={ms0*32:6.1f} ms) | RRMSE={e0:.3f}% cos={c0:.6f}", flush=True)
        cfgs = [("A1_23K u16", b"p3b_exp_u16_23k", q16), ("A2_23K u8_add", b"p3b_exp_u8_add_23k", q8),
                ("A2b_23K u8_sub119", b"p3b_exp_u8_sub119_23k", q8)] if kp <= 12288 else [("A2b_27K u8_sub119", b"p3b_exp_u8_sub119_27k", q8)]
        ss = ((Q + 31) // 32) * 32
        for nm, guid, qt in cfgs:
            pl = rmw.build_p3_rmw_plan(guid, 1, 128, Q, kp, kp, vk, gh, tile, 2, 4, f"b_{tag}_{guid.decode()}".encode())
            if not pl:
                print(f"  {nm:20s}: BUILD FAILED", flush=True); continue
            wsb = max(256, int(rmw.p3_plan_ws(pl))); ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
            ob = torch.empty((32, Q, 128), dtype=torch.bfloat16, device=dev)
            sb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            mb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            ptrs = (C.c_uint64 * 6)(addr(qt), addr(kb), addr(v128), addr(ob), addr(sb), addr(mb))
            def go():
                _debug_eager_C.join_pending_pipeline_threads()
                st = rmw.p3_launch_plan(pl, _compute_stream(), ptrs, addr(ws), 32)
                if st != 0: raise RuntimeError(f"synStatus={st}")
            ms, _ = bench(go)
            e, c = rrmse_cos(ob[:2, :256].float() * vs[:2, :1].unsqueeze(-1) / sb[:2, :256].unsqueeze(-1), o_ref)
            print(f"  {nm:20s}: {ms:6.3f} ms/L (x32={ms*32:6.1f} ms, d={(ms-ms0)*32:+6.1f}) | RRMSE={e:.3f}% cos={c:.6f}", flush=True)
            torch.hpu.synchronize(); rmw.p3_destroy_plan(pl)
        if tag == "3mp_pos_1blk":
            # Compare vs current 3MP 2-block baseline!
            kb0, kb1 = 7168, 6656
            v128_0 = v128[:, :kb0].contiguous(); v128_1 = v128[:, kb0:kb0+kb1].contiguous()
            k0 = kb[:, :kb0].contiguous(); k1 = kb[:, kb0:kb0+kb1].contiguous()
            ms2b, _ = bench(lambda: (
                hpu_attention.rmw_qwen_fp8_expmax_attention_prepared(q16, k0, v128_0, kb0),
                hpu_attention.rmw_qwen_fp8_expmax_attention_prepared(q16, k1, v128_1, vk - kb0),
            ))
            print(f"  3MP 2-blk base (7168+6656): {ms2b:6.3f} ms/L (x32={ms2b*32:6.1f} ms)", flush=True)

    print("\n=== B2: QK+ROPE BALANCED 96-TILE VARIANTS (ISOLATED + FULL PRE_FN) ===", flush=True)
    for tag, Q, P in [("2mp_pos", 8160, 1150), ("4mp_pos", 16320, 1150)]:
        torch.manual_seed(7)
        qr = torch.randn((Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        kr = torch.randn((Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        pk = torch.randn((P, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
        nq = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        nk = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        ang = torch.randn((Q, 64), dtype=torch.float32, device=dev)
        pe = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).contiguous()
        m0, o0 = bench(lambda: prod_tpc.qwen_qk_rope_fp8(qr, kr, pk, nq, nk, pe, 3, 1e-6, Q_U8, 1.0))
        m1, o1 = bench(lambda: torch.ops.p3b_op.qk_q1(qr, kr, pk, nq, nk, pe, 3, 1e-6, Q_U8))
        m2, o2 = bench(lambda: torch.ops.p3b_op.qk_q2(qr, kr, pk, nq, nk, pe, 3, 1e-6, Q_U8))
        m3, o3 = bench(lambda: torch.ops.p3b_op.qk_q3(qr, kr, pk, nq, nk, pe, 3, 1e-6, Q_U8))
        print(f"\n--- {tag} (Q={Q}, P={P}) isolated qk_rope ---", flush=True)
        print(f"  Q0 base (32h x 3ch seq)   : {m0:.3f} ms (x32={m0*32:5.1f} ms)", flush=True)
        print(f"  Q1 32h x 3ch QUAD         : {m1:.3f} ms (x32={m1*32:5.1f} ms, d={(m1-m0)*32:+5.1f}) | q={rrmse_cos(o1[0],o0[0])[0]:.4f}% k={rrmse_cos(o1[1],o0[1])[0]:.4f}%", flush=True)
        print(f"  Q2 96bal strip64 VLM QUAD : {m2:.3f} ms (x32={m2*32:5.1f} ms, d={(m2-m0)*32:+5.1f}) | q={rrmse_cos(o2[0],o0[0])[0]:.4f}% k={rrmse_cos(o2[1],o0[1])[0]:.4f}%", flush=True)
        print(f"  Q3 16pair x 6ch QUAD      : {m3:.3f} ms (x32={m3*32:5.1f} ms, d={(m3-m0)*32:+5.1f}) | q={rrmse_cos(o3[0],o0[0])[0]:.4f}% k={rrmse_cos(o3[1],o0[1])[0]:.4f}%", flush=True)

    print("\n=== B3: ISOLATED fp8_gemm_v2 (SCALED vs NONE) + SILU_DEQ_24K ===", flush=True)
    opts = {"force_static_compile": True}
    for tag, Q in [("2mp", 8160), ("4mp", 16320)]:
        torch.manual_seed(11)
        x = torch.randn((1, Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        o0 = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 20.0
        s0 = torch.full((32, ((Q + 31) // 32) * 32), 100.0, dtype=torch.float32, device=dev)
        vs = torch.full((32, 64), 0.02, dtype=torch.float32, device=dev)
        g1 = (torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        sp2 = (1.0 + torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        g2 = (torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        wo = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wgu = (torch.randn((24576, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wout = (torch.randn((4096, 12288), device=dev) * 0.02).to(torch.float8_e4m3fn)
        so = torch.tensor(0.012, dtype=torch.float32, device=dev)
        sgu = torch.tensor(0.011, dtype=torch.float32, device=dev)
        sout = torch.tensor(0.013, dtype=torch.float32, device=dev)

        qi = (torch.randn((Q, 4096), device=dev) * 10).to(torch.float8_e4m3fn)
        sc = torch.full((Q, 1), 0.01, dtype=torch.float32, device=dev)
        q3 = (torch.randn((Q, 12288), device=dev) * 10).to(torch.float8_e4m3fn)
        s3 = torch.full((Q, 1), 0.01, dtype=torch.float32, device=dev)
        print(f"\n--- {tag} (Q={Q}) isolated fp8_gemm_v2 & silu ---", flush=True)
        for nm, a, b, sa, sb in [("to_out 4k->4k", qi, wo, sc, so), ("gate_up 4k->24k", qi, wgu, sc, sgu), ("mlp.out 12k->4k", q3, wout, s3, sout)]:
            ms_sc, _ = bench(lambda: torch.ops.hpu.fp8_gemm_v2(a, False, b, True, None, torch.bfloat16, sa, sb, None, False))
            ms_nn, _ = bench(lambda: torch.ops.hpu.fp8_gemm_v2(a, False, b, True, None, torch.bfloat16, None, None, None, False))
            print(f"  {nm:16s}: scaled={ms_sc:.3f} ms vs None={ms_nn:.3f} ms (d={(ms_nn-ms_sc)*32:+5.1f} ms/32L)", flush=True)

        gu = torch.randn((Q, 24576), dtype=torch.bfloat16, device=dev)
        def pt_silu(g):
            a, b = g.chunk(2, dim=-1)
            act = F.silu(a) * b
            s = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q = torch.ops.hpu.cast_to_fp8_v2(act, s.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            return q, s
        c_pt = torch.compile(pt_silu, backend="hpu_backend", dynamic=None, options=opts)
        ms_ps, ops = bench(lambda: c_pt(gu))
        ms_ts, ots = bench(lambda: torch.ops.p3b_op.silu_deq(gu))
        es, _ = rrmse_cos(ots[0].float() * ots[1].unsqueeze(-1), ops[0].float() * ops[1])
        print(f"  [iso silu] pt_compiled={ms_ps:.3f} ms (x32={ms_ps*32:5.1f}) vs silu_deq_24k={ms_ts:.3f} ms (x32={ms_ts*32:5.1f}, d={(ms_ts-ms_ps)*32:+5.1f}) | rrmse={es:.3f}%", flush=True)

        # Full post1: F0 baseline vs F_silu_deq (normal scaled GEMMs + silu_deq_24k!)
        def post_f0(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid, q2, s2 = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3, sout, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        def post_fsilu(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid, q2, s2 = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            q3, s3 = torch.ops.p3b_op.silu_deq(gu)
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3.unsqueeze(-1), sout, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        a1 = (x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)
        cf0 = torch.compile(post_f0, backend="hpu_backend", dynamic=None, options=opts)
        cfs = torch.compile(post_fsilu, backend="hpu_backend", dynamic=None, options=opts)
        m_f0, y_f0 = bench(lambda: cf0(*a1))
        m_fs, y_fs = bench(lambda: cfs(*a1))
        ef, _ = rrmse_cos(y_fs, y_f0)
        print(f"  [post1] F0={m_f0:.3f} ms (x32={m_f0*32:5.1f}) vs F_silu_deq={m_fs:.3f} ms (x32={m_fs*32:5.1f}, d={(m_fs-m_f0)*32:+5.1f}) | rrmse={ef:.4f}%", flush=True)


if __name__ == "__main__":
    main()
