"""Phase-3 low-risk hardware screening for Qwen-Image 2.1 FP8 DiT on Gaudi2.

Screens three independent, zero-SCAL-change optimization families inspired by GaudiInfer:
  1. Attention expmax + pv256 + >16 KiB stack-local VLM (covering 2MP pos 9728 & 4MP pos 9216):
     - A0: baseline comfy_qwen_expmax_fp8 (16 KiB VLM, u16 bias, v128)
     - A1: u16 bias + 19 KiB stack-local VLM (row_vlm[76], covers <= 10240) + v128
     - A2: u8 direct (bf16_add + cvt_bf16_to_u8_all_b + cvt_f8_to_bf16 sum) + 19 KiB VLM + v128
     - A3: pv256 (V 256-col col128=1.0, NO sum in TPC -> 6 VPU ops/512!) + u8 + 19 KiB VLM
     - A4: pv256 + u8 + 0-VLM 2-pass (6 VPU ops/512)
     Also benchmarks v_quant_v128 vs v_quant_pv256 and hnd_scale_v128 vs hnd_scale_pv256!
  2. pre_fn: 64-row strip pe_cs-cached + SUM64_QUAD/RSQRT_QUAD_2N qwen_qk_rope_v2 + raw fp8_gemm_v2:
     - P0: baseline _fp8_v2_pre
     - P1: qk_rope_v2 (strip-64 + QUAD rsqrt) with dequant QKV GEMMs
     - P2: P1 + raw fp8_gemm_v2(None, None) on Q, K (exact eps/(sc*w)^2) + raw V fused into v_quant_dq
  3. post1/post2: raw fp8_gemm_v2 + 128-lane BF16 fast_silu_bf16 silu_mul_quant_dq + fused 2-block hnd2:
     - F0: baseline _fp8_v2_post1 & _fp8_v2_post2
     - F1: raw to_out -> res_adaln_quant_dq + raw mlp.out -> addcmul (PyTorch SwiGLU+quant)
     - F2: F1 + raw gate_up -> silu_mul_quant_dq (128-lane BF16 0-LUT, 4-tile QUAD, 24 KiB VLM)
     - F3: fused 2-block hnd_scale_sum_quant2 (eliminates o_merged HBM write+read on 4MP)
"""
import ctypes as C
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ["PT_HPU_LAZY_MODE"] = "0"
COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI-Gaudi"))
sys.path.insert(0, str(COMFY_ROOT))

SCRATCH_DIR = Path("/tmp/qwen21_fp8_p3_screen")
SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Experimental Gaudi2 TPC-C kernels
# ---------------------------------------------------------------------------

EXP_U16_VLM20_C = r"""
// u16 bias expmax with 19 KiB stack-local VLM (covers k_pad <= 10240 -> 2MP pos 9728 & 4MP pos 9216!)
#define EXP16_4(INC_P)                                                                           \
    do {                                                                                         \
        bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0);                                     \
        bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0);                                     \
        bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0);                                     \
        bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0);                                     \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);               \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);               \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0);               \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0);               \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                 \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                 \
        bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias_u16, u2, SW_SAT, u2, 1, 0);                 \
        bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias_u16, u3, SW_SAT, u3, 1, 0);                 \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);                                            \
        acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);                                            \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);                                            \
        acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);                                            \
        v_f8_st_tnsr(p0, p_out,                                                                  \
            v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        v_f8_st_tnsr(p1, p_out,                                                                  \
            v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        if (INC_P) { p0[0] += 512; p1[0] += 512; }                                               \
    } while (0)

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 row_vlm[76];  // 19 KiB stack-local VLM -> covers k_pad <= 10240 (body_v <= 76)
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)17262;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const float max_to_ln = 0.00541521235f;

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int loop_end = (body_v - 8) & ~7;
    const int odd4 = body_v & 4;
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

    for (int r = r0; r < r1 - 1; ++r) {
        const int rn = r + 1;
        bfloat128 nm0 = neg_inf_v, nm1 = neg_inf_v, nm2 = neg_inf_v, nm3 = neg_inf_v;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 nc0 = {0, rn, 0, 0, 0}, nc1 = {128, rn, 0, 0, 0}, nc2 = {256, rn, 0, 0, 0}, nc3 = {384, rn, 0, 0, 0};
        int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        for (int vi = 0; vi < loop_end; vi += 8) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP16_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP16_4(1);
            }
        }
        int vi = loop_end;
        if (odd4) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXP16_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXP16_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                EXP16_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP16_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
        } else {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXP16_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                EXP16_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP16_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        }
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(
            v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                        v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        m_cur = v_bf16_reduce_nolut_max(
            v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
    }
    const int rl = r1 - 1;
    bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
    int5 p0 = {0, rl, 0, 0, 0}, p1 = {256, rl, 0, 0, 0};
    for (int vi = 0; vi < body_v; vi += 4) {
        bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
        EXP16_4(1);
    }
    { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXP16_4(0); }
    float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
    float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
    float64 tot = v_f32_reduce_nolut_add(
        v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                    v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, sum_out, tot, 0, 0);
    float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1 * max_to_ln;
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
}
"""

EXP_U8_VLM20_C = r"""
// Direct u8 FP8 bit-encoding expmax (s scaled by 8*log2(e)/sqrt(128)) + exact FP8 sum_out + 19 KiB stack-local VLM.
#define EXPU8_SUM_4(INC_P)                                                                       \
    do {                                                                                         \
        bfloat128 u0 = v_bf16_add_b(x0, bb, 0, x0, 1, 0);                                        \
        bfloat128 u1 = v_bf16_add_b(x1, bb, 0, x1, 1, 0);                                        \
        bfloat128 u2 = v_bf16_add_b(x2, bb, 0, x2, 1, 0);                                        \
        bfloat128 u3 = v_bf16_add_b(x3, bb, 0, x3, 1, 0);                                        \
        uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u0, u1}, SW_RHNE);          \
        uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u2, u3}, SW_RHNE);          \
        minifloat256 pf0 = *(const minifloat256*)&pu0;                                           \
        minifloat256 pf1 = *(const minifloat256*)&pu1;                                           \
        v_f8_st_tnsr(p0, p_out, pf0);                                                            \
        v_f8_st_tnsr(p1, p_out, pf1);                                                            \
        bfloat128_pair_t bp0 = v_convert_f8_to_bf16_all_b(pf0);                                  \
        bfloat128_pair_t bp1 = v_convert_f8_to_bf16_all_b(pf1);                                  \
        acc0 = v_bf16_add_b(acc0, bp0.v1, 0, acc0, 1, 0);                                        \
        acc1 = v_bf16_add_b(acc1, bp0.v2, 0, acc1, 1, 0);                                        \
        acc2 = v_bf16_add_b(acc2, bp1.v1, 0, acc2, 1, 0);                                        \
        acc3 = v_bf16_add_b(acc3, bp1.v2, 0, acc3, 1, 0);                                        \
        if (INC_P) { p0[0] += 512; p1[0] += 512; }                                               \
    } while (0)

#define MAKE_SAFE_BIAS_BF16(M_CUR, BB_OUT, MLN_OUT)                                              \
    do {                                                                                         \
        float64 mf_ = v_convert_bf16_to_f32_all_b((M_CUR), 0, (float128){0}, 1, 0).v1;           \
        float64 br_ = (float64)118.9057f - mf_;                                                  \
        float64 bsafe_ = br_ - v_f32_abs_b(br_, 0, br_, 1, 0) * (float64)0.004f;                 \
        (BB_OUT) = v_convert_f32_to_bf16_all_b((float128){bsafe_, bsafe_}, SW_RHNE, (bfloat128){0}, 1, 0); \
        float64 bbf_ = v_convert_bf16_to_f32_all_b((BB_OUT), 0, (float128){0}, 1, 0).v1;         \
        (MLN_OUT) = ((float64)118.9057f - bbf_) * (float64)0.08664339757f;                       \
    } while (0)

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 row_vlm[76];
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const uchar256 zero_u8 = (uchar256)0;

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int loop_end = (body_v - 8) & ~7;
    const int odd4 = body_v & 4;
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

    for (int r = r0; r < r1 - 1; ++r) {
        float64 m_ln;
        bfloat128 bb;
        MAKE_SAFE_BIAS_BF16(m_cur, bb, m_ln);
        const int rn = r + 1;
        bfloat128 nm0 = neg_inf_v, nm1 = neg_inf_v, nm2 = neg_inf_v, nm3 = neg_inf_v;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        int5 nc0 = {0, rn, 0, 0, 0}, nc1 = {128, rn, 0, 0, 0}, nc2 = {256, rn, 0, 0, 0}, nc3 = {384, rn, 0, 0, 0};
        int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        for (int vi = 0; vi < loop_end; vi += 8) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_SUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_SUM_4(1);
            }
        }
        int vi = loop_end;
        if (odd4) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_SUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXPU8_SUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                EXPU8_SUM_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_SUM_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
        } else {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXPU8_SUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                EXPU8_SUM_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_SUM_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        }
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(
            v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                        v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_ln, 0, 0);
        m_cur = v_bf16_reduce_nolut_max(
            v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
    }
    const int rl = r1 - 1;
    float64 m_ln;
    bfloat128 bb;
    MAKE_SAFE_BIAS_BF16(m_cur, bb, m_ln);
    bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
    int5 p0 = {0, rl, 0, 0, 0}, p1 = {256, rl, 0, 0, 0};
    for (int vi = 0; vi < body_v; vi += 4) {
        bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
        EXPU8_SUM_4(1);
    }
    { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_SUM_4(0); }
    float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
    float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
    float64 tot = v_f32_reduce_nolut_add(
        v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                    v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, sum_out, tot, 0, 0);
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, m_ln, 0, 0);
}
"""

EXP_U8_NOSUM_VLM20_C = r"""
// pv256 partner: ONLY 6 VPU ops per 512 elements (NO sum_out -> P@1 computed for free in MME pv256 col 128!)
// 19 KiB stack-local VLM covers k_pad <= 10240.
#define EXPU8_NOSUM_4(INC_P)                                                                     \
    do {                                                                                         \
        bfloat128 u0 = v_bf16_add_b(x0, bb, 0, x0, 1, 0);                                        \
        bfloat128 u1 = v_bf16_add_b(x1, bb, 0, x1, 1, 0);                                        \
        bfloat128 u2 = v_bf16_add_b(x2, bb, 0, x2, 1, 0);                                        \
        bfloat128 u3 = v_bf16_add_b(x3, bb, 0, x3, 1, 0);                                        \
        uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u0, u1}, SW_RHNE);          \
        uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u2, u3}, SW_RHNE);          \
        v_f8_st_tnsr(p0, p_out, *(const minifloat256*)&pu0);                                     \
        v_f8_st_tnsr(p1, p_out, *(const minifloat256*)&pu1);                                     \
        if (INC_P) { p0[0] += 512; p1[0] += 512; }                                               \
    } while (0)

#define MAKE_SAFE_BIAS_BF16(M_CUR, BB_OUT, MLN_OUT)                                              \
    do {                                                                                         \
        float64 mf_ = v_convert_bf16_to_f32_all_b((M_CUR), 0, (float128){0}, 1, 0).v1;           \
        float64 br_ = (float64)118.9057f - mf_;                                                  \
        float64 bsafe_ = br_ - v_f32_abs_b(br_, 0, br_, 1, 0) * (float64)0.004f;                 \
        (BB_OUT) = v_convert_f32_to_bf16_all_b((float128){bsafe_, bsafe_}, SW_RHNE, (bfloat128){0}, 1, 0); \
        float64 bbf_ = v_convert_bf16_to_f32_all_b((BB_OUT), 0, (float128){0}, 1, 0).v1;         \
        (MLN_OUT) = ((float64)118.9057f - bbf_) * (float64)0.08664339757f;                       \
    } while (0)

void main(tensor s_in, tensor p_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 row_vlm[76];
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const uchar256 zero_u8 = (uchar256)0;

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int loop_end = (body_v - 8) & ~7;
    const int odd4 = body_v & 4;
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

    for (int r = r0; r < r1 - 1; ++r) {
        float64 m_ln;
        bfloat128 bb;
        MAKE_SAFE_BIAS_BF16(m_cur, bb, m_ln);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_ln, 0, 0);
        const int rn = r + 1;
        bfloat128 nm0 = neg_inf_v, nm1 = neg_inf_v, nm2 = neg_inf_v, nm3 = neg_inf_v;
        int5 nc0 = {0, rn, 0, 0, 0}, nc1 = {128, rn, 0, 0, 0}, nc2 = {256, rn, 0, 0, 0}, nc3 = {384, rn, 0, 0, 0};
        int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
        bfloat128 a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        bfloat128 b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
        bfloat128 b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
        bfloat128 b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
        bfloat128 b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
        for (int vi = 0; vi < loop_end; vi += 8) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_NOSUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_NOSUM_4(1);
            }
        }
        int vi = loop_end;
        if (odd4) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512;
                a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512;
                a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                EXPU8_NOSUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXPU8_NOSUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 8], x1 = row_vlm[vi + 9], x2 = row_vlm[vi + 10], x3 = row_vlm[vi + 11];
                row_vlm[vi + 8] = a0; row_vlm[vi + 9] = a1; row_vlm[vi + 10] = a2; row_vlm[vi + 11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                EXPU8_NOSUM_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_NOSUM_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, b0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, b1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, b2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, b3, tm3, 1);
        } else {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
                row_vlm[vi] = a0; row_vlm[vi + 1] = a1; row_vlm[vi + 2] = a2; row_vlm[vi + 3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                EXPU8_NOSUM_4(1);
            }
            {
                bfloat128 x0 = row_vlm[vi + 4], x1 = row_vlm[vi + 5], x2 = row_vlm[vi + 6], x3 = row_vlm[vi + 7];
                row_vlm[vi + 4] = b0; row_vlm[vi + 5] = b1; row_vlm[vi + 6] = b2; row_vlm[vi + 7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                EXPU8_NOSUM_4(1);
            }
            { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_NOSUM_4(0); }
            t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
            t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        }
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
        m_cur = v_bf16_reduce_nolut_max(
            v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
    }
    const int rl = r1 - 1;
    float64 m_ln;
    bfloat128 bb;
    MAKE_SAFE_BIAS_BF16(m_cur, bb, m_ln);
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, m_ln, 0, 0);
    int5 p0 = {0, rl, 0, 0, 0}, p1 = {256, rl, 0, 0, 0};
    for (int vi = 0; vi < body_v; vi += 4) {
        bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi + 1], x2 = row_vlm[vi + 2], x3 = row_vlm[vi + 3];
        EXPU8_NOSUM_4(1);
    }
    { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_NOSUM_4(0); }
}
"""

EXP_U8_NOSUM_2PASS_C = r"""
// pv256 partner: 0-VLM 2-pass with ONLY 6 VPU ops per 512 elements!
#define EXPU8_N4(INC_P)                                                                          \
    do {                                                                                         \
        bfloat128 u0 = v_bf16_add_b(x0, bb, 0, x0, 1, 0);                                        \
        bfloat128 u1 = v_bf16_add_b(x1, bb, 0, x1, 1, 0);                                        \
        bfloat128 u2 = v_bf16_add_b(x2, bb, 0, x2, 1, 0);                                        \
        bfloat128 u3 = v_bf16_add_b(x3, bb, 0, x3, 1, 0);                                        \
        uchar256 pu0 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u0, u1}, SW_RHNE);          \
        uchar256 pu1 = v_convert_bf16_to_u8_all_b((bfloat128_pair_t){u2, u3}, SW_RHNE);          \
        v_f8_st_tnsr(p0, p_out, *(const minifloat256*)&pu0);                                     \
        v_f8_st_tnsr(p1, p_out, *(const minifloat256*)&pu1);                                     \
        if (INC_P) { p0[0] += 512; p1[0] += 512; }                                               \
    } while (0)

void main(tensor s_in, tensor p_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const uchar256 zero_u8 = (uchar256)0;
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

        float64 mf = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
        float64 br = (float64)118.9057f - mf;
        float64 bsafe = br - v_f32_abs_b(br, 0, br, 1, 0) * (float64)0.004f;
        bfloat128 bb = v_convert_f32_to_bf16_all_b((float128){bsafe, bsafe}, SW_RHNE, (bfloat128){0}, 1, 0);
        float64 bbf = v_convert_bf16_to_f32_all_b(bb, 0, (float128){0}, 1, 0).v1;
        float64 m_ln = ((float64)118.9057f - bbf) * (float64)0.08664339757f;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_ln, 0, 0);

        int5 l0 = {0, r, 0, 0, 0}, l1 = {128, r, 0, 0, 0}, l2 = {256, r, 0, 0, 0}, l3 = {384, r, 0, 0, 0};
        int5 p0 = {0, r, 0, 0, 0}, p1 = {256, r, 0, 0, 0};
        for (int c = 0; c < n_body; c += 512) {
            bfloat128 x0 = v_bf16_ld_tnsr_b(l0, s_in); l0[0] += 512;
            bfloat128 x1 = v_bf16_ld_tnsr_b(l1, s_in); l1[0] += 512;
            bfloat128 x2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
            bfloat128 x3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
            EXPU8_N4(1);
        }
        { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; EXPU8_N4(0); }
    }
}
"""

QK_ROPE_V2_C = r"""
// Ultra-fast 64-row strip VLM-cached pe_cs + 4-way interleaved SUM64_QUAD & RSQRT_QUAD_2N Q/K RMSNorm + RoPE!
// Supports BOTH dequantized Q/K (raw_mode=0) AND raw FP8 GEMM Q/K (raw_mode=1, exact eps_eff = eps / (row_s[r]*w_s)^2)!
// Index space: [n_strips] where each strip handles 64 Q rows (+ proportional prefix K and pad tail).
// VLM: cos_vlm[64] + sin_vlm[64] + rs_vlm[1] = 32.25 KiB stack-local VLM (0 VRF spills!).
#define SUM64_QUAD(X0, X1, X2, X3) do {                                                                 \
    const int all_ = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |\
                     SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3; \
    const int grp_ = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |                                  \
                     SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;                         \
    (X0) = v_f32_add_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, all_, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, all_, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, all_, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, all_, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, all_, (X0), 1, 0), 0, (X0), 1, 0); \
    (X1) = v_f32_add_b((X1), v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, all_, (X1), 1, 0), 0, (X1), 1, 0); \
    (X2) = v_f32_add_b((X2), v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, all_, (X2), 1, 0), 0, (X2), 1, 0); \
    (X3) = v_f32_add_b((X3), v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, all_, (X3), 1, 0), 0, (X3), 1, 0); \
    (X0) = v_f32_add_b((X0), v_f32_mov_group_b((X0), 0xffffffff, grp_, (X0), 1, 0), 0, (X0), 1, 0);    \
    (X1) = v_f32_add_b((X1), v_f32_mov_group_b((X1), 0xffffffff, grp_, (X1), 1, 0), 0, (X1), 1, 0);    \
    (X2) = v_f32_add_b((X2), v_f32_mov_group_b((X2), 0xffffffff, grp_, (X2), 1, 0), 0, (X2), 1, 0);    \
    (X3) = v_f32_add_b((X3), v_f32_mov_group_b((X3), 0xffffffff, grp_, (X3), 1, 0), 0, (X3), 1, 0);    \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf4, 0, (X0), 1, 0), 0, (X0), 1, 0);               \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf4, 0, (X1), 1, 0), 0, (X1), 1, 0);               \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf4, 0, (X2), 1, 0), 0, (X2), 1, 0);               \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf4, 0, (X3), 1, 0), 0, (X3), 1, 0);               \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf2, 0, (X0), 1, 0), 0, (X0), 1, 0);               \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf2, 0, (X1), 1, 0), 0, (X1), 1, 0);               \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf2, 0, (X2), 1, 0), 0, (X2), 1, 0);               \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf2, 0, (X3), 1, 0), 0, (X3), 1, 0);               \
    (X0) = v_f32_add_b((X0), v_f32_shuffle_b((X0), shuf1, 0, (X0), 1, 0), 0, (X0), 1, 0);               \
    (X1) = v_f32_add_b((X1), v_f32_shuffle_b((X1), shuf1, 0, (X1), 1, 0), 0, (X1), 1, 0);               \
    (X2) = v_f32_add_b((X2), v_f32_shuffle_b((X2), shuf1, 0, (X2), 1, 0), 0, (X2), 1, 0);               \
    (X3) = v_f32_add_b((X3), v_f32_shuffle_b((X3), shuf1, 0, (X3), 1, 0), 0, (X3), 1, 0);               \
} while (0)

#define RSQRT_QUAD_2N(Y0, Y1, Y2, Y3, X0, X1, X2, X3) do {                                              \
    const float64 h0_ = (X0) * 0.5f, h1_ = (X1) * 0.5f, h2_ = (X2) * 0.5f, h3_ = (X3) * 0.5f;           \
    (Y0) = rsqrt_quake_f32(X0);                                                                         \
    (Y1) = rsqrt_quake_f32(X1);                                                                         \
    (Y2) = rsqrt_quake_f32(X2);                                                                         \
    (Y3) = rsqrt_quake_f32(X3);                                                                         \
    (Y0) = (Y0) * (1.5f - h0_ * (Y0) * (Y0));                                                           \
    (Y1) = (Y1) * (1.5f - h1_ * (Y1) * (Y1));                                                           \
    (Y2) = (Y2) * (1.5f - h2_ * (Y2) * (Y2));                                                           \
    (Y3) = (Y3) * (1.5f - h3_ * (Y3) * (Y3));                                                           \
    (Y0) = (Y0) * (1.5f - h0_ * (Y0) * (Y0));                                                           \
    (Y1) = (Y1) * (1.5f - h1_ * (Y1) * (Y1));                                                           \
    (Y2) = (Y2) * (1.5f - h2_ * (Y2) * (Y2));                                                           \
    (Y3) = (Y3) * (1.5f - h3_ * (Y3) * (Y3));                                                           \
} while (0)

void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor row_s, tensor sq_t, tensor sk_t,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int n_strips, int raw_mode, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int s0 = begin[0];
    const int s1 = (end[0] < n_strips) ? end[0] : n_strips;
    if (s0 >= s1) return;

    float64 cos_vlm[64];
    float64 sin_vlm[64];
    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;

    const uint64 l8 = read_lane_id_4b_b() & 7;
    const uint64 c4_u = ((l8 ^ 4) | 0x80) * 0x01010101;
    const uint64 c2_u = ((l8 ^ 2) | 0x80) * 0x01010101;
    const uint64 c1_u = ((l8 ^ 1) | 0x80) * 0x01010101;
    const uchar256 shuf4 = *(const uchar256*)&c4_u;
    const uchar256 shuf2 = *(const uchar256*)&c2_u;
    const uchar256 shuf1 = *(const uchar256*)&c1_u;

    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    const float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale;
    const float64 kw0 = kwf.v1, kw1 = kwf.v2;

    float inv_sq2 = 1.0f, inv_sk2 = 1.0f;
    if (raw_mode) {
        float sq_f = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, sq_t));
        float sk_f = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, sk_t));
        inv_sq2 = 1.0f / (sq_f * sq_f + 1e-30f);
        inv_sk2 = 1.0f / (sk_f * sk_f + 1e-30f);
    }

    const int kv_len = P + Q;
    const int pad_len = k_pad - kv_len;

    for (int st = s0; st < s1; ++st) {
        // 1. Copy prefix K slice & pad tail for a subset of strips (spread evenly across strips 0..31)
        if (st < 32) {
            const int h = st;
            int p = 0;
            for (; p + 1 < P; p += 2) {
                bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
                bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk);
                v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
                v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, b);
            }
            if (p < P) v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));
            for (int z = kv_len; z < k_pad; ++z) {
                v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
            }
        }

        // 2. Load 64 rows of pe_cs ONCE into VLM for all 32 heads (32x less pe_cs HBM traffic!)
        const int r0 = st * 64;
        int r_lim = Q - r0;
        if (r_lim > 64) r_lim = 64;
        if (r_lim <= 0) continue;
        for (int k = 0; k < r_lim; ++k) {
            cos_vlm[k] = v_f32_ld_tnsr_b((int5){0, r0 + k, 0, 0, 0}, pe_cs);
            sin_vlm[k] = v_f32_ld_tnsr_b((int5){64, r0 + k, 0, 0, 0}, pe_cs);
        }

        float inv_rs2_arr[64];
        if (raw_mode) {
            for (int k = 0; k < r_lim; ++k) {
                float rs_s = s_f32_ld_g((__global__ float*)gen_addr((int5){r0 + k, 0, 0, 0, 0}, row_s));
                inv_rs2_arr[k] = 1.0f / (rs_s * rs_s + 1e-30f);
            }
        }

        // 3. Process 2 heads x 64 contiguous rows at a time (4-way SUM64_QUAD + RSQRT_QUAD_2N, 16 KiB contiguous writes!)
        for (int h = 0; h < 32; h += 2) {
            const int col0 = h * 128;
            const int col1 = col0 + 128;
            for (int k = 0; k < r_lim; ++k) {
                const int r = r0 + k;
                float128 q0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
                float128 k0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col0, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
                float128 q1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
                float128 k1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col1, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);

                float64 sq0 = v_f32_mac_b(q0.v2, q0.v2, q0.v1 * q0.v1, 0, 1, 0);
                float64 sk0 = v_f32_mac_b(k0.v2, k0.v2, k0.v1 * k0.v1, 0, 1, 0);
                float64 sq1 = v_f32_mac_b(q1.v2, q1.v2, q1.v1 * q1.v1, 0, 1, 0);
                float64 sk1 = v_f32_mac_b(k1.v2, k1.v2, k1.v1 * k1.v1, 0, 1, 0);
                SUM64_QUAD(sq0, sk0, sq1, sk1);

                float64 eps_q = (float64)eps;
                float64 eps_k = (float64)eps;
                if (raw_mode) {
                    // Exact RMSNorm scale invariance: RMSNorm(a * x, eps) == RMSNorm(x, eps / a^2)
                    float inv_rs2 = inv_rs2_arr[k];
                    eps_q = (float64)(eps * inv_rs2 * inv_sq2);
                    eps_k = (float64)(eps * inv_rs2 * inv_sk2);
                }
                sq0 = v_f32_mac_b(sq0, (float64)inv_128, eps_q, 0, 1, 0);
                sk0 = v_f32_mac_b(sk0, (float64)inv_128, eps_k, 0, 1, 0);
                sq1 = v_f32_mac_b(sq1, (float64)inv_128, eps_q, 0, 1, 0);
                sk1 = v_f32_mac_b(sk1, (float64)inv_128, eps_k, 0, 1, 0);
                float64 iq0, ik0, iq1, ik1;
                RSQRT_QUAD_2N(iq0, ik0, iq1, ik1, sq0, sk0, sq1, sk1);

                const float64 c = cos_vlm[k];
                const float64 s = sin_vlm[k];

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
"""

V_QUANT_PV256_C = r"""
// Fused prefix V + target V concat + 512-pad + per-head FP8 quant in 256-col pv256 all_lanes layout!
// Output: vh_q256 [256, k_pad, 32] FP8 E4M3 (row order = paired 256-row all_lanes: [blk*256 + 2*j + 0/1],
//         cols 0..127 = V_fp8, col 128 = 1.0f (0x38), cols 129..255 = 0.0f).
// Wait: for MME P@V_aug with P in all_lanes 256-col order [x0_0,x1_0,x0_1,x1_1,...]:
// Row 2*j of V_aug corresponds to key (blk*256 + j), Row 2*j+1 corresponds to key (blk*256 + 128 + j)!
// Supports raw_mode=0 (v_raw already dequantized) or raw_mode=1 (multiply v_raw[r] by row_s[r] * w_s).
static inline minifloat256 bf16_128_to_f8_lo128(bfloat128 x) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(x, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 pk = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    pk = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_f8_mov_dual_group_pack_b(pk, SW_PACK21, (minifloat256)0);
}

void main(tensor v_raw, tensor pv, tensor v_scales, tensor row_s, tensor sv_t, tensor vh_q256,
          int Q, int P, int k_pad, int chunks, int raw_mode) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0];
    const int t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const bfloat128 zero_bf = (bfloat128)0.0f;
    const bfloat128 one0 = v_bf16_sel_less_u16_b(read_lane_id_2b_b(), (unsigned short)1u,
                                                 (bfloat128)1.0f, (bfloat128)0.0f);
    const minifloat256 tail_lo = bf16_128_to_f8_lo128(one0);
    const float sv_f = raw_mode ? s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, sv_t)) : 1.0f;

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

        float vsc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, 0, 0, 0}, v_scales));
        float inv_vs_f = 1.0f / vsc;
        float inv_vs_raw_f = sv_f * inv_vs_f;
        bfloat128 inv_vsb = (bfloat128)(bfloat)inv_vs_f;

        for (int blk = b_start; blk < b_end; ++blk) {
            const int src_base = blk << 8;
            const int dst_base = blk << 8;
            for (int j = 0; j < 128; ++j) {
                const int sl = src_base + j;
                const int sh = src_base + 128 + j;
                bfloat128 lo = zero_bf, hi = zero_bf;
                if (sl < P) {
                    lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sl, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                } else if (sl < kv_len) {
                    bfloat128 m_lo = inv_vsb;
                    if (raw_mode) {
                        float rs = s_f32_ld_g((__global__ float*)gen_addr((int5){sl - P, 0, 0, 0, 0}, row_s));
                        m_lo = (bfloat128)(bfloat)(rs * inv_vs_raw_f);
                    }
                    lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sl - P, 0, 0, 0}, v_raw), m_lo, 0, m_lo, 1, 0);
                }
                if (sh < P) {
                    hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sh, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                } else if (sh < kv_len) {
                    bfloat128 m_hi = inv_vsb;
                    if (raw_mode) {
                        float rs = s_f32_ld_g((__global__ float*)gen_addr((int5){sh - P, 0, 0, 0, 0}, row_s));
                        m_hi = (bfloat128)(bfloat)(rs * inv_vs_raw_f);
                    }
                    hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sh - P, 0, 0, 0}, v_raw), m_hi, 0, m_hi, 1, 0);
                }
                minifloat256 p0 = bf16_128_to_f8_lo128(lo);
                minifloat256 p1 = bf16_128_to_f8_lo128(hi);
                p0 = v_f8_mov_dual_group_b(tail_lo, 0xffffffff, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, p0);
                p0 = v_f8_mov_dual_group_b(tail_lo, 0xffffffff, 1, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, p0);
                p1 = v_f8_mov_dual_group_b(tail_lo, 0xffffffff, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, p1);
                p1 = v_f8_mov_dual_group_b(tail_lo, 0xffffffff, 1, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, p1);
                v_f8_st_tnsr((int5){0, dst_base + (j << 1), h, 0, 0}, vh_q256, p0);
                v_f8_st_tnsr((int5){0, dst_base + (j << 1) + 1, h, 0, 0}, vh_q256, p1);
            }
        }
    }
}
"""

SILU_MUL_QUANT_DQ_SCALAR_C = r"""
// GaudiInfer-style 100% 128-lane BF16 0-LUT fast_silu_bf16 + 4-tile interleaved DQ_QUAD & QUANT_QUAD!
// Adapted for Qwen-Image 2.1 scalar weight_scale (ZERO col_s HBM loads! Only 1 scalar alpha = row_s[r] * w_s!).
// 24 KiB stack-local VLM (activated[96]) caches all 96 tiles (width=12288) with 0 VRF spills!
static inline float64 fast_rcp_f32(float64 x) {
    int64 yi = (int64)0x7EF311C2 - *(const int64*)&x;
    float64 y = *(const float64*)&yi;
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    return y;
}

static inline bfloat128 fast_silu_bf16(bfloat128 x) {
    const bfloat128 xc = v_bf16_min_b(v_bf16_max_b(x, (bfloat)-80.0f, 0, x, 1, 0), (bfloat)80.0f, 0, x, 1, 0);
    const bfloat128 t = xc * (bfloat)-1.44269504f;
    const short128 n = v_convert_bf16_to_i16_b(t, SW_RHNE, (short128){0}, 1, 0);
    const bfloat128 f = t - v_convert_i16_to_bf16_b(n, 0, (bfloat128){0}, 1, 0);
    bfloat128 p = v_bf16_mac_b((bfloat128)(bfloat)0.2402265f, f, (bfloat128)(bfloat)0.6931472f, 0, 1, 0);
    p = v_bf16_mac_b(p, f, (bfloat128)(bfloat)1.0f, 0, 1, 0);
    const short128 bits = (n + (short128)127) << 7;
    const bfloat128 d = v_bf16_mac_b(p, *(const bfloat128*)&bits, (bfloat128)(bfloat)1.0f, 0, 1, 0);
    const short128 ri = (short128)0x7ef3 - *(const short128*)&d;
    bfloat128 r = *(const bfloat128*)&ri;
    r = r * ((bfloat128)(bfloat)2.0f - d * r);
    r = r * ((bfloat128)(bfloat)2.0f - d * r);
    return x * r;
}

#define DQ_QUAD(TIDX, M0, M1, M2, M3) do {                                                      \
    const int c0_ = (TIDX) * 128, c1_ = ((TIDX) + 1) * 128;                                     \
    const int c2_ = ((TIDX) + 2) * 128, c3_ = ((TIDX) + 3) * 128;                               \
    const bfloat128 g0_ = v_bf16_ld_tnsr_b((int5){c0_, row, 0, 0, 0}, raw) * alpha_b;           \
    const bfloat128 g1_ = v_bf16_ld_tnsr_b((int5){c1_, row, 0, 0, 0}, raw) * alpha_b;           \
    const bfloat128 g2_ = v_bf16_ld_tnsr_b((int5){c2_, row, 0, 0, 0}, raw) * alpha_b;           \
    const bfloat128 g3_ = v_bf16_ld_tnsr_b((int5){c3_, row, 0, 0, 0}, raw) * alpha_b;           \
    const bfloat128 u0_ = v_bf16_ld_tnsr_b((int5){c0_ + width, row, 0, 0, 0}, raw) * alpha_b;   \
    const bfloat128 u1_ = v_bf16_ld_tnsr_b((int5){c1_ + width, row, 0, 0, 0}, raw) * alpha_b;   \
    const bfloat128 u2_ = v_bf16_ld_tnsr_b((int5){c2_ + width, row, 0, 0, 0}, raw) * alpha_b;   \
    const bfloat128 u3_ = v_bf16_ld_tnsr_b((int5){c3_ + width, row, 0, 0, 0}, raw) * alpha_b;   \
    const bfloat128 v0_ = fast_silu_bf16(g0_) * u0_;                                            \
    const bfloat128 v1_ = fast_silu_bf16(g1_) * u1_;                                            \
    const bfloat128 v2_ = fast_silu_bf16(g2_) * u2_;                                            \
    const bfloat128 v3_ = fast_silu_bf16(g3_) * u3_;                                            \
    activated[(TIDX)] = v0_; activated[(TIDX) + 1] = v1_;                                       \
    activated[(TIDX) + 2] = v2_; activated[(TIDX) + 3] = v3_;                                   \
    (M0) = v_bf16_max_b((M0), v_bf16_abs_b(v0_, 0, v0_, 1, 0), 0, (M0), 1, 0);                  \
    (M1) = v_bf16_max_b((M1), v_bf16_abs_b(v1_, 0, v1_, 1, 0), 0, (M1), 1, 0);                  \
    (M2) = v_bf16_max_b((M2), v_bf16_abs_b(v2_, 0, v2_, 1, 0), 0, (M2), 1, 0);                  \
    (M3) = v_bf16_max_b((M3), v_bf16_abs_b(v3_, 0, v3_, 1, 0), 0, (M3), 1, 0);                  \
} while (0)

void main(tensor raw, tensor row_s, tensor w_s, tensor out_q, tensor out_scale, int width, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    bfloat128 activated[96];  // 24 KiB stack-local VLM for width=12288 (96 x 128)
    const int tiles = width >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const float ws_f = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, w_s));
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int row = r0; row < r1; ++row) {
        const float alpha_f = s_f32_ld_g((__global__ float*)gen_addr((int5){row, 0, 0, 0, 0}, row_s)) * ws_f;
        const bfloat128 alpha_b = (bfloat128)(bfloat)alpha_f;
        bfloat128 m0 = (bfloat128)0.0f, m1 = (bfloat128)0.0f, m2 = (bfloat128)0.0f, m3 = (bfloat128)0.0f;
        for (int t = 0; t < tiles; t += 4) {
            DQ_QUAD(t, m0, m1, m2, m3);
        }
        bfloat128 mb = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        float128 mf = v_convert_bf16_to_f32_all_b(mb, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(mf.v1, mf.v2, 0, mf.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = fast_rcp_f32(sc);
        bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int t = 0; t < tiles; t += 2) {
            bfloat128 s0 = activated[t] * inv_b;
            bfloat128 s1 = activated[t + 1] * inv_b;
            v_f8_st_tnsr((int5){t * 128, row, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){s0, s1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
        }
    }
}
"""

RES_ADALN_DQ_C = r"""
// qwen_res_adaln_quant with raw FP8 GEMM dequant folded in: mid = x + res_raw * (row_s[r] * w_s) * gate.
static inline float64 fast_rcp_f32(float64 x) {
    int64 yi = (int64)0x7EF311C2 - *(const int64*)&x;
    float64 y = *(const float64*)&yi;
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    y = y * ((float64)2.0f - x * y);
    return y;
}
void main(tensor x, tensor res_raw, tensor gate, tensor scale_p1, tensor row_s, tensor w_s,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, float inv_dim, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;
    const float ws_f = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, w_s));
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    bfloat128 row_vlm[32];

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int r = r0; r < r1; ++r) {
        const float alpha_f = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, row_s)) * ws_f;
        const bfloat128 alpha_b = (bfloat128)(bfloat)alpha_f;
        float64 s0 = 0.0f, s1 = 0.0f, q0 = 0.0f, q1 = 0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            int5 p0 = {c0, r, 0, 0, 0}, p1 = {c1, r, 0, 0, 0};
            bfloat128 g0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, gate), alpha_b, 0, alpha_b, 1, 0);
            bfloat128 g1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, gate), alpha_b, 0, alpha_b, 1, 0);
            bfloat128 x0 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p0, res_raw), g0, v_bf16_ld_tnsr_b(p0, x), 0, 1, 0);
            bfloat128 x1 = v_bf16_mac_b(v_bf16_ld_tnsr_b(p1, res_raw), g1, v_bf16_ld_tnsr_b(p1, x), 0, 1, 0);
            v_bf16_st_tnsr(p0, out_x, x0);
            v_bf16_st_tnsr(p1, out_x, x1);
            row_vlm[j] = x0; row_vlm[j + 1] = x1;
            float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
            s0 = s0 + (f0.v1 + f0.v2);
            s1 = s1 + (f1.v1 + f1.v2);
            q0 = v_f32_mac_b(f0.v1, f0.v1, q0, 0, 1, 0); q0 = v_f32_mac_b(f0.v2, f0.v2, q0, 0, 1, 0);
            q1 = v_f32_mac_b(f1.v1, f1.v1, q1, 0, 1, 0); q1 = v_f32_mac_b(f1.v2, f1.v2, q1, 0, 1, 0);
        }
        float64 mean = v_f32_reduce_nolut_noshuffle_add(s0 + s1, m32) * inv_dim;
        float64 mean_sq = v_f32_reduce_nolut_noshuffle_add(q0 + q1, m32) * inv_dim;
        float64 var = v_f32_max_b(mean_sq - mean * mean, 0.0f, 0, mean, 1, 0);
        float64 half_x = 0.5f * (var + eps);
        float64 rstd = rsqrt_quake_f32(var + eps);
        rstd = rstd * (1.5f - half_x * rstd * rstd);
        rstd = rstd * (1.5f - half_x * rstd * rstd);

        bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128, c1 = c0 + 128;
            float128 f0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 f1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 n0 = v_convert_f32_to_bf16_all_b((float128){(f0.v1 - mean) * rstd, (f0.v2 - mean) * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 n1 = v_convert_f32_to_bf16_all_b((float128){(f1.v1 - mean) * rstd, (f1.v2 - mean) * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 y0 = v_bf16_mul_b(n0, v_bf16_ld_tnsr_b((int5){c0, 0, 0, 0, 0}, scale_p1), 0, n0, 1, 0);
            bfloat128 y1 = v_bf16_mul_b(n1, v_bf16_ld_tnsr_b((int5){c1, 0, 0, 0, 0}, scale_p1), 0, n1, 1, 0);
            row_vlm[j] = y0; row_vlm[j + 1] = y1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, amax_b1, 1, 0);
        }
        float128 amax_f = v_convert_bf16_to_f32_all_b(v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0), 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0), m32);
        float64 sc = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc, 0, 0);
        float64 inv_s = fast_rcp_f32(sc);
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int j = 0; j < n128; j += 2) {
            bfloat128 z0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
            bfloat128 z1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){z0, z1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

HND_MERGE2_QUANT_C = r"""
// Fused 2-block online softmax merge (o0, s0, m0, o1, s1, m1) + v_scale + HND->NHD + per-row FP8 quant!
// Eliminates o_merged [32, Q, 128] BF16 HBM write+read (~268 MB/L at 4MP!).
static inline float64 fast_exp_neg_f32(float64 x) {
    // x <= 0.0 -> exp(x) = 2^(x * log2(e))
    float64 t = v_f32_max_b(x * 1.44269504f, -120.0f, 0, x, 1, 0) + 127.0f;
    int64 n = v_convert_f32_to_i32_b(t, SW_RHNE, (int64){0}, 1, 0);
    float64 f = t - v_convert_i32_to_f32_b(n, 0, (float64){0}, 1, 0);
    float64 p = v_f32_mac_b((float64)0.23842697f, f, (float64)0.7034453f, 0, 1, 0);
    p = v_f32_mac_b(p, f, (float64)1.00044307f, 0, 1, 0);
    int64 b = n << 23;
    float64 e = p * *(const float64*)&b;
    return v_f32_sel_less_f32_b(x, -80.0f, 0.0f, e, 0, e, 1, 0);
}

void main(tensor o0_in, tensor s0_in, tensor m0_in, tensor o1_in, tensor s1_in, tensor m1_in,
          tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    const int dg_all = SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    bfloat128 row0_vlm[32];
    float64 hs_vlm[8], e0_vlm[8], e1_vlm[8];

    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int g = 0; g < 8; ++g) {
        const int h0 = g << 2;
        float64 v = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, h0, 0, 0, 0}, head_scales));
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, h0 + 1, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, h0 + 2, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        v = v_f32_mov_dual_group_b((float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, h0 + 3, 0, 0, 0}, head_scales)),
                                   0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, v, 1, 0);
        hs_vlm[g] = v;
    }

    for (int r_blk = r0; r_blk < r1; r_blk += 8) {
        const int r_end = (r_blk + 8 < r1) ? (r_blk + 8) : r1;
        for (int g = 0; g < 8; ++g) {
            const int h0 = g << 2;
            float64 s0v = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, s0_in);
            float64 m0v = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, m0_in);
            float64 s1v = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, s1_in);
            float64 m1v = v_f32_ld_tnsr_b((int5){r_blk, h0, 0, 0, 0}, m1_in);
            s0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, s0_in), 0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s0v, 1, 0);
            s0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, s0_in), 0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s0v, 1, 0);
            s0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, s0_in), 0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s0v, 1, 0);
            m0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, m0_in), 0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m0v, 1, 0);
            m0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, m0_in), 0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m0v, 1, 0);
            m0v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, m0_in), 0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m0v, 1, 0);
            s1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, s1_in), 0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s1v, 1, 0);
            s1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, s1_in), 0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s1v, 1, 0);
            s1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, s1_in), 0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, s1v, 1, 0);
            m1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 1, 0, 0, 0}, m1_in), 0xFFFFFFFF, 0, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m1v, 1, 0);
            m1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 2, 0, 0, 0}, m1_in), 0xFFFFFFFF, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m1v, 1, 0);
            m1v = v_f32_mov_dual_group_b(v_f32_ld_tnsr_b((int5){r_blk, h0 + 3, 0, 0, 0}, m1_in), 0xFFFFFFFF, 0, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m1v, 1, 0);
            float64 mm = v_f32_max_b(m0v, m1v, 0, m0v, 1, 0);
            float64 w0 = fast_exp_neg_f32(m0v - mm);
            float64 w1 = fast_exp_neg_f32(m1v - mm);
            float64 denom = v_f32_max_b(w0 * s0v + w1 * s1v, 1e-12f, 0, s0v, 1, 0);
            float64 inv_d = hs_vlm[g] / denom;
            e0_vlm[g] = w0 * inv_d;
            e1_vlm[g] = w1 * inv_d;
        }
        for (int k = 0; r_blk + k < r_end; ++k) {
            const int r = r_blk + k;
            const uchar256 lut0 = (uchar256)(uint64)(0x80808080u + (unsigned)k * 0x01010101u);
            bfloat128 amax0 = (bfloat128)0.0f;
            for (int g = 0; g < 8; ++g) {
                const int h0 = g << 2;
                float64 a0 = v_f32_mov_group_b(v_f32_shuffle_b(e0_vlm[g], lut0, 0, e0_vlm[g], 1, 0), 0xFFFFFFFF, dg_all, e0_vlm[g], 1, 0);
                float64 a1 = v_f32_mov_group_b(v_f32_shuffle_b(e1_vlm[g], lut0, 0, e1_vlm[g], 1, 0), 0xFFFFFFFF, dg_all, e1_vlm[g], 1, 0);
#define MERGE_HEAD_D(D) do {                                                                            \
                    const int mdg_all_ = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                                         SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;  \
                    float64 c0 = v_f32_mov_dual_group_all_b(a0, 0xFFFFFFFF, (D), (D), (D), (D), mdg_all_, a0, 1, 0);         \
                    float64 c1 = v_f32_mov_dual_group_all_b(a1, 0xFFFFFFFF, (D), (D), (D), (D), mdg_all_, a1, 1, 0);         \
                    bfloat128 b0 = v_convert_f32_to_bf16_all_b((float128){c0, c0}, SW_RHNE, (bfloat128){0}, 1, 0);           \
                    bfloat128 b1 = v_convert_f32_to_bf16_all_b((float128){c1, c1}, SW_RHNE, (bfloat128){0}, 1, 0);           \
                    bfloat128 v = v_bf16_mac_b(v_bf16_ld_tnsr_b((int5){0, r, h0 + (D), 0, 0}, o1_in), b1,                    \
                                  v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h0 + (D), 0, 0}, o0_in), b0, 0, b0, 1, 0), 0, 1, 0); \
                    row0_vlm[h0 + (D)] = v;                                                                                   \
                    amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v, 0, v, 1, 0), 0, amax0, 1, 0);                                \
                } while (0)
                MERGE_HEAD_D(0);
                MERGE_HEAD_D(1);
                MERGE_HEAD_D(2);
                MERGE_HEAD_D(3);
#undef MERGE_HEAD_D
            }
            float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
            float64 sc0 = v_f32_max_b(
                v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32),
                1e-12f, 0, af0.v1, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
            float64 is0 = (float64)1.0f / sc0;
            bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, (bfloat128){0}, 1, 0);
            for (int h = 0; h < 32; h += 2) {
                bfloat128 z0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
                bfloat128 z1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
                v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q,
                    v_convert_bf16_to_f8_all_b((bfloat256){z0, z1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

HND_PV256_QUANT_C = r"""
// HND->NHD + per-row FP8 quant directly from pv256 o_aug [32, rows, 256] BF16 (cols 0..127=P@V, col 128=P@1)!
void main(tensor o_aug, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    bfloat128 row0_vlm[32];
    float hs[32];
    for (int h = 0; h < 32; ++h) {
        hs[h] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, 0, 0, 0}, head_scales));
    }
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax0 = (bfloat128)0.0f;
        for (int h = 0; h < 32; ++h) {
            bfloat sm_b = s_bf16_ld_g((__global__ bfloat*)gen_addr((int5){128, r, h, 0, 0}, o_aug));
            float sm_f = (float)sm_b;
            if (sm_f < 1e-12f) sm_f = 1e-12f;
            bfloat128 eff = (bfloat128)(bfloat)(hs[h] / sm_f);
            bfloat128 v = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, o_aug), eff, 0, eff, 1, 0);
            row0_vlm[h] = v;
            amax0 = v_bf16_max_b(amax0, v_bf16_abs_b(v, 0, v, 1, 0), 0, amax0, 1, 0);
        }
        float128 af0 = v_convert_bf16_to_f32_all_b(amax0, 0, (float128){0}, 1, 0);
        float64 sc0 = v_f32_max_b(
            v_f32_reduce_nolut_noshuffle_max(v_f32_max_b(af0.v1, af0.v2, 0, af0.v1, 1, 0), m32),
            1e-12f, 0, af0.v1, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, sc0, 0, 0);
        float64 is0 = (float64)1.0f / sc0;
        bfloat128 isb0 = v_convert_f32_to_bf16_all_b((float128){is0, is0}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 32; h += 2) {
            bfloat128 z0 = v_bf16_mul_b(row0_vlm[h], isb0, 0, isb0, 1, 0);
            bfloat128 z1 = v_bf16_mul_b(row0_vlm[h + 1], isb0, 0, isb0, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q,
                v_convert_bf16_to_f8_all_b((bfloat256){z0, z1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

GLUE_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <tpc_kernel_lib_interface.h>

extern "C" {
extern const unsigned char exp_u16_vlm20_start[], exp_u16_vlm20_end[];
extern const unsigned char exp_u8_vlm20_start[], exp_u8_vlm20_end[];
extern const unsigned char exp_u8_nosum_vlm20_start[], exp_u8_nosum_vlm20_end[];
extern const unsigned char exp_u8_nosum_2pass_start[], exp_u8_nosum_2pass_end[];
extern const unsigned char qk_rope_v2_start[], qk_rope_v2_end[];
extern const unsigned char v_quant_pv256_start[], v_quant_pv256_end[];
extern const unsigned char silu_dq_start[], silu_dq_end[];
extern const unsigned char res_adaln_dq_start[], res_adaln_dq_end[];
extern const unsigned char hnd_merge2_start[], hnd_merge2_end[];
extern const unsigned char hnd_pv256_start[], hnd_pv256_end[];
}

struct ExpPrm { int32_t valid_keys; };
struct QkV2Prm { int32_t raw_mode; float eps; float q_scale; };
struct V256Prm { int32_t chunks; int32_t raw_mode; };
struct ResDqPrm { float eps; };

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static tpc_lib_api::GlueCodeReturn copy_elf(
    tpc_lib_api::HabanaKernelInstantiation* out, const unsigned char* a, const unsigned char* b) {
    unsigned cap = out->kernel.elfSize;
    unsigned sz = static_cast<unsigned>(b - a);
    out->kernel.elfSize = sz;
    if (!out->kernel.kernelElf || cap < sz) return tpc_lib_api::GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, a, sz);
    return tpc_lib_api::GLUE_SUCCESS;
}

extern "C" {
uint64_t GetLibVersion() { return 1; }

tpc_lib_api::GlueCodeReturn GetKernelGuids(
    tpc_lib_api::DeviceId device, uint32_t* count, tpc_lib_api::GuidInfo* guids) {
    static const char* names[] = {
        "p3_exp_u16_vlm20", "p3_exp_u8_vlm20", "p3_exp_u8_nosum_vlm20", "p3_exp_u8_nosum_2pass",
        "p3_qk_rope_v2", "p3_v_quant_pv256", "p3_silu_dq", "p3_res_adaln_dq", "p3_hnd_merge2", "p3_hnd_pv256",
    };
    const uint32_t n = sizeof(names) / sizeof(names[0]);
    const uint32_t cap = *count;
    *count = (device == tpc_lib_api::DEVICE_ID_GAUDI2) ? n : 0;
    if (guids && cap >= n && *count) {
        for (uint32_t i = 0; i < n; ++i) {
            std::memset(&guids[i], 0, sizeof(guids[i]));
            std::strcpy(guids[i].name, names[i]);
        }
    }
    return tpc_lib_api::GLUE_SUCCESS;
}

tpc_lib_api::GlueCodeReturn GetShapeInference(
    tpc_lib_api::DeviceId device, const tpc_lib_api::ShapeInferenceParams* p, tpc_lib_api::ShapeInferenceOutput* out) {
    using namespace tpc_lib_api;
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    auto exp_si = [&](bool has_sum) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = sg; o0.dataType = DATA_F8_143;
        int nst = has_sum ? 2 : 1;
        for (int i = 1; i <= nst; ++i) {
            auto& ox = out->outputTensors[i]->geometry;
            std::memset(&ox, 0, sizeof(ox));
            ox.dims = 1; ox.dataType = DATA_F32;
            ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    };
    if (!std::strcmp(name, "p3_exp_u16_vlm20") || !std::strcmp(name, "p3_exp_u8_vlm20")) return exp_si(true);
    if (!std::strcmp(name, "p3_exp_u8_nosum_vlm20") || !std::strcmp(name, "p3_exp_u8_nosum_2pass")) return exp_si(false);
    if (!std::strcmp(name, "p3_qk_rope_v2")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[2]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511ULL) / 512ULL) * 512ULL;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(o0)); o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128; o0.maxSizes[1] = o0.minSizes[1] = Q; o0.maxSizes[2] = o0.minSizes[2] = 32;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(o1)); o1.dims = 3; o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = 128; o1.maxSizes[1] = o1.minSizes[1] = k_pad; o1.maxSizes[2] = o1.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3_v_quant_pv256")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t k_pad = ((P + Q + 511ULL) / 512ULL) * 512ULL;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(o0)); o0.dims = 3; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 256; o0.maxSizes[1] = o0.minSizes[1] = k_pad; o0.maxSizes[2] = o0.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3_silu_dq")) {
        const auto& rg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(o0)); o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = rg.maxSizes[0] / 2; o0.maxSizes[1] = o0.minSizes[1] = rg.maxSizes[1];
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(o1)); o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3_res_adaln_dq")) {
        const auto& xg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry; o0 = xg; o0.dataType = DATA_BF16;
        auto& o1 = out->outputTensors[1]->geometry; o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(o2)); o2.dims = 1; o2.dataType = DATA_F32;
        o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3_hnd_merge2") || !std::strcmp(name, "p3_hnd_pv256")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(o0)); o0.dims = 2; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 4096; o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(o1)); o1.dims = 1; o1.dataType = DATA_F32;
        o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

tpc_lib_api::GlueCodeReturn InstantiateTpcKernel(
    tpc_lib_api::HabanaKernelParams* p, tpc_lib_api::HabanaKernelInstantiation* out) {
    using namespace tpc_lib_api;
    const char* name = p->guid.name;
    auto exp_common = [&](bool has_sum, bool single_read, const unsigned char* a, const unsigned char* b) {
        const auto* prm = static_cast<const ExpPrm*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0], rows = sg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0];
        std::memset(&ia, 0, sizeof(ia)); ia.allRequired = 0; ia.fullyAccessedOnce = single_read ? 1 : 0;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        int n_stat = has_sum ? 2 : 1;
        for (int oi = 1; oi <= n_stat; ++oi) {
            auto& ox = out->outputTensorAccessPattern[oi];
            std::memset(&ox, 0, sizeof(ox)); ox.noRmwAccess = 1; ox.fullyWritten = 1;
            ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, a, b);
    };
    if (!std::strcmp(name, "p3_exp_u16_vlm20")) return exp_common(true, true, exp_u16_vlm20_start, exp_u16_vlm20_end);
    if (!std::strcmp(name, "p3_exp_u8_vlm20")) return exp_common(true, true, exp_u8_vlm20_start, exp_u8_vlm20_end);
    if (!std::strcmp(name, "p3_exp_u8_nosum_vlm20")) return exp_common(false, true, exp_u8_nosum_vlm20_start, exp_u8_nosum_vlm20_end);
    if (!std::strcmp(name, "p3_exp_u8_nosum_2pass")) return exp_common(false, false, exp_u8_nosum_2pass_start, exp_u8_nosum_2pass_end);

    if (!std::strcmp(name, "p3_qk_rope_v2")) {
        const auto* prm = static_cast<const QkV2Prm*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t P = p->inputTensors[2].geometry.maxSizes[2];
        uint64_t k_pad = p->outputTensors[1].geometry.maxSizes[1];
        uint64_t n_strips = std::max<uint64_t>(32ULL, (Q + 63ULL) / 64ULL);
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = n_strips; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (uint32_t i = 0; i < 9; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        for (uint32_t i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1;
        }
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), uint32_t(n_strips),
                         uint32_t(prm->raw_mode), f2u(prm->eps), f2u(prm->q_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 7;
        return copy_elf(out, qk_rope_v2_start, qk_rope_v2_end);
    }
    if (!std::strcmp(name, "p3_v_quant_pv256")) {
        const auto* prm = static_cast<const V256Prm*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t k_pad = p->outputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * prm->chunks; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (uint32_t i = 0; i < 5; ++i) {
            std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
            out->inputTensorAccessPattern[i].allRequired = 1;
        }
        auto& oa = out->outputTensorAccessPattern[0];
        std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(k_pad), uint32_t(prm->chunks), uint32_t(prm->raw_mode)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 5;
        return copy_elf(out, v_quant_pv256_start, v_quant_pv256_end);
    }
    if (!std::strcmp(name, "p3_silu_dq")) {
        uint64_t width = p->outputTensors[0].geometry.maxSizes[0];
        uint64_t rows = p->outputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& i0 = out->inputTensorAccessPattern[0];
        std::memset(&i0, 0, sizeof(i0)); i0.fullyAccessedOnce = 1;
        i0.mapping[0] = {0, 0.0f, 0.0f, float(2 * width - 1), true}; i0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int i = 1; i <= 2; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(width - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(o1)); o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(width), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 2;
        return copy_elf(out, silu_dq_start, silu_dq_end);
    }
    if (!std::strcmp(name, "p3_res_adaln_dq")) {
        const auto* prm = static_cast<const ResDqPrm*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0], rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 2; ++i) {
            auto& ia = out->inputTensorAccessPattern[i];
            std::memset(&ia, 0, sizeof(ia)); ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        for (int i = 2; i < 6; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) {
            auto& oa = out->outputTensorAccessPattern[i];
            std::memset(&oa, 0, sizeof(oa)); oa.noRmwAccess = 1; oa.fullyWritten = 1;
            oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true}; oa.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        }
        auto& o2 = out->outputTensorAccessPattern[2];
        std::memset(&o2, 0, sizeof(o2)); o2.noRmwAccess = 1; o2.fullyWritten = 1; o2.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 4;
        return copy_elf(out, res_adaln_dq_start, res_adaln_dq_end);
    }
    if (!std::strcmp(name, "p3_hnd_merge2")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i : {0, 3}) {
            auto& ia = out->inputTensorAccessPattern[i];
            std::memset(&ia, 0, sizeof(ia)); ia.fullyAccessedOnce = 1;
            ia.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false}; ia.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        }
        for (int i : {1, 2, 4, 5, 6}) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(o1)); o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)}; std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_merge2_start, hnd_merge2_end);
    }
    if (!std::strcmp(name, "p3_hnd_pv256")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& i0 = out->inputTensorAccessPattern[0];
        std::memset(&i0, 0, sizeof(i0)); i0.fullyAccessedOnce = 1;
        i0.mapping[0] = {0, 0.0f, 0.0f, 255.0f, true}; i0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false}; i0.mapping[2] = {0, 0.0f, 0.0f, 31.0f, true};
        std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[1].allRequired = 1;
        auto& o0 = out->outputTensorAccessPattern[0];
        std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, 4095.0f, true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o1 = out->outputTensorAccessPattern[1];
        std::memset(&o1, 0, sizeof(o1)); o1.noRmwAccess = 1; o1.fullyWritten = 1; o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
        uint32_t sp[] = {uint32_t(rows)}; std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_pv256_start, hnd_pv256_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include <cstring>

struct QkV2Prm { int32_t raw_mode; float eps; float q_scale; };
struct V256Prm { int32_t chunks; int32_t raw_mode; };
struct ResDqPrm { float eps; };

static habana::PartialOutputMetaDataVector meta_qk_v2(const at::Stack& s) {
    auto qr = s.at(0).toTensor();
    auto pk = s.at(2).toTensor();
    int64_t Q = qr.size(0), P = pk.size(0);
    int64_t k_pad = ((P + Q + 511) / 512) * 512;
    return {{at::kBFloat16, {32, Q, 128}}, {at::kBFloat16, {32, k_pad, 128}}};
}
static std::shared_ptr<void> fill_qk_v2(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkV2Prm);
    params->raw_mode = static_cast<int32_t>(s.at(9).toInt());
    params->eps = static_cast<float>(s.at(10).toDouble());
    params->q_scale = static_cast<float>(s.at(11).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qk_v2(
    const at::Tensor& qr, const at::Tensor& kr, const at::Tensor& pk, const at::Tensor& qw, const at::Tensor& kw,
    const at::Tensor& pe, const at::Tensor& rs, const at::Tensor& sq, const at::Tensor& sk,
    int64_t raw_mode, double eps, double q_scale) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::qk_rope_v2");
    auto r = op.execute({qr, kr, pk, qw, kw, pe, rs, sq, sk, raw_mode, eps, q_scale});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_v256(const at::Stack& s) {
    auto vr = s.at(0).toTensor();
    auto pv = s.at(1).toTensor();
    int64_t k_pad = ((vr.size(0) + pv.size(0) + 511) / 512) * 512;
    return {{at::kFloat8_e4m3fn, {32, k_pad, 256}}};
}
static std::shared_ptr<void> fill_v256(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(V256Prm);
    params->chunks = static_cast<int32_t>(s.at(5).toInt());
    params->raw_mode = static_cast<int32_t>(s.at(6).toInt());
    return params;
}
static at::Tensor exec_v256(
    const at::Tensor& vr, const at::Tensor& pv, const at::Tensor& vs, const at::Tensor& rs, const at::Tensor& sv,
    int64_t chunks, int64_t raw_mode) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::v_quant_pv256");
    return op.execute({vr, pv, vs, rs, sv, chunks, raw_mode})[0];
}

static habana::PartialOutputMetaDataVector meta_silu_dq(const at::Stack& s) {
    auto raw = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {raw.size(0), raw.size(1) / 2}}, {at::kFloat, {raw.size(0)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_silu_dq(
    const at::Tensor& raw, const at::Tensor& rs, const at::Tensor& ws) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::silu_dq");
    auto r = op.execute({raw, rs, ws});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_res_dq(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {{at::kBFloat16, {x.size(0), x.size(1)}}, {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}}, {at::kFloat, {x.size(0)}}};
}
static std::shared_ptr<void> fill_res_dq(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResDqPrm);
    params->eps = static_cast<float>(s.at(6).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res_dq(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate, const at::Tensor& sp1,
    const at::Tensor& rs, const at::Tensor& ws, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::res_adaln_dq");
    auto r = op.execute({x, res, gate, sp1, rs, ws, eps});
    return {r[0], r[1], r[2]};
}

static habana::PartialOutputMetaDataVector meta_hnd_m2(const at::Stack& s) {
    auto o0 = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {o0.size(1), 4096}}, {at::kFloat, {o0.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd_m2(
    const at::Tensor& o0, const at::Tensor& s0, const at::Tensor& m0,
    const at::Tensor& o1, const at::Tensor& s1, const at::Tensor& m1, const at::Tensor& hs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::hnd_merge2");
    auto r = op.execute({o0, s0, m0, o1, s1, m1, hs});
    return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_hnd_pv256(const at::Stack& s) {
    auto o = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {o.size(1), 4096}}, {at::kFloat, {o.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd_pv256(const at::Tensor& o, const at::Tensor& hs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3_op::hnd_pv256");
    auto r = op.execute({o, hs});
    return {r[0], r[1]};
}

TORCH_LIBRARY(p3_op, m) {
    m.def("qk_rope_v2(Tensor qr, Tensor kr, Tensor pk, Tensor qw, Tensor kw, Tensor pe, Tensor rs, Tensor sq, Tensor sk, int raw_mode, float eps, float q_scale) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3_op::qk_rope_v2", "p3_qk_rope_v2", meta_qk_v2, fill_qk_v2);
    m.def("v_quant_pv256(Tensor vr, Tensor pv, Tensor vs, Tensor rs, Tensor sv, int chunks, int raw_mode) -> Tensor");
    habana::custom_op::registerUserCustomOp("p3_op::v_quant_pv256", "p3_v_quant_pv256", meta_v256, fill_v256);
    m.def("silu_dq(Tensor raw, Tensor rs, Tensor ws) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3_op::silu_dq", "p3_silu_dq", meta_silu_dq, nullptr);
    m.def("res_adaln_dq(Tensor x, Tensor res, Tensor gate, Tensor sp1, Tensor rs, Tensor ws, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3_op::res_adaln_dq", "p3_res_adaln_dq", meta_res_dq, fill_res_dq);
    m.def("hnd_merge2(Tensor o0, Tensor s0, Tensor m0, Tensor o1, Tensor s1, Tensor m1, Tensor hs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3_op::hnd_merge2", "p3_hnd_merge2", meta_hnd_m2, nullptr);
    m.def("hnd_pv256(Tensor o, Tensor hs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3_op::hnd_pv256", "p3_hnd_pv256", meta_hnd_pv256, nullptr);
}
TORCH_LIBRARY_IMPL(p3_op, HPU, m) {
    m.impl("qk_rope_v2", exec_qk_v2);
    m.impl("v_quant_pv256", exec_v256);
    m.impl("silu_dq", exec_silu_dq);
    m.impl("res_adaln_dq", exec_res_dq);
    m.impl("hnd_merge2", exec_hnd_m2);
    m.impl("hnd_pv256", exec_hnd_pv256);
}
"""

RMW_TEST_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Binding {
    std::string name;
    int buffer;
    uint64_t offset;
    unsigned dims;
    uint64_t sizes[4];
    uint64_t id;
};
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> secs;
    std::vector<synTensor> tensors;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t head_strides[6] = {};
    uint64_t workspace = 0;
    unsigned gh = 1;
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        for (auto t : tensors) synTensorDestroy(t);
        for (auto s : secs) synSectionDestroy(s);
        if (graph) synGraphDestroy(graph);
    }
};
static void chk(synStatus s, const char* w) { if (s != synSuccess) throw std::runtime_error(std::string(w) + "=" + std::to_string(s)); }
static synSectionHandle mk_sec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s = nullptr;
    chk(synSectionCreate(&s, 0, p.graph), "sec");
    chk(synSectionSetPersistent(s, pers), "pers");
    chk(synSectionSetRMW(s, rmw), "rmw");
    p.secs.push_back(s); return s;
}
static synTensor mk_t(Plan& p, const std::string& nm, unsigned dims, uint64_t d0, uint64_t d1,
                      synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensorDescriptor desc{}; desc.m_dataType = dt; desc.m_dims = dims;
    desc.m_sizes[0] = d0; desc.m_sizes[1] = d1; desc.m_name = nm.c_str();
    synTensor t = nullptr;
    chk(synTensorCreate(&t, &desc, sec, off), "t");
    p.tensors.push_back(t); return t;
}
static synTensor mk_p(Plan& p, const std::string& nm, int buf, uint64_t off, unsigned dims,
                      uint64_t d0, uint64_t d1, synDataType dt, synSectionHandle sec) {
    synTensor t = mk_t(p, nm, dims, d0, d1, dt, sec, off);
    Binding b{nm, buf, off, dims, {d0, d1, 1, 1}, 0};
    p.bindings.push_back(b); return t;
}

extern "C" void* build_p3_rmw_plan(
    const char* exp_guid, int has_sum, unsigned v_dim,
    unsigned queries, unsigned keys, unsigned k_stride, unsigned valid_keys,
    unsigned gh, unsigned tile, unsigned slots, unsigned p_slots, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * score_bytes > 16ULL * 1024ULL * 1024ULL) return nullptr;
        uint64_t k_hs = (uint64_t)k_stride * 128ULL * 2ULL;
        uint64_t v_hs = (uint64_t)k_stride * (uint64_t)v_dim * 1ULL;
        uint64_t stat_s = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->gh = gh;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = k_hs;
        plan->head_strides[2] = v_hs;
        plan->head_strides[3] = (uint64_t)queries * v_dim * 2;
        plan->head_strides[4] = stat_s;
        plan->head_strides[5] = stat_s;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        std::vector<synSectionHandle> p_secs;
        for (unsigned k = 0; k < p_slots; ++k) p_secs.push_back(mk_sec(*plan, false, false));

        unsigned tph = (queries + tile - 1) / tile, nops = gh * tph;
        unsigned ax1 = 1, ax0 = 0;
        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, 128, queries * gh, syn_type_bf16, io[0]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, v_dim, queries * gh, syn_type_bf16, io[3]);

        std::vector<synTensor> kh(gh), vh(gh), sh(gh), mh(gh);
        for (unsigned h = 0; h < gh; ++h) {
            kh[h] = mk_p(*plan, "k" + std::to_string(h), 1, h * k_hs, 2, 128, keys, syn_type_bf16, io[1]);
            vh[h] = mk_p(*plan, "v" + std::to_string(h), 2, h * v_hs, 2, v_dim, keys, syn_type_fp8_143, io[2]);
            if (has_sum) sh[h] = mk_p(*plan, "s" + std::to_string(h), 4, h * stat_s, 1, queries, 1, syn_type_float, io[4]);
            mh[h] = mk_p(*plan, "m" + std::to_string(h), 5, h * stat_s, 1, queries, 1, syn_type_float, io[5]);
        }

        std::vector<synTensor> qt(nops), ot(nops), st(nops), mt(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                std::string sf = std::to_string(op);
                qt[op] = mk_t(*plan, "qt" + sf, 2, 128, rows, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*plan, "ot" + sf, 2, v_dim, rows, syn_type_bf16, nullptr, 0);
                if (has_sum) st[op] = (tph == 1) ? sh[h] : mk_t(*plan, "st" + sf, 1, rows, 1, syn_type_float, nullptr, 0);
                mt[op] = (tph == 1) ? mh[h] : mk_t(*plan, "mt" + sf, 1, rows, 1, syn_type_float, nullptr, 0);
                oh[op] = h; orows[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, ot.data(), &o_full, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
        if (tph > 1) {
            for (unsigned h = 0; h < gh; ++h) {
                if (has_sum) chk(synNodeCreate(plan->graph, &st[h * tph], &sh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
                chk(synNodeCreate(plan->graph, &mt[h * tph], &mh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cm" + std::to_string(h)).c_str(), nullptr, nullptr), "cm");
            }
        }
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            s_t[i] = mk_t(*plan, "s_i" + std::to_string(i), 2, keys, orows[i], syn_type_bf16, rmw_s, (i % slots) * score_bytes);
            p_t[i] = mk_t(*plan, "p_i" + std::to_string(i), 2, keys, orows[i], syn_type_fp8_143, p_secs[i % p_slots], 0);
        }
        synGEMMParams qkp(false, true), avp(false, false);
        struct { int32_t valid_keys; } emp{static_cast<int32_t>(valid_keys)};
        std::vector<synNodeId> qid(nops), eid(nops), aid(nops);
        auto eqk = [&](unsigned i) {
            synTensor in[] = {qt[i], kh[oh[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + std::to_string(i)).c_str(), &qid[i], nullptr, nullptr), "qk");
        };
        auto esp = [&](unsigned i) {
            if (has_sum) {
                synTensor eo[] = {p_t[i], st[i], mt[i]};
                chk(synNodeCreateWithId(plan->graph, &s_t[i], eo, 1, 3, &emp, sizeof(emp), exp_guid, ("em" + std::to_string(i)).c_str(), &eid[i], nullptr, nullptr), "em");
            } else {
                synTensor eo[] = {p_t[i], mt[i]};
                chk(synNodeCreateWithId(plan->graph, &s_t[i], eo, 1, 2, &emp, sizeof(emp), exp_guid, ("em" + std::to_string(i)).c_str(), &eid[i], nullptr, nullptr), "em");
            }
            synTensor ain[] = {p_t[i], vh[oh[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &ot[i], 2, 1, &avp, sizeof(avp), "gemm", ("av" + std::to_string(i)).c_str(), &aid[i], nullptr, nullptr), "av");
        };
        eqk(0);
        for (unsigned i = 1; i < nops; ++i) { eqk(i); esp(i - 1); }
        esp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) chk(synNodeDependencySet(plan->graph, &aid[i - slots], &qid[i], 1, 1), "sr");
            if (i >= 1) {
                chk(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qo");
                chk(synNodeDependencySet(plan->graph, &qid[i], &aid[i - 1], 1, 1), "qa");
                chk(synNodeDependencySet(plan->graph, &aid[i - 1], &aid[i], 1, 1), "ao");
            }
        }
        chk(synGraphCompile(&plan->recipe, plan->graph, rname, nullptr), "compile");
        chk(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> nms; for (auto& b : plan->bindings) nms.push_back(b.name.c_str());
        std::vector<uint64_t> ids(plan->bindings.size());
        chk(synTensorRetrieveIds(plan->recipe, nms.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(plan->bindings.size());
        for (size_t i = 0; i < plan->bindings.size(); ++i) {
            synLaunchTensorInfo inf{}; inf.tensorName = plan->bindings[i].name.c_str();
            inf.tensorId = ids[i]; inf.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) inf.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = inf;
        }
        return plan.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "build_p3_rmw_plan ERROR: %s\n", e.what());
        return nullptr;
    }
}
extern "C" uint64_t p3_plan_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int p3_launch_plan(void* h, void* strm, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h);
    auto* inf = p.launch_info.data();
    size_t n = p.bindings.size();
    for (unsigned hd = 0; hd < heads; hd += p.gh) {
        for (size_t i = 0; i < n; ++i) {
            auto& b = p.bindings[i];
            inf[i].pTensorAddress = base[b.buffer] + b.offset + (uint64_t)hd * p.head_strides[b.buffer];
        }
        synStatus st = synLaunch(static_cast<synStreamHandle>(strm), inf, n, ws, p.recipe, 0);
        if (st != synSuccess) return (int)st;
    }
    return 0;
}
extern "C" void p3_destroy_plan(void* h) { delete static_cast<Plan*>(h); }
"""


def build_all():
    kernels = [
        ("exp_u16_vlm20", EXP_U16_VLM20_C),
        ("exp_u8_vlm20", EXP_U8_VLM20_C),
        ("exp_u8_nosum_vlm20", EXP_U8_NOSUM_VLM20_C),
        ("exp_u8_nosum_2pass", EXP_U8_NOSUM_2PASS_C),
        ("qk_rope_v2", QK_ROPE_V2_C),
        ("v_quant_pv256", V_QUANT_PV256_C),
        ("silu_dq", SILU_MUL_QUANT_DQ_SCALAR_C),
        ("res_adaln_dq", RES_ADALN_DQ_C),
        ("hnd_merge2", HND_MERGE2_QUANT_C),
        ("hnd_pv256", HND_PV256_QUANT_C),
    ]
    asm_lines = [".section .rodata"]
    spills = {}
    for sym, src in kernels:
        cpath = SCRATCH_DIR / f"{sym}.c"
        opath = SCRATCH_DIR / f"{sym}.o"
        spath = SCRATCH_DIR / f"{sym}.s"
        cpath.write_text(src)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-S", str(cpath), "-o", str(spath)], check=True)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-c", str(cpath), "-o", str(opath)], check=True)
        stxt = spath.read_text()
        spills[sym] = {"st_l_v": stxt.count("st_l_v"), "ld_l_v": stxt.count("ld_l_v")}
        asm_lines += [f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{opath}"', f"{sym}_end:"]
    asm_lines.append('.section .note.GNU-stack,"",@progbits\n')
    print("=== TPC ASM SPILL AUDIT ===", flush=True)
    for k, v in spills.items():
        print(f"  {k:22s}: st_l_v={v['st_l_v']} ld_l_v={v['ld_l_v']}", flush=True)

    (SCRATCH_DIR / "blobs.S").write_text("\n".join(asm_lines))
    subprocess.run(["g++", "-fPIC", "-c", str(SCRATCH_DIR / "blobs.S"), "-o", str(SCRATCH_DIR / "blobs.o")], check=True)
    (SCRATCH_DIR / "glue.cpp").write_text(GLUE_CPP)
    lib_tpc = SCRATCH_DIR / "libp3_tpc.so"
    subprocess.run([
        "g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs",
        str(SCRATCH_DIR / "glue.cpp"), str(SCRATCH_DIR / "blobs.o"), "-o", str(lib_tpc),
    ], check=True)

    (SCRATCH_DIR / "rmw_test.cpp").write_text(RMW_TEST_CPP)
    lib_rmw = SCRATCH_DIR / "libp3_rmw.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
        str(SCRATCH_DIR / "rmw_test.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(lib_rmw),
    ], check=True)

    # Set GC_KERNEL_PATH BEFORE importing habana_frameworks!
    prod_tpc = COMFY_ROOT / "build" / "hpu" / "libcomfy_qwen35_tpc.so"
    os.environ["GC_KERNEL_PATH"] = f"{lib_tpc}:{prod_tpc}:/usr/lib/habanalabs/libtpc_kernels.so"
    return lib_tpc, lib_rmw


def bench_fn(fn, warmup=6, iters=20):
    import torch
    for _ in range(warmup):
        out = fn()
    torch.hpu.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        torch.hpu.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2], out


def rrmse_cos(a, b):
    af = a.detach().float().cpu()
    bf = b.detach().float().cpu()
    diff = (af - bf).pow(2).sum().sqrt().item()
    ref = bf.pow(2).sum().sqrt().item() + 1e-12
    cos = (af * bf).sum().item() / (af.norm().item() * bf.norm().item() + 1e-12)
    return 100.0 * diff / ref, cos


def main():
    lib_tpc, lib_rmw_path = build_all()
    import habana_frameworks.torch  # noqa: F401
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    pkg = Path(habana_frameworks.torch.__file__).parent
    (SCRATCH_DIR / "bridge.cpp").write_text(BRIDGE_CPP)
    load(
        name="p3_bridge",
        sources=[str(SCRATCH_DIR / "bridge.cpp")],
        build_directory=str(SCRATCH_DIR),
        extra_include_paths=[str(pkg / "include")],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )

    @torch.library.register_fake("p3_op::qk_rope_v2")
    def _fk_qk_v2(qr, kr, pk, qw, kw, pe, rs, sq, sk, raw_mode, eps, q_scale):
        Q, P = qr.shape[0], pk.shape[0]
        kp = ((P + Q + 511) // 512) * 512
        return qr.new_empty((32, Q, 128), dtype=torch.bfloat16), qr.new_empty((32, kp, 128), dtype=torch.bfloat16)

    @torch.library.register_fake("p3_op::v_quant_pv256")
    def _fk_v256(vr, pv, vs, rs, sv, chunks, raw_mode):
        kp = ((vr.shape[0] + pv.shape[0] + 511) // 512) * 512
        return vr.new_empty((32, kp, 256), dtype=torch.float8_e4m3fn)

    @torch.library.register_fake("p3_op::silu_dq")
    def _fk_silu_dq(raw, rs, ws):
        return raw.new_empty((raw.shape[0], raw.shape[1] // 2), dtype=torch.float8_e4m3fn), raw.new_empty((raw.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("p3_op::res_adaln_dq")
    def _fk_res_dq(x, res, gate, sp1, rs, ws, eps):
        return x.new_empty(x.shape, dtype=torch.bfloat16), x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("p3_op::hnd_merge2")
    def _fk_hnd_m2(o0, s0, m0, o1, s1, m1, hs):
        return o0.new_empty((o0.shape[1], 4096), dtype=torch.float8_e4m3fn), o0.new_empty((o0.shape[1],), dtype=torch.float32)

    @torch.library.register_fake("p3_op::hnd_pv256")
    def _fk_hnd_pv256(o, hs):
        return o.new_empty((o.shape[1], 4096), dtype=torch.float8_e4m3fn), o.new_empty((o.shape[1],), dtype=torch.float32)

    from comfy.text_encoders import hpu_qwen35_tpc as prod_tpc
    from comfy.ldm.modules import hpu_attention

    rmw_lib = C.CDLL(str(lib_rmw_path))
    rmw_lib.build_p3_rmw_plan.argtypes = [
        C.c_char_p, C.c_int, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
        C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p,
    ]
    rmw_lib.build_p3_rmw_plan.restype = C.c_void_p
    rmw_lib.p3_plan_ws.argtypes = [C.c_void_p]
    rmw_lib.p3_plan_ws.restype = C.c_uint64
    rmw_lib.p3_launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw_lib.p3_launch_plan.restype = C.c_int
    rmw_lib.p3_destroy_plan.argtypes = [C.c_void_p]

    dev = torch.device("hpu")
    addr = lambda t: _data_ptr(t) + t.storage_offset() * t.element_size()

    def make_v_pv256(vh_bf16, v_scales):
        # Reference [32, k_pad, 256] FP8 paired-256 all_lanes layout
        H, K, _ = vh_bf16.shape
        q = (vh_bf16.float() / v_scales[:, :1].unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        # Reorder 256-row blocks: [H, K/256, 2, 128, 128] -> [H, K/256, 128, 2, 128] -> [H, K, 128]
        q_int = q.view(H, K // 256, 2, 128, 128).transpose(2, 3).reshape(H, K, 128)
        aug = torch.zeros((H, K, 256), dtype=torch.float8_e4m3fn, device=vh_bf16.device)
        aug[:, :, :128] = q_int
        aug[:, :, 128] = 1.0
        return aug.contiguous()

    def make_v_v128(vh_bf16, v_scales):
        H, K, _ = vh_bf16.shape
        q = (vh_bf16.float() / v_scales[:, :1].unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        return q.view(H, K // 256, 2, 128, 128).transpose(2, 3).reshape(H, K, 128).contiguous()

    # =========================================================================
    # TEST 1: Attention RMW Screening (2MP neg, 2MP pos, 4MP pos blk0)
    # =========================================================================
    print("\n=== TEST 1: RMW ATTENTION + EXPMAX + PV256 + 19 KiB VLM ===", flush=True)
    Q_SCALE_U16 = hpu_attention.QWEN_FP8_EXPMAX_Q_SCALE
    Q_SCALE_U8 = (8.0 * math.log2(math.e)) / math.sqrt(128.0)

    for tag, Q, valid_kv in [("2mp_neg", 8160, 8607), ("2mp_pos", 8160, 9310), ("4mp_pos_b0", 16320, 9216)]:
        kb_pad = ((valid_kv + 511) // 512) * 512
        tile = hpu_attention._rmw_qwen_fp8_expmax_tile(Q, kb_pad, 2)
        gh = hpu_attention._RMWQwenFP8ExpMaxRuntime._group_heads(32, Q, tile)
        torch.manual_seed(42)
        q_base = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 1.5
        k_base = torch.randn((32, kb_pad, 128), dtype=torch.bfloat16, device=dev) * 1.5
        k_base[:, valid_kv:, :] = 0.0
        v_base = torch.randn((32, kb_pad, 128), dtype=torch.bfloat16, device=dev) * 0.5
        v_base[:, valid_kv:, :] = 0.0
        v_scales = (v_base.abs().amax(dim=(1, 2)).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()

        q_u16 = (q_base * Q_SCALE_U16).contiguous()
        q_u8 = (q_base * Q_SCALE_U8).contiguous()
        v128 = make_v_v128(v_base, v_scales)
        v256 = make_v_pv256(v_base, v_scales)

        # Exact FP32 reference on first 2 heads (Q=min(Q, 256) rows)
        with torch.no_grad():
            qf = q_base[:2, :256].float()
            kf = k_base[:2, :valid_kv].float()
            vf = v_base[:2, :valid_kv].float()
            sc_ref = torch.matmul(qf, kf.transpose(-2, -1)) * (128.0 ** -0.5)
            o_ref = torch.matmul(torch.softmax(sc_ref, dim=-1), vf)

        print(f"\n--- {tag} (Q={Q}, valid={valid_kv}, kb_pad={kb_pad}, tile={tile}, gh={gh}) ---", flush=True)
        stat_stride = ((Q + 31) // 32) * 32

        # Baseline A0
        def run_a0():
            res = hpu_attention.rmw_qwen_fp8_expmax_attention_prepared(q_u16, k_base, v128, valid_kv)
            return res
        ms_a0, res_a0 = bench_fn(run_a0)
        o_a0 = (res_a0[0][:2, :256].float() * v_scales[:2, :1].unsqueeze(-1) / res_a0[1][:2, :256].unsqueeze(-1))
        err_a0, cos_a0 = rrmse_cos(o_a0, o_ref)
        print(f"  A0 baseline (16K VLM u16 v128): {ms_a0:6.3f} ms/L (x32={ms_a0*32:6.1f} ms) | RRMSE={err_a0:.3f}% cos={cos_a0:.6f}", flush=True)

        configs = [
            ("A1 u16+19K_VLM v128", b"p3_exp_u16_vlm20", 1, 128, q_u16, v128),
            ("A2 u8+19K_VLM  v128", b"p3_exp_u8_vlm20", 1, 128, q_u8, v128),
            ("A3 pv256+u8+19K_VLM", b"p3_exp_u8_nosum_vlm20", 0, 256, q_u8, v256),
            ("A4 pv256+u8+0VLM_2p", b"p3_exp_u8_nosum_2pass", 0, 256, q_u8, v256),
        ]
        for cname, guid, has_sum, vdim, qt, vt in configs:
            plan = rmw_lib.build_p3_rmw_plan(
                guid, has_sum, vdim, Q, kb_pad, kb_pad, valid_kv, gh, tile, 2, 4,
                f"p3_{tag}_{guid.decode()}_{vdim}".encode(),
            )
            if not plan:
                print(f"  {cname}: BUILD FAILED", flush=True)
                continue
            ws_b = max(256, int(rmw_lib.p3_plan_ws(plan)))
            ws = torch.empty(ws_b, dtype=torch.uint8, device=dev)
            out_b = torch.empty((32, Q, vdim), dtype=torch.bfloat16, device=dev)
            sum_b = torch.empty((32, stat_stride), dtype=torch.float32, device=dev)
            max_b = torch.empty((32, stat_stride), dtype=torch.float32, device=dev)
            ptrs = (C.c_uint64 * 6)(addr(qt), addr(k_base), addr(vt), addr(out_b), addr(sum_b), addr(max_b))
            def run_cfg():
                _debug_eager_C.join_pending_pipeline_threads()
                st = rmw_lib.p3_launch_plan(plan, _compute_stream(), ptrs, addr(ws), 32)
                if st != 0:
                    raise RuntimeError(f"synStatus={st}")
                return out_b
            try:
                ms, _ = bench_fn(run_cfg)
                if has_sum:
                    o_norm = out_b[:2, :256, :128].float() * v_scales[:2, :1].unsqueeze(-1) / sum_b[:2, :256].unsqueeze(-1)
                else:
                    s_col = out_b[:2, :256, 128].float().clamp_min(1e-12)
                    o_norm = out_b[:2, :256, :128].float() * v_scales[:2, :1].unsqueeze(-1) / s_col.unsqueeze(-1)
                err, cs = rrmse_cos(o_norm, o_ref)
                print(f"  {cname:22s}: {ms:6.3f} ms/L (x32={ms*32:6.1f} ms, ws={ws_b/1048576:.1f}MiB) | RRMSE={err:.3f}% cos={cs:.6f}", flush=True)
            except Exception as e:
                print(f"  {cname:22s}: RUN FAILED ({e})", flush=True)
            finally:
                torch.hpu.synchronize()
                rmw_lib.p3_destroy_plan(plan)

    # =========================================================================
    # TEST 2: pre_fn (qk_rope_v2 + raw fp8_gemm_v2 + v_quant_pv256)
    # =========================================================================
    print("\n=== TEST 2: PRE_FN (QK_ROPE_V2 + RAW QKV GEMM + V_QUANT_PV256) ===", flush=True)
    for tag, Q, P in [("2mp_pos", 8160, 1150), ("4mp_pos", 16320, 1150)]:
        torch.manual_seed(7)
        x = torch.randn((1, Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        sp1 = (1.0 + torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        wq = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wk = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wv = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        sq = torch.tensor(0.012, dtype=torch.float32, device=dev)
        sk = torch.tensor(0.013, dtype=torch.float32, device=dev)
        sv = torch.tensor(0.011, dtype=torch.float32, device=dev)
        pk = torch.randn((P, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
        pv = torch.randn((P, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
        nq = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        nk = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        ang = torch.randn((Q, 64), dtype=torch.float32, device=dev)
        pe_cs = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).contiguous()

        opts = {"force_static_compile": True}

        def pre_p0(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, sc2, sq, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, sc2, sk, None, False)
            qh, kh = prod_tpc.qwen_qk_rope_fp8(qr, kr, pk, nq, nk, pe_cs, 3, 1e-6, Q_SCALE_U16, 1.0)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = prod_tpc.qwen_v_quant_fp8(vr, pv, vs, 3)
            return qh, kh, vh, vs

        def pre_p1_strip(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, sc2, sq, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, sc2, sk, None, False)
            qh, kh = torch.ops.p3_op.qk_rope_v2(qr, kr, pk, nq, nk, pe_cs, sc, sq, sk, 0, 1e-6, Q_SCALE_U16)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = prod_tpc.qwen_v_quant_fp8(vr, pv, vs, 3)
            return qh, kh, vh, vs

        def pre_p2_raw_qk(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, None, None, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, None, None, None, False)
            qh, kh = torch.ops.p3_op.qk_rope_v2(qr, kr, pk, nq, nk, pe_cs, sc, sq, sk, 1, 1e-6, Q_SCALE_U16)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = prod_tpc.qwen_v_quant_fp8(vr, pv, vs, 3)
            return qh, kh, vh, vs

        def pre_p3_pv256_raw(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, None, None, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, None, None, None, False)
            qh, kh = torch.ops.p3_op.qk_rope_v2(qr, kr, pk, nq, nk, pe_cs, sc, sq, sk, 1, 1e-6, Q_SCALE_U16)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, None, None, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = (vr.view(vr.shape[0], 32, 128).abs().amax(dim=2).float() * (sc.unsqueeze(-1) * sv)).amax(dim=0)
            vs = (torch.maximum(vm_p.float(), vm_v).clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = torch.ops.p3_op.v_quant_pv256(vr, pv, vs, sc, sv, 3, 1)
            return qh, kh, vh, vs

        args_pre = (x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs)
        c_p0 = torch.compile(pre_p0, backend="hpu_backend", dynamic=None, options=opts)
        c_p1 = torch.compile(pre_p1_strip, backend="hpu_backend", dynamic=None, options=opts)
        c_p2 = torch.compile(pre_p2_raw_qk, backend="hpu_backend", dynamic=None, options=opts)
        c_p3 = torch.compile(pre_p3_pv256_raw, backend="hpu_backend", dynamic=None, options=opts)

        print(f"\n--- {tag} (Q={Q}, P={P}) ---", flush=True)
        ms0, out0 = bench_fn(lambda: c_p0(*args_pre))
        ms1, out1 = bench_fn(lambda: c_p1(*args_pre))
        ms2, out2 = bench_fn(lambda: c_p2(*args_pre))
        ms3, out3 = bench_fn(lambda: c_p3(*args_pre))
        print(f"  P0 baseline pre         : {ms0:6.3f} ms/L (x32={ms0*32:6.1f} ms)", flush=True)
        e1q, _ = rrmse_cos(out1[0], out0[0]); e1k, _ = rrmse_cos(out1[1], out0[1])
        print(f"  P1 qk_rope_v2 strip64   : {ms1:6.3f} ms/L (x32={ms1*32:6.1f} ms, d={(ms1-ms0)*32:+5.1f} ms) | q={e1q:.4f}% k={e1k:.4f}%", flush=True)
        e2q, _ = rrmse_cos(out2[0], out0[0]); e2k, _ = rrmse_cos(out2[1], out0[1])
        print(f"  P2 P1 + raw QK GEMM     : {ms2:6.3f} ms/L (x32={ms2*32:6.1f} ms, d={(ms2-ms0)*32:+5.1f} ms) | q={e2q:.4f}% k={e2k:.4f}%", flush=True)
        e3q, _ = rrmse_cos(out3[0], out0[0]); e3vs, _ = rrmse_cos(out3[3], out0[3])
        print(f"  P3 P2 + raw V pv256     : {ms3:6.3f} ms/L (x32={ms3*32:6.1f} ms, d={(ms3-ms0)*32:+5.1f} ms) | q={e3q:.4f}% vs={e3vs:.4f}%", flush=True)

        # Isolated qk_rope comparison
        _, qi_iso, sc_iso = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), x[0].contiguous(), sp1, sp1, 0, 1e-6)
        qr_iso = torch.ops.hpu.fp8_gemm_v2(qi_iso, False, wq, True, None, torch.bfloat16, sc_iso.unsqueeze(-1), sq, None, False)
        kr_iso = torch.ops.hpu.fp8_gemm_v2(qi_iso, False, wk, True, None, torch.bfloat16, sc_iso.unsqueeze(-1), sk, None, False)
        torch.hpu.synchronize()
        m_qk0, _ = bench_fn(lambda: prod_tpc.qwen_qk_rope_fp8(qr_iso, kr_iso, pk, nq, nk, pe_cs, 3, 1e-6, Q_SCALE_U16, 1.0))
        m_qk1, _ = bench_fn(lambda: torch.ops.p3_op.qk_rope_v2(qr_iso, kr_iso, pk, nq, nk, pe_cs, sc_iso, sq, sk, 0, 1e-6, Q_SCALE_U16))
        print(f"  [iso qk_rope] old={m_qk0:.3f} ms (x32={m_qk0*32:.1f}) vs v2_strip64={m_qk1:.3f} ms (x32={m_qk1*32:.1f})", flush=True)

    # =========================================================================
    # TEST 3: post1 & post2 (raw GEMMs + silu_dq + hnd_merge2 + hnd_pv256)
    # =========================================================================
    print("\n=== TEST 3: POST1 & POST2 (RAW GEMM + SILU_DQ + HND_MERGE2 + HND_PV256) ===", flush=True)
    for tag, Q in [("2mp", 8160), ("4mp", 16320)]:
        torch.manual_seed(11)
        stat_stride = ((Q + 31) // 32) * 32
        x = torch.randn((1, Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        o0 = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 20.0
        o1 = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 20.0
        o_aug = torch.cat((o0, torch.full((32, Q, 128), 100.0, dtype=torch.bfloat16, device=dev)), dim=-1).contiguous()
        s0 = torch.full((32, stat_stride), 100.0, dtype=torch.float32, device=dev)
        s1 = torch.full((32, stat_stride), 110.0, dtype=torch.float32, device=dev)
        m0 = torch.randn((32, stat_stride), dtype=torch.float32, device=dev) * 2.0
        m1 = torch.randn((32, stat_stride), dtype=torch.float32, device=dev) * 2.0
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
        opts = {"force_static_compile": True}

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

        def post_f1_raw_out(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po_raw = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, None, None, None, False)
            mid, q2, s2 = torch.ops.p3_op.res_adaln_dq(x[0].contiguous(), po_raw, g1, sp2, os_, so, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo_raw = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, None, None, None, False)
            return (mid + fo_raw * (s3 * sout).to(torch.bfloat16) * g2).unsqueeze(0)

        def post_f2_silu_dq(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po_raw = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, None, None, None, False)
            mid, q2, s2 = torch.ops.p3_op.res_adaln_dq(x[0].contiguous(), po_raw, g1, sp2, os_, so, 1e-6)
            gu_raw = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, None, None, None, False)
            q3, s3 = torch.ops.p3_op.silu_dq(gu_raw, s2, sgu)
            fo_raw = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, None, None, None, False)
            return (mid + fo_raw * (s3.unsqueeze(-1) * sout).to(torch.bfloat16) * g2).unsqueeze(0)

        def post_f2b_pv256(x, o_aug, vs, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = torch.ops.p3_op.hnd_pv256(o_aug, vs)
            po_raw = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, None, None, None, False)
            mid, q2, s2 = torch.ops.p3_op.res_adaln_dq(x[0].contiguous(), po_raw, g1, sp2, os_, so, 1e-6)
            gu_raw = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, None, None, None, False)
            q3, s3 = torch.ops.p3_op.silu_dq(gu_raw, s2, sgu)
            fo_raw = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, None, None, None, False)
            return (mid + fo_raw * (s3.unsqueeze(-1) * sout).to(torch.bfloat16) * g2).unsqueeze(0)

        def post2_base(x, o0, s0, m0, o1, s1, m1, vs, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            s0c = s0[:, :Q]; m0c = m0[:, :Q]; s1c = s1[:, :Q]; m1c = m1[:, :Q]
            mm = torch.maximum(m0c, m1c)
            w0 = torch.exp(m0c - mm); w1 = torch.exp(m1c - mm)
            sm = (w0 * s0c + w1 * s1c).contiguous()
            om = (o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)).to(o0.dtype).contiguous()
            return post_f0(x, om, vs, sm, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)

        def post2_fused(x, o0, s0, m0, o1, s1, m1, vs, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = torch.ops.p3_op.hnd_merge2(o0, s0, m0, o1, s1, m1, vs)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid, q2, s2 = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3, sout, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        a1 = (x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)
        a1p = (x, o_aug, vs, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)
        a2 = (x, o0, s0, m0, o1, s1, m1, vs, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)

        cf0 = torch.compile(post_f0, backend="hpu_backend", dynamic=None, options=opts)
        cf1 = torch.compile(post_f1_raw_out, backend="hpu_backend", dynamic=None, options=opts)
        cf2 = torch.compile(post_f2_silu_dq, backend="hpu_backend", dynamic=None, options=opts)
        cf2b = torch.compile(post_f2b_pv256, backend="hpu_backend", dynamic=None, options=opts)

        print(f"\n--- {tag} (Q={Q}) ---", flush=True)
        ms_f0, yf0 = bench_fn(lambda: cf0(*a1))
        ms_f1, yf1 = bench_fn(lambda: cf1(*a1))
        ms_f2, yf2 = bench_fn(lambda: cf2(*a1))
        ms_f2b, yf2b = bench_fn(lambda: cf2b(*a1p))
        e1, _ = rrmse_cos(yf1, yf0)
        e2, _ = rrmse_cos(yf2, yf0)
        e2b, _ = rrmse_cos(yf2b, yf0)
        print(f"  F0 baseline post1       : {ms_f0:6.3f} ms/L (x32={ms_f0*32:6.1f} ms)", flush=True)
        print(f"  F1 raw to_out+mlp.out   : {ms_f1:6.3f} ms/L (x32={ms_f1*32:6.1f} ms, d={(ms_f1-ms_f0)*32:+5.1f} ms) | rrmse={e1:.4f}%", flush=True)
        print(f"  F2 F1 + silu_dq (24K)   : {ms_f2:6.3f} ms/L (x32={ms_f2*32:6.1f} ms, d={(ms_f2-ms_f0)*32:+5.1f} ms) | rrmse={e2:.4f}%", flush=True)
        print(f"  F2b F2 + hnd_pv256      : {ms_f2b:6.3f} ms/L (x32={ms_f2b*32:6.1f} ms, d={(ms_f2b-ms_f0)*32:+5.1f} ms) | rrmse={e2b:.4f}%", flush=True)

        if tag == "4mp":
            cp2b = torch.compile(post2_base, backend="hpu_backend", dynamic=None, options=opts)
            cp2f = torch.compile(post2_fused, backend="hpu_backend", dynamic=None, options=opts)
            ms_p2b, yp2b = bench_fn(lambda: cp2b(*a2))
            ms_p2f, yp2f = bench_fn(lambda: cp2f(*a2))
            ep2, _ = rrmse_cos(yp2f, yp2b)
            print(f"  POST2 baseline (o_mrg)  : {ms_p2b:6.3f} ms/L (x32={ms_p2b*32:6.1f} ms)", flush=True)
            print(f"  POST2 fused hnd_merge2  : {ms_p2f:6.3f} ms/L (x32={ms_p2f*32:6.1f} ms, d={(ms_p2f-ms_p2b)*32:+5.1f} ms) | rrmse={ep2:.4f}%", flush=True)


if __name__ == "__main__":
    main()
