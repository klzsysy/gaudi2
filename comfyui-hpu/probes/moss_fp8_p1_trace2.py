"""Trace #2: Tests how to eliminate the 1.946 ms EDMA copy in u16_t480_reuse AND traces 2blk_t576 v_dim=128 (ws=256B, ZERO VLM spill)!
Tests:
  A1: reshape(s_t -> sv_t) -> em(inputsReusability=1, binding=0/1) -> reshape(pv_t -> p_t) (exact P0 pattern!)
  A2: s_t in rmw_s, p_t with sec=nullptr (gh=1) to check if Synapse places p_t in remaining 32 MiB SRAM!
  B : 2blk_t576 (K1=4608, K2=4096, v_dim=128, ws=256B, EDMA=0) with ZERO-VLM-spill u16_sum_max kernel!
  C : 1blk_t320_nov (v_dim=128, ws=256B, EDMA=0) NativeProfile!
"""
import collections
import ctypes as C
import json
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

BMON_TEMPLATE = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json"))

# Zero-VLM-spill u16 kernel with BOTH sum_out and max_out (NO hoisted m16/m32 -> SP=8, max_vlm=0, <=16 KiB small VLM!)
# Supports ANY k_pad % 512 == 0, 1536 <= k_pad <= 8704 (including K1=4608 and K2=4096!).
U16_SUMMAX_ZEROSPILL_C = r"""
__local__ bfloat128 row_vlm[64];

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0], r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const int n_body = k_pad - 512;
    const int body_v = n_body >> 7;
    const int body_v8 = body_v & ~7;
    const int has_odd4 = body_v & 4;
    const int rem512 = valid_keys - n_body;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tm0 = v_i16_cmp_less_b(lane_id, (short)rem512, 0, (bool128){0}, 1, 0);
    const bool128 tm1 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 128), 0, (bool128){0}, 1, 0);
    const bool128 tm2 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 256), 0, (bool128){0}, 1, 0);
    const bool128 tm3 = v_i16_cmp_less_b(lane_id, (short)(rem512 - 384), 0, (bool128){0}, 1, 0);

    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias = (ushort128)(unsigned short)17262;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    bfloat128 m0 = neg_inf_v, m1 = neg_inf_v, m2 = neg_inf_v, m3 = neg_inf_v;
    int5 c0 = {0, r0, 0, 0, 0}, c1 = {128, r0, 0, 0, 0}, c2 = {256, r0, 0, 0, 0}, c3 = {384, r0, 0, 0, 0};
    for (int vi = 0; vi < body_v; vi += 4) {
        bfloat128 a0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
        bfloat128 a1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
        bfloat128 a2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
        bfloat128 a3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
        row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
        m0 = v_bf16_max_b(m0, a0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, a1, 0, m1, 1, 0);
        m2 = v_bf16_max_b(m2, a2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, a3, 0, m3, 1, 0);
    }
    bfloat128 t0 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c0, s_in), tm0, 1);
    bfloat128 t1 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c1, s_in), tm1, 1);
    bfloat128 t2 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c2, s_in), tm2, 1);
    bfloat128 t3 = v_bf16_mov_vb(neg_inf_v, 0, v_bf16_ld_tnsr_b(c3, s_in), tm3, 1);
    m0 = v_bf16_max_b(m0, t0, 0, m0, 1, 0); m1 = v_bf16_max_b(m1, t1, 0, m1, 1, 0);
    m2 = v_bf16_max_b(m2, t2, 0, m2, 1, 0); m3 = v_bf16_max_b(m3, t3, 0, m3, 1, 0);
    bfloat128 m_cur = v_bf16_reduce_nolut_max(v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0));

    #define U16_C4(INC) \
        bfloat128 d0 = v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0); \
        bfloat128 d1 = v_bf16_sub_b(m_cur, x1, 0, x1, 1, 0); \
        bfloat128 d2 = v_bf16_sub_b(m_cur, x2, 0, x2, 1, 0); \
        bfloat128 d3 = v_bf16_sub_b(m_cur, x3, 0, x3, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0); \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0); \
        ushort128 u2 = v_convert_bf16_to_u16_b(d2, SW_RHNE, (ushort128){0}, 1, 0); \
        ushort128 u3 = v_convert_bf16_to_u16_b(d3, SW_RHNE, (ushort128){0}, 1, 0); \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias, u0, SW_SAT, u0, 1, 0); \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias, u1, SW_SAT, u1, 1, 0); \
        bfloat128 e2 = (bfloat128)v_u16_sub_b(c_bias, u2, SW_SAT, u2, 1, 0); \
        bfloat128 e3 = (bfloat128)v_u16_sub_b(c_bias, u3, SW_SAT, u3, 1, 0); \
        acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0); acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0); \
        acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0); acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0); \
        v_f8_st_tnsr(p0, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        v_f8_st_tnsr(p1, p_out, v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0)); \
        INC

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

        for (int vi = 0; vi < body_v8 - 8; vi += 8) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512; a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512; a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
            {
                bfloat128 x0 = row_vlm[vi+4], x1 = row_vlm[vi+5], x2 = row_vlm[vi+6], x3 = row_vlm[vi+7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512; b1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512; b3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
        }
        int vi = body_v8 - 8;
        if (has_odd4) {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); nc0[0] += 512; a1 = v_bf16_ld_tnsr_b(nc1, s_in); nc1[0] += 512;
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); nc2[0] += 512; a3 = v_bf16_ld_tnsr_b(nc3, s_in); nc3[0] += 512;
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
            {
                bfloat128 x0 = row_vlm[vi+4], x1 = row_vlm[vi+5], x2 = row_vlm[vi+6], x3 = row_vlm[vi+7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                b0 = v_bf16_ld_tnsr_b(nc0, s_in); b1 = v_bf16_ld_tnsr_b(nc1, s_in);
                b2 = v_bf16_ld_tnsr_b(nc2, s_in); b3 = v_bf16_ld_tnsr_b(nc3, s_in);
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
            {
                bfloat128 x0 = row_vlm[vi+8], x1 = row_vlm[vi+9], x2 = row_vlm[vi+10], x3 = row_vlm[vi+11];
                row_vlm[vi+8] = a0; row_vlm[vi+9] = a1; row_vlm[vi+10] = a2; row_vlm[vi+11] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = b0; a1 = b1; a2 = b2; a3 = b3;
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
        } else {
            {
                bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3];
                row_vlm[vi] = a0; row_vlm[vi+1] = a1; row_vlm[vi+2] = a2; row_vlm[vi+3] = a3;
                nm0 = v_bf16_max_b(nm0, a0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, a1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, a2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, a3, 0, nm3, 1, 0);
                a0 = v_bf16_ld_tnsr_b(nc0, s_in); a1 = v_bf16_ld_tnsr_b(nc1, s_in);
                a2 = v_bf16_ld_tnsr_b(nc2, s_in); a3 = v_bf16_ld_tnsr_b(nc3, s_in);
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
            {
                bfloat128 x0 = row_vlm[vi+4], x1 = row_vlm[vi+5], x2 = row_vlm[vi+6], x3 = row_vlm[vi+7];
                row_vlm[vi+4] = b0; row_vlm[vi+5] = b1; row_vlm[vi+6] = b2; row_vlm[vi+7] = b3;
                nm0 = v_bf16_max_b(nm0, b0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, b1, 0, nm1, 1, 0);
                nm2 = v_bf16_max_b(nm2, b2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, b3, 0, nm3, 1, 0);
                U16_C4(p0[0] += 512; p1[0] += 512;)
            }
        }
        { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; U16_C4() }
        t0 = v_bf16_mov_vb(neg_inf_v, 0, a0, tm0, 1); t1 = v_bf16_mov_vb(neg_inf_v, 0, a1, tm1, 1);
        t2 = v_bf16_mov_vb(neg_inf_v, 0, a2, tm2, 1); t3 = v_bf16_mov_vb(neg_inf_v, 0, a3, tm3, 1);
        nm0 = v_bf16_max_b(nm0, t0, 0, nm0, 1, 0); nm1 = v_bf16_max_b(nm1, t1, 0, nm1, 1, 0);
        nm2 = v_bf16_max_b(nm2, t2, 0, nm2, 1, 0); nm3 = v_bf16_max_b(nm3, t3, 0, nm3, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        float128 mf = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0);
        m_cur = v_bf16_reduce_nolut_max(v_bf16_max_b(v_bf16_max_b(nm0, nm1, 0, nm0, 1, 0), v_bf16_max_b(nm2, nm3, 0, nm2, 1, 0), 0, nm0, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, mf.v1, 0, 0);
    }
    const int rl = r1 - 1;
    bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
    int5 p0 = {0, rl, 0, 0, 0}, p1 = {256, rl, 0, 0, 0};
    for (int vi = 0; vi < body_v; vi += 4) { bfloat128 x0 = row_vlm[vi], x1 = row_vlm[vi+1], x2 = row_vlm[vi+2], x3 = row_vlm[vi+3]; U16_C4(p0[0] += 512; p1[0] += 512;) }
    { bfloat128 x0 = t0, x1 = t1, x2 = t2, x3 = t3; U16_C4() }
    float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
    float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
    float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
    float128 mf = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0);
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, sum_out, tot, 0, 0);
    v_f32_st_tnsr_partial((int5){rl, 0, 0, 0, 0}, max_out, mf.v1, 0, 0);
}
"""

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
#define DECL_ELF(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL_ELF(u16_s); DECL_ELF(u16_sm);

static const char* kNames[] = {"pt2_u16_s", "pt2_u16_bind", "pt2_u16_sm"};
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize; out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize); return GLUE_SUCCESS;
}
extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count; *count = (device == DEVICE_ID_GAUDI2) ? 3 : 0;
    if (guids && cap >= 3 && *count) for (int i = 0; i < 3; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
    for (uint32_t i = 1; i < p->outputTensorsNr; ++i) {
        auto& oi = out->outputTensors[i]->geometry; std::memset(&oi, 0, sizeof(TensorGeometry));
        oi.dims = 1; oi.dataType = DATA_F32; oi.maxSizes[0] = oi.minSizes[0] = sg.maxSizes[1];
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    bool is_sm = !std::strcmp(name, "pt2_u16_sm");
    bool bind = !std::strcmp(name, "pt2_u16_bind");
    const unsigned char *es = is_sm ? _binary_u16_sm_elf_start : _binary_u16_s_elf_start;
    const unsigned char *ee = is_sm ? _binary_u16_sm_elf_end   : _binary_u16_s_elf_end;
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
    if (bind) { o0.inputsReusability = 1; o0.inputReusabilityBinding = 1; }
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    for (uint32_t i = 1; i < p->outputTensorNr; ++i) {
        auto& oi = out->outputTensorAccessPattern[i]; std::memset(&oi, 0, sizeof(TensorAccessPattern));
        oi.allRequired = 0; oi.noRmwAccess = 1; oi.fullyWritten = 1;
        oi.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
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
    synGraphHandle graph = nullptr; synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections; std::vector<Binding> bindings; std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0; unsigned group_heads = 1; uint64_t head_strides[10] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : sections) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) { if (st != synSuccess) { fprintf(stderr, "[PT2] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); } }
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

// p_mode: 0=nov(rmw_s), 1=alias+reshape(rmw_s), 2=p_null(sec=nullptr)
extern "C" void* build_1blk(unsigned queries, unsigned keys, unsigned valid_keys, unsigned group_heads, unsigned tile,
                            int p_mode, const char* guid, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;
        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = stat_stride;
        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 5; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        unsigned tph = (queries + tile - 1) / tile, nops = group_heads * tph, axis1 = 1, axis0 = 0;
        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, 128, keys * group_heads,    1, syn_type_bf16, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, 128, keys * group_heads,    1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> sum_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) sum_h[h] = mk_p(*plan, "sh" + std::to_string(h), 4, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[4]);
        std::vector<synTensor> k_h(group_heads), v_h(group_heads);
        if (group_heads == 1) { k_h[0] = k_full; v_h[0] = v_full; }
        else {
            for (unsigned h = 0; h < group_heads; ++h) {
                k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
                v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
            }
            chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
            chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");
        }
        std::vector<synTensor> q_t(nops), o_t(nops), sum_t(nops); std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h)
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                sum_t[op] = mk_t(*plan, "sum" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        for (unsigned h = 0; h < group_heads; ++h)
            chk(synNodeCreate(plan->graph, &sum_t[h*tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
        std::vector<synTensor> s_t(nops), p_t(nops), sv_t(nops, nullptr), pv_t(nops, nullptr);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % 2;
            if (p_mode == 0) {
                uint64_t soff = sl * (score_bytes + prob_bytes);
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, soff + score_bytes);
            } else if (p_mode == 1) {
                s_t[i]  = mk_t(*plan, "s"  + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, sl * score_bytes);
                sv_t[i] = mk_t(*plan, "sv" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, nullptr, 0);
                pv_t[i] = mk_t(*plan, "pv" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
                p_t[i]  = mk_t(*plan, "p"  + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, sl * score_bytes);
            } else {
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, sl * score_bytes);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
            }
        }
        synGEMMParams qk_p(false, true), av_p(false, false);
        ExpMaxParams em_p{int32_t(valid_keys)};
        std::vector<synNodeId> qk_id(nops), em_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            synTensor in[] = {q_t[i], k_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + std::to_string(i)).c_str(), &qk_id[i], nullptr, nullptr), "qk");
            if (p_mode == 1) chk(synNodeCreate(plan->graph, &s_t[i], &sv_t[i], 1, 1, nullptr, 0, "reshape", ("r1_" + std::to_string(i)).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            synTensor em_in = (p_mode == 1) ? sv_t[i] : s_t[i];
            synTensor outs[] = {(p_mode == 1) ? pv_t[i] : p_t[i], sum_t[i]};
            chk(synNodeCreateWithId(plan->graph, &em_in, outs, 1, 2, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            if (p_mode == 1) chk(synNodeCreate(plan->graph, &pv_t[i], &p_t[i], 1, 1, nullptr, 0, "reshape", ("r2_" + std::to_string(i)).c_str(), nullptr, nullptr), "r2");
            synTensor ain[] = {p_t[i], v_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &o_t[i], 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + std::to_string(i)).c_str(), &av_id[i], nullptr, nullptr), "av");
        };
        emit_qk(0); for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); } emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= 2) chk(synNodeDependencySet(plan->graph, &av_id[i - 2], &qk_id[i], 1, 1), "slot");
            if (i >= 1) {
                chk(synNodeDependencySet(plan->graph, &qk_id[i - 1], &qk_id[i], 1, 1), "qko");
                chk(synNodeDependencySet(plan->graph, &qk_id[i], &av_id[i - 1], 1, 1), "qka");
                chk(synNodeDependencySet(plan->graph, &av_id[i - 1], &av_id[i], 1, 1), "avo");
            }
        }
        finalize(*plan, rname); return plan.release();
    } catch (...) { return nullptr; }
}

extern "C" void* build_2blk(unsigned queries, unsigned k1, unsigned k2, unsigned valid_keys, unsigned group_heads, unsigned tile,
                            const char* guid, const char* rname) {
    try {
        unsigned keys = k1 + k2, max_kb = std::max(k1, k2);
        uint64_t score_bytes = ((uint64_t)max_kb * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)max_kb * tile * 1 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;
        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = (uint64_t)queries * 128 * 2;
        for (int i = 5; i < 9; ++i) plan->head_strides[i] = stat_stride;
        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < 9; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        unsigned tph = (queries + tile - 1) / tile, nops_h = group_heads * tph, nops = 2 * nops_h, axis1 = 1, axis0 = 0;
        synTensor q_full  = mk_p(*plan, "q",  0, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full  = mk_p(*plan, "k",  1, 0, 2, 128, keys * group_heads,    1, syn_type_bf16, io[1]);
        synTensor v_full  = mk_p(*plan, "v",  2, 0, 2, 128, keys * group_heads,    1, syn_type_fp8_143, io[2]);
        synTensor o1_full = mk_p(*plan, "o1", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        synTensor o2_full = mk_p(*plan, "o2", 4, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[4]);
        std::vector<synTensor> s1h(group_heads), m1h(group_heads), s2h(group_heads), m2h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            s1h[h] = mk_p(*plan, "s1h" + std::to_string(h), 5, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[5]);
            m1h[h] = mk_p(*plan, "m1h" + std::to_string(h), 6, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[6]);
            s2h[h] = mk_p(*plan, "s2h" + std::to_string(h), 7, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[7]);
            m2h[h] = mk_p(*plan, "m2h" + std::to_string(h), 8, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[8]);
        }
        std::vector<synTensor> kb(2*group_heads), vb(2*group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            kb[2*h] = mk_t(*plan, "kb" + std::to_string(2*h), 2, 128, k1, 1, syn_type_bf16, nullptr, 0);
            kb[2*h+1] = mk_t(*plan, "kb" + std::to_string(2*h+1), 2, 128, k2, 1, syn_type_bf16, nullptr, 0);
            vb[2*h] = mk_t(*plan, "vb" + std::to_string(2*h), 2, 128, k1, 1, syn_type_fp8_143, nullptr, 0);
            vb[2*h+1] = mk_t(*plan, "vb" + std::to_string(2*h+1), 2, 128, k2, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, kb.data(), 1, 2*group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, vb.data(), 1, 2*group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");
        std::vector<synTensor> qt(nops_h), o1t(nops_h), o2t(nops_h), s1t(nops_h), m1t(nops_h), s2t(nops_h), m2t(nops_h);
        std::vector<unsigned> qrows(nops_h); unsigned qop = 0;
        for (unsigned h = 0; h < group_heads; ++h)
            for (unsigned st = 0; st < queries; st += tile, ++qop) {
                unsigned r = std::min(tile, queries - st);
                qt[qop] = mk_t(*plan, "q" + std::to_string(qop), 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                o1t[qop] = mk_t(*plan, "o1_" + std::to_string(qop), 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                o2t[qop] = mk_t(*plan, "o2_" + std::to_string(qop), 2, 128, r, 1, syn_type_bf16, nullptr, 0);
                s1t[qop] = mk_t(*plan, "s1_" + std::to_string(qop), 1, r, 1, 1, syn_type_float, nullptr, 0);
                m1t[qop] = mk_t(*plan, "m1_" + std::to_string(qop), 1, r, 1, 1, syn_type_float, nullptr, 0);
                s2t[qop] = mk_t(*plan, "s2_" + std::to_string(qop), 1, r, 1, 1, syn_type_float, nullptr, 0);
                m2t[qop] = mk_t(*plan, "m2_" + std::to_string(qop), 1, r, 1, 1, syn_type_float, nullptr, 0);
                qrows[qop] = r;
            }
        chk(synNodeCreate(plan->graph, &q_full, qt.data(), 1, nops_h, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o1t.data(), &o1_full, nops_h, 1, &axis1, sizeof(axis1), "concat", "co1", nullptr, nullptr), "co1");
        chk(synNodeCreate(plan->graph, o2t.data(), &o2_full, nops_h, 1, &axis1, sizeof(axis1), "concat", "co2", nullptr, nullptr), "co2");
        for (unsigned h = 0; h < group_heads; ++h) {
            chk(synNodeCreate(plan->graph, &s1t[h*tph], &s1h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs1_"+std::to_string(h)).c_str(), nullptr, nullptr), "cs1");
            chk(synNodeCreate(plan->graph, &m1t[h*tph], &m1h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm1_"+std::to_string(h)).c_str(), nullptr, nullptr), "cm1");
            chk(synNodeCreate(plan->graph, &s2t[h*tph], &s2h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs2_"+std::to_string(h)).c_str(), nullptr, nullptr), "cs2");
            chk(synNodeCreate(plan->graph, &m2t[h*tph], &m2h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cm2_"+std::to_string(h)).c_str(), nullptr, nullptr), "cm2");
        }
        struct OpD { unsigned qidx, h, blk, klen, vk; }; std::vector<OpD> ops;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned t = 0; t < tph; ++t) ops.push_back({h*tph+t, h, 0, k1, k1});
            for (unsigned t = 0; t < tph; ++t) ops.push_back({h*tph+t, h, 1, k2, valid_keys - k1});
        }
        std::vector<synTensor> st(nops), pt(nops);
        for (unsigned i = 0; i < nops; ++i) {
            uint64_t soff = (i % 2) * (score_bytes + prob_bytes);
            st[i] = mk_t(*plan, "s"+std::to_string(i), 2, ops[i].klen, qrows[ops[i].qidx], 1, syn_type_bf16, rmw_s, soff);
            pt[i] = mk_t(*plan, "p"+std::to_string(i), 2, ops[i].klen, qrows[ops[i].qidx], 1, syn_type_fp8_143, rmw_s, soff + score_bytes);
        }
        synGEMMParams qkp(false, true), avp(false, false);
        std::vector<synNodeId> qkid(nops), emid(nops), avid(nops);
        auto emit_qk = [&](unsigned i) {
            const auto& d = ops[i]; synTensor in[] = {qt[d.qidx], kb[2*d.h+d.blk]};
            chk(synNodeCreateWithId(plan->graph, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk"+std::to_string(i)).c_str(), &qkid[i], nullptr, nullptr), "qk");
        };
        auto emit_sp = [&](unsigned i) {
            const auto& d = ops[i]; ExpMaxParams emp{int32_t(d.vk)};
            synTensor outs[] = {pt[i], d.blk==0?s1t[d.qidx]:s2t[d.qidx], d.blk==0?m1t[d.qidx]:m2t[d.qidx]};
            chk(synNodeCreateWithId(plan->graph, &st[i], outs, 1, 3, &emp, sizeof(emp), guid, ("em"+std::to_string(i)).c_str(), &emid[i], nullptr, nullptr), "em");
            synTensor ain[] = {pt[i], vb[2*d.h+d.blk]}; synTensor oo = d.blk==0?o1t[d.qidx]:o2t[d.qidx];
            chk(synNodeCreateWithId(plan->graph, ain, &oo, 2, 1, &avp, sizeof(avp), "gemm", ("av"+std::to_string(i)).c_str(), &avid[i], nullptr, nullptr), "av");
        };
        emit_qk(0); for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i-1); } emit_sp(nops-1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= 2) chk(synNodeDependencySet(plan->graph, &avid[i-2], &qkid[i], 1, 1), "slot");
            if (i >= 1) {
                chk(synNodeDependencySet(plan->graph, &qkid[i-1], &qkid[i], 1, 1), "qko");
                chk(synNodeDependencySet(plan->graph, &qkid[i], &avid[i-1], 1, 1), "qka");
                chk(synNodeDependencySet(plan->graph, &avid[i-1], &avid[i], 1, 1), "avo");
            }
        }
        finalize(*plan, rname); return plan.release();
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


def parse_trace(tdir: Path):
    cfg = json.loads((tdir / "profiler.json").read_text())
    hw = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    factor = ((bmon["capture_window"]["value"] + 1) / (bmon["bandwidth_window"]["value"] + 1)) * 128.0
    engines = {}; starts = collections.defaultdict(list); by_op = collections.defaultdict(list)
    rd = wr = 0.0; mme_iv, tpc_iv, edma_iv = [], [], []
    for line in (tdir / "native-events.jsonl").open():
        ev = json.loads(line); cat = ev.get("category", ""); ph = ev.get("ph", "")
        if cat == "BMON" and "counter_values" in ev:
            b = ev["counter_values"][2] * factor
            if "Read" in ev["name"]: rd += b
            elif "Write" in ev["name"]: wr += b
            continue
        if ph == "M" and ev.get("name") == "process_name":
            first = ev.get("metadata_name", "").split(" ")[0].lstrip("*")
            if first in ("MME", "TPC", "EDMA"): engines[ev["pid"]] = first
            continue
        pid = ev.get("pid")
        if pid not in engines or ph not in ("B", "E"): continue
        name = ev["name"]
        if name == "START_EVENT" or name.startswith(("MMEH_WB1_", "TPC_SPU_")): continue
        key = (pid, ev["tid"], name, ev["id"])
        if ph == "B": starts[key].append(ev["ts"])
        elif starts[key]:
            s = starts[key].pop(); e = ev["ts"]; eng = engines[pid]
            if eng == "MME": mme_iv.append([s, e])
            elif eng == "TPC": tpc_iv.append([s, e])
            elif eng == "EDMA": edma_iv.append([s, e])
            low = name.lower()
            if "qk" in low: bk = "MME:qk"
            elif "av" in low: bk = "MME:av"
            elif "em" in low or "pt2_" in low: bk = "TPC:em"
            elif "copy" in low or "dma" in low or "mem" in low: bk = f"{eng}:copy"
            else: bk = f"{eng}:{name.split('/')[0][:24]}"
            by_op[bk].append([s, e])
    def union(ivs):
        if not ivs: return []
        ivs = sorted(ivs); out = [ivs[0][:]]
        for s, e in ivs[1:]:
            if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)
            else: out.append([s, e])
        return out
    def dur(ivs): return sum(e - s for s, e in ivs) / 1000.0
    all_u = union(mme_iv + tpc_iv + edma_iv)
    span = (all_u[-1][1] - all_u[0][0]) / 1000.0 if all_u else 0.0
    print(f"    SPAN={span:.3f} ms | MME={dur(union(mme_iv)):.3f} ms | TPC={dur(union(tpc_iv)):.3f} ms | EDMA={dur(union(edma_iv)):.3f} ms | BMON Read={rd/1e9:.3f} GB, Write={wr/1e9:.3f} GB", flush=True)
    for k, ivs in sorted(by_op.items()):
        print(f"      {k:28s}: union={dur(union(ivs)):6.3f} ms (events={len(ivs)})", flush=True)


def run_case(tmp: Path, case_name: str, args: dict):
    tdir = tmp / case_name; tdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(BMON_TEMPLATE.read_text())
    cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
    cfg["GeneralSettings"]["values"]["session"]["value"] = case_name
    (tdir / "profiler.json").write_text(json.dumps(cfg, indent=2))
    env = os.environ.copy()
    env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(tmp / "libpt2.so")
    env["HABANA_PROFILE"] = "1"; env["HABANA_PROF_CONFIG"] = str(tdir / "profiler.json")
    env["P_DIR"] = str(tmp); env["P_CASE"] = case_name; env["P_ARGS"] = json.dumps(args)
    subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    if (tdir / "native-events.jsonl").is_file():
        parse_trace(tdir)


def main_child():
    import torch, habana_frameworks.torch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from moss_native_profile import NativeProfile
    _init = torch.empty(1, device="hpu")

    tmp = Path(os.environ["P_DIR"]); case_name = os.environ["P_CASE"]; args = json.loads(os.environ["P_ARGS"])
    lib = C.CDLL(str(tmp / "runner.so"))
    lib.build_1blk.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p, C.c_char_p]; lib.build_1blk.restype = C.c_void_p
    lib.build_2blk.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p, C.c_char_p]; lib.build_2blk.restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    Q, H, K, K1, K2 = 8506, 24, 8704, 4608, 4096
    inv_stride = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    s1 = torch.empty((H, inv_stride), dtype=torch.float32, device="hpu")
    m1 = torch.empty((H, inv_stride), dtype=torch.float32, device="hpu")
    s2 = torch.empty((H, inv_stride), dtype=torch.float32, device="hpu")
    m2 = torch.empty((H, inv_stride), dtype=torch.float32, device="hpu")
    q_base = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.25; k_bf128[:, Q:, :] = 50.0
    v_bf = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.5; v_bf[:, Q:, :] = 100.0
    v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(v_bf, None, False, False, torch.float8_e4m3fn)[0]
    expected_perm = [(j >> 1) + (128 if (j & 1) else 0) for j in range(256)]
    perm_idx = torch.tensor([blk * 256 + p for blk in range(K // 256) for p in expected_perm], dtype=torch.long, device="hpu")
    v128 = v_fp8_lin.index_select(1, perm_idx).contiguous()
    o1 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    o2 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    qt = (q_base * (128.0 * math.log2(math.e))).to(torch.bfloat16)

    if args["kind"] == "1blk":
        pl = lib.build_1blk(Q, K, Q, args["gh"], args["tile"], args["p_mode"], args["guid"].encode(), case_name.encode())
    else:
        pl = lib.build_2blk(Q, K1, K2, Q, args["gh"], args["tile"], args["guid"].encode(), case_name.encode())
    if not pl:
        print(f"  [{case_name}] COMPILE FAILED", flush=True); return
    ws_b = max(256, int(lib.r_ws(pl)))
    ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
    _debug_eager_C.join_pending_pipeline_threads()
    if args["kind"] == "1blk":
        ptrs = (C.c_uint64 * 10)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(v128), _data_ptr(o1), _data_ptr(s1), 0, 0, 0, 0, 0)
    else:
        ptrs = (C.c_uint64 * 10)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(v128), _data_ptr(o1), _data_ptr(o2), _data_ptr(s1), _data_ptr(m1), _data_ptr(s2), _data_ptr(m2), 0)
    for _ in range(3): assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H) == 0
    torch.hpu.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    errs = []
    for hi in (0, 11, 23):
        s_ref = torch.matmul(q_base[hi, :960].float(), k_bf128[hi, :Q].float().T)
        ref = torch.matmul(torch.softmax(s_ref, dim=-1), v_fp8_lin[hi, :Q].float()).cpu()
        if args["kind"] == "1blk":
            oa = o1[hi, :960].cpu().float() / s1[hi, :960].cpu().unsqueeze(-1)
        else:
            ma = m1[hi, :960].cpu(); mb = m2[hi, :960].cpu(); mh = torch.maximum(ma, mb)
            w1 = torch.exp2((ma - mh) / 128.0).unsqueeze(-1); w2 = torch.exp2((mb - mh) / 128.0).unsqueeze(-1)
            oa = (w1 * o1[hi, :960].cpu().float() + w2 * o2[hi, :960].cpu().float()) / (w1 * s1[hi, :960].cpu().unsqueeze(-1) + w2 * s2[hi, :960].cpu().unsqueeze(-1))
        er = 100.0 * float((oa - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        errs.append(f"h{hi}={er:.2f}%")
    print(f"  [{case_name}] ws={ws_b} plain={statistics.median(ts):.3f} ms/L | {' '.join(errs)}", flush=True)
    with NativeProfile(tmp / case_name):
        lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
    lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        main_child()
    else:
        tmp = Path(tempfile.mkdtemp(prefix="p1_tr2_"))
        try:
            tpc_cc = "/opt/habanalabs/bin/tpc-clang"; objs = []
            for k, code in [("u16_s", s8.make_ultra_kernel("u16", False)), ("u16_sm", U16_SUMMAX_ZEROSPILL_C)]:
                (tmp / f"{k}.c").write_text(code)
                subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
                subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
                objs.append(str(tmp / f"{k}_bin.o"))
            (tmp / "glue.cpp").write_text(GLUE_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "glue.cpp"), *objs, "-o", str(tmp / "libpt2.so")], check=True)
            (tmp / "runner.cpp").write_text(RUNNER_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "runner.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(tmp / "runner.so")], check=True)
            for name, a in [
                ("A1_t480_reshape_bind", {"kind": "1blk", "gh": 6, "tile": 480, "p_mode": 1, "guid": "pt2_u16_bind"}),
                ("A2_t480_nullp_gh1",    {"kind": "1blk", "gh": 1, "tile": 480, "p_mode": 2, "guid": "pt2_u16_s"}),
                ("B_2blk_t576_zspill",   {"kind": "2blk", "gh": 4, "tile": 576, "guid": "pt2_u16_sm"}),
                ("C_1blk_t320_nov",      {"kind": "1blk", "gh": 6, "tile": 320, "p_mode": 0, "guid": "pt2_u16_s"}),
            ]:
                run_case(tmp, name, a)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
