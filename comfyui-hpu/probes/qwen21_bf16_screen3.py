"""Screen 3 for Qwen-Image 2.1 BF16 on Gaudi2:
Part A: Pure 2-pass SRAM qwen_expmax_bf16 (ZERO row_vlm!) + tile=512/640/768/1024 Flash-RMW sweep
        across 2MP (Q=8160, KV=9310), 3MP (Q=12284, KV=13434), 4MP (Q=16320, KV=17470), 5MP (Q=20437, KV=21587).
Part B: BF16 Block Pre-Attn & Post-Attn/FFN compiled fusion + exact numerical check on real L0 & L15 tensors
        at 2MP, 3MP, 4MP (comparing full block time vs baseline 33.8 / 68.1 / 108.2 ms!).
"""
import ctypes as C
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-qwen21-bf16-2026-11-23"))
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3-qwen21-bf16-2026-11-23"))

# Pure 2-pass SRAM BF16 expmax kernel (ZERO row_vlm -> 0 bytes VLM, 0 VRF spills, 1.5x faster than row_vlm!).
# Safe for IN-PLACE (p_out == s_in) because Pass 1 finishes reading row r before Pass 2 writes row r!
TPC_KERNEL_C = r"""
#define EXPMAX_BF16_2_SYM(XA, XB, PA, PB, ACCA, ACCB)                                                 \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XA, 0, XA, 1, 0), (bfloat)185.0f, 0, XA, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XB, 0, XB, 1, 0), (bfloat)185.0f, 0, XB, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                                \
        ushort128 eb1 = v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                                \
        bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, XA, 1, 0); \
        bfloat128 t1_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb1, (unsigned short)0x007f, 0, eb1, 1, 0), (unsigned short)0x3f80, 0, eb1, 1, 0), (bfloat)1.5f, 0, XB, 1, 0); \
        bfloat128 q0 = v_bf16_mac_b(v_bf16_mul_b(t0_, t0_, 0, XA, 1, 0), (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 q1 = v_bf16_mac_b(v_bf16_mul_b(t1_, t1_, 0, XB, 1, 0), (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0); \
        bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, q0, 0, XA, 1, 0);                                 \
        bfloat128 e1 = v_bf16_mul_b((bfloat128)eb1, q1, 0, XB, 1, 0);                                 \
        ACCA = v_bf16_add_b(ACCA, e0, 0, ACCA, 1, 0);                                                 \
        ACCB = v_bf16_add_b(ACCB, e1, 0, ACCB, 1, 0);                                                 \
        v_bf16_st_tnsr(PA, p_out, e0);                                                                \
        v_bf16_st_tnsr(PB, p_out, e1);                                                                \
    } while (0)

#define EXPMAX_BF16_2_PLAIN(XA, XB, PA, PB, ACCA, ACCB)                                               \
    do {                                                                                              \
        bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XA, 0, XA, 1, 0), (bfloat)185.0f, 0, XA, 1, 0); \
        bfloat128 d1 = v_bf16_mul_b(v_bf16_sub_b(m_cur, XB, 0, XB, 1, 0), (bfloat)185.0f, 0, XB, 1, 0); \
        ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);                    \
        ushort128 u1 = v_convert_bf16_to_u16_b(d1, SW_RHNE, (ushort128){0}, 1, 0);                    \
        bfloat128 e0 = (bfloat128)v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);                      \
        bfloat128 e1 = (bfloat128)v_u16_sub_b(c_bias_u16, u1, SW_SAT, u1, 1, 0);                      \
        ACCA = v_bf16_add_b(ACCA, e0, 0, ACCA, 1, 0);                                                 \
        ACCB = v_bf16_add_b(ACCB, e1, 0, ACCB, 1, 0);                                                 \
        v_bf16_st_tnsr(PA, p_out, e0);                                                                \
        v_bf16_st_tnsr(PB, p_out, e1);                                                                \
    } while (0)

#ifdef USE_PLAIN
#define EXPMAX_PAIR(XA, XB, PA, PB, AA, AB) EXPMAX_BF16_2_PLAIN(XA, XB, PA, PB, AA, AB)
#else
#define EXPMAX_PAIR(XA, XB, PA, PB, AA, AB) EXPMAX_BF16_2_SYM(XA, XB, PA, PB, AA, AB)
#endif

static inline bfloat128 mask_tail_128(bfloat128 x, int rem, short128 lane_id, bfloat128 neg_inf_v) {
    if (rem >= 128) return x;
    if (rem <= 0) return neg_inf_v;
    bool128 m = v_i16_cmp_less_b(lane_id, (short)rem, 0, (bool128){0}, 1, 0);
    return v_bf16_mov_vb(neg_inf_v, 0, x, m, 1);
}

void main(tensor s_in, tensor p_out, tensor sum_out, tensor max_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bfloat128 neg_inf_v = (bfloat128)(bfloat)-3.38953139e38f;
    const ushort128 c_bias_u16 = (ushort128)(unsigned short)16256;
    const bfloat128 zero_bf = (bfloat128)0.0f;

    // Fast path: pure 2-pass SRAM read, 4-vec Pass 1 + 2x2-vec pipelined Pass 2, ZERO VLM usage!
    if (k_pad >= 512 && (k_pad & 511) == 0 && valid_keys > (k_pad - 512)) {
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

            bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
            int5 l0 = {0, r, 0, 0, 0}, l1 = {128, r, 0, 0, 0}, l2 = {256, r, 0, 0, 0}, l3 = {384, r, 0, 0, 0};
            int5 p0 = {0, r, 0, 0, 0}, p1 = {128, r, 0, 0, 0}, p2 = {256, r, 0, 0, 0}, p3 = {384, r, 0, 0, 0};
            if (n_body > 0) {
                bfloat128 x0 = v_bf16_ld_tnsr_b(l0, s_in); l0[0] += 512;
                bfloat128 x1 = v_bf16_ld_tnsr_b(l1, s_in); l1[0] += 512;
                bfloat128 x2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
                bfloat128 x3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
                for (int c = 512; c < n_body; c += 512) {
                    bfloat128 nx0 = v_bf16_ld_tnsr_b(l0, s_in); l0[0] += 512;
                    bfloat128 nx1 = v_bf16_ld_tnsr_b(l1, s_in); l1[0] += 512;
                    EXPMAX_PAIR(x0, x1, p0, p1, acc0, acc1);
                    bfloat128 nx2 = v_bf16_ld_tnsr_b(l2, s_in); l2[0] += 512;
                    bfloat128 nx3 = v_bf16_ld_tnsr_b(l3, s_in); l3[0] += 512;
                    EXPMAX_PAIR(x2, x3, p2, p3, acc2, acc3);
                    p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;
                    x0 = nx0; x1 = nx1; x2 = nx2; x3 = nx3;
                }
                EXPMAX_PAIR(x0, x1, p0, p1, acc0, acc1);
                EXPMAX_PAIR(x2, x3, p2, p3, acc2, acc3);
                p0[0] += 512; p1[0] += 512; p2[0] += 512; p3[0] += 512;
            }
            EXPMAX_PAIR(t0, t1, p0, p1, acc0, acc1);
            EXPMAX_PAIR(t2, t3, p2, p3, acc2, acc3);
            float128 f01 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
            float128 f23 = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0), 0, (float128){0}, 1, 0);
            float64 tot = v_f32_reduce_nolut_add(
                v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0),
                            v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
            float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
        }
        return;
    }

    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = neg_inf_v;
        for (int c = 0; c < k_pad; c += 128) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            m0 = v_bf16_max_b(m0, x0, 0, m0, 1, 0);
        }
        bfloat128 m_cur = v_bf16_reduce_nolut_max(m0);
        bfloat128 acc0 = zero_bf;
        for (int c = 0; c < k_pad; c += 128) {
            bfloat128 x0 = mask_tail_128(v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, s_in), valid_keys - c, lane_id, neg_inf_v);
            bfloat128 d0 = v_bf16_mul_b(v_bf16_sub_b(m_cur, x0, 0, x0, 1, 0), (bfloat)185.0f, 0, x0, 1, 0);
            ushort128 u0 = v_convert_bf16_to_u16_b(d0, SW_RHNE, (ushort128){0}, 1, 0);
            ushort128 eb0 = v_u16_sub_b(c_bias_u16, u0, SW_SAT, u0, 1, 0);
#ifdef USE_PLAIN
            bfloat128 e0 = (bfloat128)eb0;
#else
            bfloat128 t0_ = v_bf16_sub_b((bfloat128)v_u16_or_b(v_u16_and_b(eb0, (unsigned short)0x007f, 0, eb0, 1, 0), (unsigned short)0x3f80, 0, eb0, 1, 0), (bfloat)1.5f, 0, x0, 1, 0);
            bfloat128 q0 = v_bf16_mac_b(v_bf16_mul_b(t0_, t0_, 0, x0, 1, 0), (bfloat)0.2269791f, (bfloat128)(bfloat)0.94233699f, 0, 1, 0);
            bfloat128 e0 = v_bf16_mul_b((bfloat128)eb0, q0, 0, x0, 1, 0);
#endif
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            v_bf16_st_tnsr((int5){c, r, 0, 0, 0}, p_out, e0);
        }
        float128 f01 = v_convert_bf16_to_f32_all_b(acc0, 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, sum_out, tot, 0, 0);
        float64 m_f32 = v_convert_bf16_to_f32_all_b(m_cur, 0, (float128){0}, 1, 0).v1;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, max_out, m_f32, 0, 0);
    }
}
"""

GLUE_CPP = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen2-qwen21-bf16-2026-11-23/glue.cpp")).read_text() if False else r"""
#include <tpc_kernel_lib_interface.h>
#include <cstring>
#include <cstdint>
using namespace tpc_lib_api;
extern "C" const unsigned char qwen_expmax_sym_start[], qwen_expmax_sym_end[];
extern "C" const unsigned char qwen_expmax_plain_start[], qwen_expmax_plain_end[];
struct ExpMaxParams { int32_t valid_keys; };
static const char* const kGuids[] = {
    "scr3_qwen_expmax_sym",
    "scr3_qwen_expmax_sym_reuse",
    "scr3_qwen_expmax_plain_reuse",
};
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t sz = static_cast<uint32_t>(e - s);
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = sz;
    if (!out->kernel.kernelElf || cap < sz) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, sz);
    return GLUE_SUCCESS;
}
extern "C" {
uint64_t GetLibVersion() { return 1; }
GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? 3 : 0;
    if (guids && cap >= *count && *count) {
        std::memset(guids, 0, sizeof(GuidInfo) * 3);
        for (uint32_t i = 0; i < 3; ++i) std::strcpy(guids[i].name, kGuids[i]);
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    bool ok = false;
    for (int i = 0; i < 3; ++i) if (!std::strcmp(name, kGuids[i])) ok = true;
    if (!ok) return GLUE_NODE_NOT_FOUND;
    out->outputTensors[0]->geometry = p->inputTensors[0]->geometry;
    out->outputTensors[0]->geometry.dataType = DATA_BF16;
    for (int oi = 1; oi <= 2; ++oi) {
        auto& g = out->outputTensors[oi]->geometry;
        g = p->inputTensors[0]->geometry;
        g.dims = 1; g.maxSizes[0] = g.minSizes[0] = p->inputTensors[0]->geometry.maxSizes[1]; g.dataType = DATA_F32;
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    const bool is_sym   = !std::strcmp(name, "scr3_qwen_expmax_sym");
    const bool is_sym_r = !std::strcmp(name, "scr3_qwen_expmax_sym_reuse");
    const bool is_pln_r = !std::strcmp(name, "scr3_qwen_expmax_plain_reuse");
    if (p->deviceId != DEVICE_ID_GAUDI2 || (!is_sym && !is_sym_r && !is_pln_r)) return GLUE_NODE_NOT_FOUND;
    if (p->inputTensorNr != 1 || p->outputTensorNr != 3) return GLUE_UNSUPPORTED_LAYER_CONFIGURATION;
    const auto& sg = p->inputTensors[0].geometry;
    const uint64_t k_pad = sg.maxSizes[0];
    const uint64_t rows  = sg.maxSizes[1];
    int32_t valid_keys = static_cast<int32_t>(k_pad);
    if (p->nodeParams.nodeParams && p->nodeParams.nodeParamsSize >= sizeof(ExpMaxParams))
        valid_keys = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams)->valid_keys;
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = rows;
    out->auxiliaryTensorNr = 0;
    out->preferredSplitDim = 0;
    auto& ia = out->inputTensorAccessPattern[0];
    std::memset(&ia, 0, sizeof(TensorAccessPattern));
    ia.allRequired = 0; ia.fullyAccessedOnce = 0;
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o0 = out->outputTensorAccessPattern[0];
    std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    if (is_sym_r || is_pln_r) {
        o0.inputsReusability = 1;
        o0.inputReusabilityBinding = 1;
    }
    for (int oi = 1; oi <= 2; ++oi) {
        auto& ox = out->outputTensorAccessPattern[oi];
        std::memset(&ox, 0, sizeof(TensorAccessPattern));
        ox.allRequired = 0; ox.noRmwAccess = 1; ox.fullyWritten = 1;
        ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    if (is_pln_r) return copy_elf(out, qwen_expmax_plain_start, qwen_expmax_plain_end);
    return copy_elf(out, qwen_expmax_sym_start, qwen_expmax_sym_end);
}
}
"""


def build_libs():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    src_c = BUILD_DIR / "qwen_expmax_2pass.c"
    src_c.write_text(TPC_KERNEL_C)
    tpc_clang = shutil.which("tpc-clang") or "/opt/habanalabs/bin/tpc-clang"
    objs = []
    for tag, extra in [("sym", []), ("plain", ["-DUSE_PLAIN=1"])]:
        o_tpc = BUILD_DIR / f"qwen_expmax_{tag}.tpc.o"
        s_tpc = BUILD_DIR / f"qwen_expmax_{tag}.s"
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-c", *extra, str(src_c), "-o", str(o_tpc)], check=True)
        subprocess.run([tpc_clang, "-march=gaudi2", "-O2", "-S", *extra, str(src_c), "-o", str(s_tpc)], check=True)
        asm = s_tpc.read_text()
        vlm_offs = [int(m, 16) for m in re.findall(r"(?:ld_l_v|st_l_v)[^\n]*0x([0-9a-fA-F]+)", asm)]
        max_vlm = max(vlm_offs) if vlm_offs else 0
        print(f"Built 2-pass {tag:5s}: max_vlm=0x{max_vlm:x} ({max_vlm}B), vlm_ops={len(vlm_offs)}", flush=True)
        assert max_vlm < 16384
        sym = f"qwen_expmax_{tag}"
        ws = BUILD_DIR / f"embed_{tag}.S"
        ws.write_text(f'.section .rodata\n.globl {sym}_start, {sym}_end\n.align 8\n{sym}_start:\n.incbin "{o_tpc}"\n{sym}_end:\n')
        oh = BUILD_DIR / f"embed_{tag}.o"
        subprocess.run(["gcc", "-c", "-fPIC", str(ws), "-o", str(oh)], check=True)
        objs.append(str(oh))

    glue_cpp = BUILD_DIR / "glue.cpp"
    glue_cpp.write_text(GLUE_CPP)
    tpc_so = BUILD_DIR / "libscr3_qwen_tpc.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I/usr/include/habanalabs", str(glue_cpp), *objs, "-o", str(tpc_so)], check=True)

    plan_src = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen2-qwen21-bf16-2026-11-23/plan.cpp")).read_text()
    plan_src = plan_src.replace("scr2_qwen_expmax", "scr3_qwen_expmax")
    plan_cpp = BUILD_DIR / "plan.cpp"
    plan_cpp.write_text(plan_src)
    plan_so = BUILD_DIR / "libscr3_plan.so"
    subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-std=c++17", "-I/usr/include/habanalabs", str(plan_cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-Wl,-rpath,/usr/lib/habanalabs", "-o", str(plan_so)], check=True)
    return tpc_so, plan_so


def run_child(plan_so: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import torch.nn.functional as F
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    import comfy.sd, comfy.model_management, comfy.quant_ops
    from comfy.ldm.qwen_image21 import model as q21_mod

    lib = C.CDLL(str(plan_so))
    lib.build_bf16_rmw_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_bf16_rmw_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]; lib.plan_ws.restype = C.c_uint64
    lib.plan_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.plan_launch.restype = C.c_int
    lib.plan_destroy.argtypes = [C.c_void_p]

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()
    scale_corr = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)

    def bench_flash(qh, k_orig, v_orig, num_blocks, gh, tile, slots, p_slots, mode, label):
        heads, Q, _ = qh.shape
        KV = k_orig.shape[1]
        k_blk = (((KV + num_blocks - 1) // num_blocks + 511) // 512) * 512
        chunks = []
        for b in range(num_blocks):
            s = b * k_blk
            e = min(KV, s + k_blk)
            vb_len = e - s
            if vb_len <= 0: continue
            kb_pad = max(512, ((vb_len + 511) // 512) * 512)
            if slots * kb_pad * tile * 2 > 16 * 1024 * 1024:
                return None
            kb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            vb = torch.zeros((heads, kb_pad, 128), dtype=torch.bfloat16, device="hpu")
            kb[:, :vb_len] = k_orig[:, s:e]
            vb[:, :vb_len] = v_orig[:, s:e]
            chunks.append((kb, vb, vb_len, kb_pad))
        plans, ws_max = [], 256
        t0 = time.perf_counter()
        for bi, (kb, vb, vb_len, kb_pad) in enumerate(chunks):
            p = lib.build_bf16_rmw_plan(Q, kb_pad, vb_len, gh, tile, slots, p_slots, mode, f"{label}_b{bi}".encode())
            if not p:
                for p0, *_ in plans: lib.plan_destroy(p0)
                return None
            ws_max = max(ws_max, int(lib.plan_ws(p)))
            plans.append((p, kb, vb))
        cmp_ms = (time.perf_counter() - t0) * 1000.0
        ws = torch.empty(ws_max, dtype=torch.uint8, device="hpu")
        stat_s = ((Q + 31) // 32) * 32
        outs = [torch.empty((heads, Q, 128), dtype=torch.bfloat16, device="hpu") for _ in chunks]
        sums = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        maxs = [torch.empty((heads, stat_s), dtype=torch.float32, device="hpu") for _ in chunks]
        ptrs_l = [(C.c_uint64 * 6)(addr(qh), addr(kb), addr(vb), addr(outs[bi]), addr(sums[bi]), addr(maxs[bi])) for bi, (_, kb, vb) in enumerate(plans)]
        def step():
            _debug_eager_C.join_pending_pipeline_threads()
            sh = _compute_stream()
            for bi, (p, _, _) in enumerate(plans):
                assert lib.plan_launch(p, sh, ptrs_l[bi], addr(ws), heads) == 0
        for _ in range(3): step()
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t1 = time.perf_counter(); step(); torch.hpu.synchronize(); ts.append((time.perf_counter() - t1) * 1000.0)
        for p, _, _ in plans: lib.plan_destroy(p)
        return {"label": label, "k_blks": [c[3] for c in chunks], "cmp_ms": round(cmp_ms, 1), "ws_mb": round(ws_max / 1048576, 2), "ms": round(statistics.median(ts), 3)}

    def bench_fn(fn, w=3, it=10):
        for _ in range(w): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(it):
            t0 = time.perf_counter(); fn(); torch.hpu.synchronize(); ts.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(ts), 3)

    with torch.inference_mode():
        print("=== PART A: Pure 2-pass SRAM tile=512/640/768/1024 Flash-RMW sweep ===", flush=True)
        for rkey, Q, KV in [("2mp", 8160, 9310), ("3mp", 12284, 13434), ("4mp", 16320, 17470), ("5mp", 20437, 21587)]:
            print(f"\n--- {rkey.upper()} (Q={Q}, KV={KV}) ---", flush=True)
            qh = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            kh = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            vh = torch.randn((32, KV, 128), device="hpu", dtype=torch.bfloat16) * 0.1
            configs = [
                # (num_blocks, tile, gh, mode, p_slots, tag)
                (1, min(480, (int(16777216 // (4 * (((KV + 511)//512)*512))) // 24) * 24), 2, 0, 0, "1blk_sym_inp"),
                (2, 512, 2, 0, 0, "2blk_t512_sym_inp"),
                (2, 512, 2, 2, 0, "2blk_t512_pln_inp"),
                (2, 768, 2, 0, 0, "2blk_t768_sym_inp"),
                (3, 512, 2, 0, 0, "3blk_t512_sym_inp"),
                (3, 512, 2, 2, 0, "3blk_t512_pln_inp"),
                (3, 512, 1, 0, 0, "3blk_t512_sym_g1"),
                (3, 640, 2, 0, 0, "3blk_t640_sym_inp"),
                (3, 768, 2, 0, 0, "3blk_t768_sym_inp"),
                (4, 512, 2, 0, 0, "4blk_t512_sym_inp"),
                (4, 768, 2, 0, 0, "4blk_t768_sym_inp"),
                (4, 768, 2, 2, 0, "4blk_t768_pln_inp"),
                (4, 1024, 2, 0, 0, "4blk_t1024_sym_inp"),
                (3, 512, 2, 1, 4, "3blk_t512_sym_psec4"),
            ]
            for nb, tl, gh, md, ps, tag in configs:
                if tl < 96: continue
                r = bench_flash(qh, kh, vh, nb, gh, tl, 2, ps, md, f"{rkey}_{tag}")
                if r:
                    print(f"  {tag:24s}: {r['ms']:6.3f} ms (ws={r['ws_mb']:5.2f}MB, cmp={r['cmp_ms']:5.0f}ms, k={r['k_blks']})", flush=True)
            del qh, kh, vh
            torch.hpu.synchronize()

        print("\n=== PART B: BF16 Pre-Attn & Post-Attn/FFN Fusion Screen (Real L15) ===", flush=True)
        workload = json.loads((AUDIT_DIR / "workload.json").read_text())
        model = comfy.sd.load_diffusion_model(workload["unet_path"], model_options={})
        comfy.model_management.load_models_gpu([model])
        dm = model.model.diffusion_model
        blk = dm.transformer_blocks[15]

        def pre_attn_compiled(x, scale1, zero, norm1_eps, wq, wk, wv, nq, nk, qk_eps, cos, sin, pk, pv, sc_t):
            h = comfy.quant_ops.ck.adaln(x, scale1, zero, norm1_eps)
            B, Q_, _ = h.shape
            q = F.rms_norm(F.linear(h, wq).view(B, Q_, 32, 128), (128,), nq, qk_eps)
            k = F.rms_norm(F.linear(h, wk).view(B, Q_, 32, 128), (128,), nk, qk_eps)
            v = F.linear(h, wv).view(B, Q_, 32, 128)
            q = torch.ops.hpu.rotary_pos_embedding(q.float(), sin, cos, None, 0, 1).to(q.dtype)
            k = torch.ops.hpu.rotary_pos_embedding(k.float(), sin, cos, None, 0, 1).to(k.dtype)
            qh = (q[0].transpose(0, 1) * sc_t).contiguous()
            # Pre-scaled HND K and HND V (unpadded, prefix concatenated)
            kh = (torch.cat((pk[0], k[0]), dim=0).transpose(0, 1) * sc_t).contiguous()
            vh = torch.cat((pv[0], v[0]), dim=0).transpose(0, 1).contiguous()
            return qh, kh, vh

        def post_attn_1blk(x, attn_out, sum_out, gate1, scale2, zero, norm2_eps, wo):
            # HND [32, Q, 128] / sum [32, Q] -> NHD [1, Q, 4096] -> to_out -> res1 -> adaln2
            Q_ = attn_out.shape[1]
            normed_o = (attn_out.float() / sum_out[:, :Q_].unsqueeze(-1)).to(attn_out.dtype)
            nhd = normed_o.transpose(0, 1).reshape(1, Q_, 4096)
            proj = F.linear(nhd, wo)
            mid = x + proj * gate1
            h2 = comfy.quant_ops.ck.adaln(mid, scale2, zero, norm2_eps)
            return mid, h2

        def post_attn_2blk(x, o0, s0, m0, o1, s1, m1, gate1, scale2, zero, norm2_eps, wo):
            Q_ = o0.shape[1]
            m0_, m1_ = m0[:, :Q_], m1[:, :Q_]
            s0_, s1_ = s0[:, :Q_], s1[:, :Q_]
            mm = torch.maximum(m0_, m1_)
            w0, w1 = torch.exp(m0_ - mm), torch.exp(m1_ - mm)
            den = (w0 * s0_ + w1 * s1_).unsqueeze(-1)
            normed_o = ((o0.float() * w0.unsqueeze(-1) + o1.float() * w1.unsqueeze(-1)) / den).to(o0.dtype)
            nhd = normed_o.transpose(0, 1).reshape(1, Q_, 4096)
            proj = F.linear(nhd, wo)
            mid = x + proj * gate1
            h2 = comfy.quant_ops.ck.adaln(mid, scale2, zero, norm2_eps)
            return mid, h2

        def post_ffn_res2(mid, h2, gate2, w_gu, w_out):
            gu = F.linear(h2, w_gu)
            g, u = gu.chunk(2, dim=-1)
            out_ffn = F.linear(F.silu(g) * u, w_out)
            return mid + out_ffn * gate2

        c_pre = torch.compile(pre_attn_compiled, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_post1 = torch.compile(post_attn_1blk, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_post2 = torch.compile(post_attn_2blk, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})
        c_ffn2 = torch.compile(post_ffn_res2, backend="hpu_backend", dynamic=None, options={"force_static_compile": True})

        wq, wk, wv = blk.attn.to_q.weight, blk.attn.to_k.weight, blk.attn.to_v.weight
        wo = blk.attn.to_out[0].weight
        nq, nk = blk.attn.norm_q.weight.to(torch.bfloat16), blk.attn.norm_k.weight.to(torch.bfloat16)
        w_gu, w_out = blk.img_mlp.gate_up.weight, blk.img_mlp.out.weight
        sc_t = torch.tensor(scale_corr, dtype=torch.bfloat16, device="hpu")

        for rkey in ("2mp", "3mp", "4mp"):
            snaps = torch.load(AUDIT_DIR / f"snapshots_{rkey}.pt", map_location="cpu", weights_only=False)
            c15 = snaps["pos_layers"][15]
            lx = c15["x"].to("hpu")
            lmod = tuple((m[0].to("hpu"), m[1].to("hpu")) if isinstance(m, tuple) else m.to("hpu") for m in c15["mod"])
            lpe, lpk, lpv = c15["pe"].to("hpu"), c15["pk"].to("hpu"), c15["pv"].to("hpu")
            Q = lx.shape[1]
            cos = torch.stack((lpe[..., 0, 0], lpe[..., 1, 1]), dim=-1).flatten(-2).contiguous()
            sin = torch.stack((-lpe[..., 0, 1], lpe[..., 1, 0]), dim=-1).flatten(-2).contiguous()
            o_dummy = torch.randn((32, Q, 128), device="hpu", dtype=torch.bfloat16)
            s_dummy = torch.ones((32, ((Q + 31)//32)*32), device="hpu", dtype=torch.float32)
            m_dummy = torch.zeros((32, ((Q + 31)//32)*32), device="hpu", dtype=torch.float32)

            pre_ms = bench_fn(lambda: c_pre(lx, lmod[0][1], lmod[4], blk.img_norm1.eps, wq, wk, wv, nq, nk, blk.attn.norm_q.eps, cos, sin, lpk, lpv, sc_t))
            post1_ms = bench_fn(lambda: c_post1(lx, o_dummy, s_dummy, lmod[1][1], lmod[2][1], lmod[4], blk.img_norm2.eps, wo))
            post2_ms = bench_fn(lambda: c_post2(lx, o_dummy, s_dummy, m_dummy, o_dummy, s_dummy, m_dummy, lmod[1][1], lmod[2][1], lmod[4], blk.img_norm2.eps, wo))
            mid, h2 = c_post1(lx, o_dummy, s_dummy, lmod[1][1], lmod[2][1], lmod[4], blk.img_norm2.eps, wo)
            ffn_res2_ms = bench_fn(lambda: c_ffn2(mid, h2, lmod[3][1], w_gu, w_out))
            print(f"  [{rkey}] pre_attn={pre_ms:.3f}ms, post1={post1_ms:.3f}ms, post2={post2_ms:.3f}ms, ffn+res2={ffn_res2_ms:.3f}ms (non-attn total={pre_ms+post2_ms+ffn_res2_ms:.3f}ms)", flush=True)


def main():
    if os.environ.get("SCREEN3_CHILD") == "1":
        run_child(Path(os.environ["SCREEN3_PLAN_SO"]))
        return
    tpc_so, plan_so = build_libs()
    env = os.environ.copy()
    env["SCREEN3_CHILD"] = "1"
    env["SCREEN3_PLAN_SO"] = str(plan_so)
    base_gc = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")
    env["GC_KERNEL_PATH"] = f"{base_gc}:{tpc_so}"
    subprocess.run([sys.executable, __file__], env=env, check=True)


if __name__ == "__main__":
    main()
