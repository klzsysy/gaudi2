"""Screen 3c for Qwen-Image 2.1 FP8 DiT Phase-2:
1. Benchmark 24-core balanced (96-tile) 2-row interleaved qk_rope_tiled (+ v_qtiled) vs separate 2-row q/k tiled.
2. Check full 32-layer accuracy & speed on real 2MP pos/neg comparing:
   - em_direct (all 32L) vs em_185 (all 32L) vs em_direct with L0 exact BF16 RMW vs em_185 with L0 exact BF16 RMW!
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
BUILD_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3c-qwen21-fp8-2026-11-26"))

# Combined Q+K 2-row interleaved (4 parallel rsqrt chains!), 96-tile (32 heads x 3 chunks), head-contiguous!
# Also copies prefix pk[0..P) and zeros pad [P+Q..k_pad).
QK_ROPE_2R_TILED_C = r"""
static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}

void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int chunks, float eps, float q_scale, float k_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0];
    const int t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const bfloat128 ksc_bf = (bfloat128)(bfloat)k_scale;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale;
    float64 kw0 = kwf.v1 * k_scale, kw1 = kwf.v2 * k_scale;

    const int q_per_ch = ((Q + chunks - 1) / chunks + 1) & ~1;
    const int p_per_ch = (P + chunks - 1) / chunks;
    const int kv_len = P + Q;
    const int pad_len = k_pad - kv_len;
    const int pad_per_ch = (pad_len + chunks - 1) / chunks;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks;
        const int ch = tid - h * chunks;
        const int col = h * 128;

        // 1. Prefix K copy slice for this chunk
        const int p0 = ch * p_per_ch;
        int p1 = p0 + p_per_ch;
        if (p1 > P) p1 = P;
        int p = p0;
        if (k_scale == 1.0f) {
            for (; p + 1 < p1; p += 2) {
                bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
                bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk);
                v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
                v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, b);
            }
            if (p < p1) v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));
        } else {
            for (; p + 1 < p1; p += 2) {
                bfloat128 a = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk), ksc_bf, 0, ksc_bf, 1, 0);
                bfloat128 b = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk), ksc_bf, 0, ksc_bf, 1, 0);
                v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
                v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, b);
            }
            if (p < p1) {
                bfloat128 a = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk), ksc_bf, 0, ksc_bf, 1, 0);
                v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
            }
        }

        // 2. Target Q & K RMSNorm + interleaved RoPE (2 rows = 4 parallel rsqrt chains!)
        const int r0 = ch * q_per_ch;
        int r1 = r0 + q_per_ch;
        if (r1 > Q) r1 = Q;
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

            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eps);
            float64 qrB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qB.v1 * qB.v1 + qB.v2 * qB.v2, m32) * inv_128 + eps);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + eps);
            float64 krB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kB.v1 * kB.v1 + kB.v2 * kB.v2, m32) * inv_128 + eps);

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
            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eps);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + eps);
            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
        }

        // 3. Pad zeros slice
        if (pad_len > 0) {
            const int z0 = kv_len + ch * pad_per_ch;
            int z1 = z0 + pad_per_ch;
            if (z1 > k_pad) z1 = k_pad;
            for (int z = z0; z < z1; ++z) v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
        }
    }
}
"""

PARAMS_H = r"""
#pragma once
#include <cstdint>
struct QkRope2rParams { int32_t chunks; float eps; float q_scale; float k_scale; };
struct VQuantTiledParams { int32_t chunks; };
struct ResAdalnParams { int32_t has_res; float eps; };
struct ExpMaxParams { int32_t valid_keys; };
"""

GLUE_CPP = r"""
#include <cstring>
#include <cstdint>
#include <tpc_kernel_lib_interface.h>
#include "scr3c_params.h"

using namespace tpc_lib_api;

extern "C" {
extern const unsigned char qk2r_start[], qk2r_end[];
extern const unsigned char v_qtiled_start[], v_qtiled_end[];
extern const unsigned char res_1p_start[], res_1p_end[];
extern const unsigned char hnd_q_start[], hnd_q_end[];
extern const unsigned char em_direct_start[], em_direct_end[];
extern const unsigned char em_185_start[], em_185_end[];
}

static const char* const kGuids[] = {
    "s3c_qk2r", "s3c_v_qtiled", "s3c_res_1p", "s3c_hnd_q", "s3c_em_direct", "s3c_em_185"
};
static constexpr uint32_t kNumGuids = 6;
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
    if (!std::strcmp(name, "s3c_qk2r")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[2]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=3; g0.dataType=DATA_BF16; g0.maxSizes[0]=g0.minSizes[0]=128; g0.maxSizes[1]=g0.minSizes[1]=Q; g0.maxSizes[2]=g0.minSizes[2]=32;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims=3; g1.dataType=DATA_BF16; g1.maxSizes[0]=g1.minSizes[0]=128; g1.maxSizes[1]=g1.minSizes[1]=kp; g1.maxSizes[2]=g1.minSizes[2]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3c_v_qtiled")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=3; g0.dataType=DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=256; g0.maxSizes[1]=g0.minSizes[1]=kp/2; g0.maxSizes[2]=g0.minSizes[2]=32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3c_res_1p")) {
        const auto& xg = p->inputTensors[0]->geometry;
        const auto* prm = static_cast<const ResAdalnParams*>(p->nodeParams.nodeParams);
        auto& g0 = out->outputTensors[0]->geometry; g0 = xg;
        if (!prm->has_res) { g0.maxSizes[0]=g0.minSizes[0]=1; g0.maxSizes[1]=g0.minSizes[1]=1; }
        auto& g1 = out->outputTensors[1]->geometry; g1 = xg; g1.dataType = DATA_F8_143;
        auto& g2 = out->outputTensors[2]->geometry; std::memset(&g2, 0, sizeof(g2));
        g2.dims=1; g2.dataType=DATA_F32; g2.maxSizes[0]=g2.minSizes[0]=xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3c_hnd_q")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& g0 = out->outputTensors[0]->geometry; std::memset(&g0, 0, sizeof(g0));
        g0.dims=2; g0.dataType=DATA_F8_143; g0.maxSizes[0]=g0.minSizes[0]=4096; g0.maxSizes[1]=g0.minSizes[1]=rows;
        auto& g1 = out->outputTensors[1]->geometry; std::memset(&g1, 0, sizeof(g1));
        g1.dims=1; g1.dataType=DATA_F32; g1.maxSizes[0]=g1.minSizes[0]=rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "s3c_em_direct") || !std::strcmp(name, "s3c_em_185")) {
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
    if (!std::strcmp(name, "s3c_qk2r")) {
        const auto* prm = static_cast<const QkRope2rParams*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[2].geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511) / 512) * 512;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * uint64_t(prm->chunks);
        out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 6; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) { auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1; }
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->chunks), f2u(prm->eps), f2u(prm->q_scale), f2u(prm->k_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 7;
        return copy_elf(out, qk2r_start, qk2r_end);
    }
    if (!std::strcmp(name, "s3c_v_qtiled")) {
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
    if (!std::strcmp(name, "s3c_res_1p")) {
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
    if (!std::strcmp(name, "s3c_hnd_q")) {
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
    if (!std::strcmp(name, "s3c_em_direct") || !std::strcmp(name, "s3c_em_185")) {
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
        return !std::strcmp(name, "s3c_em_direct") ? copy_elf(out, em_direct_start, em_direct_end)
                                                   : copy_elf(out, em_185_start, em_185_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include "scr3c_params.h"

static habana::PartialOutputMetaDataVector meta_qk(const at::Stack& s) {
    auto q = s.at(0).toTensor(); auto pk = s.at(2).toTensor();
    int64_t Q = q.size(0), P = pk.size(0), kp = ((P + Q + 511) / 512) * 512;
    return {{at::kBFloat16, {32, Q, 128}}, {at::kBFloat16, {32, kp, 128}}};
}
static std::shared_ptr<void> fill_qk(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkRope2rParams);
    params->chunks = static_cast<int32_t>(s.at(6).toInt());
    params->eps = static_cast<float>(s.at(7).toDouble());
    params->q_scale = static_cast<float>(s.at(8).toDouble());
    params->k_scale = static_cast<float>(s.at(9).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_qk(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& pk, const at::Tensor& qn, const at::Tensor& kn,
    const at::Tensor& pe, int64_t ch, double eps, double qs, double ks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3c_op::qk2r");
    auto r = op.execute({q,k,pk,qn,kn,pe,ch,eps,qs,ks});
    return {r[0], r[1]};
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
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3c_op::v_qtiled");
    return op.execute({v, pv, vs, ch})[0];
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
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3c_op::res_1p");
    auto o = op.execute({x,r,g,sp1,hr,eps});
    return {o[0], o[1], o[2]};
}

static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 4096}}, {at::kFloat, {a.size(1)}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& a, const at::Tensor& hs, const at::Tensor& sm) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("s3c_op::hnd_q");
    auto o = op.execute({a,hs,sm});
    return {o[0], o[1]};
}

TORCH_LIBRARY_FRAGMENT(s3c_op, lib) {
    lib.def("qk2r(Tensor q, Tensor k, Tensor pk, Tensor qn, Tensor kn, Tensor pe, int ch, float eps, float qs, float ks) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3c_op::qk2r", "s3c_qk2r", meta_qk, fill_qk);
    lib.def("v_qtiled(Tensor v, Tensor pv, Tensor vs, int ch) -> Tensor");
    habana::custom_op::registerUserCustomOp("s3c_op::v_qtiled", "s3c_v_qtiled", meta_vqt, fill_vqt);
    lib.def("res_1p(Tensor x, Tensor r, Tensor g, Tensor sp1, int hr, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3c_op::res_1p", "s3c_res_1p", meta_res, fill_res);
    lib.def("hnd_q(Tensor a, Tensor hs, Tensor sm) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("s3c_op::hnd_q", "s3c_hnd_q", meta_hnd, nullptr);
}
TORCH_LIBRARY_IMPL(s3c_op, HPU, lib) {
    lib.impl("qk2r", exec_qk);
    lib.impl("v_qtiled", exec_vqt);
    lib.impl("res_1p", exec_res);
    lib.impl("hnd_q", exec_hnd);
}
"""


def build_all():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    scr1 = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen1-qwen21-fp8-2026-11-26"))
    scr3b = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3b-qwen21-fp8-2026-11-26"))
    scr3 = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/screen3-qwen21-fp8-2026-11-26"))
    (BUILD_DIR / "qk2r.c").write_text(QK_ROPE_2R_TILED_C)
    (BUILD_DIR / "v_qtiled.c").write_text((scr3b / "v_qtiled.c").read_text())
    (BUILD_DIR / "res_1p.c").write_text((scr3 / "res_1p.c").read_text())
    (BUILD_DIR / "hnd_q.c").write_text((scr3 / "hnd_q.c").read_text())
    (BUILD_DIR / "expmax.c").write_text((scr1 / "expmax.c").read_text())
    (BUILD_DIR / "scr3c_params.h").write_text(PARAMS_H)
    (BUILD_DIR / "glue.cpp").write_text(GLUE_CPP)
    (BUILD_DIR / "bridge.cpp").write_text(BRIDGE_CPP)

    tpc = "/opt/habanalabs/bin/tpc-clang" if os.path.isfile("/opt/habanalabs/bin/tpc-clang") else "tpc-clang"
    specs = [
        ("qk2r", "qk2r.c", []),
        ("v_qtiled", "v_qtiled.c", []),
        ("res_1p", "res_1p.c", []),
        ("hnd_q", "hnd_q.c", []),
        ("em_direct", "expmax.c", ["-DMODE_DIRECT"]),
        ("em_185", "expmax.c", ["-DMODE_185"]),
    ]
    asm_stats = {}
    blobs = [".section .rodata"]
    for sym, fn, extra in specs:
        obj, asm = BUILD_DIR / f"{sym}.o", BUILD_DIR / f"{sym}.s"
        subprocess.run([tpc, "-march=gaudi2", "-O2", *extra, "-c", str(BUILD_DIR / fn), "-o", str(obj)], check=True)
        subprocess.run([tpc, "-march=gaudi2", "-O2", *extra, "-S", str(BUILD_DIR / fn), "-o", str(asm)], check=True)
        txt = asm.read_text()
        hex_offs = [int(m, 16) for m in re.findall(r"(?:st_l_v|ld_l_v)[^;\n]*?0x([0-9a-fA-F]+)", txt)]
        asm_stats[sym] = {"st_l_v": sum(1 for l in txt.splitlines() if "st_l_v" in l),
                          "ld_l_v": sum(1 for l in txt.splitlines() if "ld_l_v" in l),
                          "fixed_spill_hex": hex(max(hex_offs)) if hex_offs else "0x0"}
        blobs.extend([f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{obj}"', f"{sym}_end:"])
    blobs.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(blobs))
    subprocess.run(["g++", "-fPIC", "-c", str(BUILD_DIR / "blobs.S"), "-o", str(BUILD_DIR / "blobs.o")], check=True)
    klib = BUILD_DIR / "libscr3c_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs", f"-I{BUILD_DIR}",
                    str(BUILD_DIR / "glue.cpp"), str(BUILD_DIR / "blobs.o"), "-o", str(klib)], check=True)

    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load
    pkg = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "scr3c_bridge.so"):
        (BUILD_DIR / stale).unlink(missing_ok=True)
    load(
        name="scr3c_bridge",
        sources=[str(BUILD_DIR / "bridge.cpp")],
        build_directory=str(BUILD_DIR),
        extra_include_paths=[str(pkg / "include"), str(BUILD_DIR)],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    print("Built Screen 3c libs. ASM stats:", json.dumps(asm_stats), flush=True)
    return klib, BUILD_DIR / "scr3c_bridge.so", scr3 / "libscr3_rmw.so"


def run_screen(klib: Path, blib: Path, hlib: Path):
    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch
    import torch.nn.functional as F
    import habana_frameworks.torch  # noqa: F401
    import comfy.sd
    import comfy.model_management
    from comfy.ldm.qwen_image21 import model as q21_mod
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    torch.ops.load_library(str(blib))

    @torch.library.register_fake("s3c_op::qk2r")
    def _fk_qk(q, k, pk, qn, kn, pe, ch, eps, qs, ks):
        Q, P = q.shape[0], pk.shape[0]
        return q.new_empty((32, Q, 128)), q.new_empty((32, ((P + Q + 511) // 512) * 512, 128))

    @torch.library.register_fake("s3c_op::v_qtiled")
    def _fk_vq(v, pv, vs, ch):
        return v.new_empty((32, (((pv.shape[0] + v.shape[0] + 511) // 512) * 512) // 2, 256), dtype=torch.float8_e4m3fn)

    @torch.library.register_fake("s3c_op::res_1p")
    def _fk_res(x, r, g, sp1, hr, eps):
        ox = torch.empty_like(x) if hr else x.new_empty((1, 1))
        return ox, x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)

    @torch.library.register_fake("s3c_op::hnd_q")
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
        Q, P = lx.shape[1], lpk.shape[1]
        pe_cs_128 = torch.cat((lpe[0, :, 0, :, 0, 0], lpe[0, :, 0, :, 1, 0]), dim=-1).contiguous()
        q_scale_dir = (128.0 * math.log2(math.e)) / math.sqrt(128.0)
        qk_scale_185 = (128.0 ** -0.25) * math.sqrt(128.0 * math.log2(math.e) / 185.0)

        wq, sq = blk.attn.to_q.weight._qdata, blk.attn.to_q.weight._params.scale
        wk, sk = blk.attn.to_k.weight._qdata, blk.attn.to_k.weight._params.scale
        wv, sv = blk.attn.to_v.weight._qdata, blk.attn.to_v.weight._params.scale
        nq, nk = blk.attn.norm_q.weight.contiguous(), blk.attn.norm_k.weight.contiguous()
        sp1_1 = (1.0 + lmod[0][1][0, 0]).contiguous()
        g1_v = lmod[1][1][0, 0].contiguous()
        pk0, pv0 = lpk[0].contiguous(), lpv[0].contiguous()

        _, qi, sc = torch.ops.s3c_op.res_1p(lx[0].contiguous(), lx[0].contiguous(), g1_v, sp1_1, 0, 1e-6)
        s2 = sc.unsqueeze(-1)
        qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, s2, sq, None, False)
        kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, s2, sk, None, False)
        vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, s2, sv, None, False)

        print("\n=== ISOLATED 2-ROW TILED QK ROPE (2MP pos) ===", flush=True)
        for ch in (3, 6):
            print(f"  qk2r(ch={ch}): {bench(lambda ch=ch: torch.ops.s3c_op.qk2r(qr, kr, pk0, nq, nk, pe_cs_128, ch, 1e-6, q_scale_dir, 1.0)):.3f} ms", flush=True)

        opts = {"force_static_compile": True}
        def make_pre(qs_val, ks_val, ch_qk, ch_v):
            def pre_fn(x, sp1, dg, wq_, sq_, wk_, sk_, wv_, sv_, pk_, pv_, nq_, nk_, pecs):
                _, qi_, sc_ = torch.ops.s3c_op.res_1p(x[0], x[0], dg, sp1, 0, 1e-6)
                s2_ = sc_.unsqueeze(-1)
                qr_ = torch.ops.hpu.fp8_gemm_v2(qi_, False, wq_, True, None, torch.bfloat16, s2_, sq_, None, False)
                kr_ = torch.ops.hpu.fp8_gemm_v2(qi_, False, wk_, True, None, torch.bfloat16, s2_, sk_, None, False)
                qh_, kh_ = torch.ops.s3c_op.qk2r(qr_, kr_, pk_, nq_, nk_, pecs, ch_qk, 1e-6, qs_val, ks_val)
                vr_ = torch.ops.hpu.fp8_gemm_v2(qi_, False, wv_, True, None, torch.bfloat16, s2_, sv_, None, False)
                vm_p = pv_.abs().amax(dim=(0, 2))
                vm_v = vr_.view(vr_.shape[0], 32, 128).abs().amax(dim=(0, 2))
                vs1 = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
                vq_ = torch.ops.s3c_op.v_qtiled(vr_, pv_, vs1, ch_v)
                return qh_, kh_, vq_, vs1
            return torch.compile(pre_fn, backend="hpu_backend", dynamic=None, options=opts)

        c_pre_3 = make_pre(q_scale_dir, 1.0, 3, 3)
        c_pre_6 = make_pre(q_scale_dir, 1.0, 6, 6)
        c_pre_185 = make_pre(qk_scale_185, qk_scale_185, 3, 3)
        print("\n=== COMPILED PRE_QK2R_VQT (Screen 2 was 3.295 ms!) ===", flush=True)
        t_p3 = bench(lambda: c_pre_3(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        t_p6 = bench(lambda: c_pre_6(lx, sp1_1, g1_v, wq, sq, wk, sk, wv, sv, pk0, pv0, nq, nk, pe_cs_128))
        print(f"  pre_qk2r(ch=3,3): {t_p3:.3f} ms (x32={t_p3*32:.1f} ms)", flush=True)
        print(f"  pre_qk2r(ch=6,6): {t_p6:.3f} ms (x32={t_p6*32:.1f} ms)", flush=True)

        def post_1p_pt(x, ao, vs_, sm_, g1, sp2, g2, wo_, so_, wgu_, sgu_, wout_, sout_):
            oq, os_ = torch.ops.s3c_op.hnd_q(ao, vs_, sm_)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo_, True, None, torch.bfloat16, os_.unsqueeze(-1), so_, None, False)
            mid, q2, s2 = torch.ops.s3c_op.res_1p(x[0], po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu_, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu_, None, False)
            g_, u_ = gu.chunk(2, dim=-1)
            act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout_, True, None, torch.bfloat16, s3, sout_, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)
        c_post = torch.compile(post_1p_pt, backend="hpu_backend", dynamic=None, options=opts)

        # Full 32-layer accuracy & speed matrix: em_direct vs em_185, with and without L0 exact fallback!
        print("\n=== FULL 32-LAYER MATRIX (2MP neg & pos): em_direct vs em_185 x (all32 vs L0-exact) ===", flush=True)
        orig_fwd = q21_mod.QwenImage21TransformerBlock._forward_with_prefix
        for mode_name, guid, pre_fn, l0_exact in [
            ("em_direct_all32", b"s3c_em_direct", c_pre_3, False),
            ("em_direct_L0bf16", b"s3c_em_direct", c_pre_3, True),
            ("em_185_all32",    b"s3c_em_185",    c_pre_185, False),
            ("em_185_L0bf16",   b"s3c_em_185",    c_pre_185, True),
        ]:
            plan_cache, ws_cache, pe_cache = {}, [None], {}
            def get_plan(Q_, KV_):
                kb_ = ((KV_ + 511) // 512) * 512
                key = (Q_, KV_, kb_)
                if key not in plan_cache:
                    tile_ = 480 if kb_ <= 8704 else 408
                    pl = rmw.build_scr3_plan(Q_, kb_, kb_, KV_, 4, tile_, 2, 0, guid, f"s3c_{mode_name}_{Q_}_{KV_}".encode())
                    ws_b = int(rmw.scr3_ws(pl))
                    if ws_cache[0] is None or ws_cache[0].numel() < max(256, ws_b):
                        ws_cache[0] = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
                    plan_cache[key] = (pl, kb_)
                return plan_cache[key]

            def opt_fwd(bself, x_in, mod_in, pe_in, pk_in, pv_in, opts_in, pending_in):
                if l0_exact and opts_in.get("block_index", 0) == 0:
                    return orig_fwd(bself, x_in, mod_in, pe_in, pk_in, pv_in, opts_in, pending_in)
                Q_ = x_in.shape[1]
                pk_l, pv_l = pk_in[0].contiguous(), pv_in[0].contiguous()
                KV_ = pk_l.shape[0] + Q_
                pe_key = id(pe_in)
                if pe_key not in pe_cache:
                    pe_cache[pe_key] = torch.cat((pe_in[0, :, 0, :, 0, 0], pe_in[0, :, 0, :, 1, 0]), dim=-1).contiguous()
                sp1_a = (1.0 + mod_in[0][1][0, 0]).contiguous()
                g1_a = mod_in[1][1][0, 0].contiguous()
                sp1_b = (1.0 + mod_in[2][1][0, 0]).contiguous()
                g2_a = mod_in[3][1][0, 0].contiguous()
                torch._dynamo.mark_dynamic(pk_l, 0)
                torch._dynamo.mark_dynamic(pv_l, 0)
                qh_, kh_, vq256_, vs_ = pre_fn(
                    x_in, sp1_a, g1_a,
                    bself.attn.to_q.weight._qdata, bself.attn.to_q.weight._params.scale,
                    bself.attn.to_k.weight._qdata, bself.attn.to_k.weight._params.scale,
                    bself.attn.to_v.weight._qdata, bself.attn.to_v.weight._params.scale,
                    pk_l, pv_l, bself.attn.norm_q.weight, bself.attn.norm_k.weight, pe_cache[pe_key],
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
                    x_h, ts_h, ctx_h = s["x"].to("hpu"), s["timestep"].to("hpu"), s["context"].to("hpu")
                    _ = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                    y_opt = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                    torch.hpu.synchronize()
                    ts = []
                    for _ in range(4):
                        t0 = time.perf_counter()
                        y_opt = dm._forward(x_h, ts_h, ctx_h, transformer_options=t_opts)
                        torch.hpu.synchronize()
                        ts.append((time.perf_counter() - t0) * 1000.0)
                    ms32 = statistics.median(ts)
                    y_cpu = y_opt.cpu().float()
                    r_ref = rrmse(y_cpu, s["sdpa_ref_out"])
                    cos_ref = float(F.cosine_similarity(y_cpu.flatten(), s["sdpa_ref_out"].float().flatten(), dim=0))
                    r_base = rrmse(y_cpu, s["ref_out"])
                    print(f"  {mode_name:18s} {tag:3s}: 32L={ms32:6.2f} ms | vs SDPA={r_ref:.3f}% (cos={cos_ref:.6f}) | vs base={r_base:.3f}%", flush=True)
            finally:
                q21_mod.QwenImage21TransformerBlock._forward_with_prefix = orig_fwd
                for pl, _ in plan_cache.values(): rmw.scr3_destroy(pl)


if __name__ == "__main__":
    if os.environ.get("SCR3C_CHILD") != "1":
        klib, blib, hlib = build_all()
        env = os.environ.copy()
        env["SCR3C_CHILD"] = "1"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"{klib}:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:/usr/lib/habanalabs/libtpc_kernels.so"
        subprocess.run([sys.executable, __file__, str(klib), str(blib), str(hlib)], env=env, check=True)
    else:
        run_screen(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
