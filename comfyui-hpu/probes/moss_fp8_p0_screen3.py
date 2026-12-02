"""Screen row_stride (1, 16, 32, 64, and fixed-24-core) & prologue elimination for P0-2 (res_adaln_quant) and P0-3 (hnd_scale_quant)."""
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

BUILD_DIR = Path("/tmp/moss_p0_screen3_build")
TPC_CLANG = "/opt/habanalabs/bin/tpc-clang"

# Branch-free res_adaln_quant parameterized by row_stride (0 => static 24-core partition!).
# Passes inv_dim as scalar param (zero runtime scalar div in prologue!).
RES_ADALN_FAST_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 scale_vlm[24];

void main(tensor x, tensor res, tensor gate, tensor eff_scale, tensor shift,
          tensor out_x, tensor out_q, tensor out_scale,
          int dim, int rows, int has_res, int row_stride, float inv_dim, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;

    int r0, r1;
    if (row_stride > 0) {
        r0 = begin[0] * row_stride;
        r1 = end[0] * row_stride;
        if (r1 > rows) r1 = rows;
    } else {
        // Static 24-core partition: index space is [0..24)
        int chunk = (rows + 23) / 24;
        r0 = begin[0] * chunk;
        r1 = end[0] * chunk;
        if (r1 > rows) r1 = rows;
    }
    if (r0 >= r1) return;

    for (int j = 0; j < n128; ++j) {
        scale_vlm[j] = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, eff_scale);
    }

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
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
                v_f8_st_tnsr((int5){(j + 2) * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

HND_SQ_FAST_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 hsc_vlm[24];

void main(tensor attn_in, tensor head_scales, tensor out_q, tensor out_scale, int rows, int row_stride) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;

    int r0, r1;
    if (row_stride > 0) {
        r0 = begin[0] * row_stride;
        r1 = end[0] * row_stride;
        if (r1 > rows) r1 = rows;
    } else {
        int chunk = (rows + 23) / 24;
        r0 = begin[0] * chunk;
        r1 = end[0] * chunk;
        if (r1 > rows) r1 = rows;
    }
    if (r0 >= r1) return;

    for (int h = 0; h < 24; ++h) {
        float64 sv = v_f32_ld_tnsr_b((int5){0, h, 0, 0, 0}, head_scales);
        hsc_vlm[h] = v_convert_f32_to_bf16_all_b((float128){sv, sv}, SW_RHNE, (bfloat128){0}, 1, 0);
    }

    for (int r = r0; r < r1; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f, amax_b1 = (bfloat128)0.0f;
        for (int h = 0; h < 24; h += 2) {
            bfloat128 v0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_in), hsc_vlm[h], 0, hsc_vlm[h], 1, 0);
            bfloat128 v1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, r, h + 1, 0, 0}, attn_in), hsc_vlm[h + 1], 0, hsc_vlm[h + 1], 1, 0);
            row_vlm[h] = v0;
            row_vlm[h + 1] = v1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(v0, 0, v0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(v1, 0, v1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;
        bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
        for (int h = 0; h < 24; h += 4) {
            bfloat128 q0 = v_bf16_mul_b(row_vlm[h], inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q1 = v_bf16_mul_b(row_vlm[h + 1], inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q2 = v_bf16_mul_b(row_vlm[h + 2], inv_sb, 0, inv_sb, 1, 0);
            bfloat128 q3 = v_bf16_mul_b(row_vlm[h + 3], inv_sb, 0, inv_sb, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q0, q1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){(h + 2) * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){q2, q3}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, (minifloat256){0}, 1, 0));
        }
    }
}
"""

GLUE_CPP = r"""
#include <cstdint>
#include <cstring>
#include "tpc_kernel_lib_interface.h"

using namespace tpc_lib_api;

extern "C" const unsigned char res_fast_start[], res_fast_end[];
extern "C" const unsigned char hnd_fast_start[], hnd_fast_end[];

struct ResFastParams { int32_t has_res; int32_t row_stride; float eps; };
struct HndFastParams { int32_t row_stride; };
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
    static const char* const kNames[] = {"p03_res_fast", "p03_hnd_fast"};
    const uint32_t n = 2;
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
    if (!std::strcmp(name, "p03_res_fast")) {
        const auto& xg = p->inputTensors[0]->geometry;
        out->outputTensors[0]->geometry = xg;
        auto& o1 = out->outputTensors[1]->geometry; o1 = xg; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry; std::memset(&o2, 0, sizeof(TensorGeometry));
        o2.dims = 1; o2.dataType = DATA_F32; o2.maxSizes[0] = o2.minSizes[0] = xg.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p03_hnd_fast")) {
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
    if (!std::strcmp(name, "p03_res_fast")) {
        const auto* prm = static_cast<const ResFastParams*>(p->nodeParams.nodeParams);
        const auto& xg = p->inputTensors[0].geometry;
        uint64_t dim = xg.maxSizes[0], rows = xg.maxSizes[1];
        int rs = prm->row_stride;
        out->indexSpaceRank = 1;
        out->auxiliaryTensorNr = 0;
        out->preferredSplitDim = 0;
        if (rs > 0) {
            out->indexSpaceGeometry[0] = (rows + rs - 1) / rs;
            for (int i = 0; i < 2; ++i) {
                auto& ia = out->inputTensorAccessPattern[i]; std::memset(&ia, 0, sizeof(TensorAccessPattern));
                ia.allRequired = 0; ia.fullyAccessedOnce = 1;
                ia.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
                ia.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
            }
            for (int i = 2; i < 5; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
            for (int i = 0; i < 2; ++i) {
                auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(TensorAccessPattern));
                oa.allRequired = 0; oa.noRmwAccess = 1; oa.fullyWritten = 1;
                oa.mapping[0] = {0, 0.0f, 0.0f, float(dim - 1), true};
                oa.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
            }
            auto& o2 = out->outputTensorAccessPattern[2]; std::memset(&o2, 0, sizeof(TensorAccessPattern));
            o2.allRequired = 0; o2.noRmwAccess = 1; o2.fullyWritten = 1;
            o2.mapping[0] = {0, float(rs), 0.0f, float(rs - 1), false};
        } else {
            out->indexSpaceGeometry[0] = 24;
            for (int i = 0; i < 5; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
            for (int i = 0; i < 3; ++i) { std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->outputTensorAccessPattern[i].allRequired = 1; out->outputTensorAccessPattern[i].noRmwAccess = 1; }
        }
        uint32_t sp[] = {uint32_t(dim), uint32_t(rows), uint32_t(prm->has_res), uint32_t(rs), f2u(1.0f / float(dim)), f2u(prm->eps)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 6;
        return copy_elf(out, res_fast_start, res_fast_end);
    }
    if (!std::strcmp(name, "p03_hnd_fast")) {
        const auto* prm = static_cast<const HndFastParams*>(p->nodeParams.nodeParams);
        const auto& ag = p->inputTensors[0].geometry;
        uint64_t rows = ag.maxSizes[1];
        int rs = prm->row_stride;
        out->indexSpaceRank = 1; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        if (rs > 0) {
            out->indexSpaceGeometry[0] = (rows + rs - 1) / rs;
            auto& ia0 = out->inputTensorAccessPattern[0]; std::memset(&ia0, 0, sizeof(TensorAccessPattern));
            ia0.allRequired = 0; ia0.fullyAccessedOnce = 1;
            ia0.mapping[0] = {0, 0.0f, 0.0f, 127.0f, true};
            ia0.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
            ia0.mapping[2] = {0, 0.0f, 0.0f, 23.0f, true};
            std::memset(&out->inputTensorAccessPattern[1], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[1].allRequired = 1;
            auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(TensorAccessPattern));
            o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
            o0.mapping[0] = {0, 0.0f, 0.0f, 3071.0f, true}; o0.mapping[1] = {0, float(rs), 0.0f, float(rs - 1), false};
            auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
            o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
            o1.mapping[0] = {0, float(rs), 0.0f, float(rs - 1), false};
        } else {
            out->indexSpaceGeometry[0] = 24;
            for (int i = 0; i < 2; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
            for (int i = 0; i < 2; ++i) { std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->outputTensorAccessPattern[i].allRequired = 1; out->outputTensorAccessPattern[i].noRmwAccess = 1; }
        }
        uint32_t sp[] = {uint32_t(rows), uint32_t(rs)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 2;
        return copy_elf(out, hnd_fast_start, hnd_fast_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>

struct ResFastParams { int32_t has_res; int32_t row_stride; float eps; };
struct HndFastParams { int32_t row_stride; };

static habana::PartialOutputMetaDataVector meta_res(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    return {{at::kBFloat16, {x.size(0), x.size(1)}}, {at::kFloat8_e4m3fn, {x.size(0), x.size(1)}}, {at::kFloat, {x.size(0)}}};
}
static std::shared_ptr<void> fill_res(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(ResFastParams);
    params->has_res = static_cast<int32_t>(s.at(5).toInt());
    params->row_stride = static_cast<int32_t>(s.at(6).toInt());
    params->eps = static_cast<float>(s.at(7).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_res(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& gate,
    const at::Tensor& eff_scale, const at::Tensor& shift, int64_t has_res, int64_t rs, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p03_res_fast");
    auto r = op.execute({x, res, gate, eff_scale, shift, has_res, rs, eps});
    return {r[0], r[1], r[2]};
}
static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {a.size(1), 3072}}, {at::kFloat, {a.size(1)}}};
}
static std::shared_ptr<void> fill_hnd(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(HndFastParams);
    params->row_stride = static_cast<int32_t>(s.at(2).toInt());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& attn, const at::Tensor& scales, int64_t rs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::p03_hnd_fast");
    auto r = op.execute({attn, scales, rs});
    return {r[0], r[1]};
}

TORCH_LIBRARY_FRAGMENT(custom_op, lib) {
    lib.def("p03_res_fast(Tensor x, Tensor res, Tensor gate, Tensor eff_scale, Tensor shift, int has_res, int row_stride, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p03_res_fast", "p03_res_fast", meta_res, fill_res);
    lib.def("p03_hnd_fast(Tensor attn, Tensor scales, int row_stride) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::p03_hnd_fast", "p03_hnd_fast", meta_hnd, fill_hnd);
}
TORCH_LIBRARY_IMPL(custom_op, HPU, lib) {
    lib.impl("p03_res_fast", exec_res);
    lib.impl("p03_hnd_fast", exec_hnd);
}
"""


def build():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    for fn, src in [("res_fast.c", RES_ADALN_FAST_C), ("hnd_fast.c", HND_SQ_FAST_C), ("glue.cpp", GLUE_CPP), ("bridge.cpp", BRIDGE_CPP)]:
        (BUILD_DIR / fn).write_text(src)
    asm = [".section .rodata"]
    for b in ("res_fast", "hnd_fast"):
        subprocess.run([TPC_CLANG, "-march=gaudi2", "-O2", "-c", f"{b}.c", "-o", f"{b}.o"], cwd=BUILD_DIR, check=True)
        asm += [f".global {b}_start, {b}_end", f"{b}_start:", f'.incbin "{BUILD_DIR / (b + ".o")}"', f"{b}_end:"]
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (BUILD_DIR / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", "blobs.S", "-o", "blobs.o"], cwd=BUILD_DIR, check=True)
    tpc_inc = "/usr/include/habanalabs" if Path("/usr/include/habanalabs/tpc_kernel_lib_interface.h").exists() else "/opt/habanalabs/include"
    tpc_so = BUILD_DIR / "libp03_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", f"-I{tpc_inc}", "glue.cpp", "blobs.o", "-o", str(tpc_so)], cwd=BUILD_DIR, check=True)

    import habana_frameworks.torch  # noqa
    from torch.utils.cpp_extension import load
    package = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "p03_bridge.so"):
        p = BUILD_DIR / stale
        if p.exists(): p.unlink()
    load(name="p03_bridge", sources=[str(BUILD_DIR / "bridge.cpp")], build_directory=str(BUILD_DIR),
         extra_include_paths=[str(package / "include")],
         extra_ldflags=[f'-L{package / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{package / "lib"}'],
         is_python_module=False, verbose=False)
    return tpc_so


def main():
    if os.environ.get("P03_PHASE") != "run":
        tpc_so = build()
        env = os.environ.copy()
        env["P03_PHASE"] = "run"
        env["PT_HPU_LAZY_MODE"] = "0"
        env["GC_KERNEL_PATH"] = f"/usr/lib/habanalabs/libtpc_kernels.so:{os.path.expanduser('~')}/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so:{tpc_so}"
        subprocess.run([sys.executable, __file__], env=env, check=True)
        return

    sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
    import torch, habana_frameworks.torch  # noqa
    torch.ops.load_library(str(BUILD_DIR / "p03_bridge.so"))

    @torch.library.register_fake("custom_op::p03_res_fast")
    def _f1(x, res, gate, eff_scale, shift, has_res, rs, eps):
        return (torch.empty_like(x), torch.empty((x.shape[0], x.shape[1]), device=x.device, dtype=torch.float8_e4m3fn), torch.empty((x.shape[0],), device=x.device, dtype=torch.float32))
    @torch.library.register_fake("custom_op::p03_hnd_fast")
    def _f2(a, s, rs):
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

        # PyTorch baselines
        def pt0(a, w, sh_):
            n = torch.ops.hpu.rms_norm(a, w, 1e-6)[0] + sh_
            s = n.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q = torch.ops.hpu.cast_to_fp8_v2(n, s.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            return q, s
        def pt1(a, b, g_, w, sh_):
            xn = torch.addcmul(a, b, g_)
            n = torch.ops.hpu.rms_norm(xn, w, 1e-6)[0] + sh_
            s = n.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q = torch.ops.hpu.cast_to_fp8_v2(n, s.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            return xn, q, s
        print(f"PyTorch norm+shift+quant     : {bench(lambda: torch.compile(pt0, backend='hpu_backend', dynamic=False)(x, sc, sh)):.3f} ms" if False else "", end="")
        c_pt0 = torch.compile(pt0, backend="hpu_backend", dynamic=False)
        c_pt1 = torch.compile(pt1, backend="hpu_backend", dynamic=False)
        print(f"PyTorch norm+shift+quant     : {bench(lambda: c_pt0(x, sc, sh)):.3f} ms", flush=True)
        print(f"PyTorch res+norm+shift+quant : {bench(lambda: c_pt1(x, res, g, sc, sh)):.3f} ms", flush=True)

        print("\n=== p03_res_fast stride sweep ===", flush=True)
        for rs in (1, 16, 32, 64, 0):
            c0 = torch.compile((lambda s: (lambda a: torch.ops.custom_op.p03_res_fast(a, a, g, sc, sh, 0, s, 1e-6)))(rs), backend="hpu_backend", dynamic=False)
            c1 = torch.compile((lambda s: (lambda a, b: torch.ops.custom_op.p03_res_fast(a, b, g, sc, sh, 1, s, 1e-6)))(rs), backend="hpu_backend", dynamic=False)
            lbl = f"stride={rs:2d}" if rs > 0 else "static24 "
            print(f"  {lbl}: has_res=0 -> {bench(lambda: c0(x)):.3f} ms | has_res=1 -> {bench(lambda: c1(x, res)):.3f} ms", flush=True)

        print("\n=== p03_hnd_fast stride sweep ===", flush=True)
        for rs in (1, 16, 32, 64, 0):
            ch = torch.compile((lambda s: (lambda a, b: torch.ops.custom_op.p03_hnd_fast(a, b, s)))(rs), backend="hpu_backend", dynamic=False)
            lbl = f"stride={rs:2d}" if rs > 0 else "static24 "
            print(f"  {lbl}: hnd_sq -> {bench(lambda: ch(ao, osc)):.3f} ms", flush=True)


if __name__ == "__main__":
    main()
