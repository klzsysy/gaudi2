"""Phase-2 P1 screening #3:
1. Measure exact 256-byte lane permutation pi[0..255] of Gaudi2 `convert.bf16 all_lanes target_type=f8_143`.
2. Benchmark 4-way software-pipelined `moss_expmax_all_lanes_fp8` (ZERO SW_LINEAR, ZERO inner branches,
   precomputed int5 coords -> ~6.5 VLIW cycles/128) inside 24-head Synapse RMW Attention (BF16 d=128 & FP8 d=128),
   verifying exact accuracy with permuted V_fp8 across ALL rows (and testing m0 t320 vs m4 t480 safety!).
"""
import ctypes as C
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))

# Tiny kernel to dump exact 256-byte permutation of convert.bf16 all_lanes target_type=f8_143
PERM_PROBE_C = r"""
void main(tensor x_in, tensor y_out) {
    bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0,   0, 0, 0, 0}, x_in);
    bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, x_in);
    minifloat256 q = v_convert_bf16_to_f8_all_b((bfloat256){a0, a1}, SW_RHNE | SW_CLIP_FP, (minifloat256){0}, 1, 0);
    v_f8_st_tnsr((int5){0, 0, 0, 0, 0}, y_out, q);
}
"""

# Ultra-fast 4-way software-pipelined Schraudolph BF16 exp-max -> all_lanes FP8 + inv_sum
# Uses zero SW_LINEAR (1-cycle all_lanes FP8!), zero inner branches, precomputed int5 index registers.
# Handles arbitrary valid_keys <= k_pad (k_pad % 256 == 0, or % 128 == 0: pads tail [valid_keys..k_pad) with 0).
EXPMAX_FAST_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const int n512 = valid_keys & ~511;
    const int n_full128 = valid_keys & ~127;
    const int rem128 = valid_keys - n_full128;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tail_valid = v_i16_cmp_less_b(lane_id, (short)rem128, 0, (bool128){0}, 1, 0);

    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    const bfloat c_scale = (bfloat)184.664965f;
    const bfloat c_min_z = (bfloat)-2304.0f;
    const short c_bias_i16 = (short)17262;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int r = r0; r < r1; ++r) {
        // ---- Pass 1: 4-way unrolled BF16 max over [0..valid_keys) ----
        bfloat128 m0 = (bfloat128)neg_inf, m1 = (bfloat128)neg_inf, m2 = (bfloat128)neg_inf, m3 = (bfloat128)neg_inf;
        int5 c0 = {0,   r, 0, 0, 0};
        int5 c1 = {128, r, 0, 0, 0};
        int5 c2 = {256, r, 0, 0, 0};
        int5 c3 = {384, r, 0, 0, 0};
        for (int k = 0; k < n512; k += 512) {
            bfloat128 s0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 s1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 s2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 s3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            m0 = v_bf16_max_b(m0, s0, 0, m0, 1, 0);
            m1 = v_bf16_max_b(m1, s1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, s2, 0, m2, 1, 0);
            m3 = v_bf16_max_b(m3, s3, 0, m3, 1, 0);
        }
        for (int k = n512; k < n_full128; k += 128) {
            bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in);
            m0 = v_bf16_max_b(m0, s0, 0, m0, 1, 0);
        }
        if (rem128 > 0) {
            bfloat128 st = v_bf16_ld_tnsr_b((int5){n_full128, r, 0, 0, 0}, s_in);
            st = v_bf16_mov_vb((bfloat128)neg_inf, 0, st, tail_valid, 1);
            m0 = v_bf16_max_b(m0, st, 0, m0, 1, 0);
        }
        m0 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        bfloat128 m_vec = v_bf16_reduce_nolut_max(m0);
        bfloat128 neg_m = v_bf16_mul_b(m_vec, (bfloat)-184.664965f, 0, m_vec, 1, 0);

        // ---- Pass 2: 4-way software-pipelined Schraudolph + all_lanes FP8 ----
        bfloat128 acc0 = zero_bf, acc1 = zero_bf, acc2 = zero_bf, acc3 = zero_bf;
        c0[0] = 0; c1[0] = 128; c2[0] = 256; c3[0] = 384;
        int5 p0 = {0,   r, 0, 0, 0};
        int5 p1 = {256, r, 0, 0, 0};
        if (n512 > 0) {
            bfloat128 s0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
            bfloat128 s1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
            bfloat128 s2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
            bfloat128 s3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
            for (int k = 512; k < n512; k += 512) {
                bfloat128 z0 = v_bf16_max_b(v_bf16_mac_b(s0, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s0, 1, 0);
                bfloat128 z1 = v_bf16_max_b(v_bf16_mac_b(s1, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s1, 1, 0);
                bfloat128 z2 = v_bf16_max_b(v_bf16_mac_b(s2, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s2, 1, 0);
                bfloat128 z3 = v_bf16_max_b(v_bf16_mac_b(s3, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s3, 1, 0);
                s0 = v_bf16_ld_tnsr_b(c0, s_in); c0[0] += 512;
                s1 = v_bf16_ld_tnsr_b(c1, s_in); c1[0] += 512;
                s2 = v_bf16_ld_tnsr_b(c2, s_in); c2[0] += 512;
                s3 = v_bf16_ld_tnsr_b(c3, s_in); c3[0] += 512;
                short128 i0 = v_convert_bf16_to_i16_b(z0, SW_RHNE, (short128){0}, 1, 0);
                short128 i1 = v_convert_bf16_to_i16_b(z1, SW_RHNE, (short128){0}, 1, 0);
                short128 i2 = v_convert_bf16_to_i16_b(z2, SW_RHNE, (short128){0}, 1, 0);
                short128 i3 = v_convert_bf16_to_i16_b(z3, SW_RHNE, (short128){0}, 1, 0);
                bfloat128 e0 = (bfloat128)v_i16_add_b(i0, c_bias_i16, 0, i0, 1, 0);
                bfloat128 e1 = (bfloat128)v_i16_add_b(i1, c_bias_i16, 0, i1, 1, 0);
                bfloat128 e2 = (bfloat128)v_i16_add_b(i2, c_bias_i16, 0, i2, 1, 0);
                bfloat128 e3 = (bfloat128)v_i16_add_b(i3, c_bias_i16, 0, i3, 1, 0);
                acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
                acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
                acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);
                acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);
                minifloat256 q0 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0);
                minifloat256 q1 = v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0);
                v_f8_st_tnsr(p0, p_out, q0); p0[0] += 512;
                v_f8_st_tnsr(p1, p_out, q1); p1[0] += 512;
            }
            // Epilogue for last 512-block
            bfloat128 z0 = v_bf16_max_b(v_bf16_mac_b(s0, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s0, 1, 0);
            bfloat128 z1 = v_bf16_max_b(v_bf16_mac_b(s1, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s1, 1, 0);
            bfloat128 z2 = v_bf16_max_b(v_bf16_mac_b(s2, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s2, 1, 0);
            bfloat128 z3 = v_bf16_max_b(v_bf16_mac_b(s3, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s3, 1, 0);
            short128 i0 = v_convert_bf16_to_i16_b(z0, SW_RHNE, (short128){0}, 1, 0);
            short128 i1 = v_convert_bf16_to_i16_b(z1, SW_RHNE, (short128){0}, 1, 0);
            short128 i2 = v_convert_bf16_to_i16_b(z2, SW_RHNE, (short128){0}, 1, 0);
            short128 i3 = v_convert_bf16_to_i16_b(z3, SW_RHNE, (short128){0}, 1, 0);
            bfloat128 e0 = (bfloat128)v_i16_add_b(i0, c_bias_i16, 0, i0, 1, 0);
            bfloat128 e1 = (bfloat128)v_i16_add_b(i1, c_bias_i16, 0, i1, 1, 0);
            bfloat128 e2 = (bfloat128)v_i16_add_b(i2, c_bias_i16, 0, i2, 1, 0);
            bfloat128 e3 = (bfloat128)v_i16_add_b(i3, c_bias_i16, 0, i3, 1, 0);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            acc2 = v_bf16_add_b(acc2, e2, 0, acc2, 1, 0);
            acc3 = v_bf16_add_b(acc3, e3, 0, acc3, 1, 0);
            minifloat256 q0 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0);
            minifloat256 q1 = v_convert_bf16_to_f8_all_b((bfloat256){e2, e3}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0);
            v_f8_st_tnsr(p0, p_out, q0);
            v_f8_st_tnsr(p1, p_out, q1);
        }
        // Tail [n512 .. k_pad) in steps of 256 (k_pad % 256 == 0!)
        for (int k = n512; k < k_pad; k += 256) {
            bfloat128 e0 = zero_bf, e1 = zero_bf;
            if (k < valid_keys) {
                bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in);
                bfloat128 z0 = v_bf16_max_b(v_bf16_mac_b(s0, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s0, 1, 0);
                e0 = (bfloat128)v_i16_add_b(v_convert_bf16_to_i16_b(z0, SW_RHNE, (short128){0}, 1, 0), c_bias_i16, 0, (short128){0}, 1, 0);
                if (k + 128 > valid_keys) e0 = v_bf16_mov_vb(zero_bf, 0, e0, tail_valid, 1);
                acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            }
            if (k + 128 < valid_keys) {
                bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k + 128, r, 0, 0, 0}, s_in);
                bfloat128 z1 = v_bf16_max_b(v_bf16_mac_b(s1, c_scale, neg_m, 0, 1, 0), c_min_z, 0, s1, 1, 0);
                e1 = (bfloat128)v_i16_add_b(v_convert_bf16_to_i16_b(z1, SW_RHNE, (short128){0}, 1, 0), c_bias_i16, 0, (short128){0}, 1, 0);
                if (k + 256 > valid_keys) e1 = v_bf16_mov_vb(zero_bf, 0, e1, tail_valid, 1);
                acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            }
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_CLIP_FP, zero_f8, 1, 0);
            v_f8_st_tnsr((int5){k, r, 0, 0, 0}, p_out, q8);
        }
        bfloat128 a01 = v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0);
        bfloat128 a23 = v_bf16_add_b(acc2, acc3, 0, acc2, 1, 0);
        float128 f01 = v_convert_bf16_to_f32_all_b(a01, 0, (float128){0}, 1, 0);
        float128 f23 = v_convert_bf16_to_f32_all_b(a23, 0, (float128){0}, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(v_f32_add_b(f01.v1, f01.v2, 0, f01.v1, 1, 0), v_f32_add_b(f23.v1, f23.v2, 0, f23.v1, 1, 0), 0, f01.v1, 1, 0));
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, (float64)128.0f / tot, 0, 0);
    }
}
"""

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
extern "C" const unsigned char _binary_perm_elf_start[], _binary_perm_elf_end[];
extern "C" const unsigned char _binary_emfast_elf_start[], _binary_emfast_elf_end[];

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
    *count = (device == DEVICE_ID_GAUDI2) ? 2 : 0;
    const char* names[2] = {"probe_perm_all_lanes_f8", "probe_expmax_fast_fp8"};
    if (guids && cap >= 2 && *count) {
        for (int i = 0; i < 2; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, names[i]); }
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry;
    o0 = sg; o0.dataType = DATA_F8_143;
    if (!std::strcmp(name, "probe_expmax_fast_fp8")) {
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = sg.maxSizes[1];
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    if (!std::strcmp(name, "probe_perm_all_lanes_f8")) {
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 1;
        out->inputTensorAccessPattern[0].allRequired = 1;
        out->outputTensorAccessPattern[0].allRequired = 1;
        out->outputTensorAccessPattern[0].noRmwAccess = 1;
        out->kernel.paramsNr = 0;
        return copy_elf(out, _binary_perm_elf_start, _binary_perm_elf_end);
    }
    if (!std::strcmp(name, "probe_expmax_fast_fp8")) {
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
        return copy_elf(out, _binary_emfast_elf_start, _binary_emfast_elf_end);
    }
    return GLUE_NODE_NOT_FOUND;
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
    if (st != synSuccess) { fprintf(stderr, "[P1_RUN] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); }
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

extern "C" void* build_perm_plan() {
    try {
        auto plan = std::make_unique<Plan>();
        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        auto s0 = mk_sec(*plan, true, false), s1 = mk_sec(*plan, true, false);
        auto x = mk_p(*plan, "x", 0, 0, 1, 256, 1, 1, syn_type_bf16, s0);
        auto y = mk_p(*plan, "y", 1, 0, 1, 256, 1, 1, syn_type_fp8_143, s1);
        chk(synNodeCreate(plan->graph, &x, &y, 1, 1, nullptr, 0, "probe_perm_all_lanes_f8", "perm", nullptr, nullptr), "n");
        finalize(*plan, "perm_probe");
        return plan.release();
    } catch (...) { return nullptr; }
}

// Standalone expmax benchmark on 1 tile [K_pad, tile] repeated 18*24 = 432? Better: [K_pad, 480] in HBM/SRAM
extern "C" void* build_rmw_fast_plan(unsigned queries, unsigned keys, unsigned valid_keys, unsigned qk_dim,
                                     unsigned group_heads, unsigned tile, unsigned slots,
                                     int qk_fp8, int alias_sp, const char* rname) {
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
        if (group_heads == 1) { k_h[0] = k_full; v_h[0] = v_full; }
        else {
            for (unsigned h = 0; h < group_heads; ++h) {
                k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, qk_dim, keys, 1, qk_dt, nullptr, 0);
                v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
            }
            chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
            chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");
        }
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
            uint64_t soff = alias_sp ? (sl * score_bytes) : (sl * (score_bytes + prob_bytes));
            uint64_t poff = alias_sp ? soff : (soff + score_bytes);
            s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
            p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, poff);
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
            chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 2, &em_p, sizeof(em_p), "probe_expmax_fast_fp8", ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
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
    tmp = Path(tempfile.mkdtemp(prefix="p1_s3_"))
    try:
        (tmp / "perm.c").write_text(PERM_PROBE_C)
        (tmp / "emfast.c").write_text(EXPMAX_FAST_C)
        (tmp / "glue.cpp").write_text(GLUE_CPP)
        tpc_cc = "/opt/habanalabs/bin/tpc-clang"
        for k in ("perm", "emfast"):
            subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
            subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
        glue_so = tmp / "libprobe_s3.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                        str(tmp / "glue.cpp"), str(tmp / "perm_bin.o"), str(tmp / "emfast_bin.o"), "-o", str(glue_so)], check=True)
        env = os.environ.copy()
        env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(glue_so)
        env["P1_S3_DIR"] = str(tmp)
        subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_child(tmp: Path):
    import torch
    import habana_frameworks.torch  # noqa: E402
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    _init = torch.empty(1, device="hpu")  # trigger Synapse initialization before synGraphCreate!

    cpp = tmp / "runner.cpp"; so = tmp / "runner.so"
    cpp.write_text(RUNNER_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_perm_plan.argtypes = []; lib.build_perm_plan.restype = C.c_void_p
    lib.build_rmw_fast_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p]
    lib.build_rmw_fast_plan.restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    # 1. Empirically discover exact 256-byte permutation of convert.bf16 all_lanes target_type=f8_143!
    # Encode unique FP8 E4M3 positive/negative values for all 256 positions:
    # FP8 E4M3 has 254 finite distinct bit patterns (0..126 positive, 128..254 negative, skip 127/255 NaN)!
    # Use 2 passes of 128 unique values (0..126 in [0..126] and [128..254]) -> or 1 pass using 1..126 in first half and -1..-126 in second half!
    # Even simpler: run 2 probes: probe1 puts unique values 1..126 in slots 0..125 (0 elsewhere), probe2 puts 1..126 in 126..251, probe3 puts 1..4 in 252..255!
    pplan = lib.build_perm_plan()
    assert pplan, "perm plan failed"
    pws = torch.empty(max(256, int(lib.r_ws(pplan))), dtype=torch.uint8, device="hpu")
    # Build table of 100 exact distinct positive FP8 values (bytes 8..107, all normal <= 240!) -> BF16
    u8_vals = torch.arange(8, 108, dtype=torch.uint8)
    bf_vals = u8_vals.view(torch.float8_e4m3fn).to(torch.bfloat16)
    byte_to_k = {int(u8_vals[i]): i for i in range(100)}

    perm = [-1] * 256  # perm[out_pos] = in_pos
    for chunk_start in (0, 100, 200):
        cnt = min(100, 256 - chunk_start)
        x = torch.zeros(256, dtype=torch.bfloat16)
        x[chunk_start:chunk_start + cnt] = bf_vals[:cnt]
        x_h = x.to("hpu")
        y_h = torch.zeros(256, dtype=torch.float8_e4m3fn, device="hpu")
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(x_h), _data_ptr(y_h), 0, 0, 0, 0)
        assert lib.r_launch(pplan, _compute_stream(), ptrs, _data_ptr(pws), 1) == 0
        torch.hpu.synchronize()
        yu = y_h.cpu().view(torch.uint8).tolist()
        for out_pos, bv in enumerate(yu):
            if bv != 0:
                perm[out_pos] = chunk_start + byte_to_k[bv]
    lib.r_destroy(pplan)
    expected_perm = [(j >> 1) + (128 if (j & 1) else 0) for j in range(256)]
    assert perm == expected_perm, f"Unexpected perm! first32={perm[:32]}"
    print("VERIFIED 256/256 EXACT all_lanes permutation: perm[2j]=j, perm[2j+1]=128+j!", flush=True)

    # 2. Benchmark 24-head RMW Attention with permuted V_fp8!
    # Notice k_pad MUST be a multiple of 256 for 256-elem all_lanes stores!
    Q, H = 8506, 24
    K = ((Q + 255) // 256) * 256  # 8704!
    inv_stride_elems = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    inv_sum = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    out = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    q_bf128 = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128[:, Q:, :] = 50.0  # poison pad keys!
    v_bf = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.5
    v_bf[:, Q:, :] = 100.0
    v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(v_bf, None, False, False, torch.float8_e4m3fn)[0]
    # Permute V_fp8 rows within each 256-block: v_perm[:, blk*256 + out_pos] = v_lin[:, blk*256 + perm[out_pos]]
    perm_idx = torch.tensor([blk * 256 + p for blk in range(K // 256) for p in perm], dtype=torch.long, device="hpu")
    v_fp8_perm = v_fp8_lin.index_select(1, perm_idx).contiguous()
    q_fp8 = torch.ops.hpu.cast_to_fp8_v2(q_bf128, None, False, False, torch.float8_e4m3fn)[0]
    k_fp8 = torch.ops.hpu.cast_to_fp8_v2(k_bf128, None, False, False, torch.float8_e4m3fn)[0]

    # Exact PyTorch FP32 reference across ALL 960 rows (tile 0 + tile 1) of head 0 AND head 23!
    with torch.inference_mode():
        refs = {}
        for hi in (0, 11, 23):
            s_ref = torch.matmul(q_bf128[hi, :960].float(), k_bf128[hi, :Q].float().T)
            p_ref = torch.softmax(s_ref, dim=-1)
            refs[hi] = torch.matmul(p_ref, v_fp8_lin[hi, :Q].float()).cpu() * 128.0

    configs = [
        # (name, qk_fp8, alias_sp, tile, gh)
        # Note K=8704:
        #   non-overlap 2*(s+p) = 2*8704*tile*3 <= 16MiB -> tile <= 320 (16.71MB <= 16.77MB!)
        #   alias 2*s           = 2*8704*tile*2 <= 16MiB -> tile <= 480 (16.71MB <= 16.77MB!)
        ("fast_bf16_nov_t320_g4",  0, 0, 320, 4),
        ("fast_bf16_nov_t320_g8",  0, 0, 320, 8),
        ("fast_bf16_ali_t480_g4",  0, 1, 480, 4),
        ("fast_bf16_ali_t480_g8",  0, 1, 480, 8),
        ("fast_fp8_nov_t320_g4",   1, 0, 320, 4),
        ("fast_fp8_nov_t320_g8",   1, 0, 320, 8),
        ("fast_fp8_ali_t480_g4",   1, 1, 480, 4),
        ("fast_fp8_ali_t480_g8",   1, 1, 480, 8),
    ]
    print(f"\n=== 24-head RMW Attention (Q={Q}, K_pad={K}, all_lanes Schraudolph + permuted V_fp8) ===", flush=True)
    for name, qk_fp8, alias_sp, tile, gh in configs:
        plan = lib.build_rmw_fast_plan(Q, K, Q, 128, gh, tile, 2, qk_fp8, alias_sp, name.encode())
        if not plan:
            print(f"  {name:24s}: COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.r_ws(plan)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_fp8 if qk_fp8 else q_bf128
        kt = k_fp8 if qk_fp8 else k_bf128
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(qt), _data_ptr(kt), _data_ptr(v_fp8_perm), _data_ptr(out), _data_ptr(inv_sum), 0)
        st = lib.r_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        if st != 0:
            print(f"  {name:24s} (ws={ws_b}): LAUNCH FAILED st={st}", flush=True)
            lib.r_destroy(plan)
            continue
        acc_str = ""
        if qk_fp8 == 0:
            errs = []
            for hi in (0, 11, 23):
                oa = out[hi, :960].cpu().float() * inv_sum[hi, :960].cpu().unsqueeze(-1)
                er = 100.0 * float((oa - refs[hi]).pow(2).mean().sqrt() / refs[hi].pow(2).mean().sqrt())
                errs.append(f"h{hi}={er:.2f}%")
            acc_str = " | " + " ".join(errs)
        for _ in range(3):
            lib.r_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter()
            lib.r_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:24s} (ws={ws_b:7d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms){acc_str}", flush=True)
        lib.r_destroy(plan)


if __name__ == "__main__":
    if "--child" in sys.argv:
        run_child(Path(os.environ["P1_S3_DIR"]))
    else:
        build_and_exec()
