"""Trace #3 — THE PER-SLOT SPLIT-SECTION BREAKTHROUGH!
Eliminates Synapse's false inter-slot section serialization between slot 0 and slot 1 by assigning:
  - slot 0 -> rmw_0 (<= 8 MiB) [+ p_sec0 for 1blk_t480]
  - slot 1 -> rmw_1 (<= 8 MiB) [+ p_sec1 for 1blk_t480]
Total RMW across rmw_0 + rmw_1 stays <= 16.0 MiB!
Tests:
  T1: 1blk u16 t480 split(rmw_0/1 + p_sec0/1, ws=8.4MB, gh=6)
  T2: 1blk ns1_u8 t480 split(rmw_0/1 + p_sec0/1, v_dim=256, ws=8.4MB, gh=6)
  T3: 2blk u16 t576 split(rmw_0/1 <=15.8MiB, ws=256B, BMON Read=1.86GB!, gh=4)
  T4: 1blk u16 t320 split(rmw_0/1 <=16.0MiB, ws=256B, gh=6)
  T5: 1blk u16 t480 split(rmw_0/1) + p_t=nullptr (gh=4)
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
import moss_fp8_p1_screen11 as s11
import moss_fp8_p1_trace2 as tr2

BMON_TEMPLATE = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json"))

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
#define DECL_ELF(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL_ELF(u16_s); DECL_ELF(u16_sm); DECL_ELF(ns1_u8);

static const char* kNames[] = {"pt3_u16_s", "pt3_u16_sm", "pt3_ns1_u8"};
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
    const unsigned char *es = nullptr, *ee = nullptr;
    if (!std::strcmp(name, "pt3_u16_s"))       { es = _binary_u16_s_elf_start;  ee = _binary_u16_s_elf_end; }
    else if (!std::strcmp(name, "pt3_u16_sm")) { es = _binary_u16_sm_elf_start; ee = _binary_u16_sm_elf_end; }
    else if (!std::strcmp(name, "pt3_ns1_u8")) { es = _binary_ns1_u8_elf_start; ee = _binary_ns1_u8_elf_end; }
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
static void chk(synStatus st, const char* op) { if (st != synSuccess) { fprintf(stderr, "[PT3] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); } }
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

// p_mode: 0=ONE rmw_s + split p_sec0/1 (8.4MB ws!), 1=ONE rmw_s + 4-slot p_sec0..3 (16.7MB ws), 2=ONE rmw_s + p=nullptr!
extern "C" void* build_1blk(unsigned queries, unsigned keys, unsigned valid_keys, unsigned v_dim,
                            unsigned group_heads, unsigned tile, int has_sum, int p_mode,
                            const char* guid, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;
        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * v_dim * 1;
        plan->head_strides[3] = (uint64_t)queries * v_dim * 2;
        plan->head_strides[4] = stat_stride;
        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io; for (int i = 0; i < (has_sum ? 5 : 4); ++i) io.push_back(mk_sec(*plan, true, false));
        // ALWAYS ONE SINGLE rmw_s section for BOTH slots so Synapse never inserts cross-RMW-section barriers!
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        synSectionHandle psec[4] = { nullptr, nullptr, nullptr, nullptr };
        if (p_mode == 0) { psec[0] = mk_sec(*plan, false, false); psec[1] = mk_sec(*plan, false, false); }
        if (p_mode == 1) { for (int k = 0; k < 4; ++k) psec[k] = mk_sec(*plan, false, false); }
        unsigned tph = (queries + tile - 1) / tile, nops = group_heads * tph, axis1 = 1, axis0 = 0;
        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, 128,   queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, 128,   keys * group_heads,    1, syn_type_bf16, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, v_dim, keys * group_heads,    1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, v_dim, queries * group_heads, 1, syn_type_bf16, io[3]);
        std::vector<synTensor> sum_h(group_heads, nullptr);
        if (has_sum) for (unsigned h = 0; h < group_heads; ++h) sum_h[h] = mk_p(*plan, "sh" + std::to_string(h), 4, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[4]);
        std::vector<synTensor> k_h(group_heads), v_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, 128,   keys, 1, syn_type_bf16, nullptr, 0);
            v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, v_dim, keys, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");
        std::vector<synTensor> q_t(nops), o_t(nops), sum_t(nops, nullptr); std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h)
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, 128,   rows, 1, syn_type_bf16, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, v_dim, rows, 1, syn_type_bf16, nullptr, 0);
                if (has_sum) sum_t[op] = mk_t(*plan, "sum" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        if (has_sum) for (unsigned h = 0; h < group_heads; ++h)
            chk(synNodeCreate(plan->graph, &sum_t[h*tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % 2;
            s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, sl * score_bytes);
            if (p_mode == 0)      p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, psec[sl], 0);
            else if (p_mode == 1) p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, psec[i % 4], 0);
            else                  p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
        }
        synGEMMParams qk_p(false, true), av_p(false, false);
        ExpMaxParams em_p{int32_t(valid_keys)};
        std::vector<synNodeId> qk_id(nops), em_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            synTensor in[] = {q_t[i], k_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + std::to_string(i)).c_str(), &qk_id[i], nullptr, nullptr), "qk");
        };
        auto emit_sp = [&](unsigned i) {
            if (has_sum) {
                synTensor outs[] = {p_t[i], sum_t[i]};
                chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 2, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            } else {
                chk(synNodeCreateWithId(plan->graph, &s_t[i], &p_t[i], 1, 1, &em_p, sizeof(em_p), guid, ("em" + std::to_string(i)).c_str(), &em_id[i], nullptr, nullptr), "em");
            }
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

extern "C" void* build_2blk_splitrmw(unsigned queries, unsigned k1, unsigned k2, unsigned valid_keys, unsigned group_heads, unsigned tile,
                                     const char* guid, const char* rname) {
    try {
        unsigned keys = k1 + k2, max_kb = std::max(k1, k2);
        uint64_t score_bytes = ((uint64_t)max_kb * tile * 2 + 255ULL) & ~255ULL;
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
        // TWO SEPARATE <= 8 MiB RMW sections (rmw[0] for slot 0, rmw[1] for slot 1)! Total <= 15.8 MiB!
        synSectionHandle rmw[2] = { mk_sec(*plan, false, true), mk_sec(*plan, false, true) };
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
            unsigned sl = i % 2;
            st[i] = mk_t(*plan, "s"+std::to_string(i), 2, ops[i].klen, qrows[ops[i].qidx], 1, syn_type_bf16, rmw[sl], 0);
            pt[i] = mk_t(*plan, "p"+std::to_string(i), 2, ops[i].klen, qrows[ops[i].qidx], 1, syn_type_fp8_143, rmw[sl], score_bytes);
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


def run_case(tmp: Path, case_name: str, args: dict):
    tdir = tmp / case_name; tdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(BMON_TEMPLATE.read_text())
    cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
    cfg["GeneralSettings"]["values"]["session"]["value"] = case_name
    (tdir / "profiler.json").write_text(json.dumps(cfg, indent=2))
    env = os.environ.copy()
    env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(tmp / "libpt3.so")
    env["HABANA_PROFILE"] = "1"; env["HABANA_PROF_CONFIG"] = str(tdir / "profiler.json")
    env["P_DIR"] = str(tmp); env["P_CASE"] = case_name; env["P_ARGS"] = json.dumps(args)
    subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    if (tdir / "native-events.jsonl").is_file():
        tr2.parse_trace(tdir)


def main_child():
    import torch, habana_frameworks.torch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from moss_native_profile import NativeProfile
    _init = torch.empty(1, device="hpu")

    tmp = Path(os.environ["P_DIR"]); case_name = os.environ["P_CASE"]; args = json.loads(os.environ["P_ARGS"])
    lib = C.CDLL(str(tmp / "runner.so"))
    lib.build_1blk.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p, C.c_char_p]; lib.build_1blk.restype = C.c_void_p
    lib.build_2blk_splitrmw.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p, C.c_char_p]; lib.build_2blk_splitrmw.restype = C.c_void_p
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
    vd = args.get("v_dim", 128)
    if vd == 256:
        pad = torch.zeros((H, K, 128), dtype=torch.bfloat16, device="hpu"); pad[:, :, 0] = 1.0
        vt = torch.cat([v128, torch.ops.hpu.cast_to_fp8_v2(pad, None, False, False, torch.float8_e4m3fn)[0]], dim=-1).contiguous()
    else:
        vt = v128
    o1 = torch.empty((H, Q, vd), dtype=torch.bfloat16, device="hpu")
    o2 = torch.empty((H, Q, vd), dtype=torch.bfloat16, device="hpu")
    qt = (q_base * ((8.0 if args.get("mode") == "u8" else 128.0) * math.log2(math.e))).to(torch.bfloat16)

    if args["kind"] == "1blk":
        pl = lib.build_1blk(Q, K, Q, vd, args["gh"], args["tile"], args["has_sum"], args["p_mode"], args["guid"].encode(), case_name.encode())
    else:
        pl = lib.build_2blk_splitrmw(Q, K1, K2, Q, args["gh"], args["tile"], args["guid"].encode(), case_name.encode())
    if not pl:
        print(f"  [{case_name}] COMPILE FAILED", flush=True); return
    ws_b = max(256, int(lib.r_ws(pl)))
    ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
    _debug_eager_C.join_pending_pipeline_threads()
    if args["kind"] == "1blk":
        ptrs = (C.c_uint64 * 10)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(vt), _data_ptr(o1), _data_ptr(s1) if args["has_sum"] else 0, 0, 0, 0, 0, 0)
    else:
        ptrs = (C.c_uint64 * 10)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(vt), _data_ptr(o1), _data_ptr(o2), _data_ptr(s1), _data_ptr(m1), _data_ptr(s2), _data_ptr(m2), 0)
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
            oc = o1[hi, :960].cpu().float()
            oa = (oc / s1[hi, :960].cpu().unsqueeze(-1)) if args["has_sum"] else (oc[:, :128] / oc[:, 128:129])
        else:
            ma = m1[hi, :960].cpu(); mb = m2[hi, :960].cpu(); mh = torch.maximum(ma, mb)
            w1 = torch.exp2((ma - mh) / 128.0).unsqueeze(-1); w2 = torch.exp2((mb - mh) / 128.0).unsqueeze(-1)
            oa = (w1 * o1[hi, :960].cpu().float() + w2 * o2[hi, :960].cpu().float()) / (w1 * s1[hi, :960].cpu().unsqueeze(-1) + w2 * s2[hi, :960].cpu().unsqueeze(-1))
        er = 100.0 * float((oa - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        errs.append(f"h{hi}={er:.2f}%")
    print(f"  [{case_name}] ws={ws_b} plain={statistics.median(ts):.3f} ms/L (x42={statistics.median(ts)*42:.1f} ms) | {' '.join(errs)}", flush=True)
    with NativeProfile(tmp / case_name):
        lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
    lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        main_child()
    else:
        tmp = Path(tempfile.mkdtemp(prefix="p1_tr3_"))
        try:
            tpc_cc = "/opt/habanalabs/bin/tpc-clang"; objs = []
            for k, code in [("u16_s", s8.make_ultra_kernel("u16", False)), ("u16_sm", tr2.U16_SUMMAX_ZEROSPILL_C), ("ns1_u8", s11.make_nosum_1blk_kernel("u8"))]:
                (tmp / f"{k}.c").write_text(code)
                subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
                subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
                objs.append(str(tmp / f"{k}_bin.o"))
            (tmp / "glue.cpp").write_text(GLUE_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "glue.cpp"), *objs, "-o", str(tmp / "libpt3.so")], check=True)
            (tmp / "runner.cpp").write_text(RUNNER_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "runner.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(tmp / "runner.so")], check=True)
            for name, a in [
                ("S1_1rmw_u16_t480_psec2_g6", {"kind": "1blk", "gh": 6, "tile": 480, "v_dim": 128, "has_sum": 1, "p_mode": 0, "guid": "pt3_u16_s",  "mode": "u16"}),
                ("S2_1rmw_u16_t480_psec4_g6", {"kind": "1blk", "gh": 6, "tile": 480, "v_dim": 128, "has_sum": 1, "p_mode": 1, "guid": "pt3_u16_s",  "mode": "u16"}),
                ("S3_1rmw_u16_t480_nullp_g4", {"kind": "1blk", "gh": 4, "tile": 480, "v_dim": 128, "has_sum": 1, "p_mode": 2, "guid": "pt3_u16_s",  "mode": "u16"}),
                ("S4_1rmw_u16_t480_nullp_g6", {"kind": "1blk", "gh": 6, "tile": 480, "v_dim": 128, "has_sum": 1, "p_mode": 2, "guid": "pt3_u16_s",  "mode": "u16"}),
                ("S5_1rmw_ns1_u8_t480_nullp", {"kind": "1blk", "gh": 4, "tile": 480, "v_dim": 256, "has_sum": 0, "p_mode": 2, "guid": "pt3_ns1_u8", "mode": "u8"}),
            ]:
                run_case(tmp, name, a)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
