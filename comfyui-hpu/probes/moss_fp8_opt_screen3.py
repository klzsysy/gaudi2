#!/usr/bin/env python3
"""MOSS FP8 DiT Optimization Screen 3:
1. Unlock 24-core TPC-C parallelism via exact DimIndexSpaceMapping (allRequired=0) + 64-row aligned blocks
   and benchmark all MOSS TPC-C kernels vs compiled PyTorch baselines (and vs allRequired=1).
2. Compare end-to-end RMW 1B (SOFTMAX_HF8_1B + FP8 AV) vs RMW 1C (SOFTMAX_HF8_1C + K-centering + 128-split + BF16 PV)
   including QKV prep, tail SDPA, and fused HND->NHD (+ merge) FP8 quant on real L0/L20/L41 pos & neg captures.
3. Verify Opt 2 (linear_input_act HPUFP8E4M3Layout guard) eliminates 5x TorchDynamo graph breaks per MOSS Block.
"""
import ctypes as C
import gc
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")

import torch

OUT_DIR = Path(os.environ.get("MOSS_OPT_DIR", os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen3")))
CAP_PATH = Path(os.environ.get("MOSS_CAP_PATH", os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen1/captures.pt")))
COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI-Gaudi"))

# ---------------- RMW Attention C++ (1B + 1C, mode flags) ----------------
RMW_CPP = r"""
#include <synapse_api.h>
#include <perf_lib_layer_params.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Binding {
    std::string name;
    int buffer;
    uint64_t offset;
    unsigned dims;
    uint64_t sizes[5];
    uint64_t id;
};
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t head_strides[6] = {0, 0, 0, 0, 0, 0};
    unsigned group_heads = 1;
    uint64_t workspace = 0;
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};
thread_local std::string g_err;
void check(synStatus st, const char* what) {
    if (st != synSuccess) throw std::runtime_error(std::string(what) + " failed: " + std::to_string(st));
}
synSectionHandle mk_sec(Plan& p, bool persistent, bool rmw) {
    synSectionHandle s = nullptr;
    check(synSectionCreate(&s, 0, p.graph), "sec");
    p.sections.push_back(s);
    check(synSectionSetPersistent(s, persistent), "pers");
    if (rmw) check(synSectionSetRMW(s, true), "rmw");
    return s;
}
synTensor mk_t(Plan& p, const std::string& nm, unsigned dims,
               uint64_t s0, uint64_t s1, uint64_t s2,
               synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr;
    check(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, nm.c_str()), ("t:" + nm).c_str());
    synTensorGeometry g{};
    g.dims = dims; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    check(synTensorSetGeometry(t, &g, synGeometryMaxSizes), ("geom:" + nm).c_str());
    check(synTensorSetDeviceDataType(t, dt), ("dt:" + nm).c_str());
    if (sec) check(synTensorAssignToSection(t, sec, off), ("assign:" + nm).c_str());
    return t;
}
synTensor mk_p(Plan& p, const std::string& nm, int buf, uint64_t off, unsigned dims,
               uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    synTensor t = mk_t(p, nm, dims, s0, s1, s2, dt, sec, off);
    Binding b{}; b.name = nm; b.buffer = buf; b.offset = off; b.dims = dims;
    b.sizes[0] = s0; b.sizes[1] = s1; b.sizes[2] = s2;
    p.bindings.push_back(b);
    return t;
}
} // namespace

extern "C" const char* last_err() { return g_err.c_str(); }

extern "C" void* build_1b_plan(unsigned queries, unsigned keys, unsigned gh, unsigned tile,
                               unsigned slots, int sm_mode_bits, const char* rname) {
    g_err.clear();
    try {
        const uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * score_bytes > 16ULL * 1024ULL * 1024ULL) throw std::runtime_error("rmw>16M");
        auto plan = std::make_unique<Plan>();
        plan->group_heads = gh;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = 0;
        plan->head_strides[5] = 0;

        check(synGraphCreate(&plan->graph, synDeviceGaudi2), "graph");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        auto rmw_sec = mk_sec(*plan, false, true);

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops = gh * tph;
        unsigned ax1 = 1;

        auto qf = mk_p(*plan, "q", 0, 0, 2, 128, queries * gh, 1, syn_type_bf16, io[0]);
        auto kf = mk_p(*plan, "k", 1, 0, 2, 128, keys * gh, 1, syn_type_bf16, io[1]);
        auto vf = mk_p(*plan, "v", 2, 0, 2, 128, keys * gh, 1, syn_type_fp8_143, io[2]);
        auto of = mk_p(*plan, "o", 3, 0, 2, 128, queries * gh, 1, syn_type_bf16, io[3]);
        auto sin_t = mk_p(*plan, "sin", 4, 0, 1, 1, 1, 1, syn_type_float, io[4]);
        auto sout_t = mk_p(*plan, "sout", 5, 0, 1, 1, 1, 1, syn_type_float, io[5]);

        std::vector<synTensor> kh(gh), vh(gh);
        if (gh == 1) { kh[0] = kf; vh[0] = vf; }
        else {
            for (unsigned h = 0; h < gh; ++h) {
                kh[h] = mk_t(*plan, "k" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
                vh[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
            }
            check(synNodeCreate(plan->graph, &kf, kh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sk", nullptr, nullptr), "sk");
            check(synNodeCreate(plan->graph, &vf, vh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sv", nullptr, nullptr), "sv");
        }
        std::vector<synTensor> qt(nops), ot(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h) {
            for (unsigned st = 0; st < queries; st += tile, ++op) {
                unsigned rows = std::min(tile, queries - st);
                qt[op] = mk_t(*plan, "q" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                oh[op] = h; orows[op] = rows;
            }
        }
        check(synNodeCreate(plan->graph, &qf, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
        check(synNodeCreate(plan->graph, ot.data(), &of, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");

        std::vector<synTensor> st(nops), svt(nops), pvt(nops), pt(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned rows = orows[i];
            uint64_t off = (i % slots) * score_bytes;
            std::string s = std::to_string(i);
            st[i] = mk_t(*plan, "s" + s, 2, keys, rows, 1, syn_type_bf16, rmw_sec, off);
            svt[i] = mk_t(*plan, "sv" + s, 3, keys, rows, 1, syn_type_bf16, nullptr, 0);
            pvt[i] = mk_t(*plan, "pv" + s, 3, keys, rows, 1, syn_type_fp8_143, nullptr, 0);
            pt[i] = mk_t(*plan, "p" + s, 2, keys, rows, 1, syn_type_fp8_143, rmw_sec, off);
        }
        synGEMMParams qkp(false, true), avp(false, false);
        ns_Softmax::ParamsV8 sm{};
        sm.dim = 0; sm.dataTypeSize = DATA_32BIT; sm.validCountAxis = -1;
        sm.mode = static_cast<SoftmaxMode_t>(sm_mode_bits);

        std::vector<synNodeId> qid(nops), sid(nops), pid(nops);
        auto emit_qk = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor in[] = {qt[i], kh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + s).c_str(), &qid[i], nullptr, nullptr), "qk");
            check(synNodeCreate(plan->graph, &st[i], &svt[i], 1, 1, nullptr, 0, "reshape", ("r1_" + s).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor sinp[] = {svt[i], sin_t, sout_t};
            check(synNodeCreateWithId(plan->graph, sinp, &pvt[i], 3, 1, &sm, sizeof(sm), "softmax_fwd_hf8", ("sm" + s).c_str(), &sid[i], nullptr, nullptr), "sm");
            check(synNodeCreate(plan->graph, &pvt[i], &pt[i], 1, 1, nullptr, 0, "reshape", ("r2_" + s).c_str(), nullptr, nullptr), "r2");
            synTensor pin[] = {pt[i], vh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, pin, &ot[i], 2, 1, &avp, sizeof(avp), "gemm", ("av" + s).c_str(), &pid[i], nullptr, nullptr), "av");
        };
        emit_qk(0);
        for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
        emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) check(synNodeDependencySet(plan->graph, &pid[i - slots], &qid[i], 1, 1), "reuse");
            if (i >= 1) {
                check(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qko");
                check(synNodeDependencySet(plan->graph, &qid[i], &pid[i - 1], 1, 1), "qbp");
                check(synNodeDependencySet(plan->graph, &pid[i - 1], &pid[i], 1, 1), "pvo");
            }
        }
        check(synGraphCompile(&plan->recipe, plan->graph, rname, nullptr), "compile");
        check(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> nms;
        for (const auto& b : plan->bindings) nms.push_back(b.name.c_str());
        std::vector<uint64_t> ids(nms.size());
        check(synTensorRetrieveIds(plan->recipe, nms.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(nms.size());
        for (size_t i = 0; i < nms.size(); ++i) {
            plan->bindings[i].id = ids[i];
            synLaunchTensorInfo info{};
            info.tensorName = plan->bindings[i].name.c_str();
            info.tensorId = ids[i];
            info.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) info.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = info;
        }
        return plan.release();
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

extern "C" void* build_1c_plan(unsigned queries, unsigned keys, unsigned gh, unsigned tile,
                               unsigned slots, int retained, const char* rname) {
    g_err.clear();
    try {
        const uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * score_bytes > 16ULL * 1024ULL * 1024ULL) throw std::runtime_error("rmw>16M");
        auto plan = std::make_unique<Plan>();
        plan->group_heads = gh;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 2;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        const uint64_t stat_stride = ((uint64_t)queries * 2 + 127ULL) & ~127ULL;
        plan->head_strides[4] = stat_stride;
        plan->head_strides[5] = stat_stride;

        check(synGraphCreate(&plan->graph, synDeviceGaudi2), "graph");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        auto rmw_sec = mk_sec(*plan, false, true);

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops = gh * tph;
        unsigned ax1 = 1, ax0 = 0;

        auto qf = mk_p(*plan, "q", 0, 0, 2, 128, queries * gh, 1, syn_type_bf16, io[0]);
        auto kf = mk_p(*plan, "k", 1, 0, 2, 128, keys * gh, 1, syn_type_bf16, io[1]);
        auto vf = mk_p(*plan, "v", 2, 0, 2, 128, keys * gh, 1, syn_type_bf16, io[2]);
        auto of = mk_p(*plan, "o", 3, 0, 2, 128, queries * gh, 1, syn_type_bf16, io[3]);

        std::vector<synTensor> kh(gh), vh(gh), mh(gh, nullptr), ih(gh, nullptr);
        if (retained) {
            for (unsigned h = 0; h < gh; ++h) {
                mh[h] = mk_p(*plan, "m" + std::to_string(h), 4, h * stat_stride, 2, queries, 1, 1, syn_type_bf16, io[4]);
                ih[h] = mk_p(*plan, "i" + std::to_string(h), 5, h * stat_stride, 2, queries, 1, 1, syn_type_bf16, io[5]);
            }
        }
        if (gh == 1) { kh[0] = kf; vh[0] = vf; }
        else {
            for (unsigned h = 0; h < gh; ++h) {
                kh[h] = mk_t(*plan, "k" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
                vh[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_bf16, nullptr, 0);
            }
            check(synNodeCreate(plan->graph, &kf, kh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sk", nullptr, nullptr), "sk");
            check(synNodeCreate(plan->graph, &vf, vh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sv", nullptr, nullptr), "sv");
        }
        std::vector<synTensor> qt(nops), ot(nops), mt(nops), it(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h) {
            for (unsigned st = 0; st < queries; st += tile, ++op) {
                unsigned rows = std::min(tile, queries - st);
                qt[op] = mk_t(*plan, "q" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                if (retained) {
                    mt[op] = mk_t(*plan, "mt" + std::to_string(op), 2, rows, 1, 1, syn_type_bf16, nullptr, 0);
                    it[op] = mk_t(*plan, "it" + std::to_string(op), 2, rows, 1, 1, syn_type_bf16, nullptr, 0);
                }
                oh[op] = h; orows[op] = rows;
            }
        }
        check(synNodeCreate(plan->graph, &qf, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
        check(synNodeCreate(plan->graph, ot.data(), &of, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
        if (retained) {
            for (unsigned h = 0; h < gh; ++h) {
                check(synNodeCreate(plan->graph, &mt[h * tph], &mh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cm" + std::to_string(h)).c_str(), nullptr, nullptr), "cm");
                check(synNodeCreate(plan->graph, &it[h * tph], &ih[h], tph, 1, &ax0, sizeof(ax0), "concat", ("ci" + std::to_string(h)).c_str(), nullptr, nullptr), "ci");
            }
        }
        std::vector<synTensor> st(nops), svt(nops), pvt(nops), pt(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned rows = orows[i];
            uint64_t off = (i % slots) * score_bytes;
            std::string s = std::to_string(i);
            st[i] = mk_t(*plan, "s" + s, 2, keys, rows, 1, syn_type_bf16, rmw_sec, off);
            svt[i] = mk_t(*plan, "sv" + s, 3, keys, rows, 1, syn_type_bf16, nullptr, 0);
            pvt[i] = mk_t(*plan, "pv" + s, 3, keys, rows, 1, syn_type_bf16, nullptr, 0);
            pt[i] = mk_t(*plan, "p" + s, 2, keys, rows, 1, syn_type_bf16, rmw_sec, off);
        }
        synGEMMParams qkp(false, true), pvp(false, false);
        ns_Softmax::ParamsV8 acc{};
        acc.dim = 0; acc.dataTypeSize = DATA_32BIT; acc.validCountAxis = -1;
        acc.mode = static_cast<SoftmaxMode_t>(SOFTMAX_HF8_1C | (retained ? SQUEEZED_RETAINED : 0));

        std::vector<synNodeId> qid(nops), sid(nops), pid(nops);
        auto emit_qk = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor in[] = {qt[i], kh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + s).c_str(), &qid[i], nullptr, nullptr), "qk");
            check(synNodeCreate(plan->graph, &st[i], &svt[i], 1, 1, nullptr, 0, "reshape", ("r1_" + s).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string s = std::to_string(i);
            std::vector<synTensor> outs{pvt[i]};
            if (retained) { outs.push_back(mt[i]); outs.push_back(it[i]); }
            check(synNodeCreateWithId(plan->graph, &svt[i], outs.data(), 1, outs.size(), &acc, sizeof(acc), "softmax_fwd_hf8", ("sm" + s).c_str(), &sid[i], nullptr, nullptr), "sm");
            check(synNodeCreate(plan->graph, &pvt[i], &pt[i], 1, 1, nullptr, 0, "reshape", ("r2_" + s).c_str(), nullptr, nullptr), "r2");
            synTensor pin[] = {pt[i], vh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, pin, &ot[i], 2, 1, &pvp, sizeof(pvp), "gemm", ("av" + s).c_str(), &pid[i], nullptr, nullptr), "av");
        };
        emit_qk(0);
        for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
        emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) check(synNodeDependencySet(plan->graph, &pid[i - slots], &qid[i], 1, 1), "reuse");
            if (i >= 1) {
                check(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qko");
                check(synNodeDependencySet(plan->graph, &qid[i], &pid[i - 1], 1, 1), "qbp");
                check(synNodeDependencySet(plan->graph, &pid[i - 1], &pid[i], 1, 1), "pvo");
            }
        }
        check(synGraphCompile(&plan->recipe, plan->graph, rname, nullptr), "compile");
        check(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> nms;
        for (const auto& b : plan->bindings) nms.push_back(b.name.c_str());
        std::vector<uint64_t> ids(nms.size());
        check(synTensorRetrieveIds(plan->recipe, nms.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(nms.size());
        for (size_t i = 0; i < nms.size(); ++i) {
            plan->bindings[i].id = ids[i];
            synLaunchTensorInfo info{};
            info.tensorName = plan->bindings[i].name.c_str();
            info.tensorId = ids[i];
            info.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) info.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = info;
        }
        return plan.release();
    } catch (const std::exception& e) {
        g_err = e.what();
        return nullptr;
    }
}

extern "C" uint64_t plan_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int launch_plan(void* h, void* st, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h);
    size_t n = p.bindings.size();
    auto* info = p.launch_info.data();
    for (unsigned hd = 0; hd < heads; hd += p.group_heads) {
        for (size_t i = 0; i < n; ++i) {
            const auto& b = p.bindings[i];
            info[i].pTensorAddress = base[b.buffer] + b.offset + (uint64_t)hd * p.head_strides[b.buffer];
        }
        synStatus rc = synLaunch(static_cast<synStreamHandle>(st), info, n, ws, p.recipe, 0);
        if (rc != synSuccess) return (int)rc;
    }
    return 0;
}
extern "C" void destroy_plan(void* h) { delete static_cast<Plan*>(h); }
"""

# ---------------- TPC-C Kernel Sources (24-core partitioned!) ----------------

# 1a. situ_bf16 (ONLY 2 tanh_bf16 + 4-FMA rcp(1+t^2), ZERO LUT thrashing, BF16 quant!)
TPC_SITU_BF16_C = r"""
__local__ bfloat128 row_vlm[64];

static inline bfloat128 rcp_1_plus_s_bf16(bfloat128 s) {
    // 1/(1+s) for s in [0, 1]: minimax quad seed + 1 NR step -> max rel err < 1e-4 (far better than bf16!)
    const bfloat c0 = (bfloat)0.9918f;
    const bfloat c1 = (bfloat)-0.8185f;
    const bfloat c2 = (bfloat)0.3300f;
    const bfloat c1_0 = (bfloat)1.0f;
    const bfloat c2_0 = (bfloat)2.0f;
    bfloat128 r = v_bf16_mac_b(s, c2, c1, 0, 1, 0);
    r = v_bf16_mac_b(s, r, c0, 0, 1, 0);
    bfloat128 u = v_bf16_add_b(s, c1_0, 0, s, 1, 0);
    bfloat128 corr = v_bf16_sub_b(c2_0, v_bf16_mul_b(u, r, 0, u, 1, 0), 0, r, 1, 0);
    return v_bf16_mul_b(r, corr, 0, r, 1, 0);
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c004 = (bfloat)0.04f;
    const bfloat c025 = (bfloat)0.25f;
    const bfloat c100 = (bfloat)1.0f;
    const bfloat c500 = (bfloat)50.0f;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;
    const float inv_240 = 1.0f / 240.0f;

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk * 64;
        const int r1 = (r0 + 64 < rows) ? (r0 + 64) : rows;
        for (int r = r0; r < r1; ++r) {
            bfloat128 amax_b0 = (bfloat128)0.0f;
            bfloat128 amax_b1 = (bfloat128)0.0f;
            for (int j = 0; j < n128; j += 2) {
                const int c0 = j * 128;
                const int c1 = c0 + 128;
                bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in);
                bfloat128 g0 = v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in);
                bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in);
                bfloat128 g1 = v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in);

                // 4*tanh(g/4)*sigmoid(g)*25*tanh(h/25) = 50 * t*(1+t)^2 / (1+t^2) * tanh(h/25), ONLY 2 tanh!
                bfloat128 th0 = tanh_bf16(v_bf16_mul_b(h0, c004, 0, h0, 1, 0));
                bfloat128 th1 = tanh_bf16(v_bf16_mul_b(h1, c004, 0, h1, 1, 0));
                bfloat128 t0 = tanh_bf16(v_bf16_mul_b(g0, c025, 0, g0, 1, 0));
                bfloat128 t1 = tanh_bf16(v_bf16_mul_b(g1, c025, 0, g1, 1, 0));

                bfloat128 op0 = v_bf16_add_b(t0, c100, 0, t0, 1, 0);
                bfloat128 op1 = v_bf16_add_b(t1, c100, 0, t1, 1, 0);
                bfloat128 r0_v = rcp_1_plus_s_bf16(v_bf16_mul_b(t0, t0, 0, t0, 1, 0));
                bfloat128 r1_v = rcp_1_plus_s_bf16(v_bf16_mul_b(t1, t1, 0, t1, 1, 0));
                bfloat128 num0 = v_bf16_mul_b(v_bf16_mul_b(op0, op0, 0, op0, 1, 0), v_bf16_mul_b(t0, c500, 0, t0, 1, 0), 0, t0, 1, 0);
                bfloat128 num1 = v_bf16_mul_b(v_bf16_mul_b(op1, op1, 0, op1, 1, 0), v_bf16_mul_b(t1, c500, 0, t1, 1, 0), 0, t1, 1, 0);
                bfloat128 p0 = v_bf16_mul_b(v_bf16_mul_b(num0, r0_v, 0, num0, 1, 0), th0, 0, th0, 1, 0);
                bfloat128 p1 = v_bf16_mul_b(v_bf16_mul_b(num1, r1_v, 0, num1, 1, 0), th1, 0, th1, 1, 0);

                row_vlm[j] = p0;
                row_vlm[j + 1] = p1;
                amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax_b0, 1, 0);
                amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax_b1, 1, 0);
            }
            bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
            float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

            for (int j = 0; j < n128; j += 2) {
                bfloat128 y0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
                bfloat128 y1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
                y0 = v_bf16_min_b(v_bf16_max_b(y0, cn240, 0, y0, 1, 0), c240, 0, y0, 1, 0);
                y1 = v_bf16_min_b(v_bf16_max_b(y1, cn240, 0, y1, 1, 0), c240, 0, y1, 1, 0);
                minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
            }
        }
    }
}
"""

# 1b. situ_f32_fast (ONLY 2 v_tanh_fast_f32 + 4-FMA rcp(1+t^2), ZERO LUT misses!)
TPC_SITU_F32_FAST_C = r"""
__local__ bfloat128 row_vlm[64];

static inline float64 act_f32(float64 h, float64 g) {
    float64 th = v_tanh_fast_f32(h * 0.04f);
    float64 t = v_tanh_fast_f32(g * 0.25f);
    float64 s = t * t;
    float64 r = (0.3300f * s - 0.8185f) * s + 0.9918f;
    r = r * (2.0f - (1.0f + s) * r);
    float64 op = 1.0f + t;
    return (50.0f * t) * (op * op * r) * th;
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;
    const float inv_240 = 1.0f / 240.0f;

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk * 64;
        const int r1 = (r0 + 64 < rows) ? (r0 + 64) : rows;
        for (int r = r0; r < r1; ++r) {
            float64 amax0 = 0.0f, amax1 = 0.0f;
            for (int j = 0; j < n128; ++j) {
                const int c = j * 128;
                bfloat128 hb = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, y_in);
                bfloat128 gb = v_bf16_ld_tnsr_b((int5){dim + c, r, 0, 0, 0}, y_in);
                float128 hf = v_convert_bf16_to_f32_all_b(hb, 0, (float128){0}, 1, 0);
                float128 gf = v_convert_bf16_to_f32_all_b(gb, 0, (float128){0}, 1, 0);
                float64 p0 = act_f32(hf.v1, gf.v1);
                float64 p1 = act_f32(hf.v2, gf.v2);
                bfloat128 pb = v_convert_f32_to_bf16_all_b((float128){p0, p1}, SW_RHNE, (bfloat128){0}, 1, 0);
                row_vlm[j] = pb;
                amax0 = v_f32_max_b(amax0, v_f32_abs_b(p0, 0, p0, 1, 0), 0, amax0, 1, 0);
                amax1 = v_f32_max_b(amax1, v_f32_abs_b(p1, 0, p1, 1, 0), 0, amax1, 1, 0);
            }
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax0, amax1, 0, amax0, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

            for (int j = 0; j < n128; j += 2) {
                bfloat128 y0 = v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0);
                bfloat128 y1 = v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0);
                y0 = v_bf16_min_b(v_bf16_max_b(y0, cn240, 0, y0, 1, 0), c240, 0, y0, 1, 0);
                y1 = v_bf16_min_b(v_bf16_max_b(y1, cn240, 0, y1, 1, 0), c240, 0, y1, 1, 0);
                minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
            }
        }
    }
}
"""

# 2a. qkv_prep_1b (24 heads, 2-row unrolled Pass 1 + 4-row unrolled Pass 2!)
TPC_QKV_PREP_1B_C = r"""
static inline float64 ld_bf16_lin(int5 p, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(p, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

void main(tensor qkv, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor kh_out, tensor vh_q_out, tensor out_scales,
          int rows, float eps, float q_scale, float k_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_128 = 1.0f / 128.0f;
    const float inv_240 = 1.0f / 240.0f;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;

    float64 qw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 qw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 kw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, kn_w) * (float64)k_scale;
    float64 kw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, kn_w) * (float64)k_scale;

    for (int h = begin[0]; h < end[0] && h < 24; ++h) {
        const int q_col = h * 128;
        const int k_col = 3072 + q_col;
        const int v_col = 6144 + q_col;

        bfloat128 vmax_b0 = (bfloat128)0.0f;
        bfloat128 vmax_b1 = (bfloat128)0.0f;
        int r = 0;
        for (; r + 1 < rows; r += 2) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
            float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);

            float64 q0A = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1A = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 q0B = ld_bf16_lin((int5){q_col, r + 1, 0, 0, 0}, qkv);
            float64 q1B = ld_bf16_lin((int5){q_col + 64, r + 1, 0, 0, 0}, qkv);

            float64 k0A = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1A = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 k0B = ld_bf16_lin((int5){k_col, r + 1, 0, 0, 0}, qkv);
            float64 k1B = ld_bf16_lin((int5){k_col + 64, r + 1, 0, 0, 0}, qkv);

            bfloat128 vbA = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            bfloat128 vbB = v_bf16_ld_tnsr_b((int5){v_col, r + 1, 0, 0, 0}, qkv);

            float64 qrA = rsqrt_f32(v_f32_reduce_nolut_add(q0A * q0A + q1A * q1A) * inv_128 + eps);
            float64 qrB = rsqrt_f32(v_f32_reduce_nolut_add(q0B * q0B + q1B * q1B) * inv_128 + eps);
            float64 krA = rsqrt_f32(v_f32_reduce_nolut_add(k0A * k0A + k1A * k1A) * inv_128 + eps);
            float64 krB = rsqrt_f32(v_f32_reduce_nolut_add(k0B * k0B + k1B * k1B) * inv_128 + eps);

            float64 qf0A = q0A * qrA * qw0, qf1A = q1A * qrA * qw1;
            float64 qf0B = q0B * qrB * qw0, qf1B = q1B * qrB * qw1;
            float64 kf0A = k0A * krA * kw0, kf1A = k1A * krA * kw1;
            float64 kf0B = k0B * krB * kw0, kf1B = k1B * krB * kw1;

            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0A * cA - qf1A * sA, qf1A * cA + qf0A * sA}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0B * cB - qf1B * sB, qf1B * cB + qf0B * sB}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){kf0A * cA - kf1A * sA, kf1A * cA + kf0A * sA}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){kf0B * cB - kf1B * sB, kf1B * cB + kf0B * sB}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));

            vmax_b0 = v_bf16_max_b(vmax_b0, v_bf16_abs_b(vbA, 0, vbA, 1, 0), 0, vmax_b0, 1, 0);
            vmax_b1 = v_bf16_max_b(vmax_b1, v_bf16_abs_b(vbB, 0, vbB, 1, 0), 0, vmax_b1, 1, 0);
        }
        for (; r < rows; ++r) {
            float64 c64 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 s64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 q0 = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1 = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 qr = rsqrt_f32(v_f32_reduce_nolut_add(q0 * q0 + q1 * q1) * inv_128 + eps);
            float64 qf0 = q0 * qr * qw0, qf1 = q1 * qr * qw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0 * c64 - qf1 * s64, qf1 * c64 + qf0 * s64}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            float64 k0 = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1 = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 kr = rsqrt_f32(v_f32_reduce_nolut_add(k0 * k0 + k1 * k1) * inv_128 + eps);
            float64 kf0 = k0 * kr * kw0, kf1 = k1 * kr * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){kf0 * c64 - kf1 * s64, kf1 * c64 + kf0 * s64}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            vmax_b0 = v_bf16_max_b(vmax_b0, v_bf16_abs_b(vb, 0, vb, 1, 0), 0, vmax_b0, 1, 0);
        }

        bfloat128 vmax_b = v_bf16_max_b(vmax_b0, vmax_b1, 0, vmax_b0, 1, 0);
        float128 vmax_f = v_convert_bf16_to_f32_all_b(vmax_b, 0, (float128){0}, 1, 0);
        float64 vamax = v_f32_reduce_nolut_max(v_f32_max_b(vmax_f.v1, vmax_f.v2, 0, vmax_f.v1, 1, 0));
        float64 vscale = v_f32_max_b(vamax, 1e-12f, 0, vamax, 1, 0) * inv_240;
        v_f32_st_tnsr((int5){0, h, 0, 0, 0}, out_scales, vscale * inv_128);
        float64 inv_vs = (float64)1.0f / vscale;
        bfloat128 inv_vsb = v_convert_f32_to_bf16_all_b((float128){inv_vs, inv_vs}, SW_RHNE, (bfloat128){0}, 1, 0);

        r = 0;
        for (; r + 3 < rows; r += 4) {
            bfloat128 v0 = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            bfloat128 v1 = v_bf16_ld_tnsr_b((int5){v_col, r + 1, 0, 0, 0}, qkv);
            bfloat128 v2 = v_bf16_ld_tnsr_b((int5){v_col, r + 2, 0, 0, 0}, qkv);
            bfloat128 v3 = v_bf16_ld_tnsr_b((int5){v_col, r + 3, 0, 0, 0}, qkv);
            v0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v0, inv_vsb, 0, v0, 1, 0), cn240, 0, v0, 1, 0), c240, 0, v0, 1, 0);
            v1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v1, inv_vsb, 0, v1, 1, 0), cn240, 0, v1, 1, 0), c240, 0, v1, 1, 0);
            v2 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v2, inv_vsb, 0, v2, 1, 0), cn240, 0, v2, 1, 0), c240, 0, v2, 1, 0);
            v3 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(v3, inv_vsb, 0, v3, 1, 0), cn240, 0, v3, 1, 0), c240, 0, v3, 1, 0);
            v_f8_st_tnsr((int5){0, r, h, 0, 0}, vh_q_out, v_convert_bf16_to_f8_all_b((bfloat256){v0, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){0, r + 1, h, 0, 0}, vh_q_out, v_convert_bf16_to_f8_all_b((bfloat256){v1, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){0, r + 2, h, 0, 0}, vh_q_out, v_convert_bf16_to_f8_all_b((bfloat256){v2, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
            v_f8_st_tnsr((int5){0, r + 3, h, 0, 0}, vh_q_out, v_convert_bf16_to_f8_all_b((bfloat256){v3, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
        }
        for (; r < rows; ++r) {
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            bfloat128 qbf = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(vb, inv_vsb, 0, vb, 1, 0), cn240, 0, vb, 1, 0), c240, 0, vb, 1, 0);
            v_f8_st_tnsr((int5){0, r, h, 0, 0}, vh_q_out, v_convert_bf16_to_f8_all_b((bfloat256){qbf, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
        }
    }
}
"""

# 2b. qkv_prep_1c (24 heads, 2-row unrolled Pass 1 + 4-row unrolled K-centering Pass 2!)
TPC_QKV_PREP_1C_C = r"""
static inline float64 ld_bf16_lin(int5 p, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(p, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

void main(tensor qkv, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor qh_out, tensor k1_out, tensor v1_out, tensor k2_out, tensor v2_out,
          int rows, int split_rows, float eps, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_128 = 1.0f / 128.0f;
    const float inv_rows = 1.0f / (float)rows;

    float64 qw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 qw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, qn_w) * (float64)q_scale;
    float64 kw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, kn_w);
    float64 kw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, kn_w);

    for (int h = begin[0]; h < end[0] && h < 24; ++h) {
        const int q_col = h * 128;
        const int k_col = 3072 + q_col;
        const int v_col = 6144 + q_col;

        float64 ksum0 = 0.0f, ksum1 = 0.0f;
        // Main part (r < split_rows, always even since split_rows is multiple of 128!)
        for (int r = 0; r < split_rows; r += 2) {
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
            float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);

            float64 q0A = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1A = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 q0B = ld_bf16_lin((int5){q_col, r + 1, 0, 0, 0}, qkv);
            float64 q1B = ld_bf16_lin((int5){q_col + 64, r + 1, 0, 0, 0}, qkv);

            float64 k0A = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1A = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 k0B = ld_bf16_lin((int5){k_col, r + 1, 0, 0, 0}, qkv);
            float64 k1B = ld_bf16_lin((int5){k_col + 64, r + 1, 0, 0, 0}, qkv);

            bfloat128 vbA = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            bfloat128 vbB = v_bf16_ld_tnsr_b((int5){v_col, r + 1, 0, 0, 0}, qkv);

            float64 qrA = rsqrt_f32(v_f32_reduce_nolut_add(q0A * q0A + q1A * q1A) * inv_128 + eps);
            float64 qrB = rsqrt_f32(v_f32_reduce_nolut_add(q0B * q0B + q1B * q1B) * inv_128 + eps);
            float64 krA = rsqrt_f32(v_f32_reduce_nolut_add(k0A * k0A + k1A * k1A) * inv_128 + eps);
            float64 krB = rsqrt_f32(v_f32_reduce_nolut_add(k0B * k0B + k1B * k1B) * inv_128 + eps);

            float64 qf0A = q0A * qrA * qw0, qf1A = q1A * qrA * qw1;
            float64 qf0B = q0B * qrB * qw0, qf1B = q1B * qrB * qw1;
            float64 kf0A = k0A * krA * kw0, kf1A = k1A * krA * kw1;
            float64 kf0B = k0B * krB * kw0, kf1B = k1B * krB * kw1;

            float64 kr0A = kf0A * cA - kf1A * sA, kr1A = kf1A * cA + kf0A * sA;
            float64 kr0B = kf0B * cB - kf1B * sB, kr1B = kf1B * cB + kf0B * sB;
            ksum0 += kr0A + kr0B;
            ksum1 += kr1A + kr1B;

            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0A * cA - qf1A * sA, qf1A * cA + qf0A * sA}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0B * cB - qf1B * sB, qf1B * cB + qf0B * sB}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, k1_out,
                v_convert_f32_to_bf16_all_b((float128){kr0A, kr1A}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, k1_out,
                v_convert_f32_to_bf16_all_b((float128){kr0B, kr1B}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, v1_out, vbA);
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, v1_out, vbB);
        }
        // Tail part (r = split_rows .. rows-1)
        for (int r = split_rows; r < rows; ++r) {
            float64 c64 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 s64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 q0 = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1 = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 qr = rsqrt_f32(v_f32_reduce_nolut_add(q0 * q0 + q1 * q1) * inv_128 + eps);
            float64 qf0 = q0 * qr * qw0, qf1 = q1 * qr * qw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){qf0 * c64 - qf1 * s64, qf1 * c64 + qf0 * s64}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            float64 k0 = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1 = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 kr = rsqrt_f32(v_f32_reduce_nolut_add(k0 * k0 + k1 * k1) * inv_128 + eps);
            float64 kf0 = k0 * kr * kw0, kf1 = k1 * kr * kw1;
            float64 kr0 = kf0 * c64 - kf1 * s64, kr1 = kf1 * c64 + kf0 * s64;
            ksum0 += kr0; ksum1 += kr1;
            v_bf16_st_tnsr((int5){0, r - split_rows, h, 0, 0}, k2_out,
                v_convert_f32_to_bf16_all_b((float128){kr0, kr1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0));
            v_bf16_st_tnsr((int5){0, r - split_rows, h, 0, 0}, v2_out, v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv));
        }
        // Pass 2: 4-way unrolled K-centering
        bfloat128 kmean_b = v_convert_f32_to_bf16_all_b((float128){ksum0 * inv_rows, ksum1 * inv_rows}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
        for (int r = 0; r < split_rows; r += 4) {
            bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, k1_out);
            bfloat128 a1 = v_bf16_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, k1_out);
            bfloat128 a2 = v_bf16_ld_tnsr_b((int5){0, r + 2, h, 0, 0}, k1_out);
            bfloat128 a3 = v_bf16_ld_tnsr_b((int5){0, r + 3, h, 0, 0}, k1_out);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, k1_out, v_bf16_sub_b(a0, kmean_b, 0, a0, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, k1_out, v_bf16_sub_b(a1, kmean_b, 0, a1, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 2, h, 0, 0}, k1_out, v_bf16_sub_b(a2, kmean_b, 0, a2, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 3, h, 0, 0}, k1_out, v_bf16_sub_b(a3, kmean_b, 0, a3, 1, 0));
        }
        for (int r = split_rows; r < rows; ++r) {
            bfloat128 kb = v_bf16_ld_tnsr_b((int5){0, r - split_rows, h, 0, 0}, k2_out);
            v_bf16_st_tnsr((int5){0, r - split_rows, h, 0, 0}, k2_out, v_bf16_sub_b(kb, kmean_b, 0, kb, 1, 0));
        }
    }
}
"""

# 3a. hnd_quant (2-row contiguous burst per head! 2x24 = 48 bfloat128 = 12 KiB <= 16 KiB VLM)
TPC_HND_QUANT_C = r"""
__local__ bfloat128 tile_vlm[2][24];

void main(tensor attn_hnd, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;

    float hsc[24];
    for (int h = 0; h < 24; ++h) {
        hsc[h] = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, 0, 0, 0}, head_scales));
    }

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk * 64;
        const int r1 = (r0 + 64 < rows) ? (r0 + 64) : rows;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            bfloat128 am0 = (bfloat128)0.0f, am1 = (bfloat128)0.0f;
            for (int h = 0; h < 24; ++h) {
                bfloat hs = (bfloat)hsc[h];
                bfloat128 x0 = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_hnd);
                bfloat128 x1 = v_bf16_ld_tnsr_b((int5){0, r + 1, h, 0, 0}, attn_hnd);
                bfloat128 s0 = v_bf16_mul_b(x0, hs, 0, x0, 1, 0);
                bfloat128 s1 = v_bf16_mul_b(x1, hs, 0, x1, 1, 0);
                tile_vlm[0][h] = s0; tile_vlm[1][h] = s1;
                am0 = v_bf16_max_b(am0, v_bf16_abs_b(s0, 0, s0, 1, 0), 0, am0, 1, 0);
                am1 = v_bf16_max_b(am1, v_bf16_abs_b(s1, 0, s1, 1, 0), 0, am1, 1, 0);
            }
            for (int k = 0; k < 2; ++k) {
                bfloat128 amk = (k == 0) ? am0 : am1;
                float128 af = v_convert_bf16_to_f32_all_b(amk, 0, (float128){0}, 1, 0);
                float64 am = v_f32_reduce_nolut_max(v_f32_max_b(af.v1, af.v2, 0, af.v1, 1, 0));
                float64 sc = v_f32_max_b(am, 1e-12f, 0, am, 1, 0) * inv_240;
                v_f32_st_tnsr_partial((int5){r + k, 0, 0, 0, 0}, out_scale, sc, 0, 0);
                float64 inv_s = (float64)1.0f / sc;
                bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
                for (int h = 0; h < 24; h += 2) {
                    bfloat128 y0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(tile_vlm[k][h], inv_sb, 0, tile_vlm[k][h], 1, 0), cn240, 0, tile_vlm[k][h], 1, 0), c240, 0, tile_vlm[k][h], 1, 0);
                    bfloat128 y1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(tile_vlm[k][h + 1], inv_sb, 0, tile_vlm[k][h + 1], 1, 0), cn240, 0, tile_vlm[k][h + 1], 1, 0), c240, 0, tile_vlm[k][h + 1], 1, 0);
                    v_f8_st_tnsr((int5){h * 128, r + k, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
                }
            }
        }
        for (; r < r1; ++r) {
            bfloat128 amax_b = (bfloat128)0.0f;
            for (int h = 0; h < 24; ++h) {
                bfloat128 xb = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_hnd);
                bfloat128 sb = v_bf16_mul_b(xb, (bfloat)hsc[h], 0, xb, 1, 0);
                tile_vlm[0][h] = sb;
                amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(sb, 0, sb, 1, 0), 0, amax_b, 1, 0);
            }
            float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
            for (int h = 0; h < 24; h += 2) {
                bfloat128 y0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(tile_vlm[0][h], inv_sb, 0, tile_vlm[0][h], 1, 0), cn240, 0, tile_vlm[0][h], 1, 0), c240, 0, tile_vlm[0][h], 1, 0);
                bfloat128 y1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(tile_vlm[0][h + 1], inv_sb, 0, tile_vlm[0][h + 1], 1, 0), cn240, 0, tile_vlm[0][h + 1], 1, 0), c240, 0, tile_vlm[0][h + 1], 1, 0);
                v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

# 3b. merge_1c_hnd_quant (12 KiB VLM: row_vlm[24] + share_vlm[24], 2-head unrolled!)
TPC_MERGE_1C_HND_QUANT_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ float64 share_vlm[24];

static inline float64 first_group(float64 x) {
    const int writes = SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 |
                       SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3;
    return v_f32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 0, writes, 0);
}

static inline float64 ld_bf16_64(int5 p, tensor t) {
    bfloat128 u = v_bf16_ld_tnsr_b(p, t, SW_UNPACK | SW_UNPCK_16_TO_32, (bfloat128){0}, 1, 0);
    return v_convert_bf16_to_f32_b(u, 0, 0, 1, 0);
}

void main(tensor first, tensor max1, tensor inv1,
          tensor last, tensor max2, tensor inv2,
          tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk * 64;
        for (int sub = 0; sub < 64; sub += 16) {
            const int sr0 = r0 + sub;
            if (sr0 >= rows) break;
            const int sr1 = (sr0 + 16 < rows) ? (sr0 + 16) : rows;
            for (int h = 0; h < 24; ++h) {
                float64 m1 = ld_bf16_64((int5){sr0, h, 0, 0, 0}, max1);
                float64 i1 = ld_bf16_64((int5){sr0, h, 0, 0, 0}, inv1);
                float64 m2 = ld_bf16_64((int5){sr0, h, 0, 0, 0}, max2);
                float64 i2 = ld_bf16_64((int5){sr0, h, 0, 0, 0}, inv2);
                float64 mx = v_f32_max_b(m1, m2, 0, m1, 1, 0);
                float64 w1 = exp_f32(m1 - mx) / i1;
                float64 w2 = exp_f32(m2 - mx) / i2;
                share_vlm[h] = first_group(w2 / (w1 + w2));
            }
            for (int r = sr0; r < sr1; ++r) {
                const unsigned char sh_idx = (unsigned char)(128 + (r - sr0));
                bfloat128 am0 = (bfloat128)0.0f, am1 = (bfloat128)0.0f;
                for (int h = 0; h < 24; h += 2) {
                    bfloat128 f0 = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, first);
                    bfloat128 f1 = v_bf16_ld_tnsr_b((int5){0, r, h + 1, 0, 0}, first);
                    bfloat128 l0 = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, last);
                    bfloat128 l1 = v_bf16_ld_tnsr_b((int5){0, r, h + 1, 0, 0}, last);
                    float64 sh0 = v_f32_shuffle_b(share_vlm[h], sh_idx, 0, 0);
                    float64 sh1 = v_f32_shuffle_b(share_vlm[h + 1], sh_idx, 0, 0);
                    bfloat128 sb0 = v_convert_f32_to_bf16_all_b((float128){sh0, sh0}, SW_RHNE, (bfloat128){0}, 1, 0);
                    bfloat128 sb1 = v_convert_f32_to_bf16_all_b((float128){sh1, sh1}, SW_RHNE, (bfloat128){0}, 1, 0);
                    bfloat128 m0 = v_bf16_mac_b(v_bf16_sub_b(l0, f0, 0, l0, 1, 0), sb0, f0, 0, 1, 0);
                    bfloat128 m1 = v_bf16_mac_b(v_bf16_sub_b(l1, f1, 0, l1, 1, 0), sb1, f1, 0, 1, 0);
                    row_vlm[h] = m0; row_vlm[h + 1] = m1;
                    am0 = v_bf16_max_b(am0, v_bf16_abs_b(m0, 0, m0, 1, 0), 0, am0, 1, 0);
                    am1 = v_bf16_max_b(am1, v_bf16_abs_b(m1, 0, m1, 1, 0), 0, am1, 1, 0);
                }
                bfloat128 amax_b = v_bf16_max_b(am0, am1, 0, am0, 1, 0);
                float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
                float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
                float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
                v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
                float64 inv_s = (float64)1.0f / scale;
                bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);
                for (int h = 0; h < 24; h += 2) {
                    bfloat128 y0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(row_vlm[h], inv_sb, 0, row_vlm[h], 1, 0), cn240, 0, row_vlm[h], 1, 0), c240, 0, row_vlm[h], 1, 0);
                    bfloat128 y1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(row_vlm[h + 1], inv_sb, 0, row_vlm[h + 1], 1, 0), cn240, 0, row_vlm[h + 1], 1, 0), c240, 0, row_vlm[h + 1], 1, 0);
                    v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
                }
            }
        }
    }
}
"""

# 4. adaln_quant (12 KiB VLM: row_vlm[24] + ew_vlm[24] hoisted ONCE! 2-way unrolled + BF16 rstd!)
TPC_ADALN_QUANT_C = r"""
__local__ bfloat128 row_vlm[24];
__local__ bfloat128 ew_vlm[24];

void main(tensor x, tensor res, tensor res_gate, tensor norm_w, tensor mod_scale, tensor mod_shift,
          tensor out_x, tensor out_q, tensor out_scale, int dim, int rows, int has_res, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_dim = 1.0f / (float)dim;
    const float inv_240 = 1.0f / 240.0f;
    const int n128 = dim >> 7;
    const bfloat one_b = (bfloat)1.0f;
    const bfloat c240 = (bfloat)240.0f;
    const bfloat cn240 = (bfloat)-240.0f;

    for (int j = 0; j < n128; ++j) {
        int5 p0 = {j * 128, 0, 0, 0, 0};
        bfloat128 nw = v_bf16_ld_tnsr_b(p0, norm_w);
        bfloat128 ms = v_bf16_ld_tnsr_b(p0, mod_scale);
        ew_vlm[j] = v_bf16_mul_b(nw, v_bf16_add_b(one_b, ms, 0, ms, 1, 0), 0, nw, 1, 0);
    }

    for (int blk = begin[0]; blk < end[0]; ++blk) {
        const int r0 = blk * 64;
        const int r1 = (r0 + 64 < rows) ? (r0 + 64) : rows;
        for (int r = r0; r < r1; ++r) {
            float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
            for (int j = 0; j < n128; j += 2) {
                int5 p0 = {j * 128, r, 0, 0, 0};
                int5 p1 = {(j + 1) * 128, r, 0, 0, 0};
                bfloat128 x0 = v_bf16_ld_tnsr_b(p0, x);
                bfloat128 x1 = v_bf16_ld_tnsr_b(p1, x);
                if (has_res) {
                    bfloat128 r0_v = v_bf16_ld_tnsr_b(p0, res);
                    bfloat128 r1_v = v_bf16_ld_tnsr_b(p1, res);
                    bfloat128 g0 = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, res_gate);
                    bfloat128 g1 = v_bf16_ld_tnsr_b((int5){(j + 1) * 128, 0, 0, 0, 0}, res_gate);
                    x0 = v_bf16_mac_b(r0_v, g0, x0, 0, 1, 0);
                    x1 = v_bf16_mac_b(r1_v, g1, x1, 0, 1, 0);
                    v_bf16_st_tnsr(p0, out_x, x0);
                    v_bf16_st_tnsr(p1, out_x, x1);
                }
                row_vlm[j] = x0;
                row_vlm[j + 1] = x1;
                float128 f0 = v_convert_bf16_to_f32_all_b(x0, 0, (float128){0}, 1, 0);
                float128 f1 = v_convert_bf16_to_f32_all_b(x1, 0, (float128){0}, 1, 0);
                sq0 += f0.v1 * f0.v1;
                sq1 += f0.v2 * f0.v2;
                sq2 += f1.v1 * f1.v1;
                sq3 += f1.v2 * f1.v2;
            }
            float64 sum_sq = v_f32_reduce_nolut_add((sq0 + sq1) + (sq2 + sq3));
            float64 rstd_f = rsqrt_f32(sum_sq * inv_dim + eps);
            bfloat128 rstd_b = v_convert_f32_to_bf16_all_b((float128){rstd_f, rstd_f}, SW_RHNE, (bfloat128){0}, 1, 0);

            bfloat128 am0 = (bfloat128)0.0f, am1 = (bfloat128)0.0f;
            for (int j = 0; j < n128; j += 2) {
                bfloat128 sh0 = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, mod_shift);
                bfloat128 sh1 = v_bf16_ld_tnsr_b((int5){(j + 1) * 128, 0, 0, 0, 0}, mod_shift);
                bfloat128 n0 = v_bf16_mul_b(row_vlm[j], rstd_b, 0, row_vlm[j], 1, 0);
                bfloat128 n1 = v_bf16_mul_b(row_vlm[j + 1], rstd_b, 0, row_vlm[j + 1], 1, 0);
                bfloat128 y0 = v_bf16_mac_b(n0, ew_vlm[j], sh0, 0, 1, 0);
                bfloat128 y1 = v_bf16_mac_b(n1, ew_vlm[j + 1], sh1, 0, 1, 0);
                row_vlm[j] = y0;
                row_vlm[j + 1] = y1;
                am0 = v_bf16_max_b(am0, v_bf16_abs_b(y0, 0, y0, 1, 0), 0, am0, 1, 0);
                am1 = v_bf16_max_b(am1, v_bf16_abs_b(y1, 0, y1, 1, 0), 0, am1, 1, 0);
            }
            bfloat128 amax_b = v_bf16_max_b(am0, am1, 0, am0, 1, 0);
            float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
            float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
            float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
            v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, out_scale, scale, 0, 0);
            float64 inv_s = (float64)1.0f / scale;
            bfloat128 inv_sb = v_convert_f32_to_bf16_all_b((float128){inv_s, inv_s}, SW_RHNE, (bfloat128){0}, 1, 0);

            for (int j = 0; j < n128; j += 2) {
                bfloat128 y0 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(row_vlm[j], inv_sb, 0, row_vlm[j], 1, 0), cn240, 0, row_vlm[j], 1, 0), c240, 0, row_vlm[j], 1, 0);
                bfloat128 y1 = v_bf16_min_b(v_bf16_max_b(v_bf16_mul_b(row_vlm[j + 1], inv_sb, 0, row_vlm[j + 1], 1, 0), cn240, 0, row_vlm[j + 1], 1, 0), c240, 0, row_vlm[j + 1], 1, 0);
                v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, v_convert_bf16_to_f8_all_b((bfloat256){y0, y1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0));
            }
        }
    }
}
"""

TPC_GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstring>
#include <cstdint>

using namespace tpc_lib_api;

struct Qkv1BParams { float eps; float q_scale; float k_scale; };
struct Qkv1CParams { int32_t split_rows; float eps; float q_scale; };
struct AdalnParams { int32_t has_res; float eps; };

extern "C" const unsigned char situ_bf16_start[], situ_bf16_end[];
extern "C" const unsigned char situ_f32_start[], situ_f32_end[];
extern "C" const unsigned char qkv_1b_start[], qkv_1b_end[];
extern "C" const unsigned char qkv_1c_start[], qkv_1c_end[];
extern "C" const unsigned char hnd_quant_start[], hnd_quant_end[];
extern "C" const unsigned char merge_1c_start[], merge_1c_end[];
extern "C" const unsigned char adaln_quant_start[], adaln_quant_end[];

static const char* const kGuids[] = {
    "m3_situ_bf16_map",
    "m3_situ_f32_map",
    "m3_qkv_1b_map",
    "m3_qkv_1b_pref1",
    "m3_qkv_1c_map",
    "m3_hnd_quant_map",
    "m3_merge_1c_map",
    "m3_adaln_quant_map",
};
static constexpr uint32_t kNumGuids = sizeof(kGuids) / sizeof(kGuids[0]);

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void init_in_all(TensorAccessPattern& ap) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 1;
}
static void init_out_2d_row64(TensorAccessPattern& ap, uint64_t dim0_size) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.noRmwAccess = 1;
    ap.fullyWritten = 1;
    ap.mapping[0] = {0, 0.0f, 0.0f, (float)(dim0_size ? dim0_size - 1 : 0), true};
    ap.mapping[1] = {0, 64.0f, 0.0f, 63.0f, false};
}
static void init_in_2d_row64(TensorAccessPattern& ap, uint64_t dim0_size) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.fullyAccessedOnce = 1;
    ap.mapping[0] = {0, 0.0f, 0.0f, (float)(dim0_size ? dim0_size - 1 : 0), true};
    ap.mapping[1] = {0, 64.0f, 0.0f, 63.0f, false};
}
static void init_out_1d_row64(TensorAccessPattern& ap) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.noRmwAccess = 1;
    ap.fullyWritten = 1;
    ap.mapping[0] = {0, 64.0f, 0.0f, 63.0f, false};
}
static void init_in_3d_row64(TensorAccessPattern& ap, uint64_t d0, uint64_t d2) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.mapping[0] = {0, 0.0f, 0.0f, (float)(d0 ? d0 - 1 : 0), true};
    ap.mapping[1] = {0, 64.0f, 0.0f, 63.0f, false};
    ap.mapping[2] = {0, 0.0f, 0.0f, (float)(d2 ? d2 - 1 : 0), true};
}
static void init_in_2d_stat_row64(TensorAccessPattern& ap, uint64_t d1) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.mapping[0] = {0, 64.0f, 0.0f, 63.0f, false};
    ap.mapping[1] = {0, 0.0f, 0.0f, (float)(d1 ? d1 - 1 : 0), true};
}
static void init_out_3d_head(TensorAccessPattern& ap, uint64_t d0, uint64_t d1) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.noRmwAccess = 1;
    ap.fullyWritten = 1;
    ap.mapping[0] = {0, 0.0f, 0.0f, (float)(d0 ? d0 - 1 : 0), true};
    ap.mapping[1] = {0, 0.0f, 0.0f, (float)(d1 ? d1 - 1 : 0), true};
    ap.mapping[2] = {0, 1.0f, 0.0f, 0.0f, false};
}
static void init_out_2d_head(TensorAccessPattern& ap, uint64_t d0) {
    std::memset(&ap, 0, sizeof(ap));
    ap.allRequired = 0;
    ap.noRmwAccess = 1;
    ap.fullyWritten = 1;
    ap.mapping[0] = {0, 0.0f, 0.0f, (float)(d0 ? d0 - 1 : 0), true};
    ap.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
}

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = (uint32_t)(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId dev, uint32_t* count, GuidInfo* guids) {
    uint32_t cap = *count;
    *count = (dev == DEVICE_ID_GAUDI2) ? kNumGuids : 0;
    if (guids && cap >= kNumGuids && *count) {
        for (uint32_t i = 0; i < kNumGuids; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, kGuids[i]);
        }
    }
    return GLUE_SUCCESS;
}

extern "C" GlueCodeReturn GetShapeInference(DeviceId dev, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (dev != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* nm = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strcmp(nm, "m3_situ_bf16_map") || !std::strcmp(nm, "m3_situ_f32_map")) {
        auto g = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = g; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = g.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(o1));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = g.maxSizes[1];
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "m3_qkv_1b_map") || !std::strcmp(nm, "m3_qkv_1b_pref1")) {
        auto g = p->inputTensors[0]->geometry;
        uint64_t rows = g.maxSizes[1];
        for (int i = 0; i < 3; ++i) {
            auto& o = out->outputTensors[i]->geometry;
            std::memset(&o, 0, sizeof(o));
            o.dims = 3; o.dataType = (i == 2) ? DATA_F8_143 : DATA_BF16;
            o.maxSizes[0] = o.minSizes[0] = 128; o.maxSizes[1] = o.minSizes[1] = rows; o.maxSizes[2] = o.minSizes[2] = 24;
        }
        auto& o3 = out->outputTensors[3]->geometry;
        std::memset(&o3, 0, sizeof(o3));
        o3.dims = 2; o3.dataType = DATA_F32; o3.maxSizes[0] = o3.minSizes[0] = 64; o3.maxSizes[1] = o3.minSizes[1] = 24;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "m3_qkv_1c_map")) {
        const auto* pr = static_cast<const Qkv1CParams*>(p->nodeParams.nodeParams);
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        uint64_t sr = (uint64_t)pr->split_rows;
        uint64_t tr = (rows > sr) ? (rows - sr) : 1;
        uint64_t lens[5] = {rows, sr, sr, tr, tr};
        for (int i = 0; i < 5; ++i) {
            auto& o = out->outputTensors[i]->geometry;
            std::memset(&o, 0, sizeof(o));
            o.dims = 3; o.dataType = DATA_BF16;
            o.maxSizes[0] = o.minSizes[0] = 128; o.maxSizes[1] = o.minSizes[1] = lens[i]; o.maxSizes[2] = o.minSizes[2] = 24;
        }
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "m3_hnd_quant_map") || !std::strcmp(nm, "m3_merge_1c_map")) {
        uint64_t rows = p->inputTensors[0]->geometry.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        std::memset(&o0, 0, sizeof(o0));
        o0.dims = 2; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = 3072; o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        std::memset(&o1, 0, sizeof(o1));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "m3_adaln_quant_map")) {
        const auto* pr = static_cast<const AdalnParams*>(p->nodeParams.nodeParams);
        auto g = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = g; if (!pr->has_res) { o0.maxSizes[0] = o0.minSizes[0] = 1; o0.maxSizes[1] = o0.minSizes[1] = 1; }
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = g; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        std::memset(&o2, 0, sizeof(o2));
        o2.dims = 1; o2.dataType = DATA_F32; o2.maxSizes[0] = o2.minSizes[0] = g.maxSizes[1];
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* nm = p->guid.name;
    out->indexSpaceRank = 1;
    out->auxiliaryTensorNr = 0;
    out->preferredSplitDim = 0;

    if (!std::strcmp(nm, "m3_situ_bf16_map") || !std::strcmp(nm, "m3_situ_f32_map")) {
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0] / 2;
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = (rows + 63) / 64;
        init_in_2d_row64(out->inputTensorAccessPattern[0], dim * 2);
        init_out_2d_row64(out->outputTensorAccessPattern[0], dim);
        init_out_1d_row64(out->outputTensorAccessPattern[1]);
        out->kernel.scalarParams[0] = (uint32_t)dim;
        out->kernel.scalarParams[1] = (uint32_t)rows;
        out->kernel.paramsNr = 2;
        return !std::strcmp(nm, "m3_situ_bf16_map") ? copy_elf(out, situ_bf16_start, situ_bf16_end) : copy_elf(out, situ_f32_start, situ_f32_end);
    }
    if (!std::strcmp(nm, "m3_qkv_1b_map") || !std::strcmp(nm, "m3_qkv_1b_pref1")) {
        const auto* pr = static_cast<const Qkv1BParams*>(p->nodeParams.nodeParams);
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = 24;
        for (uint32_t i = 0; i < 4; ++i) init_in_all(out->inputTensorAccessPattern[i]);
        if (!std::strcmp(nm, "m3_qkv_1b_pref1")) {
            out->preferredSplitDim = 1;
            for (uint32_t i = 0; i < 4; ++i) {
                std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
                out->outputTensorAccessPattern[i].allRequired = 1;
                out->outputTensorAccessPattern[i].noRmwAccess = 1;
            }
        } else {
            for (uint32_t i = 0; i < 3; ++i) init_out_3d_head(out->outputTensorAccessPattern[i], 128, rows);
            init_out_2d_head(out->outputTensorAccessPattern[3], 64);
        }
        out->kernel.scalarParams[0] = (uint32_t)rows;
        out->kernel.scalarParams[1] = f2u(pr->eps);
        out->kernel.scalarParams[2] = f2u(pr->q_scale);
        out->kernel.scalarParams[3] = f2u(pr->k_scale);
        out->kernel.paramsNr = 4;
        return copy_elf(out, qkv_1b_start, qkv_1b_end);
    }
    if (!std::strcmp(nm, "m3_qkv_1c_map")) {
        const auto* pr = static_cast<const Qkv1CParams*>(p->nodeParams.nodeParams);
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        uint64_t sr = (uint64_t)pr->split_rows;
        uint64_t tr = (rows > sr) ? (rows - sr) : 1;
        out->indexSpaceGeometry[0] = 24;
        for (uint32_t i = 0; i < 4; ++i) init_in_all(out->inputTensorAccessPattern[i]);
        uint64_t lens[5] = {rows, sr, sr, tr, tr};
        for (uint32_t i = 0; i < 5; ++i) init_out_3d_head(out->outputTensorAccessPattern[i], 128, lens[i]);
        out->kernel.scalarParams[0] = (uint32_t)rows;
        out->kernel.scalarParams[1] = (uint32_t)sr;
        out->kernel.scalarParams[2] = f2u(pr->eps);
        out->kernel.scalarParams[3] = f2u(pr->q_scale);
        out->kernel.paramsNr = 4;
        return copy_elf(out, qkv_1c_start, qkv_1c_end);
    }
    if (!std::strcmp(nm, "m3_hnd_quant_map")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = (rows + 63) / 64;
        init_in_3d_row64(out->inputTensorAccessPattern[0], 128, 24);
        init_in_all(out->inputTensorAccessPattern[1]);
        init_out_2d_row64(out->outputTensorAccessPattern[0], 3072);
        init_out_1d_row64(out->outputTensorAccessPattern[1]);
        out->kernel.scalarParams[0] = (uint32_t)rows;
        out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_quant_start, hnd_quant_end);
    }
    if (!std::strcmp(nm, "m3_merge_1c_map")) {
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = (rows + 63) / 64;
        init_in_3d_row64(out->inputTensorAccessPattern[0], 128, 24);
        init_in_2d_stat_row64(out->inputTensorAccessPattern[1], 24);
        init_in_2d_stat_row64(out->inputTensorAccessPattern[2], 24);
        init_in_3d_row64(out->inputTensorAccessPattern[3], 128, 24);
        init_in_2d_stat_row64(out->inputTensorAccessPattern[4], 24);
        init_in_2d_stat_row64(out->inputTensorAccessPattern[5], 24);
        init_out_2d_row64(out->outputTensorAccessPattern[0], 3072);
        init_out_1d_row64(out->outputTensorAccessPattern[1]);
        out->kernel.scalarParams[0] = (uint32_t)rows;
        out->kernel.paramsNr = 1;
        return copy_elf(out, merge_1c_start, merge_1c_end);
    }
    if (!std::strcmp(nm, "m3_adaln_quant_map")) {
        const auto* pr = static_cast<const AdalnParams*>(p->nodeParams.nodeParams);
        uint64_t dim = p->inputTensors[0].geometry.maxSizes[0];
        uint64_t rows = p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = (rows + 63) / 64;
        init_in_2d_row64(out->inputTensorAccessPattern[0], dim);
        if (pr->has_res) init_in_2d_row64(out->inputTensorAccessPattern[1], dim);
        else init_in_all(out->inputTensorAccessPattern[1]);
        for (uint32_t i = 2; i < 6; ++i) init_in_all(out->inputTensorAccessPattern[i]);
        if (pr->has_res) init_out_2d_row64(out->outputTensorAccessPattern[0], dim);
        else {
            std::memset(&out->outputTensorAccessPattern[0], 0, sizeof(TensorAccessPattern));
            out->outputTensorAccessPattern[0].allRequired = 0;
            out->outputTensorAccessPattern[0].noRmwAccess = 1;
            out->outputTensorAccessPattern[0].mapping[0] = {0, 0.0f, 0.0f, 0.0f, true};
            out->outputTensorAccessPattern[0].mapping[1] = {0, 0.0f, 0.0f, 0.0f, true};
        }
        init_out_2d_row64(out->outputTensorAccessPattern[1], dim);
        init_out_1d_row64(out->outputTensorAccessPattern[2]);
        out->kernel.scalarParams[0] = (uint32_t)dim;
        out->kernel.scalarParams[1] = (uint32_t)rows;
        out->kernel.scalarParams[2] = (uint32_t)pr->has_res;
        out->kernel.scalarParams[3] = f2u(pr->eps);
        out->kernel.paramsNr = 4;
        return copy_elf(out, adaln_quant_start, adaln_quant_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
"""

TPC_BRIDGE_CPP = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
#include <vector>
#include <cstdint>

struct Qkv1BParams { float eps; float q_scale; float k_scale; };
struct Qkv1CParams { int32_t split_rows; float eps; float q_scale; };
struct AdalnParams { int32_t has_res; float eps; };

static habana::PartialOutputMetaDataVector meta_situ(const at::Stack& st) {
    auto x = st.at(0).toTensor();
    int64_t rows = x.size(0), dim = x.size(1) / 2;
    return {{at::kFloat8_e4m3fn, {rows, dim}}, {at::kFloat, {rows}}};
}
static habana::PartialOutputMetaDataVector meta_qkv1b(const at::Stack& st) {
    auto qkv = st.at(0).toTensor();
    int64_t rows = qkv.size(0);
    return {
        {at::kBFloat16, {24, rows, 128}},
        {at::kBFloat16, {24, rows, 128}},
        {at::kFloat8_e4m3fn, {24, rows, 128}},
        {at::kFloat, {24, 64}},
    };
}
static std::shared_ptr<void> prm_qkv1b(const at::Stack& st, size_t& size) {
    HPU_PARAMS_STUB(Qkv1BParams);
    params->eps = (float)st.at(4).toDouble();
    params->q_scale = (float)st.at(5).toDouble();
    params->k_scale = (float)st.at(6).toDouble();
    return params;
}
static habana::PartialOutputMetaDataVector meta_qkv1c(const at::Stack& st) {
    auto qkv = st.at(0).toTensor();
    int64_t rows = qkv.size(0);
    int64_t sr = st.at(4).toInt();
    int64_t tr = (rows > sr) ? (rows - sr) : 1;
    return {
        {at::kBFloat16, {24, rows, 128}},
        {at::kBFloat16, {24, sr, 128}},
        {at::kBFloat16, {24, sr, 128}},
        {at::kBFloat16, {24, tr, 128}},
        {at::kBFloat16, {24, tr, 128}},
    };
}
static std::shared_ptr<void> prm_qkv1c(const at::Stack& st, size_t& size) {
    HPU_PARAMS_STUB(Qkv1CParams);
    params->split_rows = (int32_t)st.at(4).toInt();
    params->eps = (float)st.at(5).toDouble();
    params->q_scale = (float)st.at(6).toDouble();
    return params;
}
static habana::PartialOutputMetaDataVector meta_hndq(const at::Stack& st) {
    auto a = st.at(0).toTensor();
    int64_t rows = a.size(1);
    return {{at::kFloat8_e4m3fn, {rows, 3072}}, {at::kFloat, {rows}}};
}
static habana::PartialOutputMetaDataVector meta_adaln(const at::Stack& st) {
    auto x = st.at(0).toTensor();
    int64_t rows = x.size(0), dim = x.size(1);
    bool has_res = st.at(6).toBool();
    return {
        {at::kBFloat16, has_res ? std::vector<int64_t>{rows, dim} : std::vector<int64_t>{1, 1}},
        {at::kFloat8_e4m3fn, {rows, dim}},
        {at::kFloat, {rows}},
    };
}
static std::shared_ptr<void> prm_adaln(const at::Stack& st, size_t& size) {
    HPU_PARAMS_STUB(AdalnParams);
    params->has_res = st.at(6).toBool() ? 1 : 0;
    params->eps = (float)st.at(7).toDouble();
    return params;
}

static std::tuple<at::Tensor, at::Tensor> fn_situ_bf16(at::Tensor y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::situ_bf16");
    auto r = op.execute({y});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor> fn_situ_f32(at::Tensor y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::situ_f32");
    auto r = op.execute({y});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fn_qkv1b_map(
    at::Tensor qkv, at::Tensor qw, at::Tensor kw, at::Tensor pe, double eps, double qs, double ks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::qkv1b_map");
    auto r = op.execute({qkv, qw, kw, pe, eps, qs, ks});
    return {r[0], r[1], r[2], r[3]};
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> fn_qkv1b_pref1(
    at::Tensor qkv, at::Tensor qw, at::Tensor kw, at::Tensor pe, double eps, double qs, double ks) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::qkv1b_pref1");
    auto r = op.execute({qkv, qw, kw, pe, eps, qs, ks});
    return {r[0], r[1], r[2], r[3]};
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> fn_qkv1c_map(
    at::Tensor qkv, at::Tensor qw, at::Tensor kw, at::Tensor pe, int64_t sr, double eps, double qs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::qkv1c_map");
    auto r = op.execute({qkv, qw, kw, pe, sr, eps, qs});
    return {r[0], r[1], r[2], r[3], r[4]};
}
static std::tuple<at::Tensor, at::Tensor> fn_hnd_quant(at::Tensor a, at::Tensor sc) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::hnd_quant");
    auto r = op.execute({a, sc});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor> fn_merge_1c(
    at::Tensor f, at::Tensor m1, at::Tensor i1, at::Tensor l, at::Tensor m2, at::Tensor i2) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::merge_1c");
    auto r = op.execute({f, m1, i1, l, m2, i2});
    return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> fn_adaln_quant(
    at::Tensor x, at::Tensor res, at::Tensor rg, at::Tensor nw, at::Tensor ms, at::Tensor sh, bool has_res, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("m3::adaln_quant");
    auto r = op.execute({x, res, rg, nw, ms, sh, has_res, eps});
    return {r[0], r[1], r[2]};
}

TORCH_LIBRARY_FRAGMENT(m3, m) {
    m.def("situ_bf16(Tensor y) -> (Tensor, Tensor)");
    m.def("situ_f32(Tensor y) -> (Tensor, Tensor)");
    m.def("qkv1b_map(Tensor qkv, Tensor qw, Tensor kw, Tensor pe, float eps, float qs, float ks) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("qkv1b_pref1(Tensor qkv, Tensor qw, Tensor kw, Tensor pe, float eps, float qs, float ks) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def("qkv1c_map(Tensor qkv, Tensor qw, Tensor kw, Tensor pe, int sr, float eps, float qs) -> (Tensor, Tensor, Tensor, Tensor, Tensor)");
    m.def("hnd_quant(Tensor a, Tensor sc) -> (Tensor, Tensor)");
    m.def("merge_1c(Tensor f, Tensor m1, Tensor i1, Tensor l, Tensor m2, Tensor i2) -> (Tensor, Tensor)");
    m.def("adaln_quant(Tensor x, Tensor res, Tensor rg, Tensor nw, Tensor ms, Tensor sh, bool has_res, float eps) -> (Tensor, Tensor, Tensor)");

    habana::custom_op::registerUserCustomOp("m3::situ_bf16", "m3_situ_bf16_map", meta_situ, nullptr);
    habana::custom_op::registerUserCustomOp("m3::situ_f32", "m3_situ_f32_map", meta_situ, nullptr);
    habana::custom_op::registerUserCustomOp("m3::qkv1b_map", "m3_qkv_1b_map", meta_qkv1b, prm_qkv1b);
    habana::custom_op::registerUserCustomOp("m3::qkv1b_pref1", "m3_qkv_1b_pref1", meta_qkv1b, prm_qkv1b);
    habana::custom_op::registerUserCustomOp("m3::qkv1c_map", "m3_qkv_1c_map", meta_qkv1c, prm_qkv1c);
    habana::custom_op::registerUserCustomOp("m3::hnd_quant", "m3_hnd_quant_map", meta_hndq, nullptr);
    habana::custom_op::registerUserCustomOp("m3::merge_1c", "m3_merge_1c_map", meta_hndq, nullptr);
    habana::custom_op::registerUserCustomOp("m3::adaln_quant", "m3_adaln_quant_map", meta_adaln, prm_adaln);
}
TORCH_LIBRARY_IMPL(m3, HPU, m) {
    m.impl("situ_bf16", fn_situ_bf16);
    m.impl("situ_f32", fn_situ_f32);
    m.impl("qkv1b_map", fn_qkv1b_map);
    m.impl("qkv1b_pref1", fn_qkv1b_pref1);
    m.impl("qkv1c_map", fn_qkv1c_map);
    m.impl("hnd_quant", fn_hnd_quant);
    m.impl("merge_1c", fn_merge_1c);
    m.impl("adaln_quant", fn_adaln_quant);
}
"""


def rrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def bench(fn, warmup=3, iters=12, repeats=5):
    for _ in range(warmup):
        out = fn()
    torch.hpu.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            out = fn()
        torch.hpu.synchronize()
        times.append((time.perf_counter_ns() - t0) / 1e6 / iters)
    return out, statistics.median(times)


def build_rmw(build_dir: Path):
    cpp = build_dir / "rmw3.cpp"
    so = build_dir / "librmw3.so"
    cpp.write_text(RMW_CPP)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        "-I/usr/include/habanalabs", str(cpp),
        "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so),
    ], check=True)
    lib = C.CDLL(str(so))
    lib.last_err.restype = C.c_char_p
    lib.build_1b_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_1b_plan.restype = C.c_void_p
    lib.build_1c_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_1c_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]
    lib.plan_ws.restype = C.c_uint64
    lib.launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    lib.launch_plan.restype = C.c_int
    lib.destroy_plan.argtypes = [C.c_void_p]
    return lib


def build_tpc(build_dir: Path):
    kernels = [
        ("situ_bf16", TPC_SITU_BF16_C),
        ("situ_f32", TPC_SITU_F32_FAST_C),
        ("qkv_1b", TPC_QKV_PREP_1B_C),
        ("qkv_1c", TPC_QKV_PREP_1C_C),
        ("hnd_quant", TPC_HND_QUANT_C),
        ("merge_1c", TPC_MERGE_1C_HND_QUANT_C),
        ("adaln_quant", TPC_ADALN_QUANT_C),
    ]
    tpc_clang = "/opt/habanalabs/bin/tpc-clang" if Path("/opt/habanalabs/bin/tpc-clang").exists() else "tpc-clang"
    asm_lines = []
    for nm, src in kernels:
        cfile = build_dir / f"{nm}.c"
        ofile = build_dir / f"{nm}.o"
        cfile.write_text(src)
        subprocess.run([
            tpc_clang, "-march=gaudi2", "-O2", "-c", str(cfile), "-o", str(ofile),
        ], check=True)
        asm_lines.append(
            f'.section .rodata\n.balign 64\n.globl {nm}_start, {nm}_end\n'
            f'{nm}_start:\n.incbin "{ofile}"\n{nm}_end:\n'
        )
    asm_file = build_dir / "blobs.S"
    asm_file.write_text("\n".join(asm_lines))
    blobs_o = build_dir / "blobs.o"
    subprocess.run(["gcc", "-c", "-fPIC", str(asm_file), "-o", str(blobs_o)], check=True)

    glue_cpp = build_dir / "glue.cpp"
    glue_cpp.write_text(TPC_GLUE_CPP)
    tpc_so = build_dir / "libm3_tpc.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        "-I/usr/include/habanalabs", str(glue_cpp), str(blobs_o), "-o", str(tpc_so),
    ], check=True)

    import sysconfig
    import torch.utils.cpp_extension as cpp_ext
    import habana_frameworks.torch as htorch
    hf_dir = Path(htorch.__file__).resolve().parent
    inc_dirs = cpp_ext.include_paths() + [sysconfig.get_path("include"), str(hf_dir / "include"), "/usr/include/habanalabs"]
    lib_dirs = cpp_ext.library_paths() + [str(hf_dir / "lib")]
    bridge_cpp = build_dir / "bridge.cpp"
    bridge_cpp.write_text(TPC_BRIDGE_CPP)
    bridge_so = build_dir / "libm3_bridge.so"
    cmd = ["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-D_GLIBCXX_USE_CXX11_ABI=1"]
    for d in inc_dirs:
        cmd += ["-I", d]
    cmd += [str(bridge_cpp)]
    for d in lib_dirs:
        cmd += ["-L", d, f"-Wl,-rpath,{d}"]
    cmd += ["-ltorch", "-ltorch_cpu", "-lc10", "-lhabana_pytorch2_plugin", "-o", str(bridge_so)]
    subprocess.run(cmd, check=True)
    return tpc_so, bridge_so


def register_fakes():
    @torch.library.register_fake("m3::situ_bf16")
    def _(y):
        return (y.new_empty((y.shape[0], y.shape[1] // 2), dtype=torch.float8_e4m3fn),
                y.new_empty((y.shape[0],), dtype=torch.float32))

    @torch.library.register_fake("m3::situ_f32")
    def _(y):
        return (y.new_empty((y.shape[0], y.shape[1] // 2), dtype=torch.float8_e4m3fn),
                y.new_empty((y.shape[0],), dtype=torch.float32))

    @torch.library.register_fake("m3::qkv1b_map")
    def _(qkv, qw, kw, pe, eps, qs, ks):
        r = qkv.shape[0]
        return (qkv.new_empty((24, r, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, r, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, r, 128), dtype=torch.float8_e4m3fn),
                qkv.new_empty((24, 64), dtype=torch.float32))

    @torch.library.register_fake("m3::qkv1b_pref1")
    def _(qkv, qw, kw, pe, eps, qs, ks):
        r = qkv.shape[0]
        return (qkv.new_empty((24, r, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, r, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, r, 128), dtype=torch.float8_e4m3fn),
                qkv.new_empty((24, 64), dtype=torch.float32))

    @torch.library.register_fake("m3::qkv1c_map")
    def _(qkv, qw, kw, pe, sr, eps, qs):
        r = qkv.shape[0]
        tr = max(1, r - sr)
        return (qkv.new_empty((24, r, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, sr, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, sr, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, tr, 128), dtype=torch.bfloat16),
                qkv.new_empty((24, tr, 128), dtype=torch.bfloat16))

    @torch.library.register_fake("m3::hnd_quant")
    def _(a, sc):
        r = a.shape[1]
        return (a.new_empty((r, 3072), dtype=torch.float8_e4m3fn),
                a.new_empty((r,), dtype=torch.float32))

    @torch.library.register_fake("m3::merge_1c")
    def _(f, m1, i1, l, m2, i2):
        r = f.shape[1]
        return (f.new_empty((r, 3072), dtype=torch.float8_e4m3fn),
                f.new_empty((r,), dtype=torch.float32))

    @torch.library.register_fake("m3::adaln_quant")
    def _(x, res, rg, nw, ms, sh, has_res, eps):
        return (x.new_empty(x.shape if has_res else (1, 1), dtype=torch.bfloat16),
                x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
                x.new_empty((x.shape[0],), dtype=torch.float32))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_dir = OUT_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)

    if os.environ.get("MOSS_SCREEN3_STAGE") != "run":
        print("Building RMW + 24-core TPC-C libraries...", flush=True)
        build_rmw(build_dir)
        tpc_so, bridge_so = build_tpc(build_dir)
        env = os.environ.copy()
        env["MOSS_SCREEN3_STAGE"] = "run"
        env["GC_KERNEL_PATH"] = f"{tpc_so}:{env.get('GC_KERNEL_PATH', '')}".rstrip(":")
        env["M3_BRIDGE_SO"] = str(bridge_so)
        env["M3_RMW_SO"] = str(build_dir / "librmw3.so")
        subprocess.run([sys.executable, __file__], env=env, check=True)
        return

    import habana_frameworks.torch as htorch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    sys.path.insert(0, str(COMFY_ROOT))
    from comfy.ldm.moss_image.model import rope_split_half
    from comfy.ldm.moss_image import hpu as moss_hpu
    from comfy.ldm.modules.attention import _hpu_fp8_attention_av

    torch.ops.load_library(os.environ["M3_BRIDGE_SO"])
    register_fakes()

    rmw = C.CDLL(os.environ["M3_RMW_SO"])
    rmw.last_err.restype = C.c_char_p
    rmw.build_1b_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    rmw.build_1b_plan.restype = C.c_void_p
    rmw.build_1c_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    rmw.build_1c_plan.restype = C.c_void_p
    rmw.plan_ws.argtypes = [C.c_void_p]
    rmw.plan_ws.restype = C.c_uint64
    rmw.launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw.launch_plan.restype = C.c_int
    rmw.destroy_plan.argtypes = [C.c_void_p]

    def addr(t):
        return _data_ptr(t) + t.storage_offset() * t.element_size()

    caps = torch.load(CAP_PATH, map_location="cpu", weights_only=False)
    report = {"tpc_24core": {}, "rmw_variants": {}, "e2e_attention": {}, "dynamo_opt2": {}}

    # ==========================================================
    # PART 1: 24-Core TPC-C Kernels vs Compiled PyTorch Baselines
    # ==========================================================
    print("\n=== PART 1: 24-CORE TPC-C KERNELS (pos_L20, N=8506) ===", flush=True)
    cap = caps["pos_L20"]
    N = int(cap["N"])
    device = torch.device("hpu")

    # 1.1 SiTU + dynamic FP8 quant
    y_cpu = cap["ffn_up"][0]  # [N, 16384] bf16
    y_hpu = y_cpu.to(device).contiguous()
    def py_situ_quant(y):
        h, g = y.chunk(2, dim=-1)
        out = (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
        sc = out.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
        q = torch.ops.hpu.cast_to_fp8_v2(out, sc.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        return q, sc
    # CPU FP64 ref
    hc, gc_ = y_cpu.double().chunk(2, dim=-1)
    situ_fp64 = (4.0 * torch.tanh(gc_ * 0.25) * torch.sigmoid(gc_)) * (25.0 * torch.tanh(hc * 0.04))

    def py_situ_only(y):
        h, g = y.chunk(2, dim=-1)
        return (4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04))
    c_py_situ_only = torch.compile(py_situ_only, backend="hpu_backend", dynamic=False)
    _, ms_py_situ_only = bench(lambda: c_py_situ_only(y_hpu))
    c_py_situ = torch.compile(py_situ_quant, backend="hpu_backend", dynamic=False)
    c_tpc_situ_bf16 = torch.compile(lambda y: torch.ops.m3.situ_bf16(y), backend="hpu_backend", dynamic=False)
    c_tpc_situ_f32 = torch.compile(lambda y: torch.ops.m3.situ_f32(y), backend="hpu_backend", dynamic=False)

    (pq, psc), ms_py_situ = bench(lambda: c_py_situ(y_hpu))
    py_deq = pq.cpu().float() * psc.cpu()
    (bq, bsc), ms_bf16_situ = bench(lambda: c_tpc_situ_bf16(y_hpu))
    bf16_deq = bq.cpu().float() * bsc.cpu().unsqueeze(-1)
    (fq, fsc), ms_f32_situ = bench(lambda: c_tpc_situ_f32(y_hpu))
    f32_deq = fq.cpu().float() * fsc.cpu().unsqueeze(-1)
    situ_bytes = N * (16384 * 2 + 8192 * 1 + 4)  # ~348 MB
    report["tpc_24core"]["situ"] = {
        "py_only_ms": round(ms_py_situ_only, 4),
        "py_quant_ms": round(ms_py_situ, 4), "py_vs_fp64": round(rrmse(py_deq, situ_fp64), 6),
        "bf16_ms": round(ms_bf16_situ, 4), "bf16_gbps": round(situ_bytes / (ms_bf16_situ * 1e6), 1),
        "bf16_vs_fp64": round(rrmse(bf16_deq, situ_fp64), 6), "bf16_vs_py": round(rrmse(bf16_deq, py_deq), 6),
        "f32_ms": round(ms_f32_situ, 4), "f32_gbps": round(situ_bytes / (ms_f32_situ * 1e6), 1),
        "f32_vs_fp64": round(rrmse(f32_deq, situ_fp64), 6), "f32_vs_py": round(rrmse(f32_deq, py_deq), 6),
    }
    print("SiTU:", json.dumps(report["tpc_24core"]["situ"]), flush=True)

    # 1.2 QKV prep (1B mapped vs 1B pref1 vs 1C mapped vs PyTorch baseline)
    qkv_hpu = cap["qkv"][0].to(device).contiguous()  # [N, 9216]
    qw_hpu = torch.ones(128, dtype=torch.bfloat16, device=device)
    kw_hpu = torch.ones(128, dtype=torch.bfloat16, device=device)
    pe = cap["pe"]  # [1, N, 1, 64, 2, 2]
    pe_cs_cpu = torch.cat([pe[0, :, 0, :, 0, 0], pe[0, :, 0, :, 1, 0]], dim=-1).float().contiguous()
    pe_cs_hpu = pe_cs_cpu.to(device)
    pe_hpu = pe.to(device)
    q_sc = 128 ** -0.25
    q_sc_1c = 128 ** -0.5
    N_main = (N // 128) * 128

    def py_qkv_prep_1b(qkv, qw, kw, pe_in):
        q, k, v = qkv.unsqueeze(0).chunk(3, dim=-1)
        q, k = moss_hpu.rms_rope_split_half(q.view(1, N, 24, 128), k.view(1, N, 24, 128), pe_in, qw, kw, 1e-6, blockwise=True)
        qs = (q.transpose(1, 2) * q_sc).contiguous()[0]
        ks = (k.transpose(1, 2) * q_sc).contiguous()[0]
        vc = v.view(1, N, 24, 128).transpose(1, 2)[0].contiguous()
        vmax = vc.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
        vq = torch.ops.hpu.cast_to_fp8_v2(vc, vmax.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        return qs, ks, vq, (vmax.reshape(24) / 128.0)

    c_py_qkv = torch.compile(py_qkv_prep_1b, backend="hpu_backend", dynamic=False)
    c_qkv_1b_map = torch.compile(lambda a, b, c, d: torch.ops.m3.qkv1b_map(a, b, c, d, 1e-6, q_sc, q_sc), backend="hpu_backend", dynamic=False)
    c_qkv_1b_pref1 = torch.compile(lambda a, b, c, d: torch.ops.m3.qkv1b_pref1(a, b, c, d, 1e-6, q_sc, q_sc), backend="hpu_backend", dynamic=False)
    c_qkv_1c_map = torch.compile(lambda a, b, c, d: torch.ops.m3.qkv1c_map(a, b, c, d, N_main, 1e-6, q_sc_1c), backend="hpu_backend", dynamic=False)

    (pq, pk, pvq, pvs), ms_py_qkv = bench(lambda: c_py_qkv(qkv_hpu, qw_hpu, kw_hpu, pe_hpu))
    (mq, mk, mvq, mvs), ms_qkv_1b_map = bench(lambda: c_qkv_1b_map(qkv_hpu, qw_hpu, kw_hpu, pe_cs_hpu))
    (fq, fk, fvq, fvs), ms_qkv_1b_pref1 = bench(lambda: c_qkv_1b_pref1(qkv_hpu, qw_hpu, kw_hpu, pe_cs_hpu))
    (cq, ck1, cv1, ck2, cv2), ms_qkv_1c_map = bench(lambda: c_qkv_1c_map(qkv_hpu, qw_hpu, kw_hpu, pe_cs_hpu))

    qkv1b_bytes = N * (9216 * 2 + 3072 * 2 * 2 + 3072 * 2 + 3072 * 1)  # ~339 MB
    qkv1c_bytes = N * (9216 * 2 + 3072 * 2 * 3 + 3072 * 4)  # ~417 MB
    v_hnd_ref = cap["v_flat"][0].view(N, 24, 128).transpose(0, 1).float()
    k_ref_1c = (pk.cpu().float() / q_sc)
    k_ref_1c = k_ref_1c - k_ref_1c.mean(dim=1, keepdim=True)
    k_1c_cat = torch.cat([ck1.cpu(), ck2.cpu()], dim=1).float()
    report["tpc_24core"]["qkv_prep"] = {
        "py_ms": round(ms_py_qkv, 4),
        "1b_map_ms": round(ms_qkv_1b_map, 4), "1b_map_gbps": round(qkv1b_bytes / (ms_qkv_1b_map * 1e6), 1),
        "1b_pref1_ms": round(ms_qkv_1b_pref1, 4),
        "1b_q_err": round(rrmse(mq.cpu(), pq.cpu()), 6), "1b_k_err": round(rrmse(mk.cpu(), pk.cpu()), 6),
        "1b_v_err": round(rrmse(mvq.cpu().float() * (mvs.cpu()[:, 0].view(24, 1, 1) * 128.0), v_hnd_ref), 6),
        "1c_map_ms": round(ms_qkv_1c_map, 4), "1c_map_gbps": round(qkv1c_bytes / (ms_qkv_1c_map * 1e6), 1),
        "1c_q_err": round(rrmse(cq.cpu(), pq.cpu() * (q_sc_1c / q_sc)), 6),
        "1c_k_center_err": round(rrmse(k_1c_cat, k_ref_1c), 6),
    }
    print("QKV_PREP:", json.dumps(report["tpc_24core"]["qkv_prep"]), flush=True)

    # 1.3 HND->NHD quant (1B)
    attn_hnd_hpu = cap["attn_ref"][0].reshape(N, 24, 128).transpose(0, 1).contiguous().to(device)
    hs_hpu = mvs  # [24, 64]
    def py_hnd_quant(a, sc):
        x = (a * sc[:, 0].view(24, 1, 1).to(a.dtype)).transpose(0, 1).reshape(N, 3072)
        s = x.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
        q = torch.ops.hpu.cast_to_fp8_v2(x, s.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        return q, s
    c_py_hndq = torch.compile(py_hnd_quant, backend="hpu_backend", dynamic=False)
    c_tpc_hndq = torch.compile(lambda a, s: torch.ops.m3.hnd_quant(a, s), backend="hpu_backend", dynamic=False)
    (pqh, psh), ms_py_hndq = bench(lambda: c_py_hndq(attn_hnd_hpu, hs_hpu))
    (tqh, tsh), ms_tpc_hndq = bench(lambda: c_tpc_hndq(attn_hnd_hpu, hs_hpu))
    hnd_bytes = N * (3072 * 2 + 3072 * 1 + 4)  # ~78 MB
    report["tpc_24core"]["hnd_quant"] = {
        "py_ms": round(ms_py_hndq, 4), "tpc_ms": round(ms_tpc_hndq, 4),
        "tpc_gbps": round(hnd_bytes / (ms_tpc_hndq * 1e6), 1),
        "vs_py": round(rrmse(tqh.cpu().float() * tsh.cpu().unsqueeze(-1), pqh.cpu().float() * psh.cpu()), 6),
    }
    print("HND_QUANT:", json.dumps(report["tpc_24core"]["hnd_quant"]), flush=True)

    # 1.4 AdaLN + optional res + FP8 quant
    x_hpu = cap["x_in"][0].to(device).contiguous()
    res_hpu = torch.randn_like(x_hpu) * 0.1
    rg_hpu = torch.randn(3072, dtype=torch.bfloat16, device=device) * 0.5
    nw_hpu = torch.ones(3072, dtype=torch.bfloat16, device=device)
    ms_hpu = torch.randn(3072, dtype=torch.bfloat16, device=device) * 0.1
    sh_hpu = torch.randn(3072, dtype=torch.bfloat16, device=device) * 0.1
    dummy = torch.empty((1, 1), dtype=torch.bfloat16, device=device)
    def py_adaln_res_quant(x, res, rg, nw, ms, sh):
        xn = x + res * rg
        y = moss_hpu.rms_adaln(xn.unsqueeze(0), nw * (1 + ms) - 1, sh, 1e-6)[0]
        s = y.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
        q = torch.ops.hpu.cast_to_fp8_v2(y, s.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        return xn, q, s
    c_py_adaln = torch.compile(py_adaln_res_quant, backend="hpu_backend", dynamic=False)
    c_tpc_adaln_res = torch.compile(lambda a, b, c, d, e, f: torch.ops.m3.adaln_quant(a, b, c, d, e, f, True, 1e-6), backend="hpu_backend", dynamic=False)
    c_tpc_adaln_nores = torch.compile(lambda a, b, c, d, e, f: torch.ops.m3.adaln_quant(a, b, c, d, e, f, False, 1e-6), backend="hpu_backend", dynamic=False)
    (pxn, paq, pas), ms_py_adaln = bench(lambda: c_py_adaln(x_hpu, res_hpu, rg_hpu, nw_hpu, ms_hpu, sh_hpu))
    (txn, taq, tas), ms_tpc_adaln_res = bench(lambda: c_tpc_adaln_res(x_hpu, res_hpu, rg_hpu, nw_hpu, ms_hpu, sh_hpu))
    (_, tnq, tns), ms_tpc_adaln_nores = bench(lambda: c_tpc_adaln_nores(x_hpu, dummy, dummy, nw_hpu, ms_hpu, sh_hpu))
    adaln_res_bytes = N * (3072 * 2 * 3 + 3072 * 1 + 4)  # ~183 MB
    adaln_nores_bytes = N * (3072 * 2 + 3072 * 1 + 4)  # ~78 MB
    report["tpc_24core"]["adaln_quant"] = {
        "py_res_ms": round(ms_py_adaln, 4),
        "tpc_res_ms": round(ms_tpc_adaln_res, 4), "tpc_res_gbps": round(adaln_res_bytes / (ms_tpc_adaln_res * 1e6), 1),
        "tpc_nores_ms": round(ms_tpc_adaln_nores, 4), "tpc_nores_gbps": round(adaln_nores_bytes / (ms_tpc_adaln_nores * 1e6), 1),
        "x_err": round(rrmse(txn.cpu(), pxn.cpu()), 6),
        "q_vs_py": round(rrmse(taq.cpu().float() * tas.cpu().unsqueeze(-1), paq.cpu().float() * pas.cpu()), 6),
    }
    print("ADALN_QUANT:", json.dumps(report["tpc_24core"]["adaln_quant"]), flush=True)

    # ==========================================================
    # PART 2: RMW 1B Variants (aligned vs unaligned, NO_LUT, gh)
    # ==========================================================
    print("\n=== PART 2: RMW 1B VARIANTS ===", flush=True)
    ws = torch.empty(16384, dtype=torch.uint8, device=device)
    sin_t = torch.tensor([1.0], dtype=torch.float32, device=device)
    sout_t = torch.tensor([128.0], dtype=torch.float32, device=device)
    for label, q_len, k_len, gh, tile, sm_bits in [
        ("1b_8506_g4_t480", N, N, 4, 480, 1),
        ("1b_8506_g4_t480_nolut", N, N, 4, 480, 1 | 128),
        ("1b_8448_g4_t480", N, N_main, 4, 480, 1),
        ("1b_8448_g4_t480_nolut", N, N_main, 4, 480, 1 | 128),
        ("1b_8506_g6_t480", N, N, 6, 480, 1),
        ("1b_8506_g8_t480", N, N, 8, 480, 1),
    ]:
        t0 = time.perf_counter()
        plan = rmw.build_1b_plan(q_len, k_len, gh, tile, 2, sm_bits, label.encode())
        ct = time.perf_counter() - t0
        if not plan:
            report["rmw_variants"][label] = {"error": rmw.last_err().decode()}
            print(f"  {label}: FAIL {rmw.last_err().decode()}", flush=True)
            continue
        pws = int(rmw.plan_ws(plan))
        o_buf = torch.empty_like(mq)
        k_in = mk[:, :k_len, :].contiguous()
        v_in = mvq[:, :k_len, :].contiguous()
        def run_1b():
            _debug_eager_C.join_pending_pipeline_threads()
            ptrs = (C.c_uint64 * 6)(addr(mq), addr(k_in), addr(v_in), addr(o_buf), addr(sin_t), addr(sout_t))
            st = rmw.launch_plan(plan, _compute_stream(), ptrs, addr(ws), 24)
            assert st == 0, f"st={st}"
            return o_buf
        _, ms = bench(run_1b)
        rmw.destroy_plan(plan)
        report["rmw_variants"][label] = {"ms": round(ms, 4), "x42_ms": round(ms * 42, 2), "ws": pws, "compile_s": round(ct, 3)}
        print(f"  {label}: {ms:.4f} ms (x42={ms*42:.1f} ms) ws={pws} compile={ct:.2f}s", flush=True)

    # ==========================================================
    # PART 3: Full End-to-End Attention Pipeline (Baseline vs 1B vs 1C)
    # ==========================================================
    print("\n=== PART 3: END-TO-END ATTENTION PIPELINE (QKV_PREP -> ATTN -> OUT_QUANT) ===", flush=True)
    def tail_sdpa_fn(qh, k2, v2):
        return torch.ops.hpu.sdpa_recomp_fwd(
            qh.unsqueeze(0), k2.unsqueeze(0), v2.unsqueeze(0),
            None, 0.0, 1.0, False, True, "fast", None, "right"
        )[:3]
    c_tail_sdpa = torch.compile(tail_sdpa_fn, backend="hpu_backend", dynamic=False)

    for tag in ["pos_L0", "pos_L20", "pos_L41", "neg_L0", "neg_L20", "neg_L41"]:
        c = caps[tag]
        Ni = int(c["N"])
        Ni_main = (Ni // 128) * 128
        qkv_i = c["qkv"][0].to(device).contiguous()
        pe_i = c["pe"]
        pe_cs_i = torch.cat([pe_i[0, :, 0, :, 0, 0], pe_i[0, :, 0, :, 1, 0]], dim=-1).float().contiguous().to(device)
        o_cur_ref = c["attn_ref"][0].float()  # [Ni, 3072]
        rows_idx = c["rows_idx"]
        fp64_sample = c["fp64_sample"][0].float()  # [128, 3072]

        # Build 1B plan and 1C plan for Ni
        p1b = rmw.build_1b_plan(Ni, Ni, 4, 480, 2, 1, f"e2e_1b_{Ni}".encode())
        p1c = rmw.build_1c_plan(Ni, Ni_main, 4, 448, 2, 1, f"e2e_1c_{Ni}".encode())
        assert p1b and p1c
        stat_q = ((Ni + 63) // 64) * 64

        c_q1b = torch.compile(lambda a, b, cc, d: torch.ops.m3.qkv1b_map(a, b, cc, d, 1e-6, q_sc, q_sc), backend="hpu_backend", dynamic=False)
        c_q1c = torch.compile(lambda a, b, cc, d: torch.ops.m3.qkv1c_map(a, b, cc, d, Ni_main, 1e-6, q_sc_1c), backend="hpu_backend", dynamic=False)
        c_hq = torch.compile(lambda a, s: torch.ops.m3.hnd_quant(a, s), backend="hpu_backend", dynamic=False)
        c_m1c = torch.compile(lambda f, m1, i1, l, m2, i2: torch.ops.m3.merge_1c(f, m1, i1, l, m2, i2), backend="hpu_backend", dynamic=False)

        o1b_buf = torch.empty((24, Ni, 128), dtype=torch.bfloat16, device=device)
        o1c_buf = torch.empty((24, Ni, 128), dtype=torch.bfloat16, device=device)
        m1_buf = torch.empty((24, stat_q), dtype=torch.bfloat16, device=device)
        i1_buf = torch.empty((24, stat_q), dtype=torch.bfloat16, device=device)

        # Accuracy check using EXACT captured post-norm/RoPE q_flat, k_flat, v_flat!
        q_exact = c["q_flat"][0].view(Ni, 24, 128).transpose(0, 1).contiguous().to(device)
        k_exact = c["k_flat"][0].view(Ni, 24, 128).transpose(0, 1).contiguous().to(device)
        v_exact = c["v_flat"][0].view(Ni, 24, 128).transpose(0, 1).contiguous().to(device)

        # 1B exact run
        q1b_ex = (q_exact * q_sc).contiguous()
        k1b_ex = (k_exact * q_sc).contiguous()
        vmax_ex = v_exact.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
        v1b_ex = torch.ops.hpu.cast_to_fp8_v2(v_exact, vmax_ex.reciprocal(), False, False, torch.float8_e4m3fn)[0].contiguous()
        hs_ex = torch.zeros((24, 64), dtype=torch.float32, device=device)
        hs_ex[:, 0] = vmax_ex.reshape(24) / 128.0
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(addr(q1b_ex), addr(k1b_ex), addr(v1b_ex), addr(o1b_buf), addr(sin_t), addr(sout_t))
        assert rmw.launch_plan(p1b, _compute_stream(), ptrs, addr(ws), 24) == 0
        q1b_o, s1b_o = c_hq(o1b_buf, hs_ex)

        # 1C exact run
        q1c_ex = (q_exact * q_sc_1c).contiguous()
        k1c_ex = (k_exact.float() - k_exact.float().mean(dim=1, keepdim=True)).to(torch.bfloat16)
        k1_ex = k1c_ex[:, :Ni_main, :].contiguous()
        v1_ex = v_exact[:, :Ni_main, :].contiguous()
        k2_ex = k1c_ex[:, Ni_main:, :].contiguous()
        v2_ex = v_exact[:, Ni_main:, :].contiguous()
        last_ex, max2_ex, inv2_ex = c_tail_sdpa(q1c_ex, k2_ex, v2_ex)
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(addr(q1c_ex), addr(k1_ex), addr(v1_ex), addr(o1c_buf), addr(m1_buf), addr(i1_buf))
        assert rmw.launch_plan(p1c, _compute_stream(), ptrs, addr(ws), 24) == 0
        q1c_o, s1c_o = c_m1c(o1c_buf, m1_buf, i1_buf, last_ex[0], max2_ex[0, :, :, 0].contiguous(), inv2_ex[0, :, :, 0].contiguous())
        torch.hpu.synchronize()

        deq_1b = (q1b_o.cpu().float() * s1b_o.cpu().unsqueeze(-1))  # [Ni, 3072]
        deq_1c = (q1c_o.cpu().float() * s1c_o.cpu().unsqueeze(-1))  # [Ni, 3072]
        o1b_pre = (o1b_buf.cpu().float() * hs_ex.cpu()[:, 0].view(24, 1, 1)).transpose(0, 1).reshape(Ni, 3072)

        rec = {
            "N": Ni,
            "cur_vs_fp64": round(rrmse(o_cur_ref[rows_idx], fp64_sample), 6),
            "1b_pre_vs_fp64": round(rrmse(o1b_pre[rows_idx], fp64_sample), 6),
            "1b_deq_vs_fp64": round(rrmse(deq_1b[rows_idx], fp64_sample), 6),
            "1b_deq_vs_cur": round(rrmse(deq_1b, o_cur_ref), 6),
            "1c_deq_vs_fp64": round(rrmse(deq_1c[rows_idx], fp64_sample), 6),
            "1c_deq_vs_cur": round(rrmse(deq_1c, o_cur_ref), 6),
        }
        if tag.endswith("L20"):
            def run_e2e_1b():
                qh, kh, vhq, out_sc = c_q1b(qkv_i, qw_hpu, kw_hpu, pe_cs_i)
                _debug_eager_C.join_pending_pipeline_threads()
                pt = (C.c_uint64 * 6)(addr(qh), addr(kh), addr(vhq), addr(o1b_buf), addr(sin_t), addr(sout_t))
                assert rmw.launch_plan(p1b, _compute_stream(), pt, addr(ws), 24) == 0
                return c_hq(o1b_buf, out_sc)

            def run_e2e_1c():
                qh, k1, v1, k2, v2 = c_q1c(qkv_i, qw_hpu, kw_hpu, pe_cs_i)
                last, max2, inv2 = c_tail_sdpa(qh, k2, v2)
                _debug_eager_C.join_pending_pipeline_threads()
                pt = (C.c_uint64 * 6)(addr(qh), addr(k1), addr(v1), addr(o1c_buf), addr(m1_buf), addr(i1_buf))
                assert rmw.launch_plan(p1c, _compute_stream(), pt, addr(ws), 24) == 0
                return c_m1c(o1c_buf, m1_buf, i1_buf, last[0], max2[0, :, :, 0].contiguous(), inv2[0, :, :, 0].contiguous())

            _, ms_1b = bench(run_e2e_1b)
            _, ms_1c = bench(run_e2e_1c)
            qh_c, k1_c, v1_c, k2_c, v2_c = c_q1c(qkv_i, qw_hpu, kw_hpu, pe_cs_i)
            _, ms_q1c = bench(lambda: c_q1c(qkv_i, qw_hpu, kw_hpu, pe_cs_i))
            (last_c, max2_c, inv2_c), ms_tail = bench(lambda: c_tail_sdpa(qh_c, k2_c, v2_c))
            m2_2d = max2_c[0, :, :, 0].contiguous()
            i2_2d = inv2_c[0, :, :, 0].contiguous()
            _, ms_m1c = bench(lambda: c_m1c(o1c_buf, m1_buf, i1_buf, last_c[0], m2_2d, i2_2d))
            rec.update({
                "1b_e2e_ms": round(ms_1b, 4), "1b_x42_ms": round(ms_1b * 42, 2),
                "1c_e2e_ms": round(ms_1c, 4), "1c_x42_ms": round(ms_1c * 42, 2),
                "1c_qkv_ms": round(ms_q1c, 4), "1c_tail_ms": round(ms_tail, 4), "1c_merge_ms": round(ms_m1c, 4),
            })
        report["e2e_attention"][tag] = rec
        print(f"  {tag}: {json.dumps(rec)}", flush=True)
        rmw.destroy_plan(p1b)
        rmw.destroy_plan(p1c)

    # ==========================================================
    # PART 4: Opt 2 (linear_input_act graph break verification)
    # ==========================================================
    print("\n=== PART 4: OPT 2 DYNAMO GRAPH BREAK CHECK ===", flush=True)
    import comfy.ops as comfy_ops
    from comfy.quant_ops import QuantizedTensor, HPUFP8E4M3Layout

    lin = comfy_ops.mixed_precision_ops({"weight": {"format": "float8_e4m3fn"}}).Linear(8192, 3072, bias=True)
    # Create an actual HPUFP8E4M3Layout QuantizedTensor weight on HPU
    w_q = torch.randn(3072, 8192, dtype=torch.bfloat16, device=device)
    w_sc = (w_q.abs().amax().float().clamp_min(1e-12) / 224.0)
    w_fp8 = torch.ops.hpu.cast_to_fp8_v2(w_q, w_sc.reciprocal(), False, False, torch.float8_e4m3fn)[0]
    w_qt = QuantizedTensor(w_fp8, "HPUFP8E4M3Layout", HPUFP8E4M3Layout.Params(scale=w_sc, orig_dtype=torch.bfloat16, orig_shape=(3072, 8192)))
    lin.weight = torch.nn.Parameter(w_qt, requires_grad=False)
    lin.bias = torch.nn.Parameter(torch.zeros(3072, dtype=torch.bfloat16, device=device), requires_grad=False)
    lin.layout_type = "HPUFP8E4M3Layout"

    def ffn_tail(y):
        return comfy_ops.linear_input_act(lin, y, "situ")

    exp_before = torch._dynamo.explain(ffn_tail)(y_hpu.unsqueeze(0))
    orig_lia = comfy_ops.linear_input_act
    def patched_lia(linear, x, activation, *args, **kwargs):
        if getattr(linear, "layout_type", None) == "HPUFP8E4M3Layout":
            h, g = x.chunk(2, dim=-1)
            return linear((4.0 * torch.tanh(g * 0.25) * torch.sigmoid(g)) * (25.0 * torch.tanh(h * 0.04)))
        return orig_lia(linear, x, activation, *args, **kwargs)
    comfy_ops.linear_input_act = patched_lia
    torch._dynamo.reset()
    exp_after = torch._dynamo.explain(ffn_tail)(y_hpu.unsqueeze(0))
    report["dynamo_opt2"] = {
        "before_graphs": exp_before.graph_count,
        "before_breaks": exp_before.graph_break_count,
        "after_graphs": exp_after.graph_count,
        "after_breaks": exp_after.graph_break_count,
    }
    print("DYNAMO OPT 2:", json.dumps(report["dynamo_opt2"]), flush=True)

    out_json = OUT_DIR / "screen3-report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nSaved report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
