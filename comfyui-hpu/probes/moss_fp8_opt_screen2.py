"""Screen RMW Attention (1B tuned vs 1C split-tail) + all 4 Gaudi2 TPC-C kernels on captured MOSS FP8 tensors."""
import argparse
import ctypes as C
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path


RMW_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <perf_lib_layer_params.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Binding {
    std::string name;
    unsigned buffer;
    uint64_t offset;
    uint64_t id = 0;
    unsigned dims;
    uint64_t sizes[3];
};

struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0;
    unsigned group_heads = 1;
    uint64_t head_strides[6] = {};

    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};

static std::string g_err;
extern "C" const char* last_err() { return g_err.c_str(); }

static void check(synStatus st, const char* op) {
    if (st != synSuccess) throw std::runtime_error(std::string(op) + "=" + std::to_string(st));
}

static synSectionHandle mk_sec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s = nullptr;
    check(synSectionCreate(&s, 0, p.graph), "sec");
    p.sections.push_back(s);
    check(synSectionSetPersistent(s, pers), "pers");
    if (rmw) check(synSectionSetRMW(s, true), "rmw");
    return s;
}

static synTensor mk_t(Plan& p, const std::string& nm, unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2,
                      synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr;
    check(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, nm.c_str()), "t");
    synTensorGeometry g{};
    g.dims = dims; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    check(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "geom");
    check(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) check(synTensorAssignToSection(t, sec, off), "assign");
    return t;
}

static synTensor mk_p(Plan& p, const std::string& nm, unsigned buf, uint64_t off,
                      unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mk_t(p, nm, dims, s0, s1, s2, dt, sec, off);
    p.bindings.push_back({nm, buf, off, 0, dims, {s0, s1, s2}});
    return t;
}

// dep_mode: 0=full(qk_ord+qk_bef_pv+pv_ord+slot), 1=slot+qk_ord+pv_ord, 2=slot_only
// sm_mode: 1=SOFTMAX_HF8_1B (FP8 AV), 2=SOFTMAX_HF8_2B (FP8 AV)
extern "C" void* build_1b_plan(unsigned queries, unsigned keys, unsigned gh, unsigned tile,
                               unsigned slots, int dep_mode, int sm_mode, const char* rname) {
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
        auto isc = mk_p(*plan, "is", 4, 0, 1, 1, 1, 1, syn_type_single, io[4]);
        auto osc = mk_p(*plan, "os", 5, 0, 1, 1, 1, 1, syn_type_single, io[5]);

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
        if (nops == 1) { qt[0] = qf; ot[0] = of; }
        else {
            check(synNodeCreate(plan->graph, &qf, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
            check(synNodeCreate(plan->graph, ot.data(), &of, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
        }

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

        synGEMMParams qkp(false, true), pvp(false, false);
        ns_Softmax::ParamsV7 smp{};
        smp.dim = 0;
        smp.mode = (sm_mode == 2) ? SOFTMAX_HF8_2B : SOFTMAX_HF8_1B;

        std::vector<synNodeId> qid(nops), sid(nops), pid(nops);
        auto emit_qk = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor in[] = {qt[i], kh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + s).c_str(), &qid[i], nullptr, nullptr), "qk");
            check(synNodeCreate(plan->graph, &st[i], &svt[i], 1, 1, nullptr, 0, "reshape", ("r1_" + s).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor in[] = {svt[i], isc, osc};
            check(synNodeCreateWithId(plan->graph, in, &pvt[i], 3, 1, &smp, sizeof(smp), "softmax_fwd_hf8", ("sm" + s).c_str(), &sid[i], nullptr, nullptr), "sm");
            check(synNodeCreate(plan->graph, &pvt[i], &pt[i], 1, 1, nullptr, 0, "reshape", ("r2_" + s).c_str(), nullptr, nullptr), "r2");
            synTensor pin[] = {pt[i], vh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, pin, &ot[i], 2, 1, &pvp, sizeof(pvp), "gemm", ("av" + s).c_str(), &pid[i], nullptr, nullptr), "av");
        };

        if (slots >= 2) {
            emit_qk(0);
            for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
            emit_sp(nops - 1);
        } else {
            for (unsigned i = 0; i < nops; ++i) { emit_qk(i); emit_sp(i); }
        }

        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) check(synNodeDependencySet(plan->graph, &pid[i - slots], &qid[i], 1, 1), "reuse");
            if (slots >= 2 && i >= 1 && dep_mode <= 1) {
                check(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qko");
                check(synNodeDependencySet(plan->graph, &pid[i - 1], &pid[i], 1, 1), "pvo");
                if (dep_mode == 0) check(synNodeDependencySet(plan->graph, &qid[i], &pid[i - 1], 1, 1), "qbp");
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

// 1C mode (Qwen D2 Plan A exact style, generalized for any group_heads / 24 heads)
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

# ---------------- TPC-C Kernel Sources ----------------

TPC_SITU_BF16_C = r"""
// Fused SiTU(hidden, gate) + per-row FP8 E4M3 quantization using 128-wide BF16 tanh_bf16 + VLM.
// Input y: [16384, rows] BF16 (hidden=0..8191, gate=8192..16383), dim=8192 (64 bfloat128 = 16 KiB VLM).
__local__ bfloat128 row_vlm[64];

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const bfloat c004 = (bfloat)0.04f;
    const bfloat c025 = (bfloat)0.25f;
    const bfloat c050 = (bfloat)0.5f;
    const bfloat c100 = (bfloat)1.0f;
    const bfloat c500 = (bfloat)50.0f;
    const float inv_240 = 1.0f / 240.0f;

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        bfloat128 amax_b0 = (bfloat128)0.0f;
        bfloat128 amax_b1 = (bfloat128)0.0f;
        for (int j = 0; j < n128; j += 2) {
            const int c0 = j * 128;
            const int c1 = c0 + 128;
            bfloat128 h0 = v_bf16_ld_tnsr_b((int5){c0, r, 0, 0, 0}, y_in);
            bfloat128 g0 = v_bf16_ld_tnsr_b((int5){dim + c0, r, 0, 0, 0}, y_in);
            bfloat128 h1 = v_bf16_ld_tnsr_b((int5){c1, r, 0, 0, 0}, y_in);
            bfloat128 g1 = v_bf16_ld_tnsr_b((int5){dim + c1, r, 0, 0, 0}, y_in);

            bfloat128 th0 = tanh_bf16(v_bf16_mul_b(h0, c004, 0, h0, 1, 0));
            bfloat128 th1 = tanh_bf16(v_bf16_mul_b(h1, c004, 0, h1, 1, 0));
            bfloat128 tg4_0 = tanh_bf16(v_bf16_mul_b(g0, c025, 0, g0, 1, 0));
            bfloat128 tg4_1 = tanh_bf16(v_bf16_mul_b(g1, c025, 0, g1, 1, 0));
            bfloat128 tg2_0 = tanh_bf16(v_bf16_mul_b(g0, c050, 0, g0, 1, 0));
            bfloat128 tg2_1 = tanh_bf16(v_bf16_mul_b(g1, c050, 0, g1, 1, 0));

            bfloat128 s0 = v_bf16_add_b(tg2_0, c100, 0, tg2_0, 1, 0);
            bfloat128 s1 = v_bf16_add_b(tg2_1, c100, 0, tg2_1, 1, 0);
            bfloat128 p0 = v_bf16_mul_b(v_bf16_mul_b(tg4_0, s0, 0, tg4_0, 1, 0), v_bf16_mul_b(th0, c500, 0, th0, 1, 0), 0, th0, 1, 0);
            bfloat128 p1 = v_bf16_mul_b(v_bf16_mul_b(tg4_1, s1, 0, tg4_1, 1, 0), v_bf16_mul_b(th1, c500, 0, th1, 1, 0), 0, th1, 1, 0);

            row_vlm[j] = p0;
            row_vlm[j + 1] = p1;
            amax_b0 = v_bf16_max_b(amax_b0, v_bf16_abs_b(p0, 0, p0, 1, 0), 0, amax_b0, 1, 0);
            amax_b1 = v_bf16_max_b(amax_b1, v_bf16_abs_b(p1, 0, p1, 1, 0), 0, amax_b1, 1, 0);
        }
        bfloat128 amax_b = v_bf16_max_b(amax_b0, amax_b1, 0, amax_b0, 1, 0);
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;

        for (int j = 0; j < n128; j += 2) {
            float128 y0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 y1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0.v1 * inv_s, -240.0f, 0, y0.v1, 1, 0), 240.0f, 0, y0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y0.v2 * inv_s, -240.0f, 0, y0.v2, 1, 0), 240.0f, 0, y0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y1.v1 * inv_s, -240.0f, 0, y1.v1, 1, 0), 240.0f, 0, y1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y1.v2 * inv_s, -240.0f, 0, y1.v2, 1, 0), 240.0f, 0, y1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

TPC_SITU_F32_C = r"""
// Fused SiTU(hidden, gate) + per-row FP8 E4M3 quantization in FP32 + VLM.
__local__ bfloat128 row_vlm[64];

static inline float64 situ_part_f32(float64 h, float64 g) {
    float64 th = tanh_f32(h * 0.04f);
    float64 tg4 = tanh_f32(g * 0.25f);
    float64 tg2 = tanh_f32(g * 0.5f);
    return (50.0f * tg4) * ((1.0f + tg2) * th);
}

void main(tensor y_in, tensor out_q, tensor out_scale, int dim, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int n128 = dim >> 7;
    const float inv_240 = 1.0f / 240.0f;

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        float64 amax0 = 0.0f, amax1 = 0.0f;
        for (int j = 0; j < n128; ++j) {
            const int c = j * 128;
            bfloat128 hb = v_bf16_ld_tnsr_b((int5){c, r, 0, 0, 0}, y_in);
            bfloat128 gb = v_bf16_ld_tnsr_b((int5){dim + c, r, 0, 0, 0}, y_in);
            float128 hf = v_convert_bf16_to_f32_all_b(hb, 0, (float128){0}, 1, 0);
            float128 gf = v_convert_bf16_to_f32_all_b(gb, 0, (float128){0}, 1, 0);
            float64 p0 = situ_part_f32(hf.v1, gf.v1);
            float64 p1 = situ_part_f32(hf.v2, gf.v2);
            bfloat128 pb = v_convert_f32_to_bf16_all_b((float128){p0, p1}, SW_RHNE, (bfloat128){0}, 1, 0);
            row_vlm[j] = pb;
            amax0 = v_f32_max_b(amax0, v_f32_abs_b(p0, 0, p0, 1, 0), 0, amax0, 1, 0);
            amax1 = v_f32_max_b(amax1, v_f32_abs_b(p1, 0, p1, 1, 0), 0, amax1, 1, 0);
        }
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax0, amax1, 0, amax0, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;

        for (int j = 0; j < n128; j += 2) {
            float128 y0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 y1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0.v1 * inv_s, -240.0f, 0, y0.v1, 1, 0), 240.0f, 0, y0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y0.v2 * inv_s, -240.0f, 0, y0.v2, 1, 0), 240.0f, 0, y0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y1.v1 * inv_s, -240.0f, 0, y1.v1, 1, 0), 240.0f, 0, y1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y1.v2 * inv_s, -240.0f, 0, y1.v2, 1, 0), 240.0f, 0, y1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

TPC_QKV_PREP_C = r"""
// Fused MOSS QKV split + FP32 Q/K RMSNorm + Blockwise Split-Half RoPE + Scale + HND transpose + V FP8 quant.
// 24 TPC cores == 24 heads! Each core h owns all rows of head h (perfect 24-core balance).
// qkv: [9216, rows] BF16 (Q=0..3071, K=3072..6143, V=6144..9215)
// qn_w, kn_w: [128] BF16
// pe_cs: [128, rows] FP32 (0..63 = cos64, 64..127 = sin64 = pe[..., 1, 0])
// Outputs: qh [128, rows, 24] BF16, kh [128, rows, 24] BF16, vh_fp8 [128, rows, 24] FP8, out_scales [24] FP32 (v_scale / 128.0)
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

    float64 qw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, qn_w);
    float64 qw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, qn_w);
    float64 kw0 = ld_bf16_lin((int5){0, 0, 0, 0, 0}, kn_w);
    float64 kw1 = ld_bf16_lin((int5){64, 0, 0, 0, 0}, kn_w);
    const float64 qsc = (float64)q_scale;
    const float64 ksc = (float64)k_scale;

    for (int h = begin[0]; h < end[0] && h < 24; ++h) {
        const int q_col = h * 128;
        const int k_col = 3072 + q_col;
        const int v_col = 6144 + q_col;

        bfloat128 vmax_b = (bfloat128)0.0f;
        for (int r = 0; r < rows; ++r) {
            float64 c64 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 s64 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);

            // Q: FP32 RMSNorm -> BF16 round -> Split-Half RoPE -> * q_scale
            float64 q0 = ld_bf16_lin((int5){q_col, r, 0, 0, 0}, qkv);
            float64 q1 = ld_bf16_lin((int5){q_col + 64, r, 0, 0, 0}, qkv);
            float64 qss = v_f32_reduce_nolut_add(q0 * q0 + q1 * q1);
            float64 qrstd = rsqrt_f32(qss * inv_128 + eps);
            float64 qf0 = q0 * qrstd * qw0;
            float64 qf1 = q1 * qrstd * qw1;
            float64 qr0 = (qf0 * c64 - qf1 * s64) * qsc;
            float64 qr1 = (qf1 * c64 + qf0 * s64) * qsc;
            bfloat128 qout = v_convert_f32_to_bf16_all_b((float128){qr0, qr1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out, qout);

            // K: FP32 RMSNorm -> Split-Half RoPE -> * k_scale
            float64 k0 = ld_bf16_lin((int5){k_col, r, 0, 0, 0}, qkv);
            float64 k1 = ld_bf16_lin((int5){k_col + 64, r, 0, 0, 0}, qkv);
            float64 kss = v_f32_reduce_nolut_add(k0 * k0 + k1 * k1);
            float64 krstd = rsqrt_f32(kss * inv_128 + eps);
            float64 kf0 = k0 * krstd * kw0;
            float64 kf1 = k1 * krstd * kw1;
            float64 kr0 = (kf0 * c64 - kf1 * s64) * ksc;
            float64 kr1 = (kf1 * c64 + kf0 * s64) * ksc;
            bfloat128 kout = v_convert_f32_to_bf16_all_b((float128){kr0, kr1}, SW_RHNE | SW_LINEAR, (bfloat128){0}, 1, 0);
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, kh_out, kout);

            // V: accumulate head amax
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            vmax_b = v_bf16_max_b(vmax_b, v_bf16_abs_b(vb, 0, vb, 1, 0), 0, vmax_b, 1, 0);
        }

        float128 vmax_f = v_convert_bf16_to_f32_all_b(vmax_b, 0, (float128){0}, 1, 0);
        float64 vamax = v_f32_reduce_nolut_max(v_f32_max_b(vmax_f.v1, vmax_f.v2, 0, vmax_f.v1, 1, 0));
        float64 vscale = v_f32_max_b(vamax, 1e-12f, 0, vamax, 1, 0) * inv_240;
        float64 out_sc = vscale * inv_128; // v_scale / 128.0 for post-AV scaling!
        v_f32_st_tnsr_partial((int5){h, 0, 0, 0, 0}, out_scales, out_sc, 0, 0);
        float64 inv_vs = (float64)1.0f / vscale;

        // Pass 2: quantize V -> vh_q_out [128, rows, 24] FP8 (tensor dim0=128 hardware-clips lanes 128..255)
        for (int r = 0; r < rows; ++r) {
            bfloat128 vb = v_bf16_ld_tnsr_b((int5){v_col, r, 0, 0, 0}, qkv);
            float128 vf = v_convert_bf16_to_f32_all_b(vb, 0, (float128){0}, 1, 0);
            bfloat128 qbf = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(vf.v1 * inv_vs, -240.0f, 0, vf.v1, 1, 0), 240.0f, 0, vf.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(vf.v2 * inv_vs, -240.0f, 0, vf.v2, 1, 0), 240.0f, 0, vf.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){qbf, (bfloat128)0.0f}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){0, r, h, 0, 0}, vh_q_out, q8);
        }
    }
}
"""

TPC_HND_QUANT_C = r"""
// Fused per-head scale + HND[24, rows, 128] -> NHD[rows, 3072] transpose + per-row dynamic FP8 quantization.
// 24 heads * 128 = 3072 -> 24 bfloat128 = 6 KiB VLM.
__local__ bfloat128 row_vlm[24];

void main(tensor attn_hnd, tensor head_scales, tensor out_q, tensor out_scale, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_240 = 1.0f / 240.0f;

    float hsc[24];
    for (int h = 0; h < 24; ++h) {
        hsc[h] = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, head_scales));
    }

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        bfloat128 amax_b = (bfloat128)0.0f;
        for (int h = 0; h < 24; ++h) {
            bfloat128 xb = v_bf16_ld_tnsr_b((int5){0, r, h, 0, 0}, attn_hnd);
            float128 xf = v_convert_bf16_to_f32_all_b(xb, 0, (float128){0}, 1, 0);
            float64 hs = (float64)hsc[h];
            bfloat128 sb = v_convert_f32_to_bf16_all_b((float128){xf.v1 * hs, xf.v2 * hs}, SW_RHNE, (bfloat128){0}, 1, 0);
            row_vlm[h] = sb;
            amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(sb, 0, sb, 1, 0), 0, amax_b, 1, 0);
        }
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;

        for (int h = 0; h < 24; h += 2) {
            float128 y0 = v_convert_bf16_to_f32_all_b(row_vlm[h], 0, (float128){0}, 1, 0);
            float128 y1 = v_convert_bf16_to_f32_all_b(row_vlm[h + 1], 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0.v1 * inv_s, -240.0f, 0, y0.v1, 1, 0), 240.0f, 0, y0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y0.v2 * inv_s, -240.0f, 0, y0.v2, 1, 0), 240.0f, 0, y0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y1.v1 * inv_s, -240.0f, 0, y1.v1, 1, 0), 240.0f, 0, y1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y1.v2 * inv_s, -240.0f, 0, y1.v2, 1, 0), 240.0f, 0, y1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){h * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

TPC_ADALN_QUANT_C = r"""
// Fused optional gated residual (x = x + res * res_gate) + rms_adaln + per-row dynamic FP8 quantization.
// dim=3072 (24 bfloat128 = 6 KiB VLM, fits easily within 16 KiB small VLM).
__local__ bfloat128 row_vlm[24];

void main(tensor x, tensor res, tensor res_gate, tensor norm_w, tensor mod_scale, tensor mod_shift,
          tensor out_x, tensor out_q, tensor out_scale, int dim, int rows, int has_res, float eps) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const float inv_dim = 1.0f / (float)dim;
    const float inv_240 = 1.0f / 240.0f;
    const int n128 = dim >> 7;
    const bfloat one_b = (bfloat)1.0f;

    for (int r = begin[0]; r < end[0] && r < rows; ++r) {
        float64 sq0 = 0.0f, sq1 = 0.0f;
        for (int j = 0; j < n128; ++j) {
            int5 p = {j * 128, r, 0, 0, 0};
            bfloat128 xb = v_bf16_ld_tnsr_b(p, x);
            if (has_res) {
                bfloat128 rb = v_bf16_ld_tnsr_b(p, res);
                bfloat128 rg = v_bf16_ld_tnsr_b((int5){j * 128, 0, 0, 0, 0}, res_gate);
                xb = v_bf16_mac_b(rb, rg, xb, 0, 1, 0);
                v_bf16_st_tnsr(p, out_x, xb);
            }
            row_vlm[j] = xb;
            float128 xf = v_convert_bf16_to_f32_all_b(xb, 0, (float128){0}, 1, 0);
            sq0 += xf.v1 * xf.v1;
            sq1 += xf.v2 * xf.v2;
        }
        float64 sum_sq = v_f32_reduce_nolut_add(sq0 + sq1);
        float64 rstd = rsqrt_f32(sum_sq * inv_dim + eps);

        bfloat128 amax_b = (bfloat128)0.0f;
        for (int j = 0; j < n128; ++j) {
            int5 p0 = {j * 128, 0, 0, 0, 0};
            float128 xf = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            bfloat128 nb = v_convert_f32_to_bf16_all_b((float128){xf.v1 * rstd, xf.v2 * rstd}, SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 nw = v_bf16_ld_tnsr_b(p0, norm_w);
            bfloat128 ms = v_bf16_ld_tnsr_b(p0, mod_scale);
            bfloat128 sh = v_bf16_ld_tnsr_b(p0, mod_shift);
            bfloat128 ew = v_bf16_mul_b(nw, v_bf16_add_b(one_b, ms, 0, ms, 1, 0), 0, nw, 1, 0);
            bfloat128 yb = v_bf16_mac_b(nb, ew, sh, 0, 1, 0);
            row_vlm[j] = yb;
            amax_b = v_bf16_max_b(amax_b, v_bf16_abs_b(yb, 0, yb, 1, 0), 0, amax_b, 1, 0);
        }
        float128 amax_f = v_convert_bf16_to_f32_all_b(amax_b, 0, (float128){0}, 1, 0);
        float64 amax = v_f32_reduce_nolut_max(v_f32_max_b(amax_f.v1, amax_f.v2, 0, amax_f.v1, 1, 0));
        float64 scale = v_f32_max_b(amax, 1e-12f, 0, amax, 1, 0) * inv_240;
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, out_scale, scale, 0, 0);
        float64 inv_s = (float64)1.0f / scale;

        for (int j = 0; j < n128; j += 2) {
            float128 y0 = v_convert_bf16_to_f32_all_b(row_vlm[j], 0, (float128){0}, 1, 0);
            float128 y1 = v_convert_bf16_to_f32_all_b(row_vlm[j + 1], 0, (float128){0}, 1, 0);
            bfloat128 qbf0 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y0.v1 * inv_s, -240.0f, 0, y0.v1, 1, 0), 240.0f, 0, y0.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y0.v2 * inv_s, -240.0f, 0, y0.v2, 1, 0), 240.0f, 0, y0.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            bfloat128 qbf1 = v_convert_f32_to_bf16_all_b((float128){
                v_f32_min_b(v_f32_max_b(y1.v1 * inv_s, -240.0f, 0, y1.v1, 1, 0), 240.0f, 0, y1.v1, 1, 0),
                v_f32_min_b(v_f32_max_b(y1.v2 * inv_s, -240.0f, 0, y1.v2, 1, 0), 240.0f, 0, y1.v2, 1, 0)},
                SW_RHNE, (bfloat128){0}, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){qbf0, qbf1}, SW_RHNE | SW_LINEAR, (minifloat256){0}, 1, 0);
            v_f8_st_tnsr((int5){j * 128, r, 0, 0, 0}, out_q, q8);
        }
    }
}
"""

TPC_GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstring>
#include <cstdint>

using namespace tpc_lib_api;

struct QkvPrepParams { float eps; float q_scale; float k_scale; };
struct AdalnQuantParams { int32_t has_res; float eps; };

extern "C" const unsigned char situ_bf16_start[], situ_bf16_end[];
extern "C" const unsigned char situ_f32_start[], situ_f32_end[];
extern "C" const unsigned char qkv_prep_start[], qkv_prep_end[];
extern "C" const unsigned char hnd_quant_start[], hnd_quant_end[];
extern "C" const unsigned char adaln_quant_start[], adaln_quant_end[];

static const char* const kGuids[] = {
    "moss_test_situ_bf16",
    "moss_test_situ_f32",
    "moss_test_qkv_prep",
    "moss_test_hnd_quant",
    "moss_test_adaln_quant",
};
static constexpr uint32_t kNumGuids = 5;

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static void set_all(HabanaKernelInstantiation* out, uint32_t nin, uint32_t nout) {
    out->auxiliaryTensorNr = 0;
    for (uint32_t i = 0; i < nin; ++i) {
        std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->inputTensorAccessPattern[i].allRequired = 1;
    }
    for (uint32_t i = 0; i < nout; ++i) {
        std::memset(&out->outputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern));
        out->outputTensorAccessPattern[i].allRequired = 1;
        out->outputTensorAccessPattern[i].noRmwAccess = 1;
    }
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
    if (!std::strcmp(nm, "moss_test_situ_bf16") || !std::strcmp(nm, "moss_test_situ_f32")) {
        auto g = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = g; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = g.maxSizes[0] / 2;
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = g; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "moss_test_qkv_prep")) {
        auto g = p->inputTensors[0]->geometry;
        uint64_t rows = g.maxSizes[1];
        for (int i = 0; i < 3; ++i) {
            auto& o = out->outputTensors[i]->geometry;
            o.dims = 3; o.dataType = (i == 2) ? DATA_F8_143 : DATA_BF16;
            o.maxSizes[0] = o.minSizes[0] = 128;
            o.maxSizes[1] = o.minSizes[1] = rows;
            o.maxSizes[2] = o.minSizes[2] = 24;
        }
        auto& o3 = out->outputTensors[3]->geometry;
        o3.dims = 1; o3.dataType = DATA_F32; o3.maxSizes[0] = o3.minSizes[0] = 24;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "moss_test_hnd_quant")) {
        auto g = p->inputTensors[0]->geometry;
        uint64_t rows = g.maxSizes[1];
        auto& o0 = out->outputTensors[0]->geometry;
        o0.dims = 2; o0.dataType = DATA_F8_143; o0.maxSizes[0] = o0.minSizes[0] = 3072; o0.maxSizes[1] = o0.minSizes[1] = rows;
        auto& o1 = out->outputTensors[1]->geometry;
        o1.dims = 2; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = 1; o1.maxSizes[1] = o1.minSizes[1] = rows;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(nm, "moss_test_adaln_quant")) {
        const auto* pr = static_cast<const AdalnQuantParams*>(p->nodeParams.nodeParams);
        auto g = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry;
        o0 = g; if (!pr->has_res) { o0.maxSizes[0] = o0.minSizes[0] = 1; o0.maxSizes[1] = o0.minSizes[1] = 1; }
        auto& o1 = out->outputTensors[1]->geometry;
        o1 = g; o1.dataType = DATA_F8_143;
        auto& o2 = out->outputTensors[2]->geometry;
        o2 = g; o2.dataType = DATA_F32; o2.maxSizes[0] = o2.minSizes[0] = 1;
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}

extern "C" GlueCodeReturn InstantiateTpcKernel(const HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* nm = p->guid.name;
    out->indexSpaceRank = 1;
    out->kernel.paramsNr = 0;

    if (!std::strcmp(nm, "moss_test_situ_bf16") || !std::strcmp(nm, "moss_test_situ_f32")) {
        uint32_t dim = (uint32_t)(p->inputTensors[0].geometry.maxSizes[0] / 2);
        uint32_t rows = (uint32_t)p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = rows;
        set_all(out, 1, 2);
        out->kernel.scalarParams[0] = dim;
        out->kernel.scalarParams[1] = rows;
        out->kernel.paramsNr = 2;
        return !std::strcmp(nm, "moss_test_situ_bf16") ? copy_elf(out, situ_bf16_start, situ_bf16_end) : copy_elf(out, situ_f32_start, situ_f32_end);
    }
    if (!std::strcmp(nm, "moss_test_qkv_prep")) {
        const auto* pr = static_cast<const QkvPrepParams*>(p->nodeParams.nodeParams);
        uint32_t rows = (uint32_t)p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = 24;
        set_all(out, 4, 4);
        out->kernel.scalarParams[0] = rows;
        out->kernel.scalarParams[1] = f2u(pr->eps);
        out->kernel.scalarParams[2] = f2u(pr->q_scale);
        out->kernel.scalarParams[3] = f2u(pr->k_scale);
        out->kernel.paramsNr = 4;
        return copy_elf(out, qkv_prep_start, qkv_prep_end);
    }
    if (!std::strcmp(nm, "moss_test_hnd_quant")) {
        uint32_t rows = (uint32_t)p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = rows;
        set_all(out, 2, 2);
        out->kernel.scalarParams[0] = rows;
        out->kernel.paramsNr = 1;
        return copy_elf(out, hnd_quant_start, hnd_quant_end);
    }
    if (!std::strcmp(nm, "moss_test_adaln_quant")) {
        const auto* pr = static_cast<const AdalnQuantParams*>(p->nodeParams.nodeParams);
        uint32_t dim = (uint32_t)p->inputTensors[0].geometry.maxSizes[0];
        uint32_t rows = (uint32_t)p->inputTensors[0].geometry.maxSizes[1];
        out->indexSpaceGeometry[0] = rows;
        set_all(out, 6, 3);
        out->kernel.scalarParams[0] = dim;
        out->kernel.scalarParams[1] = rows;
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

struct QkvPrepParams { float eps; float q_scale; float k_scale; };
struct AdalnQuantParams { int32_t has_res; float eps; };

static habana::PartialOutputMetaDataVector meta_situ(const at::Stack& s) {
    auto y = s.at(0).toTensor();
    return {{at::kFloat8_e4m3fn, {y.size(0), y.size(1) / 2}}, {at::kFloat, {y.size(0), 1}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_situ_bf16(const at::Tensor& y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::moss_test_situ_bf16");
    auto r = op.execute({y}); return {r[0], r[1]};
}
static std::tuple<at::Tensor, at::Tensor> exec_situ_f32(const at::Tensor& y) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::moss_test_situ_f32");
    auto r = op.execute({y}); return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_qkv(const at::Stack& s) {
    auto qkv = s.at(0).toTensor();
    int64_t rows = qkv.size(0);
    return {
        {at::kBFloat16, {24, rows, 128}},
        {at::kBFloat16, {24, rows, 128}},
        {at::kFloat8_e4m3fn, {24, rows, 128}},
        {at::kFloat, {24}},
    };
}
static std::shared_ptr<void> fill_qkv(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkvPrepParams);
    params->eps = (float)s.at(4).toDouble();
    params->q_scale = (float)s.at(5).toDouble();
    params->k_scale = (float)s.at(6).toDouble();
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> exec_qkv(
    const at::Tensor& qkv, const at::Tensor& qw, const at::Tensor& kw, const at::Tensor& pe_cs,
    double eps, double q_scale, double k_scale) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::moss_test_qkv_prep");
    auto r = op.execute({qkv, qw, kw, pe_cs, eps, q_scale, k_scale});
    return {r[0], r[1], r[2], r[3]};
}

static habana::PartialOutputMetaDataVector meta_hnd(const at::Stack& s) {
    auto a = s.at(0).toTensor();
    int64_t rows = a.size(1);
    return {{at::kFloat8_e4m3fn, {rows, 3072}}, {at::kFloat, {rows, 1}}};
}
static std::tuple<at::Tensor, at::Tensor> exec_hnd(const at::Tensor& a, const at::Tensor& hs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::moss_test_hnd_quant");
    auto r = op.execute({a, hs}); return {r[0], r[1]};
}

static habana::PartialOutputMetaDataVector meta_adaln(const at::Stack& s) {
    auto x = s.at(0).toTensor();
    int64_t hr = s.at(6).toInt();
    std::vector<int64_t> ox = hr ? x.sizes().vec() : std::vector<int64_t>{1, 1};
    return {{at::kBFloat16, ox}, {at::kFloat8_e4m3fn, x.sizes().vec()}, {at::kFloat, {x.size(0), 1}}};
}
static std::shared_ptr<void> fill_adaln(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(AdalnQuantParams);
    params->has_res = (int32_t)s.at(6).toInt();
    params->eps = (float)s.at(7).toDouble();
    return params;
}
static std::tuple<at::Tensor, at::Tensor, at::Tensor> exec_adaln(
    const at::Tensor& x, const at::Tensor& res, const at::Tensor& rg,
    const at::Tensor& nw, const at::Tensor& ms, const at::Tensor& sh,
    int64_t has_res, double eps) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("custom_op::moss_test_adaln_quant");
    auto r = op.execute({x, res, rg, nw, ms, sh, has_res, eps});
    return {r[0], r[1], r[2]};
}

TORCH_LIBRARY_FRAGMENT(custom_op, m) {
    m.def("moss_test_situ_bf16(Tensor y) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::moss_test_situ_bf16", "moss_test_situ_bf16", meta_situ, nullptr);
    m.def("moss_test_situ_f32(Tensor y) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::moss_test_situ_f32", "moss_test_situ_f32", meta_situ, nullptr);
    m.def("moss_test_qkv_prep(Tensor qkv, Tensor qw, Tensor kw, Tensor pe_cs, float eps, float q_scale, float k_scale) -> (Tensor, Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::moss_test_qkv_prep", "moss_test_qkv_prep", meta_qkv, fill_qkv);
    m.def("moss_test_hnd_quant(Tensor a, Tensor hs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::moss_test_hnd_quant", "moss_test_hnd_quant", meta_hnd, nullptr);
    m.def("moss_test_adaln_quant(Tensor x, Tensor res, Tensor rg, Tensor nw, Tensor ms, Tensor sh, int has_res, float eps) -> (Tensor, Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("custom_op::moss_test_adaln_quant", "moss_test_adaln_quant", meta_adaln, fill_adaln);
}
TORCH_LIBRARY_IMPL(custom_op, HPU, m) {
    m.impl("moss_test_situ_bf16", exec_situ_bf16);
    m.impl("moss_test_situ_f32", exec_situ_f32);
    m.impl("moss_test_qkv_prep", exec_qkv);
    m.impl("moss_test_hnd_quant", exec_hnd);
    m.impl("moss_test_adaln_quant", exec_adaln);
}
"""


def build_tpc_test(build_dir: Path):
    build_dir.mkdir(parents=True, exist_ok=True)
    tpc = "/opt/habanalabs/bin/tpc-clang"
    sources = [
        ("situ_bf16", "situ_bf16.c", TPC_SITU_BF16_C),
        ("situ_f32", "situ_f32.c", TPC_SITU_F32_C),
        ("qkv_prep", "qkv_prep.c", TPC_QKV_PREP_C),
        ("hnd_quant", "hnd_quant.c", TPC_HND_QUANT_C),
        ("adaln_quant", "adaln_quant.c", TPC_ADALN_QUANT_C),
    ]
    asm = [".section .rodata"]
    for sym, fn, code in sources:
        cfile = build_dir / fn
        ofile = build_dir / f"{sym}.o"
        cfile.write_text(code)
        subprocess.run([tpc, "-march=gaudi2", "-O2", "-c", str(cfile), "-o", str(ofile)], check=True)
        asm.extend([f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{ofile}"', f"{sym}_end:"])
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (build_dir / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", str(build_dir / "blobs.S"), "-o", str(build_dir / "blobs.o")], check=True)
    (build_dir / "glue.cpp").write_text(TPC_GLUE_CPP)
    klib = build_dir / "libmoss_test_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs",
                    str(build_dir / "glue.cpp"), str(build_dir / "blobs.o"), "-o", str(klib)], check=True)

    (build_dir / "bridge.cpp").write_text(TPC_BRIDGE_CPP)
    import habana_frameworks.torch  # noqa: F401
    from torch.utils.cpp_extension import load
    pkg = Path(habana_frameworks.torch.__file__).parent
    for stale in ("bridge.o", "bridge.o.d", "build.ninja", "moss_test_tpc_bridge.so"):
        (build_dir / stale).unlink(missing_ok=True)
    load(
        name="moss_test_tpc_bridge",
        sources=[str(build_dir / "bridge.cpp")],
        build_directory=str(build_dir),
        extra_include_paths=[str(pkg / "include")],
        extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
        is_python_module=False,
        verbose=False,
    )
    print("Built test TPC kernels:", klib, flush=True)
    return klib, build_dir / "moss_test_tpc_bridge.so"


def rrmse(a, b):
    af, bf = a.float(), b.float()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-12))


def run_bench(out_dir: Path, cap_path: Path):
    comfy_root = Path(os.path.expanduser("~/ComfyUI-Gaudi"))
    if str(comfy_root) not in sys.path:
        sys.path.insert(0, str(comfy_root))
    import torch
    import habana_frameworks.torch  # noqa: F401
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    torch.ops.load_library(str(out_dir / "tpc" / "moss_test_tpc_bridge.so"))

    # Compile RMW lib
    cpp = out_dir / "rmw2.cpp"
    so = out_dir / "rmw2.so"
    cpp.write_text(RMW_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC",
                    "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_1b_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p]
    lib.build_1b_plan.restype = C.c_void_p
    lib.build_1c_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    lib.build_1c_plan.restype = C.c_void_p
    lib.plan_ws.argtypes = [C.c_void_p]; lib.plan_ws.restype = C.c_uint64
    lib.launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.launch_plan.restype = C.c_int
    lib.destroy_plan.argtypes = [C.c_void_p]; lib.destroy_plan.restype = None
    lib.last_err.argtypes = []; lib.last_err.restype = C.c_char_p

    def addr(t): return _data_ptr(t) + t.storage_offset() * t.element_size()

    def bench_sync(fn, warmup=3, iters=15):
        for _ in range(warmup): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            torch.hpu.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.hpu.synchronize()
            ts.append(time.perf_counter() - t0)
        return round(statistics.median(ts) * 1000.0, 4)

    captures = torch.load(cap_path, map_location="cpu", weights_only=False)
    report = {"rmw_1b_sweep": [], "rmw_1c_eval": [], "tpc_kernels": {}}

    with torch.inference_mode():
        # -------- PART A: RMW 1B Sweep on pos_L20 (N=8506) --------
        cap = captures["pos_L20"]
        N = cap["N"]
        q_hnd = cap["q_flat"].to("hpu").view(1, N, 24, 128).transpose(1, 2).contiguous()
        k_hnd = cap["k_flat"].to("hpu").view(1, N, 24, 128).transpose(1, 2).contiguous()
        v_hnd = cap["v_flat"].to("hpu").view(1, N, 24, 128).transpose(1, 2).contiguous()
        sc25 = 128.0 ** -0.25
        qs = (q_hnd * sc25).contiguous()
        ks = (k_hnd * sc25).contiguous()
        v_scales = v_hnd.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
        v_fp8 = torch.empty_like(v_hnd, dtype=torch.float8_e4m3fn)
        for h in range(24):
            v_fp8[0, h] = torch.ops.hpu.cast_to_fp8_v2(v_hnd[0, h], v_scales[0, h, 0, 0].reciprocal(), False, False, torch.float8_e4m3fn)[0]
        out_scales = (v_scales / 128.0).to(torch.float32)
        in_sc = torch.tensor([1.0], device="hpu", dtype=torch.float32)
        out_sc = torch.tensor([128.0], device="hpu", dtype=torch.float32)
        ref_cur = cap["attn_ref"]
        rows_idx = cap["rows_idx"]
        fp64_sample = cap["fp64_sample"]

        print("\n=== PART A: RMW 1B (3D Softmax + FP8 AV) SWEEP ON pos_L20 (N=8506) ===", flush=True)
        for gh, tile, slots, dep, sm in [
            (4, 480, 2, 0, 1),
            (4, 480, 2, 1, 1),
            (4, 480, 2, 2, 1),
            (4, 384, 2, 0, 1),
            (4, 320, 2, 0, 1),
            (4, 256, 2, 0, 1),
            (4, 320, 3, 0, 1),
            (4, 320, 3, 1, 1),
            (4, 240, 4, 0, 1),
            (2, 480, 2, 0, 1),
            (3, 480, 2, 0, 1),
            (6, 480, 2, 0, 1),
            (8, 480, 2, 0, 1),
            (4, 480, 2, 0, 2),  # SOFTMAX_HF8_2B test!
        ]:
            t0 = time.perf_counter()
            pl = lib.build_1b_plan(N, N, gh, tile, slots, dep, sm, f"p1b_g{gh}_t{tile}_s{slots}_d{dep}_m{sm}".encode())
            cs = time.perf_counter() - t0
            if not pl:
                print(f"  [FAIL] gh={gh} t={tile} s={slots} dep={dep} sm={sm}: {lib.last_err().decode()}", flush=True)
                continue
            ws_b = int(lib.plan_ws(pl))
            ws = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
            out_raw = torch.empty_like(q_hnd)
            def run_1b():
                _debug_eager_C.join_pending_pipeline_threads()
                ptrs = (C.c_uint64 * 6)(addr(qs), addr(ks), addr(v_fp8), addr(out_raw), addr(in_sc), addr(out_sc))
                st = lib.launch_plan(pl, _compute_stream(), ptrs, addr(ws), 24)
                if st != 0: raise RuntimeError(st)
            try:
                ms = bench_sync(run_1b)
                out_nhd = (out_raw.float() * out_scales).to(torch.bfloat16).transpose(1, 2).reshape(1, N, 3072).cpu()
                e_cur = rrmse(out_nhd, ref_cur) * 100.0
                e_64 = rrmse(out_nhd[:, rows_idx], fp64_sample) * 100.0
                row = dict(gh=gh, tile=tile, slots=slots, dep=dep, sm=sm, ws=ws_b, compile_s=round(cs, 3),
                           ms=ms, x42_ms=round(ms * 42, 1), vs_cur_pct=round(e_cur, 4), vs_fp64_pct=round(e_64, 4))
                report["rmw_1b_sweep"].append(row)
                print(f"  [OK] gh={gh:2d} t={tile:3d} s={slots} dep={dep} sm={sm} | ws={ws_b:4d}B c={cs:.2f}s | {ms:.3f}ms (x42={ms*42:.1f}ms) | vs_cur={e_cur:.4f}% vs_fp64={e_64:.4f}%", flush=True)
            except Exception as ex:
                print(f"  [ERR] gh={gh} t={tile} s={slots} dep={dep} sm={sm}: {ex}", flush=True)
            finally:
                torch.hpu.synchronize()
                lib.destroy_plan(pl)

        # -------- PART B: RMW 1C (Qwen D2 Plan A style) on ALL 6 captures --------
        print("\n=== PART B: RMW 1C (K-centered + 128-split + BF16 PV) ON ALL 6 CAPTURES ===", flush=True)
        for key in ("pos_L0", "pos_L20", "pos_L41", "neg_L0", "neg_L20", "neg_L41"):
            cap = captures[key]
            Nk = cap["N"]
            aligned = (Nk // 128) * 128
            qh = (cap["q_flat"].to("hpu").view(1, Nk, 24, 128).transpose(1, 2) * (128.0 ** -0.5)).contiguous()
            kh_raw = cap["k_flat"].to("hpu").view(1, Nk, 24, 128).transpose(1, 2)
            kh_c = (kh_raw.float() - kh_raw.float().mean(dim=-2, keepdim=True)).to(torch.bfloat16)
            vh = cap["v_flat"].to("hpu").view(1, Nk, 24, 128).transpose(1, 2)
            k1, v1 = kh_c[..., :aligned, :].contiguous(), vh[..., :aligned, :].contiguous()
            k2, v2 = kh_c[..., aligned:, :].contiguous(), vh[..., aligned:, :].contiguous()
            tile = 448
            while tile > 64 and 2 * ((aligned * tile * 2 + 255) & ~255) > 16 * 1024 * 1024:
                tile -= 64
            pl = lib.build_1c_plan(Nk, aligned, 4, tile, 2, 1, f"p1c_{key}".encode())
            ws_b = int(lib.plan_ws(pl))
            ws = torch.empty(max(256, ws_b), dtype=torch.uint8, device="hpu")
            stat_q = ((Nk + 63) // 64) * 64
            first = torch.empty_like(qh)
            m1 = torch.empty(1, 24, stat_q, 1, device="hpu", dtype=torch.bfloat16)
            i1 = torch.empty_like(m1)

            def tail_and_merge():
                last, m2, i2 = torch.ops.hpu.sdpa_recomp_fwd(qh, k2, v2, None, 0.0, 1.0, False, True, "fast", None, "right")[:3]
                _debug_eager_C.join_pending_pipeline_threads()
                ptrs = (C.c_uint64 * 6)(addr(qh), addr(k1), addr(v1), addr(first), addr(m1), addr(i1))
                st = lib.launch_plan(pl, _compute_stream(), ptrs, addr(ws), 24)
                if st != 0: raise RuntimeError(st)
                mm1, mm2 = m1[:, :, :Nk].float(), m2.float()
                mx = torch.maximum(mm1, mm2)
                w1 = (mm1 - mx).exp() / i1[:, :, :Nk].float()
                w2 = (mm2 - mx).exp() / i2.float()
                sh = (w2 / (w1 + w2)).to(torch.bfloat16)
                return torch.addcmul(first, last - first, sh)

            def rmw_only():
                _debug_eager_C.join_pending_pipeline_threads()
                ptrs = (C.c_uint64 * 6)(addr(qh), addr(k1), addr(v1), addr(first), addr(m1), addr(i1))
                st = lib.launch_plan(pl, _compute_stream(), ptrs, addr(ws), 24)
                if st != 0: raise RuntimeError(st)

            ms_core = bench_sync(rmw_only)
            out1c = tail_and_merge().transpose(1, 2).reshape(1, Nk, 3072).cpu()
            e_64 = rrmse(out1c[:, cap["rows_idx"]], cap["fp64_sample"]) * 100.0
            e_cur = rrmse(out1c, cap["attn_ref"]) * 100.0
            cur_64 = rrmse(cap["attn_ref"][:, cap["rows_idx"]], cap["fp64_sample"]) * 100.0
            row = dict(key=key, N=Nk, aligned=aligned, tile=tile, ws=ws_b, core_ms=ms_core, x42_core_ms=round(ms_core * 42, 1),
                       vs_fp64_pct=round(e_64, 4), cur_vs_fp64_pct=round(cur_64, 4), vs_cur_pct=round(e_cur, 4))
            report["rmw_1c_eval"].append(row)
            print(f"  [1C] {key:8s} (N={Nk}, al={aligned}, t={tile}) | ws={ws_b}B | core={ms_core:.3f}ms (x42={ms_core*42:.1f}ms) | 1C_vs_fp64={e_64:.4f}% (cur_vs_fp64={cur_64:.4f}%) vs_cur={e_cur:.4f}%", flush=True)
            torch.hpu.synchronize()
            lib.destroy_plan(pl)

        # -------- PART C: Custom TPC-C Kernels on pos_L20 (N=8506) --------
        print("\n=== PART C: TPC-C KERNELS BENCHMARK & ACCURACY ON pos_L20 (N=8506) ===", flush=True)
        cap = captures["pos_L20"]
        N = cap["N"]

        # 1. moss_situ_quant_fp8 (bf16 vs f32)
        ffn_up = cap["ffn_up"][0].to("hpu").contiguous()  # [N, 16384]
        situ_ref = cap["situ_ref"][0]  # CPU [N, 8192]
        # Reference CPU FP64 situ
        h64, g64 = cap["ffn_up"][0, :, :8192].double(), cap["ffn_up"][0, :, 8192:].double()
        situ_fp64 = (4.0 * torch.tanh(g64 / 4.0) * torch.sigmoid(g64)) * (25.0 * torch.tanh(h64 / 25.0))
        # PyTorch reference FP8 quantized situ
        sref_h = situ_ref.to("hpu")
        s_scale_ref = sref_h.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
        s_q_ref = torch.ops.hpu.cast_to_fp8_v2(sref_h, s_scale_ref.reciprocal(), False, False, torch.float8_e4m3fn)[0]
        s_deq_ref = (s_q_ref.float() * s_scale_ref).cpu()

        for vname, opfn in [("situ_bf16", torch.ops.custom_op.moss_test_situ_bf16),
                            ("situ_f32", torch.ops.custom_op.moss_test_situ_f32)]:
            ms = bench_sync(lambda: opfn(ffn_up))
            oq, osc = opfn(ffn_up)
            deq = (oq.float() * osc).cpu()
            e_ref = rrmse(deq, s_deq_ref) * 100.0
            e_64 = rrmse(deq, situ_fp64) * 100.0
            ref_64 = rrmse(s_deq_ref, situ_fp64) * 100.0
            report["tpc_kernels"][vname] = dict(ms=ms, x42_ms=round(ms * 42, 2), vs_pt_q_pct=round(e_ref, 4),
                                                vs_fp64_pct=round(e_64, 4), pt_q_vs_fp64_pct=round(ref_64, 4))
            print(f"  [TPC {vname:10s}] {ms:.4f} ms (x42={ms*42:.2f} ms) | vs_pt_q={e_ref:.4f}% | vs_fp64={e_64:.4f}% (pt_q_vs_fp64={ref_64:.4f}%)", flush=True)

        # 2. moss_qkv_prep
        qkv_h = cap["qkv"][0].to("hpu").contiguous()  # [N, 9216]
        # Need real q_norm/k_norm weights? Use unit+noise matching scale or load from model? Use ones (we can check exact match with PyTorch!)
        qw_h = torch.ones(128, device="hpu", dtype=torch.bfloat16)
        kw_h = torch.ones(128, device="hpu", dtype=torch.bfloat16)
        pe_h = cap["pe"].to("hpu")  # [1, N, 1, 64, 2, 2]
        pe_cs = torch.cat([pe_h[0, :, 0, :, 0, 0], pe_h[0, :, 0, :, 1, 0]], dim=-1).contiguous()  # [N, 128] FP32
        sc25 = 128.0 ** -0.25
        ms_qkv = bench_sync(lambda: torch.ops.custom_op.moss_test_qkv_prep(qkv_h, qw_h, kw_h, pe_cs, 1e-6, sc25, sc25))
        qh_o, kh_o, vq_o, out_sc_o = torch.ops.custom_op.moss_test_qkv_prep(qkv_h, qw_h, kw_h, pe_cs, 1e-6, sc25, sc25)
        # Compare against PyTorch hpu.rms_rope_split_half with same qw_h/kw_h
        from comfy.ldm.moss_image import hpu as moss_hpu
        q_raw, k_raw, v_raw = qkv_h.unsqueeze(0).chunk(3, dim=-1)
        qr_pt, kr_pt = moss_hpu.rms_rope_split_half(q_raw.view(1, N, 24, 128), k_raw.view(1, N, 24, 128), pe_h, qw_h, kw_h, 1e-6, blockwise=True)
        qh_ref = (qr_pt.transpose(1, 2)[0] * sc25).cpu()
        kh_ref = (kr_pt.transpose(1, 2)[0] * sc25).cpu()
        vh_ref = v_raw.view(1, N, 24, 128).transpose(1, 2)[0].cpu()
        v_deq = (vq_o.float() * (out_sc_o.view(24, 1, 1) * 128.0)).cpu()
        report["tpc_kernels"]["qkv_prep"] = dict(
            ms=ms_qkv, x42_ms=round(ms_qkv * 42, 2),
            q_rrmse_pct=round(rrmse(qh_o.cpu(), qh_ref) * 100.0, 5),
            k_rrmse_pct=round(rrmse(kh_o.cpu(), kh_ref) * 100.0, 5),
            v_deq_rrmse_pct=round(rrmse(v_deq, vh_ref) * 100.0, 4),
        )
        print(f"  [TPC qkv_prep  ] {ms_qkv:.4f} ms (x42={ms_qkv*42:.2f} ms) | q_err={report['tpc_kernels']['qkv_prep']['q_rrmse_pct']}% k_err={report['tpc_kernels']['qkv_prep']['k_rrmse_pct']}% v_deq_err={report['tpc_kernels']['qkv_prep']['v_deq_rrmse_pct']}%", flush=True)

        # 3. moss_hnd_to_nhd_quant_fp8
        attn_hnd = cap["attn_ref"][0].to("hpu").view(N, 24, 128).transpose(0, 1).contiguous()  # [24, N, 128]
        hs_h = torch.linspace(0.5, 1.5, 24, device="hpu", dtype=torch.float32)
        ms_hnd = bench_sync(lambda: torch.ops.custom_op.moss_test_hnd_quant(attn_hnd, hs_h))
        oq_h, osc_h = torch.ops.custom_op.moss_test_hnd_quant(attn_hnd, hs_h)
        ref_nhd_s = (attn_hnd.float() * hs_h.view(24, 1, 1)).to(torch.bfloat16).transpose(0, 1).reshape(N, 3072)
        deq_hnd = (oq_h.float() * osc_h).cpu()
        report["tpc_kernels"]["hnd_quant"] = dict(ms=ms_hnd, x42_ms=round(ms_hnd * 42, 2), vs_ref_pct=round(rrmse(deq_hnd, ref_nhd_s.cpu()) * 100.0, 4))
        print(f"  [TPC hnd_quant ] {ms_hnd:.4f} ms (x42={ms_hnd*42:.2f} ms) | deq_err={report['tpc_kernels']['hnd_quant']['vs_ref_pct']}%", flush=True)

        # 4. moss_adaln_quant_fp8 (with residual AND without residual)
        x_h = cap["x_in"][0].to("hpu").contiguous()  # [N, 3072]
        res_h = torch.randn_like(x_h) * 0.1
        rg_h = torch.ones(3072, device="hpu", dtype=torch.bfloat16) * 0.5
        nw_h = torch.ones(3072, device="hpu", dtype=torch.bfloat16)
        ms_v = torch.randn(3072, device="hpu", dtype=torch.bfloat16) * 0.1
        sh_v = torch.randn(3072, device="hpu", dtype=torch.bfloat16) * 0.1
        ms_ad1 = bench_sync(lambda: torch.ops.custom_op.moss_test_adaln_quant(x_h, res_h, rg_h, nw_h, ms_v, sh_v, 1, 1e-6))
        ms_ad0 = bench_sync(lambda: torch.ops.custom_op.moss_test_adaln_quant(x_h, res_h, rg_h, nw_h, ms_v, sh_v, 0, 1e-6))
        ox, oq_a, osc_a = torch.ops.custom_op.moss_test_adaln_quant(x_h, res_h, rg_h, nw_h, ms_v, sh_v, 1, 1e-6)
        # PyTorch reference
        x_new_ref = x_h + res_h * rg_h
        from comfy.ldm.moss_image import hpu as moss_hpu
        y_ad_ref = moss_hpu.rms_adaln(x_new_ref, nw_h * (1 + ms_v) - 1, sh_v, 1e-6)
        deq_ad = (oq_a.float() * osc_a).cpu()
        report["tpc_kernels"]["adaln_quant"] = dict(
            ms_with_res=ms_ad1, x42_with_res_ms=round(ms_ad1 * 42, 2),
            ms_no_res=ms_ad0, x42_no_res_ms=round(ms_ad0 * 42, 2),
            x_err_pct=round(rrmse(ox.cpu(), x_new_ref.cpu()) * 100.0, 5),
            deq_err_pct=round(rrmse(deq_ad, y_ad_ref.cpu()) * 100.0, 4),
        )
        print(f"  [TPC adaln_q   ] with_res={ms_ad1:.4f}ms (x42={ms_ad1*42:.2f}ms) no_res={ms_ad0:.4f}ms | x_err={report['tpc_kernels']['adaln_quant']['x_err_pct']}% deq_err={report['tpc_kernels']['adaln_quant']['deq_err_pct']}%", flush=True)

    (out_dir / "screen2-report.json").write_text(json.dumps(report, indent=2))
    print("Wrote screen2-report.json", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", required=True, choices=("build", "run"))
    parser.add_argument("--out-dir", type=Path, default=Path(os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen2")))
    parser.add_argument("--captures", type=Path, default=Path(os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen1/captures.pt")))
    args = parser.parse_args()
    if args.phase == "build":
        build_tpc_test(args.out_dir / "tpc")
    else:
        run_bench(args.out_dir, args.captures)


if __name__ == "__main__":
    main()
