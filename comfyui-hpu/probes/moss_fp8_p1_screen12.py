"""Phase-2 P1 screening #12 — TESTING GAUDI2's FULL 48 MiB ON-CHIP SRAM (non-overlapping S+P in rmw_sec)!
Tests whether Synapse RMW section accepts >16 MiB (25..42 MiB of Gaudi2's 48 MiB physical SRAM)
with ws=256B (ZERO HBM spill of P!), cutting K/V reloads AND eliminating the 3.56 GB/L HBM spill of p_sec!
Compares:
  - MME floor at tile=480, 576, 600, 720, 768 (v_dim=128 vs v_dim=256)
  - ZERO-SUM MME-SUM (ns1_u8, ns1_u16, v_dim=256) at tile=480, 576, 600, 720, 768 in rmw_sec!
  - TPC-SUM (v_dim=128, u8 & u16) at tile=480, 600, 720 in rmw_sec!
"""
import ctypes as C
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
import moss_fp8_p1_screen11 as s11
import moss_fp8_p1_screen8 as s8


GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
#define DECL_ELF(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL_ELF(noop1); DECL_ELF(ns1_u8); DECL_ELF(ns1_u16); DECL_ELF(u8_sum); DECL_ELF(u16_sum);

static const char* kNames[] = {"p12_noop1", "p12_ns1_u8", "p12_ns1_u16", "p12_u8_sum", "p12_u16_sum"};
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
    *count = (device == DEVICE_ID_GAUDI2) ? 5 : 0;
    if (guids && cap >= 5 && *count) {
        for (int i = 0; i < 5; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    }
    return GLUE_SUCCESS;
}
static bool has_sum(const char* name) {
    return !std::strcmp(name, "p12_u8_sum") || !std::strcmp(name, "p12_u16_sum");
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
    if (p->outputTensorsNr >= 2) {
        auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(TensorGeometry));
        o1.dims = 1; o1.dataType = DATA_F32; o1.maxSizes[0] = o1.minSizes[0] = sg.maxSizes[1];
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    const unsigned char *es = nullptr, *ee = nullptr;
    if      (!std::strcmp(name, "p12_noop1"))   { es = _binary_noop1_elf_start;   ee = _binary_noop1_elf_end; }
    else if (!std::strcmp(name, "p12_ns1_u8"))  { es = _binary_ns1_u8_elf_start;  ee = _binary_ns1_u8_elf_end; }
    else if (!std::strcmp(name, "p12_ns1_u16")) { es = _binary_ns1_u16_elf_start; ee = _binary_ns1_u16_elf_end; }
    else if (!std::strcmp(name, "p12_u8_sum"))  { es = _binary_u8_sum_elf_start;  ee = _binary_u8_sum_elf_end; }
    else if (!std::strcmp(name, "p12_u16_sum")) { es = _binary_u16_sum_elf_start; ee = _binary_u16_sum_elf_end; }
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
    if (has_sum(name)) {
        auto& o1 = out->outputTensorAccessPattern[1]; std::memset(&o1, 0, sizeof(TensorAccessPattern));
        o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
        o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    }
    uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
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
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0;
    unsigned group_heads = 1;
    uint64_t head_strides[8] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : sections) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) {
    if (st != synSuccess) { fprintf(stderr, "[P1_S12] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); }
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

extern "C" void* build_rmw_bigsram(unsigned queries, unsigned keys, unsigned valid_keys, unsigned v_dim,
                                   unsigned group_heads, unsigned tile, unsigned slots,
                                   int has_sum, int p_in_rmw, const char* guid, const char* rname) {
    try {
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t stat_stride = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = (uint64_t)keys * 128 * 2;
        plan->head_strides[2] = (uint64_t)keys * v_dim * 1;
        plan->head_strides[3] = (uint64_t)queries * v_dim * 2;
        plan->head_strides[4] = stat_stride;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < (has_sum ? 5 : 4); ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s0 = mk_sec(*plan, false, true);
        synSectionHandle rmw_s1 = (p_in_rmw == 2) ? mk_sec(*plan, false, true) : rmw_s0;
        synSectionHandle rmw_p  = (p_in_rmw >= 1) ? mk_sec(*plan, false, true) : mk_sec(*plan, false, false);

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops = group_heads * tph;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, 128,   queries * group_heads, 1, syn_type_bf16, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, 128,   keys * group_heads,    1, syn_type_bf16, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, v_dim, keys * group_heads,    1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, v_dim, queries * group_heads, 1, syn_type_bf16, io[3]);

        std::vector<synTensor> sum_h(group_heads, nullptr);
        if (has_sum) {
            for (unsigned h = 0; h < group_heads; ++h)
                sum_h[h] = mk_p(*plan, "sh" + std::to_string(h), 4, h * stat_stride, 1, queries, 1, 1, syn_type_float, io[4]);
        }

        std::vector<synTensor> k_h(group_heads), v_h(group_heads);
        for (unsigned h = 0; h < group_heads; ++h) {
            k_h[h] = mk_t(*plan, "k" + std::to_string(h), 2, 128,   keys, 1, syn_type_bf16, nullptr, 0);
            v_h[h] = mk_t(*plan, "v" + std::to_string(h), 2, v_dim, keys, 1, syn_type_fp8_143, nullptr, 0);
        }
        chk(synNodeCreate(plan->graph, &k_full, k_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sk", nullptr, nullptr), "sk");
        chk(synNodeCreate(plan->graph, &v_full, v_h.data(), 1, group_heads, &axis1, sizeof(axis1), "split", "sv", nullptr, nullptr), "sv");

        std::vector<synTensor> q_t(nops), o_t(nops), sum_t(nops, nullptr);
        std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, 128,   rows, 1, syn_type_bf16, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, v_dim, rows, 1, syn_type_bf16, nullptr, 0);
                if (has_sum) sum_t[op] = mk_t(*plan, "sum" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        if (has_sum) {
            for (unsigned h = 0; h < group_heads; ++h)
                chk(synNodeCreate(plan->graph, &sum_t[h*tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
        }

        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            if (p_in_rmw == 2) {
                // 3 separate <=16MiB RMW sections: rmw_s0 (slot0 S), rmw_s1 (slot1 S), rmw_p (slot0+slot1 P)
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, sl == 0 ? rmw_s0 : rmw_s1, 0);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_p, sl * prob_bytes);
            } else {
                // 2 separate <=16MiB sections: rmw_s0 (slot0+slot1 S <=16MiB), rmw_p (slot0+slot1 P <=16MiB, RMW if p_in_rmw==1)
                s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s0, sl * score_bytes);
                p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_p, sl * prob_bytes);
            }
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
    tmp = Path(tempfile.mkdtemp(prefix="p1_s12_"))
    try:
        kernels = [
            ("noop1",   s11.NOOP_1OUT_C),
            ("ns1_u8",  s11.make_nosum_1blk_kernel("u8")),
            ("ns1_u16", s11.make_nosum_1blk_kernel("u16")),
            ("u8_sum",  s8.make_ultra_kernel("u8", False)),
            ("u16_sum", s8.make_ultra_kernel("u16", False)),
        ]
        tpc_cc = "/opt/habanalabs/bin/tpc-clang"
        objs = []
        for k, code in kernels:
            (tmp / f"{k}.c").write_text(code)
            subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
            subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
            objs.append(str(tmp / f"{k}_bin.o"))
        (tmp / "glue.cpp").write_text(GLUE_CPP)
        glue_so = tmp / "libprobe_s12.so"
        subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                        str(tmp / "glue.cpp"), *objs, "-o", str(glue_so)], check=True)
        env = os.environ.copy()
        env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(glue_so)
        env["P1_S12_DIR"] = str(tmp)
        subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_child(tmp: Path):
    import torch
    import habana_frameworks.torch  # noqa: E402
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    _init = torch.empty(1, device="hpu")

    cpp = tmp / "runner.cpp"; so = tmp / "runner.so"
    cpp.write_text(RUNNER_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_rmw_bigsram.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p, C.c_char_p]
    lib.build_rmw_bigsram.restype = C.c_void_p
    lib.r_ws.argtypes = [C.c_void_p]; lib.r_ws.restype = C.c_uint64
    lib.r_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.r_launch.restype = C.c_int
    lib.r_destroy.argtypes = [C.c_void_p]; lib.r_destroy.restype = None

    Q, H, K = 8506, 24, 8704
    inv_stride = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    sum_buf = torch.empty((H, inv_stride), dtype=torch.float32, device="hpu")
    q_base = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128[:, Q:, :] = 50.0
    v_bf = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.5
    v_bf[:, Q:, :] = 100.0
    v_fp8_lin = torch.ops.hpu.cast_to_fp8_v2(v_bf, None, False, False, torch.float8_e4m3fn)[0]
    expected_perm = [(j >> 1) + (128 if (j & 1) else 0) for j in range(256)]
    perm_idx = torch.tensor([blk * 256 + p for blk in range(K // 256) for p in expected_perm], dtype=torch.long, device="hpu")
    v128 = v_fp8_lin.index_select(1, perm_idx).contiguous()
    pad = torch.zeros((H, K, 128), dtype=torch.bfloat16, device="hpu"); pad[:, :, 0] = 1.0
    v256 = torch.cat([v128, torch.ops.hpu.cast_to_fp8_v2(pad, None, False, False, torch.float8_e4m3fn)[0]], dim=-1).contiguous()
    o128 = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    o256 = torch.empty((H, Q, 256), dtype=torch.bfloat16, device="hpu")
    q_u16 = (q_base * (128.0 * math.log2(math.e))).to(torch.bfloat16)
    q_u8 = (q_base * (8.0 * math.log2(math.e))).to(torch.bfloat16)

    with torch.inference_mode():
        refs = {}
        for hi in (0, 11, 23):
            s_ref = torch.matmul(q_base[hi, :960].float(), k_bf128[hi, :Q].float().T)
            p_ref = torch.softmax(s_ref, dim=-1)
            refs[hi] = torch.matmul(p_ref, v_fp8_lin[hi, :Q].float()).cpu()

    print(f"=== GAUDI2 FULL 48 MiB SRAM RMW SWEEP (non-overlapping S+P in rmw_sec, Q={Q}, K={K} vs P0=4.612 ms/L!) ===", flush=True)
    configs = [
        # (name, tile, gh, vd, has_sum, p_in_rmw, guid, mode)
        # p_in_rmw=1: 2 RMW sections (rmw_s0 <=16MiB + rmw_p <=16MiB)
        # p_in_rmw=2: 3 RMW sections (rmw_s0 <=16MiB + rmw_s1 <=16MiB + rmw_p <=16MiB)
        ("MME_t480_2rmw_v256",     480, 6, 256, 0, 1, b"p12_noop1",   None),
        ("MME_t600_3rmw_v256",     600, 6, 256, 0, 2, b"p12_noop1",   None),
        ("MME_t720_3rmw_v256",     720, 6, 256, 0, 2, b"p12_noop1",   None),
        ("MME_t768_3rmw_v256",     768, 6, 256, 0, 2, b"p12_noop1",   None),
        ("MME_t864_3rmw_v256",     864, 6, 256, 0, 2, b"p12_noop1",   None),
        ("MME_t720_3rmw_v128",     720, 6, 128, 0, 2, b"p12_noop1",   None),
        ("ns1_u8_t480_2rmw",       480, 6, 256, 0, 1, b"p12_ns1_u8",  "u8"),
        ("ns1_u8_t600_3rmw",       600, 6, 256, 0, 2, b"p12_ns1_u8",  "u8"),
        ("ns1_u8_t720_3rmw",       720, 6, 256, 0, 2, b"p12_ns1_u8",  "u8"),
        ("ns1_u8_t768_3rmw",       768, 6, 256, 0, 2, b"p12_ns1_u8",  "u8"),
        ("ns1_u16_t480_2rmw",      480, 6, 256, 0, 1, b"p12_ns1_u16", "u16"),
        ("ns1_u16_t720_3rmw",      720, 6, 256, 0, 2, b"p12_ns1_u16", "u16"),
        ("sum_u8_t480_2rmw",       480, 6, 128, 1, 1, b"p12_u8_sum",  "u8"),
        ("sum_u8_t600_3rmw",       600, 6, 128, 1, 2, b"p12_u8_sum",  "u8"),
        ("sum_u8_t720_3rmw",       720, 6, 128, 1, 2, b"p12_u8_sum",  "u8"),
        ("sum_u16_t480_2rmw",      480, 6, 128, 1, 1, b"p12_u16_sum", "u16"),
        ("sum_u16_t720_3rmw",      720, 6, 128, 1, 2, b"p12_u16_sum", "u16"),
    ]
    for name, tile, gh, vd, hs, pinr, guid, mode in configs:
        sram_mb = 2 * tile * K * 3 / (1024 * 1024)
        pl = lib.build_rmw_bigsram(Q, K, Q, vd, gh, tile, 2, hs, pinr, guid, name.encode())
        if not pl:
            print(f"  {name:26s} (sram={sram_mb:4.1f}MiB): COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.r_ws(pl)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_u16 if mode == "u16" else q_u8
        vt = v256 if vd == 256 else v128
        ot = o256 if vd == 256 else o128
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 8)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(vt), _data_ptr(ot), _data_ptr(sum_buf) if hs else 0, 0, 0, 0)
        rc = lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        if rc != 0:
            print(f"  {name:26s} (sram={sram_mb:4.1f}MiB ws={ws_b:9d}): LAUNCH FAILED rc={rc}", flush=True)
            lib.r_destroy(pl)
            continue
        torch.hpu.synchronize()
        acc = ""
        if mode is not None:
            errs = []
            for hi in (0, 11, 23):
                oc = ot[hi, :960].cpu().float()
                oa = (oc / sum_buf[hi, :960].cpu().unsqueeze(-1)) if hs else (oc[:, :128] / oc[:, 128:129])
                er = 100.0 * float((oa - refs[hi]).pow(2).mean().sqrt() / refs[hi].pow(2).mean().sqrt())
                errs.append(f"h{hi}={er:.2f}%")
            acc = " | " + " ".join(errs)
        for _ in range(3): lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(12):
            t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:26s} (sram={sram_mb:4.1f}MiB ws={ws_b:9d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms){acc}", flush=True)
        lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        run_child(Path(os.environ["P1_S12_DIR"]))
    else:
        build_and_exec()
