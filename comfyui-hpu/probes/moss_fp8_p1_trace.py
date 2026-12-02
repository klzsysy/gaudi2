"""Quick NativeProfile micro-anatomy of P1 attention candidates:
Prints exact per-tile qk/em/av durations, MME/TPC overlap, and calibrated BMON HBM Read/Write GB/layer!
Also tests `o0.inputsReusability = 1` with aliased s_t/p_t in rmw_sec (and verifies accuracy!).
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

BMON_TEMPLATE = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/performance-qwen-hbm-2026-11-15/text0-c16383-b255-confirm/profiler.json"))

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>
using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };
#define DECL_ELF(n) extern "C" const unsigned char _binary_##n##_elf_start[], _binary_##n##_elf_end[]
DECL_ELF(u16_sum); DECL_ELF(ns1_u8);

static const char* kNames[] = {"pt_u16_sum", "pt_u16_reuse", "pt_ns1_u8", "pt_ns1_reuse"};
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}
extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    const uint32_t cap = *count; *count = (device == DEVICE_ID_GAUDI2) ? 4 : 0;
    if (guids && cap >= 4 && *count) {
        for (int i = 0; i < 4; ++i) { std::memset(&guids[i], 0, sizeof(GuidInfo)); std::strcpy(guids[i].name, kNames[i]); }
    }
    return GLUE_SUCCESS;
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
    bool reuse = (!std::strcmp(name, "pt_u16_reuse") || !std::strcmp(name, "pt_ns1_reuse"));
    bool has_sum = (!std::strcmp(name, "pt_u16_sum") || !std::strcmp(name, "pt_u16_reuse"));
    const unsigned char *es = has_sum ? _binary_u16_sum_elf_start : _binary_ns1_u8_elf_start;
    const unsigned char *ee = has_sum ? _binary_u16_sum_elf_end   : _binary_ns1_u8_elf_end;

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
    if (reuse) o0.inputsReusability = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    if (has_sum) {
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
    synGraphHandle graph = nullptr; synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections; std::vector<Binding> bindings; std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0; unsigned group_heads = 1; uint64_t head_strides[8] = {};
    ~Plan() { if (recipe) synRecipeDestroy(recipe); if (graph) synGraphDestroy(graph); for (auto s : sections) synSectionDestroy(s); }
};
static void chk(synStatus st, const char* op) { if (st != synSuccess) { fprintf(stderr, "[PT] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); } }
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
// p_mode: 0=p_sec (non-RMW HBM), 1=aliased in rmw_s at same off, 2=aliased via reshape like vendor softmax!
extern "C" void* build_plan(unsigned queries, unsigned keys, unsigned valid_keys, unsigned v_dim,
                            unsigned group_heads, unsigned tile, unsigned slots,
                            int has_sum, int p_mode, const char* guid, const char* rname) {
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
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        synSectionHandle p_sec = (p_mode == 0) ? mk_sec(*plan, false, false) : nullptr;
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
        if (has_sum) for (unsigned h = 0; h < group_heads; ++h) chk(synNodeCreate(plan->graph, &sum_t[h*tph], &sum_h[h], tph, 1, &axis0, sizeof(axis0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
        std::vector<synTensor> s_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            s_t[i] = mk_t(*plan, "s" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, sl * score_bytes);
            if (p_mode == 0) p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, p_sec, sl * prob_bytes);
            else             p_t[i] = mk_t(*plan, "p" + std::to_string(i), 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, sl * score_bytes);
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


def parse_trace(tdir: Path):
    cfg = json.loads((tdir / "profiler.json").read_text())
    hw = next(p for p in cfg["Plugins"] if p["name"] == "HwTrace")
    bmon = hw["values"]["archProfileUnits"]["gaudi2"]["HMMU"]["DCORE0_HMMU0_CS"]["bmonParams"]["b10"]
    factor = ((bmon["capture_window"]["value"] + 1) / (bmon["bandwidth_window"]["value"] + 1)) * 128.0
    engines = {}; starts = collections.defaultdict(list)
    by_op = collections.defaultdict(list)
    rd = wr = 0.0
    mme_iv, tpc_iv, edma_iv = [], [], []
    for line in (tdir / "native-events.jsonl").open():
        ev = json.loads(line)
        cat = ev.get("category", ""); ph = ev.get("ph", "")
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
            s = starts[key].pop(); e = ev["ts"]
            eng = engines[pid]
            if eng == "MME": mme_iv.append([s, e])
            elif eng == "TPC": tpc_iv.append([s, e])
            elif eng == "EDMA": edma_iv.append([s, e])
            # bucket qk, av, em, memcpy
            low = name.lower()
            if "qk" in low: bk = "MME:qk"
            elif "av" in low: bk = "MME:av"
            elif "em" in low or "pt_" in low: bk = "TPC:em"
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


def run_case(tmp: Path, case_name: str, v_dim: int, has_sum: int, p_mode: int, guid: str, mode: str):
    tdir = tmp / case_name
    tdir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(BMON_TEMPLATE.read_text())
    cfg["GeneralSettings"]["values"]["outdir"]["value"] = str(tdir / "hw")
    cfg["GeneralSettings"]["values"]["session"]["value"] = case_name
    (tdir / "profiler.json").write_text(json.dumps(cfg, indent=2))
    env = os.environ.copy()
    env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(tmp / "libpt.so")
    env["HABANA_PROFILE"] = "1"
    env["HABANA_PROF_CONFIG"] = str(tdir / "profiler.json")
    env["P_DIR"] = str(tmp); env["P_CASE"] = case_name
    env["P_ARGS"] = json.dumps([v_dim, has_sum, p_mode, guid, mode])
    subprocess.run([sys.executable, __file__, "--child"], env=env, check=True)
    parse_trace(tdir)


def main_child():
    import torch, habana_frameworks.torch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from moss_native_profile import NativeProfile
    _init = torch.empty(1, device="hpu")

    tmp = Path(os.environ["P_DIR"])
    case_name = os.environ["P_CASE"]
    v_dim, has_sum, p_mode, guid, mode = json.loads(os.environ["P_ARGS"])
    lib = C.CDLL(str(tmp / "runner.so"))
    lib.build_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_char_p, C.c_char_p]
    lib.build_plan.restype = C.c_void_p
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
    if v_dim == 256:
        pad = torch.zeros((H, K, 128), dtype=torch.bfloat16, device="hpu"); pad[:, :, 0] = 1.0
        vt = torch.cat([v128, torch.ops.hpu.cast_to_fp8_v2(pad, None, False, False, torch.float8_e4m3fn)[0]], dim=-1).contiguous()
    else:
        vt = v128
    ot = torch.empty((H, Q, v_dim), dtype=torch.bfloat16, device="hpu")
    qt = (q_base * ((128.0 if mode == "u16" else 8.0) * math.log2(math.e))).to(torch.bfloat16)

    pl = lib.build_plan(Q, K, Q, v_dim, 6, 480, 2, has_sum, p_mode, guid.encode(), case_name.encode())
    ws_b = max(256, int(lib.r_ws(pl)))
    ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
    _debug_eager_C.join_pending_pipeline_threads()
    ptrs = (C.c_uint64 * 8)(_data_ptr(qt), _data_ptr(k_bf128), _data_ptr(vt), _data_ptr(ot), _data_ptr(sum_buf) if has_sum else 0, 0, 0, 0)
    for _ in range(3): assert lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H) == 0
    torch.hpu.synchronize()
    ts = []
    for _ in range(10):
        t0 = time.perf_counter(); lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H); torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    # Check accuracy on h0, h11, h23
    errs = []
    for hi in (0, 11, 23):
        s_ref = torch.matmul(q_base[hi, :960].float(), k_bf128[hi, :Q].float().T)
        ref = torch.matmul(torch.softmax(s_ref, dim=-1), v_fp8_lin[hi, :Q].float()).cpu()
        oc = ot[hi, :960].cpu().float()
        oa = (oc / sum_buf[hi, :960].cpu().unsqueeze(-1)) if has_sum else (oc[:, :128] / oc[:, 128:129])
        er = 100.0 * float((oa - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt())
        errs.append(f"h{hi}={er:.2f}%")
    print(f"  [{case_name}] ws={ws_b} plain={statistics.median(ts):.3f} ms/L | {' '.join(errs)}", flush=True)
    with NativeProfile(tmp / case_name):
        lib.r_launch(pl, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
    lib.r_destroy(pl)


if __name__ == "__main__":
    if "--child" in sys.argv:
        main_child()
    else:
        tmp = Path(tempfile.mkdtemp(prefix="p1_trace_"))
        try:
            tpc_cc = "/opt/habanalabs/bin/tpc-clang"
            objs = []
            for k, code in [("u16_sum", s8.make_ultra_kernel("u16", False)), ("ns1_u8", s11.make_nosum_1blk_kernel("u8"))]:
                (tmp / f"{k}.c").write_text(code)
                subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
                subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
                objs.append(str(tmp / f"{k}_bin.o"))
            (tmp / "glue.cpp").write_text(GLUE_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "glue.cpp"), *objs, "-o", str(tmp / "libpt.so")], check=True)
            (tmp / "runner.cpp").write_text(RUNNER_CPP)
            subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(tmp / "runner.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(tmp / "runner.so")], check=True)
            for name, vd, hs, pm, guid, md in [
                ("u16_t480_psec",  128, 1, 0, "pt_u16_sum",   "u16"),
                ("ns1_u8_t480_psec", 256, 0, 0, "pt_ns1_u8",  "u8"),
                ("u16_t480_reuse", 128, 1, 1, "pt_u16_reuse", "u16"),
                ("ns1_u8_t480_reuse", 256, 0, 1, "pt_ns1_reuse", "u8"),
            ]:
                run_case(tmp, name, vd, hs, pm, guid, md)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
