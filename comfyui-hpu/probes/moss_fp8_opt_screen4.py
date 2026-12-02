#!/usr/bin/env python3
"""Screen 4: Test 128-aligned RMW 1B padding tricks for arbitrary non-128-aligned N (8506, 8629):
  A) SOFTMAX_HF8_1B | FUSED_ADD with 1D [pad_keys] mask (0 for <N, -1e4 for >=N)
  B) SOFTMAX_HF8_1B with validCountAxis=0 and scalar valid_count=N
  C) Zero-extra-op algebraic Q_aug/K_aug trick: head_dim = D_pad (129, 130, 132, 136, 144, 160),
     Q_aug[:, 128]=1.0, K_aug[:N, 128]=0.0, K_aug[N:, 128]=-1e4, V[N:]=0 -> BIT-EXACT softmax on pad_keys!
Also check per-kernel tpc-clang warnings and situ_bf16 without rcp LUT.
"""
import ctypes as C
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
import torch

OUT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen4"))
CAP_PATH = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/opt-moss-fp8-2026-11-22/screen1/captures.pt"))

RMW4_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.hpp>
#include <perf_lib_layer_params.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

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
    uint64_t head_strides[8] = {};
    unsigned group_heads = 1;
    uint64_t workspace = 0;
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};
static std::string g_err;
extern "C" const char* last_err() { return g_err.c_str(); }
static void check(synStatus st, const char* what) {
    if (st != synSuccess) throw std::runtime_error(std::string(what) + "=" + std::to_string(st));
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
    check(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, nm.c_str()), ("t:" + nm).c_str());
    synTensorGeometry g{};
    g.dims = dims; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    check(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "geom");
    check(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) check(synTensorAssignToSection(t, sec, off), "assign");
    return t;
}
static synTensor mk_p(Plan& p, const std::string& nm, int buf, uint64_t off, unsigned dims,
                      uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mk_t(p, nm, dims, s0, s1, s2, dt, sec, off);
    Binding b{}; b.name = nm; b.buffer = buf; b.offset = off; b.dims = dims;
    b.sizes[0] = s0; b.sizes[1] = s1; b.sizes[2] = s2;
    p.bindings.push_back(b);
    return t;
}

// variant:
//   0 = standard 1B with arbitrary qk_dim (128, 129, 130, 132, 136, 144, 160), v_dim=128
//   1 = 1B | FUSED_ADD (extra input 6 = mask [keys, 1, 1] bf16, order: scores, mask, sin, sout)
//   2 = 1B | FUSED_ADD (order: scores, sin, sout, mask)
//   3 = 1B with validCountAxis=0 (extra input 6 = valid_count [1] i32, order: scores, vc, sin, sout)
//   4 = 1B with validCountAxis=0 (order: scores, sin, sout, vc)
extern "C" void* build_plan(unsigned queries, unsigned keys, unsigned qk_dim, unsigned q_stride_rows,
                            unsigned gh, unsigned tile, unsigned slots, int variant, const char* rname) {
    g_err.clear();
    try {
        const uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        if (slots * score_bytes > 16ULL * 1024ULL * 1024ULL) throw std::runtime_error("rmw>16M");
        auto plan = std::make_unique<Plan>();
        plan->group_heads = gh;
        plan->head_strides[0] = (uint64_t)q_stride_rows * qk_dim * 2;
        plan->head_strides[1] = (uint64_t)keys * qk_dim * 2;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = 0;
        plan->head_strides[5] = 0;
        plan->head_strides[6] = 0;

        check(synGraphCreate(&plan->graph, synDeviceGaudi2), "graph");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 7; ++i) io.push_back(mk_sec(*plan, true, false));
        auto rmw_sec = mk_sec(*plan, false, true);

        unsigned tph = (queries + tile - 1) / tile;
        unsigned nops = gh * tph;
        unsigned ax1 = 1;

        std::vector<synTensor> qh_in(gh);
        for (unsigned h = 0; h < gh; ++h) {
            qh_in[h] = mk_p(*plan, "q" + std::to_string(h), 0, (uint64_t)h * plan->head_strides[0],
                            2, qk_dim, queries, 1, syn_type_bf16, io[0]);
        }
        auto kf = mk_p(*plan, "k", 1, 0, 2, qk_dim, keys * gh, 1, syn_type_bf16, io[1]);
        auto vf = mk_p(*plan, "v", 2, 0, 2, 128, keys * gh, 1, syn_type_fp8_143, io[2]);
        auto of = mk_p(*plan, "o", 3, 0, 2, 128, queries * gh, 1, syn_type_bf16, io[3]);
        auto sin_t = mk_p(*plan, "sin", 4, 0, 1, 1, 1, 1, syn_type_float, io[4]);
        auto sout_t = mk_p(*plan, "sout", 5, 0, 1, 1, 1, 1, syn_type_float, io[5]);
        synTensor extra_t = nullptr;
        if (variant == 1 || variant == 2) {
            extra_t = mk_p(*plan, "mask", 6, 0, 3, keys, 1, 1, syn_type_bf16, io[6]);
        }

        std::vector<synTensor> kh(gh), vh(gh);
        if (gh == 1) { kh[0] = kf; vh[0] = vf; }
        else {
            for (unsigned h = 0; h < gh; ++h) {
                kh[h] = mk_t(*plan, "k" + std::to_string(h), 2, qk_dim, keys, 1, syn_type_bf16, nullptr, 0);
                vh[h] = mk_t(*plan, "v" + std::to_string(h), 2, 128, keys, 1, syn_type_fp8_143, nullptr, 0);
            }
            check(synNodeCreate(plan->graph, &kf, kh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sk", nullptr, nullptr), "sk");
            check(synNodeCreate(plan->graph, &vf, vh.data(), 1, gh, &ax1, sizeof(ax1), "split", "sv", nullptr, nullptr), "sv");
        }
        std::vector<synTensor> qt(nops), ot(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h) {
            std::vector<synTensor> hqt;
            for (unsigned st = 0; st < queries; st += tile, ++op) {
                unsigned rows = std::min(tile, queries - st);
                qt[op] = mk_t(*plan, "qt" + std::to_string(op), 2, qk_dim, rows, 1, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                oh[op] = h; orows[op] = rows;
                hqt.push_back(qt[op]);
            }
            check(synNodeCreate(plan->graph, &qh_in[h], hqt.data(), 1, hqt.size(), &ax1, sizeof(ax1), "split", ("sq" + std::to_string(h)).c_str(), nullptr, nullptr), "sq");
        }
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
        sm.dim = 0; sm.dataTypeSize = DATA_32BIT;
        sm.validCountAxis = (variant == 3 || variant == 4) ? 0 : -1;
        sm.mode = static_cast<SoftmaxMode_t>(SOFTMAX_HF8_1B | ((variant == 1 || variant == 2) ? FUSED_ADD : 0));

        std::vector<synNodeId> qid(nops), sid(nops), pid(nops);
        auto emit_qk = [&](unsigned i) {
            std::string s = std::to_string(i);
            synTensor in[] = {qt[i], kh[oh[i]]};
            check(synNodeCreateWithId(plan->graph, in, &st[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + s).c_str(), &qid[i], nullptr, nullptr), "qk");
            check(synNodeCreate(plan->graph, &st[i], &svt[i], 1, 1, nullptr, 0, "reshape", ("r1_" + s).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string s = std::to_string(i);
            std::vector<synTensor> sinp;
            if (variant == 0) sinp = {svt[i], sin_t, sout_t};
            else if (variant == 1 || variant == 3) sinp = {svt[i], extra_t, sin_t, sout_t};
            else sinp = {svt[i], sin_t, sout_t, extra_t};
            check(synNodeCreateWithId(plan->graph, sinp.data(), &pvt[i], sinp.size(), 1, &sm, sizeof(sm), "softmax_fwd_hf8", ("sm" + s).c_str(), &sid[i], nullptr, nullptr), "sm");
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


def rrmse(a, b):
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cpp = OUT_DIR / "rmw4.cpp"
    so = OUT_DIR / "librmw4.so"
    cpp.write_text(RMW4_CPP)
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC",
        "-I/usr/include/habanalabs", str(cpp),
        "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so),
    ], check=True)
    if os.environ.get("BUILD_ONLY") == "1":
        print("BUILD OK!")
        return

    import habana_frameworks.torch as htorch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    def addr(t):
        return _data_ptr(t) + t.storage_offset() * t.element_size()

    rmw = C.CDLL(str(so))
    rmw.last_err.restype = C.c_char_p
    rmw.build_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_char_p]
    rmw.build_plan.restype = C.c_void_p
    rmw.plan_ws.argtypes = [C.c_void_p]
    rmw.plan_ws.restype = C.c_uint64
    rmw.launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw.launch_plan.restype = C.c_int
    rmw.destroy_plan.argtypes = [C.c_void_p]

    caps = torch.load(CAP_PATH, map_location="cpu", weights_only=False)
    dev = torch.device("hpu")
    ws = torch.empty(16384, dtype=torch.uint8, device=dev)
    sin_t = torch.tensor([1.0], dtype=torch.float32, device=dev)
    sout_t = torch.tensor([128.0], dtype=torch.float32, device=dev)
    q_sc = 128 ** -0.25

    results = {}
    for tag in ["pos_L20", "neg_L20"]:
        c = caps[tag]
        N = int(c["N"])
        K_pad = ((N + 127) // 128) * 128
        Q_stride = ((N + 63) // 64) * 64
        rows_idx = c["rows_idx"]
        fp64_sample = c["fp64_sample"][0].float()
        cur_ref = c["attn_ref"][0].float()

        q_h = (c["q_flat"][0].view(N, 24, 128).transpose(0, 1).to(dev) * q_sc).contiguous()
        k_h = (c["k_flat"][0].view(N, 24, 128).transpose(0, 1).to(dev) * q_sc).contiguous()
        v_h = c["v_flat"][0].view(N, 24, 128).transpose(0, 1).to(dev).contiguous()
        vmax = v_h.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
        vq = torch.ops.hpu.cast_to_fp8_v2(v_h, vmax.reciprocal(), False, False, torch.float8_e4m3fn)[0].contiguous()
        vq_pad = torch.zeros((24, K_pad, 128), dtype=torch.float8_e4m3fn, device=dev)
        vq_pad[:, :N, :].copy_(vq)
        out_sc = (vmax.reshape(24, 1, 1) / 128.0).cpu()

        mask_t = torch.zeros((1, 1, K_pad), dtype=torch.bfloat16, device=dev)
        mask_t[:, :, N:] = -10000.0
        vc_t = torch.tensor([N], dtype=torch.int32, device=dev)

        tests = [
            ("unaligned_128", N, 128, N, 480, 0),
            ("pad_fused_add_ord2", K_pad, 128, N, 480, 2),
            ("pad_qaug_d130", K_pad, 130, Q_stride, 480, 0),
            ("pad_qaug_d132", K_pad, 132, Q_stride, 480, 0),
            ("pad_qaug_d136", K_pad, 136, Q_stride, 480, 0),
            ("pad_qaug_d144", K_pad, 144, Q_stride, 480, 0),
            ("pad_qaug_d160", K_pad, 160, Q_stride, 480, 0),
            ("pad_qaug_d192", K_pad, 192, Q_stride, 480, 0),
        ]
        if tag == "neg_L20":
            tests = [
                ("unaligned_128", N, 128, N, 480, 0),
                ("pad_fused_add_ord2", K_pad, 128, N, 480, 2),
                ("pad_qaug_d132", K_pad, 132, Q_stride, 480, 0),
                ("pad_qaug_d136", K_pad, 136, Q_stride, 480, 0),
                ("pad_qaug_d144", K_pad, 144, Q_stride, 480, 0),
                ("pad_qaug_d192", K_pad, 192, Q_stride, 480, 0),
            ]

        print(f"\n=== {tag} (N={N}, K_pad={K_pad}, Q_stride={Q_stride}) ===", flush=True)
        for nm, kl, qkd, qst, tile, var in tests:
            while tile > 64 and 2 * (((kl * tile * 2) + 255) & ~255) > 16 * 1024 * 1024:
                tile -= 8
            t0 = time.perf_counter()
            pl = rmw.build_plan(N, kl, qkd, qst, 4, tile, 2, var, f"{tag}_{nm}".encode())
            ct = time.perf_counter() - t0
            if not pl:
                print(f"  {nm:20s}: COMPILE FAIL ({rmw.last_err().decode()})", flush=True)
                continue
            pws = int(rmw.plan_ws(pl))
            if qkd == 128:
                q_in = q_h
                if kl == N:
                    k_in, v_in = k_h, vq
                else:
                    k_in = torch.zeros((24, kl, 128), dtype=torch.bfloat16, device=dev)
                    k_in[:, :N, :].copy_(k_h)
                    v_in = vq_pad
            else:
                q_in = torch.zeros((24, qst, qkd), dtype=torch.bfloat16, device=dev)
                q_in[:, :N, :128].copy_(q_h)
                q_in[:, :N, 128] = 1.0
                k_in = torch.zeros((24, kl, qkd), dtype=torch.bfloat16, device=dev)
                k_in[:, :N, :128].copy_(k_h)
                k_in[:, N:, 128] = -1000.0
                v_in = vq_pad
            o_buf = torch.empty((24, N, 128), dtype=torch.bfloat16, device=dev)
            ex = mask_t if var in (1, 2) else vc_t
            def run():
                _debug_eager_C.join_pending_pipeline_threads()
                ptrs = (C.c_uint64 * 7)(addr(q_in), addr(k_in), addr(v_in), addr(o_buf), addr(sin_t), addr(sout_t), addr(ex))
                st = rmw.launch_plan(pl, _compute_stream(), ptrs, addr(ws), 24)
                assert st == 0, f"st={st}"
                return o_buf
            o_out, ms = bench(run)
            out_flat = (o_out.cpu().float() * out_sc).transpose(0, 1).reshape(N, 3072)
            e64 = rrmse(out_flat[rows_idx], fp64_sample)
            ecur = rrmse(out_flat, cur_ref)
            rec = dict(ms=round(ms, 4), x42_ms=round(ms * 42, 1), ws=pws, tile=tile, compile_s=round(ct, 2),
                       vs_fp64_pct=round(e64 * 100, 4), vs_cur_pct=round(ecur * 100, 4))
            results[f"{tag}:{nm}"] = rec
            print(f"  {nm:20s}: {ms:.4f} ms (x42={ms*42:5.1f} ms) ws={pws:3d}B t={tile} | vs_fp64={e64*100:.4f}% vs_cur={ecur*100:.4f}%", flush=True)
            rmw.destroy_plan(pl)

    (OUT_DIR / "screen4-report.json").write_text(json.dumps(results, indent=2))
    print("\nSaved screen4-report.json", flush=True)


if __name__ == "__main__":
    main()
