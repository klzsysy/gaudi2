"""Phase-2 P1 feasibility screening for MOSS FP8 DiT on Gaudi2:
Part A: 42-layer numerical accuracy of P1-1 (d=128 unnormalized exp-max FP8) and
        P1-2 (FP8 QK^T variants: per-head, per-row Q + per-head K, K-centered).
Part B: Synapse RMW SRAM capacity probe (16/24/32/40 MiB), FP8 QK^T RMW plan speed,
        and custom TPC-C moss_expmax_fp8 kernel speed vs vendor SOFTMAX_HF8_1B.
"""
import ctypes as C
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
import habana_frameworks.torch  # noqa: E402
from habana_frameworks.torch.utils import _debug_eager_C  # noqa: E402
from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr  # noqa: E402

from comfy.cli_args import args as comfy_args  # noqa: E402

comfy_args.disable_dynamic_vram = True
comfy_args.disable_pinned_memory = True
comfy_args.disable_async_offload = True
comfy_args.disable_xformers = True
comfy_args.use_pytorch_cross_attention = True

import comfy.model_management  # noqa: E402
import comfy.sd  # noqa: E402
from comfy.ldm.modules import hpu_attention  # noqa: E402
from comfy.ldm.moss_image import model as moss_mod  # noqa: E402


AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-p0-2026-11-22"))


def fp8_quant(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    q, _ = torch.ops.hpu.cast_to_fp8_v2(x, scale.reciprocal(), False, False, torch.float8_e4m3fn)
    return q


def run_part_a_accuracy():
    print("=== PART A: 42-layer numerical accuracy (P1-1 & P1-2 FP8 QK^T) ===", flush=True)
    wl = json.loads((AUDIT_DIR / "workload.json").read_text())
    snaps = torch.load(AUDIT_DIR / "snapshots.pt", map_location="cpu", weights_only=False)
    model = comfy.sd.load_diffusion_model(wl["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model

    # Capture layer-by-layer test helper via monkeypatching Block._forward_hpu_pre_attn/post?
    # Cleaner: simulate exact attention variants inside a single custom rmw_fp8_attention_prepared wrapper!
    # Wait: pre_attn already applied RMSNorm+RoPE+128^-0.25 to qh[:,:,:128], kh[:,:N,:128], and quantized vh[:,:N,:].
    # So we can inspect q_real = qh[:, :, :128] (BF16), k_real = kh[:, :N, :128] (BF16), v_fp8 = vh[:, :N, :] (FP8)!
    orig_rmw = hpu_attention.rmw_fp8_attention_prepared

    def make_sim_rmw(mode: str):
        def sim_rmw(qh, kh, vh):
            # qh: [24, N, 192 or 128] BF16 (already scaled by 128^-0.25)
            # kh: [24, K_pad, 192 or 128] BF16 (already scaled by 128^-0.25)
            # vh: [24, K_pad, 128] FP8
            H, N, _ = qh.shape
            q = qh[:, :, :128]
            k = kh[:, :N, :128]
            v = vh[:, :N, :]
            if mode == "p0_exact":
                return orig_rmw(qh, kh, vh)

            # Compute QK^T per tile to avoid OOM (tile=1024)
            if mode == "p1_1_bf16qk_expmax":
                q_use, k_use = q, k
                qk_scale = None
            elif mode == "p1_2a_fp8_headQ_headK":
                qs = q.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                ks = k.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                q_use = fp8_quant(q, qs)
                k_use = fp8_quant(k, ks)
                qk_scale = (qs * ks)  # [24, 1, 1]
            elif mode == "p1_2b_fp8_rowQ_headK":
                qs = q.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
                ks = k.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                q_use = fp8_quant(q, qs)
                k_use = fp8_quant(k, ks)
                qk_scale = qs * ks  # [24, N, 1]
            elif mode == "p1_2c_fp8_rowQ_headK_kcenter":
                k_c = (k.float() - k.float().mean(dim=-2, keepdim=True)).to(k.dtype)
                qs = q.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
                ks = k_c.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                q_use = fp8_quant(q, qs)
                k_use = fp8_quant(k_c, ks)
                qk_scale = qs * ks  # [24, N, 1]
            elif mode == "p1_2d_fp8_headQ_headK_kcenter":
                k_c = (k.float() - k.float().mean(dim=-2, keepdim=True)).to(k.dtype)
                qs = q.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                ks = k_c.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                q_use = fp8_quant(q, qs)
                k_use = fp8_quant(k_c, ks)
                qk_scale = qs * ks  # [24, 1, 1]
            else:
                raise ValueError(mode)

            out = torch.empty((H, N, 128), dtype=torch.bfloat16, device=q.device)
            v_bf = v.to(torch.bfloat16)
            tile = 512
            for s0 in range(0, N, tile):
                s1 = min(N, s0 + tile)
                if qk_scale is None:
                    scores = torch.bmm(q_use[:, s0:s1, :], k_use.transpose(1, 2)).float()
                else:
                    # Simulate FP8xFP8->BF16 GEMM (exact Gaudi2 MME semantics) then multiply scale
                    # fp8_gemm_v2 is 2D, so loop heads or cast_from_fp8 to bf16 (exact for E4M3 values!)
                    scores_raw = torch.bmm(q_use[:, s0:s1, :].to(torch.bfloat16), k_use.to(torch.bfloat16).transpose(1, 2))
                    sc = qk_scale[:, s0:s1, :] if qk_scale.shape[1] > 1 else qk_scale
                    scores = scores_raw.float() * sc
                m = scores.amax(dim=-1, keepdim=True)
                e = torch.exp(scores - m)
                inv_sum = 1.0 / (240.0 * e.sum(dim=-1, keepdim=True))
                # Quantize 240 * exp(S - m) to FP8 E4M3 (exact hardware unnormalized exp-max semantics!)
                p_fp8, _ = torch.ops.hpu.cast_to_fp8_v2((e * 240.0).to(torch.bfloat16), None, False, False, torch.float8_e4m3fn)
                o_raw = torch.bmm(p_fp8.to(torch.bfloat16), v_bf)
                # P0's post_attn multiplies by out_scales (= vmax/240/128), so multiply by 128.0 * inv_sum here
                # to match RMW_FP8_1B's exact output scale convention (where RMW_FP8_1B had sout=128.0)!
                out[:, s0:s1, :] = (o_raw.float() * (128.0 * inv_sum)).to(torch.bfloat16)
            return out
        return sim_rmw

    modes = [
        "p0_exact",
        "p1_1_bf16qk_expmax",
        "p1_2a_fp8_headQ_headK",
        "p1_2b_fp8_rowQ_headK",
        "p1_2c_fp8_rowQ_headK_kcenter",
        "p1_2d_fp8_headQ_headK_kcenter",
    ]
    with torch.inference_mode():
        for tag in ("pos", "neg"):
            snap = snaps[tag]
            x_h = snap["x"].to("hpu")
            ts_h = snap["timestep"].to("hpu")
            ctx_h = snap["context"].to("hpu")
            pc_h = snap["prepared_context"].to("hpu")
            pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"), pe_cs=snap["prepared_rope"]["pe_cs"].to("hpu"))
            y_bf = dm._forward(x_h, ts_h, ctx_h, transformer_options={"fp8_attention": False}, prepared_context=pc_h, prepared_rope=pr_h).cpu().float()
            print(f"\n--- Tag={tag} (N={x_h.shape[2]*x_h.shape[3]+ctx_h.shape[1]}) vs BF16 SDPA ---", flush=True)
            for mode in modes:
                hpu_attention.rmw_fp8_attention_prepared = make_sim_rmw(mode)
                y = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h).cpu().float()
                diff = y - y_bf
                rrmse = 100.0 * float(diff.pow(2).mean().sqrt() / y_bf.pow(2).mean().sqrt())
                cos = float(torch.nn.functional.cosine_similarity(y.flatten(), y_bf.flatten(), dim=0))
                mae = float(diff.abs().mean())
                print(f"  {mode:32s}: RRMSE={rrmse:6.3f}%  cos={cos:.6f}  MAE={mae:.5f}  max={y.abs().max():.3f}", flush=True)
            hpu_attention.rmw_fp8_attention_prepared = orig_rmw

    del model
    comfy.model_management.soft_empty_cache()


RMW_PROBE_CPP = r"""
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

struct Binding { std::string name; unsigned buffer; uint64_t offset; uint64_t id = 0; unsigned dims; uint64_t sizes[3]; };
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> sections;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t workspace = 0;
    unsigned group_heads = 1;
    uint64_t head_strides[7] = {};
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};

static void chk(synStatus st, const char* op) {
    if (st != synSuccess) {
        fprintf(stderr, "[RMW_PROBE] %s failed: %d\n", op, int(st));
        throw std::runtime_error(op);
    }
}
static synSectionHandle mk_sec(Plan& p, bool persistent, bool rmw) {
    synSectionHandle s = nullptr;
    chk(synSectionCreate(&s, 0, p.graph), "sec");
    p.sections.push_back(s);
    chk(synSectionSetPersistent(s, persistent), "pers");
    if (rmw) chk(synSectionSetRMW(s, true), "rmw");
    return s;
}
static synTensor mk_t(Plan& p, const std::string& name, unsigned dims, uint64_t s0, uint64_t s1, uint64_t s2,
                      synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensor t = nullptr;
    chk(synTensorHandleCreate(&t, p.graph, DATA_TENSOR, name.c_str()), "t");
    synTensorGeometry g{}; g.dims = dims; g.sizes[0] = s0; g.sizes[1] = s1; g.sizes[2] = s2;
    chk(synTensorSetGeometry(t, &g, synGeometryMaxSizes), "geom");
    chk(synTensorSetDeviceDataType(t, dt), "dt");
    if (sec) chk(synTensorAssignToSection(t, sec, off), "assign");
    return t;
}
static synTensor mk_p(Plan& p, const std::string& name, unsigned buf, uint64_t off, unsigned dims,
                      uint64_t s0, uint64_t s1, uint64_t s2, synDataType dt, synSectionHandle sec) {
    auto t = mk_t(p, name, dims, s0, s1, s2, dt, sec, off);
    p.bindings.push_back({name, buf, off, 0, dims, {s0, s1, s2}});
    return t;
}

// mode_flags:
//   bit 0: qk_fp8 (0=bf16 QK, 1=fp8 QK)
//   bit 1: sm_2b  (0=SOFTMAX_HF8_1B, 1=SOFTMAX_HF8_2B)
//   bit 2: non_overlap_sp (0=s & p alias at off, 1=p at off+score_bytes)
extern "C" void* build_probe_plan(unsigned queries, unsigned keys, unsigned qk_dim,
                                  unsigned group_heads, unsigned tile, unsigned slots,
                                  unsigned mode_flags, const char* rname) {
    try {
        bool qk_fp8 = (mode_flags & 1) != 0;
        bool sm_2b = (mode_flags & 2) != 0;
        bool non_ov = (mode_flags & 4) != 0;
        synDataType qk_dt = qk_fp8 ? syn_type_fp8_143 : syn_type_bf16;
        uint64_t qk_elem = qk_fp8 ? 1 : 2;
        uint64_t score_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t prob_bytes  = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t slot_stride = non_ov ? (score_bytes + prob_bytes) : score_bytes;

        auto plan = std::make_unique<Plan>();
        plan->group_heads = group_heads;
        plan->head_strides[0] = (uint64_t)queries * qk_dim * qk_elem;
        plan->head_strides[1] = (uint64_t)keys * qk_dim * qk_elem;
        plan->head_strides[2] = (uint64_t)keys * 128 * 1;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = 0;
        plan->head_strides[5] = 0;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_sec = mk_sec(*plan, false, true);

        unsigned tiles_per_head = (queries + tile - 1) / tile;
        unsigned nops = group_heads * tiles_per_head;
        unsigned axis1 = 1;

        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, qk_dim, queries * group_heads, 1, qk_dt, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, qk_dim, keys * group_heads, 1, qk_dt, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, 128, keys * group_heads, 1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        synTensor sin_t = mk_p(*plan, "sin", 4, 0, 1, 1, 1, 1, syn_type_float, io[4]);
        synTensor sout_t = mk_p(*plan, "sout", 5, 0, 1, 1, 1, 1, syn_type_float, io[5]);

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
        std::vector<synTensor> q_t(nops), o_t(nops);
        std::vector<unsigned> op_h(nops), op_r(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < group_heads; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                q_t[op] = mk_t(*plan, "q" + std::to_string(op), 2, qk_dim, rows, 1, qk_dt, nullptr, 0);
                o_t[op] = mk_t(*plan, "o" + std::to_string(op), 2, 128, rows, 1, syn_type_bf16, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");

        std::vector<synTensor> s_t(nops), sv_t(nops), pv_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            uint64_t off = (i % slots) * slot_stride;
            uint64_t poff = non_ov ? (off + score_bytes) : off;
            std::string suf = std::to_string(i);
            s_t[i] = mk_t(*plan, "s" + suf, 2, keys, op_r[i], 1, syn_type_bf16, rmw_sec, off);
            sv_t[i] = mk_t(*plan, "sv" + suf, 3, keys, op_r[i], 1, syn_type_bf16, nullptr, 0);
            pv_t[i] = mk_t(*plan, "pv" + suf, 3, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
            p_t[i] = mk_t(*plan, "p" + suf, 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_sec, poff);
        }
        synGEMMParams qk_p(false, true), av_p(false, false);
        ns_Softmax::ParamsV8 sm_p{};
        sm_p.dim = 0; sm_p.dataTypeSize = DATA_32BIT; sm_p.validCountAxis = -1;
        sm_p.mode = sm_2b ? SOFTMAX_HF8_2B : SOFTMAX_HF8_1B;

        std::vector<synNodeId> qk_id(nops), sm_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            std::string suf = std::to_string(i);
            synTensor in[] = {q_t[i], k_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + suf).c_str(), &qk_id[i], nullptr, nullptr), "qk");
            chk(synNodeCreate(plan->graph, &s_t[i], &sv_t[i], 1, 1, nullptr, 0, "reshape", ("r1_" + suf).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string suf = std::to_string(i);
            synTensor in[] = {sv_t[i], sin_t, sout_t};
            chk(synNodeCreateWithId(plan->graph, in, &pv_t[i], 3, 1, &sm_p, sizeof(sm_p), "softmax_fwd_hf8", ("sm" + suf).c_str(), &sm_id[i], nullptr, nullptr), "sm");
            chk(synNodeCreate(plan->graph, &pv_t[i], &p_t[i], 1, 1, nullptr, 0, "reshape", ("r2_" + suf).c_str(), nullptr, nullptr), "r2");
            synTensor ain[] = {p_t[i], v_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &o_t[i], 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + suf).c_str(), &av_id[i], nullptr, nullptr), "av");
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
        chk(synGraphCompile(&plan->recipe, plan->graph, rname, nullptr), "compile");
        chk(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> names;
        std::vector<uint64_t> ids(plan->bindings.size());
        for (auto& b : plan->bindings) names.push_back(b.name.c_str());
        chk(synTensorRetrieveIds(plan->recipe, names.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(plan->bindings.size());
        for (size_t i = 0; i < plan->bindings.size(); ++i) {
            plan->bindings[i].id = ids[i];
            synLaunchTensorInfo info{}; info.tensorName = plan->bindings[i].name.c_str(); info.tensorId = ids[i]; info.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) info.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = info;
        }
        return plan.release();
    } catch (...) {
        return nullptr;
    }
}
extern "C" uint64_t probe_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int probe_launch(void* h, void* st, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h);
    auto* info = p.launch_info.data();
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
extern "C" void probe_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def run_part_b_rmw_matrix():
    print("\n=== PART B: RMW SRAM Capacity, BF16 d=128 vs FP8 d=128, 1B vs 2B ===", flush=True)
    tmp = Path(tempfile.mkdtemp(prefix="p1_rmw_probe_"))
    cpp = tmp / "probe.cpp"
    so = tmp / "probe.so"
    cpp.write_text(RMW_PROBE_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_probe_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p]
    lib.build_probe_plan.restype = C.c_void_p
    lib.probe_ws.argtypes = [C.c_void_p]; lib.probe_ws.restype = C.c_uint64
    lib.probe_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.probe_launch.restype = C.c_int
    lib.probe_destroy.argtypes = [C.c_void_p]; lib.probe_destroy.restype = None

    Q, K, H = 8506, 8576, 24
    sin = torch.tensor([1.0], dtype=torch.float32, device="hpu")
    sout = torch.tensor([128.0], dtype=torch.float32, device="hpu")
    v_fp8 = torch.zeros((H, K, 128), dtype=torch.float8_e4m3fn, device="hpu")
    out = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    q_bf192 = torch.randn((H, Q, 192), dtype=torch.bfloat16, device="hpu") * 0.1
    k_bf192 = torch.randn((H, K, 192), dtype=torch.bfloat16, device="hpu") * 0.1
    q_bf128 = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.1
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.1
    q_fp8 = torch.ops.hpu.cast_to_fp8_v2(q_bf128, None, False, False, torch.float8_e4m3fn)[0]
    k_fp8 = torch.ops.hpu.cast_to_fp8_v2(k_bf128, None, False, False, torch.float8_e4m3fn)[0]

    configs = [
        ("P0_bf16_d192_1B_t480_g4",  192, 4, 480, 2, 0, q_bf192, k_bf192),
        ("bf16_d128_1B_t480_g4",     128, 4, 480, 2, 0, q_bf128, k_bf128),
        ("bf16_d128_2B_t480_g4",     128, 4, 480, 2, 2, q_bf128, k_bf128),
        ("fp8_d128_1B_t480_g4",      128, 4, 480, 2, 1, q_fp8,   k_fp8),
        ("fp8_d128_2B_t480_g4",      128, 4, 480, 2, 3, q_fp8,   k_fp8),
        # Probe >16 MiB SRAM (tile=640 -> 22 MiB, tile=960 -> 33 MiB, tile=1088 -> 37 MiB)
        ("fp8_d128_1B_t640_g4",      128, 4, 640, 2, 1, q_fp8,   k_fp8),
        ("fp8_d128_1B_t960_g4",      128, 4, 960, 2, 1, q_fp8,   k_fp8),
        ("fp8_d128_1B_t1088_g4",     128, 4, 1088, 2, 1, q_fp8,  k_fp8),
        ("fp8_d128_1B_t480_g8",      128, 8, 480, 2, 1, q_fp8,   k_fp8),
        ("fp8_d128_1B_t960_g8",      128, 8, 960, 2, 1, q_fp8,   k_fp8),
        ("fp8_d128_1B_t320_nov_g4",  128, 4, 320, 2, 5, q_fp8,   k_fp8),
        ("fp8_d128_1B_t640_nov_g4",  128, 4, 640, 2, 5, q_fp8,   k_fp8),
        ("bf16_d128_1B_t960_g4",     128, 4, 960, 2, 0, q_bf128, k_bf128),
    ]
    for name, d, gh, tile, slots, flags, qt, kt in configs:
        sram_mb = slots * (K * tile * (3 if (flags & 4) else 2)) / (1024 * 1024)
        plan = lib.build_probe_plan(Q, K, d, gh, tile, slots, flags, name.encode())
        if not plan:
            print(f"  {name:28s} (SRAM={sram_mb:5.1f}MiB): COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.probe_ws(plan)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(qt), _data_ptr(kt), _data_ptr(v_fp8), _data_ptr(out), _data_ptr(sin), _data_ptr(sout))
        st = lib.probe_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        if st != 0:
            print(f"  {name:28s} (SRAM={sram_mb:5.1f}MiB ws={ws_b}): LAUNCH FAILED st={st}", flush=True)
            lib.probe_destroy(plan)
            continue
        for _ in range(3):
            lib.probe_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.probe_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:28s} (SRAM={sram_mb:5.1f}MiB ws={ws_b:8d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms)", flush=True)
        lib.probe_destroy(plan)

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_part_a_accuracy()
    run_part_b_rmw_matrix()
