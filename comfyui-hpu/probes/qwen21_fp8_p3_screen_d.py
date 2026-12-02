"""Phase-3 Screen D: Test S+P both in 16MiB RMW SRAM, em->qk dep fix, slots=3, 256-aligned k_pad, and real-snapshot accuracy."""
import ctypes as C
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["PT_HPU_LAZY_MODE"] = "0"
COMFY_ROOT = Path(os.path.expanduser("~/ComfyUI-Gaudi"))
sys.path.insert(0, str(COMFY_ROOT))
SCRATCH = Path("/tmp/qwen21_fp8_p3_screen_d")
SCRATCH.mkdir(parents=True, exist_ok=True)

RMW_D_CPP = r"""
#include <synapse_api.h>
#include <synapse_common_types.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct Binding { std::string name; int buffer; uint64_t offset; unsigned dims; uint64_t sizes[4]; uint64_t id; };
struct Plan {
    synGraphHandle graph = nullptr;
    synRecipeHandle recipe = nullptr;
    std::vector<synSectionHandle> secs;
    std::vector<synTensor> tensors;
    std::vector<Binding> bindings;
    std::vector<synLaunchTensorInfo> launch_info;
    uint64_t head_strides[6] = {};
    uint64_t workspace = 0;
    unsigned gh = 1;
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        for (auto t : tensors) synTensorDestroy(t);
        for (auto s : secs) synSectionDestroy(s);
        if (graph) synGraphDestroy(graph);
    }
};
static void chk(synStatus s, const char* w) { if (s != synSuccess) throw std::runtime_error(std::string(w) + "=" + std::to_string(s)); }
static synSectionHandle mk_sec(Plan& p, bool pers, bool rmw) {
    synSectionHandle s = nullptr;
    chk(synSectionCreate(&s, 0, p.graph), "sec");
    chk(synSectionSetPersistent(s, pers), "pers");
    chk(synSectionSetRMW(s, rmw), "rmw");
    p.secs.push_back(s); return s;
}
static synTensor mk_t(Plan& p, const std::string& nm, unsigned dims, uint64_t d0, uint64_t d1,
                      synDataType dt, synSectionHandle sec, uint64_t off) {
    synTensorDescriptor desc{}; desc.m_dataType = dt; desc.m_dims = dims;
    desc.m_sizes[0] = d0; desc.m_sizes[1] = d1; desc.m_name = nm.c_str();
    synTensor t = nullptr; chk(synTensorCreate(&t, &desc, sec, off), "t");
    p.tensors.push_back(t); return t;
}
static synTensor mk_p(Plan& p, const std::string& nm, int buf, uint64_t off, unsigned dims,
                      uint64_t d0, uint64_t d1, synDataType dt, synSectionHandle sec) {
    synTensor t = mk_t(p, nm, dims, d0, d1, dt, sec, off);
    p.bindings.push_back({nm, buf, off, dims, {d0, d1, 1, 1}, 0}); return t;
}

// p_mode: 0 = p_secs HBM + av->qk dep (baseline);
//         1 = p_secs HBM + em->qk & av->em dep;
//         2 = S+P BOTH inside single <=16MiB rmw_s (ZERO HBM for P!);
//         3 = p_secs HBM + NO qk_before_av (free MME scheduling!)
extern "C" void* build_d_plan(
    const char* exp_guid, int p_mode,
    unsigned queries, unsigned keys, unsigned k_stride, unsigned valid_keys,
    unsigned gh, unsigned tile, unsigned slots, unsigned p_slots, const char* rname) {
    try {
        uint64_t s_bytes = ((uint64_t)keys * tile * 2 + 255ULL) & ~255ULL;
        uint64_t p_bytes = ((uint64_t)keys * tile * 1 + 255ULL) & ~255ULL;
        uint64_t total_rmw = (p_mode == 2) ? (slots * s_bytes + p_slots * p_bytes) : (slots * s_bytes);
        if (total_rmw > 16ULL * 1024ULL * 1024ULL) {
            fprintf(stderr, "RMW overflow: %llu > 16MiB\n", (unsigned long long)total_rmw);
            return nullptr;
        }
        uint64_t k_hs = (uint64_t)k_stride * 128ULL * 2ULL;
        uint64_t v_hs = (uint64_t)k_stride * 128ULL * 1ULL;
        uint64_t stat_s = ((uint64_t)queries * 4 + 127ULL) & ~127ULL;

        auto plan = std::make_unique<Plan>();
        plan->gh = gh;
        plan->head_strides[0] = (uint64_t)queries * 128 * 2;
        plan->head_strides[1] = k_hs;
        plan->head_strides[2] = v_hs;
        plan->head_strides[3] = (uint64_t)queries * 128 * 2;
        plan->head_strides[4] = stat_s;
        plan->head_strides[5] = stat_s;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        for (int i = 0; i < 6; ++i) io.push_back(mk_sec(*plan, true, false));
        synSectionHandle rmw_s = mk_sec(*plan, false, true);
        std::vector<synSectionHandle> p_secs;
        if (p_mode != 2) {
            for (unsigned k = 0; k < p_slots; ++k) p_secs.push_back(mk_sec(*plan, false, false));
        }

        unsigned tph = (queries + tile - 1) / tile, nops = gh * tph;
        unsigned ax1 = 1, ax0 = 0;
        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, 128, queries * gh, syn_type_bf16, io[0]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * gh, syn_type_bf16, io[3]);

        std::vector<synTensor> kh(gh), vh(gh), sh(gh), mh(gh);
        for (unsigned h = 0; h < gh; ++h) {
            kh[h] = mk_p(*plan, "k" + std::to_string(h), 1, h * k_hs, 2, 128, keys, syn_type_bf16, io[1]);
            vh[h] = mk_p(*plan, "v" + std::to_string(h), 2, h * v_hs, 2, 128, keys, syn_type_fp8_143, io[2]);
            sh[h] = mk_p(*plan, "s" + std::to_string(h), 4, h * stat_s, 1, queries, 1, syn_type_float, io[4]);
            mh[h] = mk_p(*plan, "m" + std::to_string(h), 5, h * stat_s, 1, queries, 1, syn_type_float, io[5]);
        }

        std::vector<synTensor> qt(nops), ot(nops), st(nops), mt(nops);
        std::vector<unsigned> oh(nops), orows(nops);
        unsigned op = 0;
        for (unsigned h = 0; h < gh; ++h) {
            for (unsigned start = 0; start < queries; start += tile, ++op) {
                unsigned rows = std::min(tile, queries - start);
                std::string sf = std::to_string(op);
                qt[op] = mk_t(*plan, "qt" + sf, 2, 128, rows, syn_type_bf16, nullptr, 0);
                ot[op] = mk_t(*plan, "ot" + sf, 2, 128, rows, syn_type_bf16, nullptr, 0);
                st[op] = (tph == 1) ? sh[h] : mk_t(*plan, "st" + sf, 1, rows, 1, syn_type_float, nullptr, 0);
                mt[op] = (tph == 1) ? mh[h] : mk_t(*plan, "mt" + sf, 1, rows, 1, syn_type_float, nullptr, 0);
                oh[op] = h; orows[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, qt.data(), 1, nops, &ax1, sizeof(ax1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, ot.data(), &o_full, nops, 1, &ax1, sizeof(ax1), "concat", "co", nullptr, nullptr), "co");
        if (tph > 1) {
            for (unsigned h = 0; h < gh; ++h) {
                chk(synNodeCreate(plan->graph, &st[h * tph], &sh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cs" + std::to_string(h)).c_str(), nullptr, nullptr), "cs");
                chk(synNodeCreate(plan->graph, &mt[h * tph], &mh[h], tph, 1, &ax0, sizeof(ax0), "concat", ("cm" + std::to_string(h)).c_str(), nullptr, nullptr), "cm");
            }
        }
        std::vector<synTensor> s_t(nops), p_t(nops);
        uint64_t p_base_off = slots * s_bytes;
        for (unsigned i = 0; i < nops; ++i) {
            s_t[i] = mk_t(*plan, "s_i" + std::to_string(i), 2, keys, orows[i], syn_type_bf16, rmw_s, (i % slots) * s_bytes);
            if (p_mode == 2) {
                p_t[i] = mk_t(*plan, "p_i" + std::to_string(i), 2, keys, orows[i], syn_type_fp8_143, rmw_s, p_base_off + (i % p_slots) * p_bytes);
            } else {
                p_t[i] = mk_t(*plan, "p_i" + std::to_string(i), 2, keys, orows[i], syn_type_fp8_143, p_secs[i % p_slots], 0);
            }
        }
        synGEMMParams qkp(false, true), avp(false, false);
        struct { int32_t valid_keys; } emp{static_cast<int32_t>(valid_keys)};
        std::vector<synNodeId> qid(nops), eid(nops), aid(nops);
        auto eqk = [&](unsigned i) {
            synTensor in[] = {qt[i], kh[oh[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qkp, sizeof(qkp), "gemm", ("qk" + std::to_string(i)).c_str(), &qid[i], nullptr, nullptr), "qk");
        };
        auto esp = [&](unsigned i) {
            synTensor eo[] = {p_t[i], st[i], mt[i]};
            chk(synNodeCreateWithId(plan->graph, &s_t[i], eo, 1, 3, &emp, sizeof(emp), exp_guid, ("em" + std::to_string(i)).c_str(), &eid[i], nullptr, nullptr), "em");
            synTensor ain[] = {p_t[i], vh[oh[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &ot[i], 2, 1, &avp, sizeof(avp), "gemm", ("av" + std::to_string(i)).c_str(), &aid[i], nullptr, nullptr), "av");
        };
        eqk(0);
        for (unsigned i = 1; i < nops; ++i) { eqk(i); esp(i - 1); }
        esp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (p_mode == 0) {
                if (i >= slots) chk(synNodeDependencySet(plan->graph, &aid[i - slots], &qid[i], 1, 1), "sr");
                if (i >= 1) {
                    chk(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qo");
                    chk(synNodeDependencySet(plan->graph, &qid[i], &aid[i - 1], 1, 1), "qa");
                    chk(synNodeDependencySet(plan->graph, &aid[i - 1], &aid[i], 1, 1), "ao");
                }
            } else if (p_mode == 1 || p_mode == 2) {
                if (i >= slots) chk(synNodeDependencySet(plan->graph, &eid[i - slots], &qid[i], 1, 1), "sr_em");
                if (i >= p_slots) chk(synNodeDependencySet(plan->graph, &aid[i - p_slots], &eid[i], 1, 1), "pr_av");
                if (i >= 1) {
                    chk(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qo");
                    chk(synNodeDependencySet(plan->graph, &qid[i], &aid[i - 1], 1, 1), "qa");
                    chk(synNodeDependencySet(plan->graph, &aid[i - 1], &aid[i], 1, 1), "ao");
                }
            } else { // p_mode == 3: only memory hazards + per-type order, no qk_before_av
                if (i >= slots) chk(synNodeDependencySet(plan->graph, &eid[i - slots], &qid[i], 1, 1), "sr_em");
                if (i >= p_slots) chk(synNodeDependencySet(plan->graph, &aid[i - p_slots], &eid[i], 1, 1), "pr_av");
                if (i >= 1) {
                    chk(synNodeDependencySet(plan->graph, &qid[i - 1], &qid[i], 1, 1), "qo");
                    chk(synNodeDependencySet(plan->graph, &aid[i - 1], &aid[i], 1, 1), "ao");
                }
            }
        }
        chk(synGraphCompile(&plan->recipe, plan->graph, rname, nullptr), "compile");
        chk(synWorkspaceGetSize(&plan->workspace, plan->recipe), "ws");
        std::vector<const char*> nms; for (auto& b : plan->bindings) nms.push_back(b.name.c_str());
        std::vector<uint64_t> ids(plan->bindings.size());
        chk(synTensorRetrieveIds(plan->recipe, nms.data(), ids.data(), ids.size()), "ids");
        plan->launch_info.resize(plan->bindings.size());
        for (size_t i = 0; i < plan->bindings.size(); ++i) {
            synLaunchTensorInfo inf{}; inf.tensorName = plan->bindings[i].name.c_str();
            inf.tensorId = ids[i]; inf.tensorType = DATA_TENSOR;
            for (unsigned d = 0; d < plan->bindings[i].dims; ++d) inf.tensorSize[d] = plan->bindings[i].sizes[d];
            plan->launch_info[i] = inf;
        }
        return plan.release();
    } catch (const std::exception& e) {
        fprintf(stderr, "build_d_plan ERROR: %s\n", e.what());
        return nullptr;
    }
}
extern "C" uint64_t d_plan_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int d_launch_plan(void* h, void* strm, const uint64_t* base, uint64_t ws, unsigned heads) {
    auto& p = *static_cast<Plan*>(h);
    auto* inf = p.launch_info.data(); size_t n = p.bindings.size();
    for (unsigned hd = 0; hd < heads; hd += p.gh) {
        for (size_t i = 0; i < n; ++i) {
            auto& b = p.bindings[i];
            inf[i].pTensorAddress = base[b.buffer] + b.offset + (uint64_t)hd * p.head_strides[b.buffer];
        }
        synStatus st = synLaunch(static_cast<synStreamHandle>(strm), inf, n, ws, p.recipe, 0);
        if (st != synSuccess) return (int)st;
    }
    return 0;
}
extern "C" void d_destroy_plan(void* h) { delete static_cast<Plan*>(h); }
"""


def main():
    (SCRATCH / "rmw_d.cpp").write_text(RMW_D_CPP)
    lib_d = SCRATCH / "libp3d_rmw.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
                    str(SCRATCH / "rmw_d.cpp"), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(lib_d)], check=True)
    p3c = Path("/tmp/qwen21_fp8_p3_screen_c/libp3c_tpc.so")
    p3b = Path("/tmp/qwen21_fp8_p3_screen_b/libp3b_tpc.so")
    prod = COMFY_ROOT / "build" / "hpu" / "libcomfy_qwen35_tpc.so"
    os.environ["GC_KERNEL_PATH"] = f"{p3c}:{p3b}:{prod}:/usr/lib/habanalabs/libtpc_kernels.so"

    import habana_frameworks.torch  # noqa
    import torch
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    from comfy.ldm.modules import hpu_attention

    rmw = C.CDLL(str(lib_d))
    rmw.build_d_plan.argtypes = [C.c_char_p, C.c_int, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                 C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p]
    rmw.build_d_plan.restype = C.c_void_p
    rmw.d_plan_ws.argtypes = [C.c_void_p]; rmw.d_plan_ws.restype = C.c_uint64
    rmw.d_launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw.d_launch_plan.restype = C.c_int
    rmw.d_destroy_plan.argtypes = [C.c_void_p]

    dev = torch.device("hpu")
    addr = lambda t: _data_ptr(t) + t.storage_offset() * t.element_size()
    Q_U8 = (8.0 * math.log2(math.e)) / math.sqrt(128.0)

    def bench(fn, warmup=6, iters=20):
        for _ in range(warmup): fn()
        torch.hpu.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter(); fn(); torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort(); return ts[len(ts) // 2]

    def rrmse_cos(a, b):
        af, bf = a.detach().float().cpu(), b.detach().float().cpu()
        return 100.0 * (af - bf).pow(2).sum().sqrt().item() / (bf.pow(2).sum().sqrt().item() + 1e-12), \
               (af * bf).sum().item() / (af.norm().item() * bf.norm().item() + 1e-12)

    print("=== D1: RMW SRAM P-IN-SRAM vs DEP FIX vs SLOTS=3 vs TILE TUNING ===", flush=True)
    for tag, Q, vk, kp, cfgs in [
        ("2mp_neg", 8160, 8607, 8704, [
            ("base_u8_add (HBM P, t480, s2p4)", 0, 480, 4, 2, 4),
            ("dep_fix     (HBM P, t480, s2p4)", 1, 480, 4, 2, 4),
            ("free_mme    (HBM P, t480, s2p4)", 3, 480, 4, 2, 4),
            ("HBM P       (t384, s2p4, d1)   ", 1, 384, 4, 2, 4),
            ("HBM P       (t288, s3p4, d1)   ", 1, 288, 2, 3, 4),
            ("SRAM S+P!   (t288, s2p2, d2)   ", 2, 288, 2, 2, 2),
            ("SRAM S+P!   (t256, s2p2, d2)   ", 2, 256, 2, 2, 2),
        ]),
        ("2mp_pos", 8160, 9310, 9728, [
            ("base_u8_add (HBM P, t408, s2p4)", 0, 408, 4, 2, 4),
            ("dep_fix     (HBM P, t408, s2p4)", 1, 408, 4, 2, 4),
            ("free_mme    (HBM P, t408, s2p4)", 3, 408, 4, 2, 4),
            ("HBM P       (t384, s2p4, d1)   ", 1, 384, 4, 2, 4),
            ("HBM P       (t264, s3p4, d1)   ", 1, 264, 2, 3, 4),
            ("SRAM S+P!   (t264, s2p2, d2)   ", 2, 264, 2, 2, 2),
            ("SRAM S+P!   (t256, s2p2, d2)   ", 2, 256, 2, 2, 2),
        ]),
        ("3mp_pos_1b", 12240, 13390, 13824, [
            ("base_u8_add (HBM P, t288, s2p4)", 0, 288, 2, 2, 4),
            ("dep_fix     (HBM P, t288, s2p4)", 1, 288, 2, 2, 4),
            ("free_mme    (HBM P, t288, s2p4)", 3, 288, 2, 2, 4),
            ("SRAM S+P!   (t192, s2p2, d2)   ", 2, 192, 1, 2, 2),
        ]),
        ("4mp_pos_b0", 16320, 9216, 9216, [
            ("base_u8_add (HBM P, t432, s2p4)", 0, 432, 2, 2, 4),
            ("dep_fix     (HBM P, t432, s2p4)", 1, 432, 2, 2, 4),
            ("free_mme    (HBM P, t432, s2p4)", 3, 432, 2, 2, 4),
            ("HBM P       (t384, s2p4, d1)   ", 1, 384, 2, 2, 4),
            ("SRAM S+P!   (t288, s2p2, d2)   ", 2, 288, 1, 2, 2),
            ("SRAM S+P!   (t256, s2p2, d2)   ", 2, 256, 1, 2, 2),
        ]),
    ]:
        torch.manual_seed(42)
        qb = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 2.0
        kb = torch.randn((32, kp, 128), dtype=torch.bfloat16, device=dev) * 2.0
        kb[:, vk:, :] = 0.0
        vb = torch.randn((32, kp, 128), dtype=torch.bfloat16, device=dev) * 0.5
        vb[:, vk:, :] = 0.0
        vs = (vb.abs().amax(dim=(1, 2)).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
        q8 = (qb * Q_U8).contiguous()
        v128 = (vb.float() / vs[:, :1].unsqueeze(-1)).clamp(-240.0, 240.0).to(torch.float8_e4m3fn)
        v128 = v128.view(32, kp // 256, 2, 128, 128).transpose(2, 3).reshape(32, kp, 128).contiguous()
        with torch.no_grad():
            o_ref = torch.matmul(torch.softmax(torch.matmul(qb[:2, :256].float(), kb[:2, :vk].float().transpose(-2, -1)) * (128.0 ** -0.5), dim=-1), vb[:2, :vk].float())
        ss = ((Q + 31) // 32) * 32
        print(f"\n--- {tag} (Q={Q}, kp={kp}) ---", flush=True)
        for nm, pm, tile, gh, sl, psl in cfgs:
            pl = rmw.build_d_plan(b"p3c_exp_u8_add_27k", pm, Q, kp, kp, vk, gh, tile, sl, psl, f"d_{tag}_{pm}_{tile}_{sl}_{psl}".encode())
            if not pl:
                print(f"  {nm}: BUILD FAILED", flush=True); continue
            wsb = max(256, int(rmw.d_plan_ws(pl))); ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
            ob = torch.empty((32, Q, 128), dtype=torch.bfloat16, device=dev)
            sb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            mb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            ptrs = (C.c_uint64 * 6)(addr(q8), addr(kb), addr(v128), addr(ob), addr(sb), addr(mb))
            def go():
                _debug_eager_C.join_pending_pipeline_threads()
                st = rmw.d_launch_plan(pl, _compute_stream(), ptrs, addr(ws), 32)
                if st != 0: raise RuntimeError(f"synStatus={st}")
            ms = bench(go)
            e, c = rrmse_cos(ob[:2, :256].float() * vs[:2, :1].unsqueeze(-1) / sb[:2, :256].unsqueeze(-1), o_ref)
            print(f"  {nm}: {ms:6.3f} ms/L (x32={ms*32:6.1f} ms, ws={wsb/1048576:4.1f}MiB) | RRMSE={e:.3f}%", flush=True)
            torch.hpu.synchronize(); rmw.d_destroy_plan(pl)


if __name__ == "__main__":
    main()
