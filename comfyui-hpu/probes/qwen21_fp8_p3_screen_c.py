"""Phase-3 Screen C: Isolate raw-GEMM winners (to_out, mlp.out, QKV) + 27K VLM u16/u8_add/u8_sub119 across 1MP..5MP."""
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
SCRATCH = Path("/tmp/qwen21_fp8_p3_screen_c")
SCRATCH.mkdir(parents=True, exist_ok=True)

# 1. qwen_qk_rope_fp8 (EXACT Phase-2 96-tile kernel) + optional precomputed inv_eps_q[Q], inv_eps_k[Q] (ZERO division!)
QK_RAW_C = r"""
static inline float64 rsqrt_nolut_f32(float64 x) {
    float64 half_x = 0.5f * x;
    float64 y = rsqrt_quake_f32(x);
    y = y * (1.5f - half_x * y * y);
    y = y * (1.5f - half_x * y * y);
    return y;
}
void main(tensor q_raw, tensor k_raw, tensor pk, tensor qn_w, tensor kn_w, tensor pe_cs,
          tensor eps_q_t, tensor eps_k_t,
          tensor qh_out, tensor kh_out,
          int Q, int P, int k_pad, int chunks, float q_scale) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0], t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const float inv_128 = 1.0f / 128.0f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const shuffle_mask_results_t m32 = gen_shuffle_map_32bit_nolut();
    float128 qwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, qn_w), 0, (float128){0}, 1, 0);
    float128 kwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, kn_w), 0, (float128){0}, 1, 0);
    float64 qw0 = qwf.v1 * q_scale, qw1 = qwf.v2 * q_scale, kw0 = kwf.v1, kw1 = kwf.v2;

    const int q_per_ch = ((Q + chunks - 1) / chunks + 1) & ~1;
    const int p_per_ch = (P + chunks - 1) / chunks;
    const int kv_len = P + Q, pad_len = k_pad - kv_len, pad_per_ch = (pad_len + chunks - 1) / chunks;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks, ch = tid - h * chunks, col = h * 128;
        const int p0 = ch * p_per_ch; int p1 = p0 + p_per_ch; if (p1 > P) p1 = P;
        int p = p0;
        for (; p + 1 < p1; p += 2) {
            bfloat128 a = v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk);
            bfloat128 b = v_bf16_ld_tnsr_b((int5){0, h, p + 1, 0, 0}, pk);
            v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, a);
            v_bf16_st_tnsr((int5){0, p + 1, h, 0, 0}, kh_out, b);
        }
        if (p < p1) v_bf16_st_tnsr((int5){0, p, h, 0, 0}, kh_out, v_bf16_ld_tnsr_b((int5){0, h, p, 0, 0}, pk));

        const int r0 = ch * q_per_ch; int r1 = r0 + q_per_ch; if (r1 > Q) r1 = Q;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            float eqA = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, eps_q_t));
            float eqB = s_f32_ld_g((__global__ float*)gen_addr((int5){r + 1, 0, 0, 0, 0}, eps_q_t));
            float ekA = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, eps_k_t));
            float ekB = s_f32_ld_g((__global__ float*)gen_addr((int5){r + 1, 0, 0, 0, 0}, eps_k_t));
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float64 cB = v_f32_ld_tnsr_b((int5){0, r + 1, 0, 0, 0}, pe_cs);
            float64 sB = v_f32_ld_tnsr_b((int5){64, r + 1, 0, 0, 0}, pe_cs);
            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 qB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float128 kB = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r + 1, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eqA);
            float64 qrB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qB.v1 * qB.v1 + qB.v2 * qB.v2, m32) * inv_128 + eqB);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + ekA);
            float64 krB = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kB.v1 * kB.v1 + kB.v2 * kB.v2, m32) * inv_128 + ekB);
            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 q0B = qB.v1 * qrB * qw0, q1B = qB.v2 * qrB * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            float64 k0B = kB.v1 * krB * kw0, k1B = kB.v2 * krB * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, r + 1, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0B * cB - q1B * sB, q1B * cB + q0B * sB}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r + 1, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0B * cB - k1B * sB, k1B * cB + k0B * sB}, SW_RHNE, zero_bf, 1, 0));
        }
        if (r < r1) {
            float eqA = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, eps_q_t));
            float ekA = s_f32_ld_g((__global__ float*)gen_addr((int5){r, 0, 0, 0, 0}, eps_k_t));
            float64 cA = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, pe_cs);
            float64 sA = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, pe_cs);
            float128 qA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, q_raw), 0, (float128){0}, 1, 0);
            float128 kA = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, k_raw), 0, (float128){0}, 1, 0);
            float64 qrA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(qA.v1 * qA.v1 + qA.v2 * qA.v2, m32) * inv_128 + eqA);
            float64 krA = rsqrt_nolut_f32(v_f32_reduce_nolut_noshuffle_add(kA.v1 * kA.v1 + kA.v2 * kA.v2, m32) * inv_128 + ekA);
            float64 q0A = qA.v1 * qrA * qw0, q1A = qA.v2 * qrA * qw1;
            float64 k0A = kA.v1 * krA * kw0, k1A = kA.v2 * krA * kw1;
            v_bf16_st_tnsr((int5){0, r, h, 0, 0}, qh_out,
                v_convert_f32_to_bf16_all_b((float128){q0A * cA - q1A * sA, q1A * cA + q0A * sA}, SW_RHNE, zero_bf, 1, 0));
            v_bf16_st_tnsr((int5){0, P + r, h, 0, 0}, kh_out,
                v_convert_f32_to_bf16_all_b((float128){k0A * cA - k1A * sA, k1A * cA + k0A * sA}, SW_RHNE, zero_bf, 1, 0));
        }
        if (pad_len > 0) {
            const int z0 = kv_len + ch * pad_per_ch; int z1 = z0 + pad_per_ch; if (z1 > k_pad) z1 = k_pad;
            for (int z = z0; z < z1; ++z) v_bf16_st_tnsr((int5){0, z, h, 0, 0}, kh_out, zero_bf);
        }
    }
}
"""

# 2. v_quant_v128_dq: exact qwen_v_quant_fp8 + fused row_s * sv dequant (ZERO extra vector ops!)
V_QUANT_DQ_C = r"""
void main(tensor v_raw, tensor pv, tensor v_scales, tensor row_sv, tensor vh_q_out, int Q, int P, int k_pad, int chunks) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int total_tiles = 32 * chunks;
    const int t0 = begin[0], t1 = (end[0] < total_tiles) ? end[0] : total_tiles;
    if (t0 >= t1) return;

    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;
    const int kv_len = P + Q, total_blks = k_pad >> 8, blks_per_ch = (total_blks + chunks - 1) / chunks;

    for (int tid = t0; tid < t1; ++tid) {
        const int h = tid / chunks, ch = tid - h * chunks, col = h * 128;
        const int b_start = ch * blks_per_ch;
        int b_end = b_start + blks_per_ch; if (b_end > total_blks) b_end = total_blks;
        if (b_start >= b_end) continue;

        float vsc = s_f32_ld_g((__global__ float*)gen_addr((int5){0, h, 0, 0, 0}, v_scales));
        float inv_vs_f = 1.0f / vsc;
        bfloat128 inv_vsb = (bfloat128)(bfloat)inv_vs_f;

        for (int blk = b_start; blk < b_end; ++blk) {
            const int src_base = blk << 8, dst_base = blk << 7;
            if (src_base >= P && src_base + 256 <= kv_len) {
                const int vb = src_base - P;
                for (int j = 0; j < 128; j += 2) {
                    bfloat128 ml0 = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){vb + j, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                    bfloat128 mh0 = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){vb + 128 + j, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                    bfloat128 ml1 = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){vb + j + 1, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                    bfloat128 mh1 = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){vb + 129 + j, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                    bfloat128 lo0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + j, 0, 0, 0}, v_raw), ml0, 0, ml0, 1, 0);
                    bfloat128 hi0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + 128 + j, 0, 0, 0}, v_raw), mh0, 0, mh0, 1, 0);
                    bfloat128 lo1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + j + 1, 0, 0, 0}, v_raw), ml1, 0, ml1, 1, 0);
                    bfloat128 hi1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, vb + 129 + j, 0, 0, 0}, v_raw), mh1, 0, mh1, 1, 0);
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo0, hi0}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                    v_f8_st_tnsr((int5){0, dst_base + j + 1, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo1, hi1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            } else if (src_base + 256 <= P) {
                for (int j = 0; j < 128; j += 2) {
                    bfloat128 lo0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi0 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + 128 + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 lo1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + j + 1, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    bfloat128 hi1 = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, src_base + 129 + j, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo0, hi0}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                    v_f8_st_tnsr((int5){0, dst_base + j + 1, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo1, hi1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            } else {
                for (int j = 0; j < 128; ++j) {
                    const int sl = src_base + j, sh = src_base + 128 + j;
                    bfloat128 lo = zero_bf, hi = zero_bf;
                    if (sl < P) lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sl, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    else if (sl < kv_len) {
                        bfloat128 ml = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){sl - P, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                        lo = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sl - P, 0, 0, 0}, v_raw), ml, 0, ml, 1, 0);
                    }
                    if (sh < P) hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){0, h, sh, 0, 0}, pv), inv_vsb, 0, inv_vsb, 1, 0);
                    else if (sh < kv_len) {
                        bfloat128 mh = (bfloat128)(bfloat)(s_f32_ld_g((__global__ float*)gen_addr((int5){sh - P, 0, 0, 0, 0}, row_sv)) * inv_vs_f);
                        hi = v_bf16_mul_b(v_bf16_ld_tnsr_b((int5){col, sh - P, 0, 0, 0}, v_raw), mh, 0, mh, 1, 0);
                    }
                    v_f8_st_tnsr((int5){0, dst_base + j, h, 0, 0}, vh_q_out,
                        v_convert_bf16_to_f8_all_b((bfloat256){lo, hi}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0));
                }
            }
        }
    }
}
"""

# Reuse res_adaln_dq from Screen A!
GLUE_C = r"""
#include <cstdint>
#include <cstring>
#include <tpc_kernel_lib_interface.h>
using namespace tpc_lib_api;
extern "C" {
extern const unsigned char qk_raw_start[], qk_raw_end[];
extern const unsigned char v_dq_start[], v_dq_end[];
extern const unsigned char exp_u8_add_27k_start[], exp_u8_add_27k_end[];
}
struct QkRP { int32_t chunks; float q_scale; };
struct VDP { int32_t chunks; };
struct ExpP { int32_t valid_keys; };
static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* a, const unsigned char* b) {
    unsigned cap = out->kernel.elfSize, sz = static_cast<unsigned>(b - a);
    out->kernel.elfSize = sz;
    if (!out->kernel.kernelElf || cap < sz) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, a, sz); return GLUE_SUCCESS;
}
extern "C" {
uint64_t GetLibVersion() { return 1; }
GlueCodeReturn GetKernelGuids(DeviceId device, uint32_t* count, GuidInfo* guids) {
    static const char* names[] = {"p3c_qk_raw", "p3c_v_dq", "p3c_exp_u8_add_27k"};
    const uint32_t n = 3, cap = *count;
    *count = (device == DEVICE_ID_GAUDI2) ? n : 0;
    if (guids && cap >= n && *count) {
        for (uint32_t i = 0; i < n; ++i) { std::memset(&guids[i], 0, sizeof(guids[i])); std::strcpy(guids[i].name, names[i]); }
    }
    return GLUE_SUCCESS;
}
GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = (p->pGuid ? p->pGuid : &p->guid)->name;
    if (!std::strcmp(name, "p3c_qk_raw")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[2]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511ULL) / 512ULL) * 512ULL;
        auto& o0 = out->outputTensors[0]->geometry; std::memset(&o0, 0, sizeof(o0)); o0.dims = 3; o0.dataType = DATA_BF16;
        o0.maxSizes[0] = o0.minSizes[0] = 128; o0.maxSizes[1] = o0.minSizes[1] = Q; o0.maxSizes[2] = o0.minSizes[2] = 32;
        auto& o1 = out->outputTensors[1]->geometry; std::memset(&o1, 0, sizeof(o1)); o1.dims = 3; o1.dataType = DATA_BF16;
        o1.maxSizes[0] = o1.minSizes[0] = 128; o1.maxSizes[1] = o1.minSizes[1] = kp; o1.maxSizes[2] = o1.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3c_v_dq")) {
        uint64_t Q = p->inputTensors[0]->geometry.maxSizes[1], P = p->inputTensors[1]->geometry.maxSizes[2];
        uint64_t kp = ((P + Q + 511ULL) / 512ULL) * 512ULL;
        auto& o0 = out->outputTensors[0]->geometry; std::memset(&o0, 0, sizeof(o0)); o0.dims = 3; o0.dataType = DATA_F8_143;
        o0.maxSizes[0] = o0.minSizes[0] = 256; o0.maxSizes[1] = o0.minSizes[1] = kp / 2; o0.maxSizes[2] = o0.minSizes[2] = 32;
        return GLUE_SUCCESS;
    }
    if (!std::strcmp(name, "p3c_exp_u8_add_27k")) {
        const auto& sg = p->inputTensors[0]->geometry;
        auto& o0 = out->outputTensors[0]->geometry; o0 = sg; o0.dataType = DATA_F8_143;
        for (int i = 1; i <= 2; ++i) {
            auto& ox = out->outputTensors[i]->geometry; std::memset(&ox, 0, sizeof(ox));
            ox.dims = 1; ox.dataType = DATA_F32; ox.maxSizes[0] = ox.minSizes[0] = sg.maxSizes[1];
        }
        return GLUE_SUCCESS;
    }
    return GLUE_NODE_NOT_FOUND;
}
GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    const char* name = p->guid.name;
    if (!std::strcmp(name, "p3c_qk_raw")) {
        const auto* prm = static_cast<const QkRP*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[2].geometry.maxSizes[2];
        uint64_t kp = p->outputTensors[1].geometry.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * prm->chunks; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 8; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        for (int i = 0; i < 2; ++i) { auto& oa = out->outputTensorAccessPattern[i]; std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1; }
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->chunks), f2u(prm->q_scale)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 5;
        return copy_elf(out, qk_raw_start, qk_raw_end);
    }
    if (!std::strcmp(name, "p3c_v_dq")) {
        const auto* prm = static_cast<const VDP*>(p->nodeParams.nodeParams);
        uint64_t Q = p->inputTensors[0].geometry.maxSizes[1], P = p->inputTensors[1].geometry.maxSizes[2];
        uint64_t kp = p->outputTensors[0].geometry.maxSizes[1] * 2;
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = 32ULL * prm->chunks; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        for (int i = 0; i < 4; ++i) { std::memset(&out->inputTensorAccessPattern[i], 0, sizeof(TensorAccessPattern)); out->inputTensorAccessPattern[i].allRequired = 1; }
        auto& oa = out->outputTensorAccessPattern[0]; std::memset(&oa, 0, sizeof(oa)); oa.allRequired = 1; oa.noRmwAccess = 1; oa.fullyWritten = 1;
        uint32_t sp[] = {uint32_t(Q), uint32_t(P), uint32_t(kp), uint32_t(prm->chunks)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 4;
        return copy_elf(out, v_dq_start, v_dq_end);
    }
    if (!std::strcmp(name, "p3c_exp_u8_add_27k")) {
        const auto* prm = static_cast<const ExpP*>(p->nodeParams.nodeParams);
        const auto& sg = p->inputTensors[0].geometry;
        uint64_t k_pad = sg.maxSizes[0], rows = sg.maxSizes[1];
        out->indexSpaceRank = 1; out->indexSpaceGeometry[0] = rows; out->auxiliaryTensorNr = 0; out->preferredSplitDim = 0;
        auto& ia = out->inputTensorAccessPattern[0]; std::memset(&ia, 0, sizeof(ia)); ia.fullyAccessedOnce = 1;
        ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        auto& o0 = out->outputTensorAccessPattern[0]; std::memset(&o0, 0, sizeof(o0)); o0.noRmwAccess = 1; o0.fullyWritten = 1;
        o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true}; o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
        for (int oi = 1; oi <= 2; ++oi) { auto& ox = out->outputTensorAccessPattern[oi]; std::memset(&ox, 0, sizeof(ox)); ox.noRmwAccess = 1; ox.fullyWritten = 1; ox.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false}; }
        uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
        std::memcpy(out->kernel.scalarParams, sp, sizeof(sp)); out->kernel.paramsNr = 3;
        return copy_elf(out, exp_u8_add_27k_start, exp_u8_add_27k_end);
    }
    return GLUE_NODE_NOT_FOUND;
}
}
"""

BRIDGE_C = r"""
#include <torch/library.h>
#include <ATen/ATen.h>
#include <hpu_custom_op_pt2.h>
struct QkRP { int32_t chunks; float q_scale; };
struct VDP { int32_t chunks; };
static habana::PartialOutputMetaDataVector meta_qkr(const at::Stack& s) {
    auto qr = s.at(0).toTensor(), pk = s.at(2).toTensor();
    int64_t Q = qr.size(0), P = pk.size(0), kp = ((P + Q + 511) / 512) * 512;
    return {{at::kBFloat16, {32, Q, 128}}, {at::kBFloat16, {32, kp, 128}}};
}
static std::shared_ptr<void> fill_qkr(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(QkRP);
    params->chunks = static_cast<int32_t>(s.at(8).toInt());
    params->q_scale = static_cast<float>(s.at(9).toDouble());
    return params;
}
static std::tuple<at::Tensor, at::Tensor> ex_qkr(const at::Tensor& qr, const at::Tensor& kr, const at::Tensor& pk,
    const at::Tensor& qw, const at::Tensor& kw, const at::Tensor& pe, const at::Tensor& eq, const at::Tensor& ek, int64_t ch, double qs) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3c_op::qk_raw");
    auto r = op.execute({qr, kr, pk, qw, kw, pe, eq, ek, ch, qs}); return {r[0], r[1]};
}
static habana::PartialOutputMetaDataVector meta_vdq(const at::Stack& s) {
    auto vr = s.at(0).toTensor(), pv = s.at(1).toTensor();
    int64_t kp = ((vr.size(0) + pv.size(0) + 511) / 512) * 512;
    return {{at::kFloat8_e4m3fn, {32, kp / 2, 256}}};
}
static std::shared_ptr<void> fill_vdq(const at::Stack& s, size_t& size) {
    HPU_PARAMS_STUB(VDP);
    params->chunks = static_cast<int32_t>(s.at(4).toInt());
    return params;
}
static at::Tensor ex_vdq(const at::Tensor& vr, const at::Tensor& pv, const at::Tensor& vs, const at::Tensor& rsv, int64_t ch) {
    auto op = habana::custom_op::UserCustomOpDescriptor::getUserCustomOpDescriptor("p3c_op::v_dq");
    return op.execute({vr, pv, vs, rsv, ch})[0].view({32, -1, 128});
}
TORCH_LIBRARY(p3c_op, m) {
    m.def("qk_raw(Tensor qr, Tensor kr, Tensor pk, Tensor qw, Tensor kw, Tensor pe, Tensor eq, Tensor ek, int ch, float qs) -> (Tensor, Tensor)");
    habana::custom_op::registerUserCustomOp("p3c_op::qk_raw", "p3c_qk_raw", meta_qkr, fill_qkr);
    m.def("v_dq(Tensor vr, Tensor pv, Tensor vs, Tensor rsv, int ch) -> Tensor");
    habana::custom_op::registerUserCustomOp("p3c_op::v_dq", "p3c_v_dq", meta_vdq, fill_vdq);
}
TORCH_LIBRARY_IMPL(p3c_op, HPU, m) {
    m.impl("qk_raw", ex_qkr); m.impl("v_dq", ex_vdq);
}
"""


def build_c():
    sys.path.insert(0, os.path.expanduser("~/gaudi2/comfyui-hpu/probes"))
    from qwen21_fp8_p3_screen_b import make_exp_c
    kernels = [("qk_raw", QK_RAW_C), ("v_dq", V_QUANT_DQ_C), ("exp_u8_add_27k", make_exp_c("u8_add", 108))]
    asm = [".section .rodata"]
    for sym, src in kernels:
        cp, op, sp = SCRATCH / f"{sym}.c", SCRATCH / f"{sym}.o", SCRATCH / f"{sym}.s"
        cp.write_text(src)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-S", str(cp), "-o", str(sp)], check=True)
        subprocess.run(["tpc-clang", "-march=gaudi2", "-O2", "-c", str(cp), "-o", str(op)], check=True)
        st = sp.read_text()
        print(f"  {sym:18s}: st_l_v={st.count('st_l_v')} ld_l_v={st.count('ld_l_v')}", flush=True)
        asm += [f".global {sym}_start, {sym}_end", f"{sym}_start:", f'.incbin "{op}"', f"{sym}_end:"]
    asm.append('.section .note.GNU-stack,"",@progbits\n')
    (SCRATCH / "blobs.S").write_text("\n".join(asm))
    subprocess.run(["g++", "-fPIC", "-c", str(SCRATCH / "blobs.S"), "-o", str(SCRATCH / "blobs.o")], check=True)
    (SCRATCH / "glue.cpp").write_text(GLUE_C)
    lib_tpc = SCRATCH / "libp3c_tpc.so"
    subprocess.run(["g++", "-shared", "-fPIC", "-O2", "-I/usr/include/habanalabs",
                    str(SCRATCH / "glue.cpp"), str(SCRATCH / "blobs.o"), "-o", str(lib_tpc)], check=True)
    prod = COMFY_ROOT / "build" / "hpu" / "libcomfy_qwen35_tpc.so"
    p3a = Path("/tmp/qwen21_fp8_p3_screen/libp3_tpc.so")
    p3b = Path("/tmp/qwen21_fp8_p3_screen_b/libp3b_tpc.so")
    os.environ["GC_KERNEL_PATH"] = f"{lib_tpc}:{p3a}:{p3b}:{prod}:/usr/lib/habanalabs/libtpc_kernels.so"
    return lib_tpc


def bench(fn, warmup=6, iters=20):
    import torch
    for _ in range(warmup): out = fn()
    torch.hpu.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); out = fn(); torch.hpu.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort(); return ts[len(ts) // 2], out


def rrmse_cos(a, b):
    af, bf = a.detach().float().cpu(), b.detach().float().cpu()
    return 100.0 * (af - bf).pow(2).sum().sqrt().item() / (bf.pow(2).sum().sqrt().item() + 1e-12), \
           (af * bf).sum().item() / (af.norm().item() * bf.norm().item() + 1e-12)


def main():
    build_c()
    import habana_frameworks.torch  # noqa
    import torch
    import torch.nn.functional as F
    from torch.utils.cpp_extension import load
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr
    pkg = Path(habana_frameworks.torch.__file__).parent
    (SCRATCH / "bridge.cpp").write_text(BRIDGE_C)
    load(name="p3c_bridge", sources=[str(SCRATCH / "bridge.cpp")], build_directory=str(SCRATCH),
         extra_include_paths=[str(pkg / "include")],
         extra_ldflags=[f'-L{pkg / "lib"}', "-lhabana_pytorch2_plugin", f'-Wl,-rpath,{pkg / "lib"}'],
         is_python_module=False, verbose=False)
    # Also load p3_bridge from Screen A for res_adaln_dq!
    torch.ops.load_library("/tmp/qwen21_fp8_p3_screen/p3_bridge.so")
    @torch.library.register_fake("p3_op::res_adaln_dq")
    def _fk_rdq(x, res, gate, sp1, rs, ws, eps):
        return x.new_empty(x.shape, dtype=torch.bfloat16), x.new_empty(x.shape, dtype=torch.float8_e4m3fn), x.new_empty((x.shape[0],), dtype=torch.float32)
    @torch.library.register_fake("p3c_op::qk_raw")
    def _fk_qkr(qr, kr, pk, qw, kw, pe, eq, ek, ch, qs):
        Q, P = qr.shape[0], pk.shape[0]
        return qr.new_empty((32, Q, 128), dtype=torch.bfloat16), qr.new_empty((32, ((P + Q + 511) // 512) * 512, 128), dtype=torch.bfloat16)
    @torch.library.register_fake("p3c_op::v_dq")
    def _fk_vdq(vr, pv, vs, rsv, ch):
        kp = ((vr.shape[0] + pv.shape[0] + 511) // 512) * 512
        return vr.new_empty((32, kp, 128), dtype=torch.float8_e4m3fn)

    from comfy.text_encoders import hpu_qwen35_tpc as prod_tpc
    from comfy.ldm.modules import hpu_attention
    dev = torch.device("hpu")
    opts = {"force_static_compile": True}
    Q_U8 = (8.0 * math.log2(math.e)) / math.sqrt(128.0)

    print("\n=== C1: PRE_FN RAW QKV (0-div qk_raw + v_dq) vs BASELINE ===", flush=True)
    for tag, Q, P in [("2mp_pos", 8160, 1150), ("4mp_pos", 16320, 1150)]:
        torch.manual_seed(7)
        x = torch.randn((1, Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        sp1 = (1.0 + torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        wq = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wk = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wv = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        sq = torch.tensor(0.012, dtype=torch.float32, device=dev)
        sk = torch.tensor(0.013, dtype=torch.float32, device=dev)
        sv = torch.tensor(0.011, dtype=torch.float32, device=dev)
        pk = torch.randn((P, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
        pv = torch.randn((P, 32, 128), dtype=torch.bfloat16, device=dev) * 0.5
        nq = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        nk = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        ang = torch.randn((Q, 64), dtype=torch.float32, device=dev)
        pe_cs = torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1).contiguous()

        def pre_base(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, sc2, sq, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, sc2, sk, None, False)
            qh, kh = prod_tpc.qwen_qk_rope_fp8(qr, kr, pk, nq, nk, pe_cs, 3, 1e-6, Q_U8, 1.0)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = prod_tpc.qwen_v_quant_fp8(vr, pv, vs, 3)
            return qh, kh, vh, vs

        def pre_raw_qk(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            sc2 = sc.unsqueeze(-1)
            inv_sc2 = (sc * sc).clamp_min(1e-30).reciprocal()
            eq = inv_sc2 * (1e-6 / (sq * sq).clamp_min(1e-30))
            ek = inv_sc2 * (1e-6 / (sk * sk).clamp_min(1e-30))
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, None, None, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, None, None, None, False)
            qh, kh = torch.ops.p3c_op.qk_raw(qr, kr, pk, nq, nk, pe_cs, eq, ek, 3, Q_U8)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, sc2, sv, None, False)
            vm_p = pv.abs().amax(dim=(0, 2))
            vm_v = vr.view(vr.shape[0], 32, 128).abs().amax(dim=(0, 2))
            vs = (torch.maximum(vm_p, vm_v).float().clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = prod_tpc.qwen_v_quant_fp8(vr, pv, vs, 3)
            return qh, kh, vh, vs

        def pre_raw_qkv(x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs):
            x0 = x[0].contiguous()
            _, qi, sc = prod_tpc.qwen_res_adaln_quant(x0, x0, sp1, sp1, 0, 1e-6)
            inv_sc2 = (sc * sc).clamp_min(1e-30).reciprocal()
            eq = inv_sc2 * (1e-6 / (sq * sq).clamp_min(1e-30))
            ek = inv_sc2 * (1e-6 / (sk * sk).clamp_min(1e-30))
            rsv = sc * sv
            qr = torch.ops.hpu.fp8_gemm_v2(qi, False, wq, True, None, torch.bfloat16, None, None, None, False)
            kr = torch.ops.hpu.fp8_gemm_v2(qi, False, wk, True, None, torch.bfloat16, None, None, None, False)
            qh, kh = torch.ops.p3c_op.qk_raw(qr, kr, pk, nq, nk, pe_cs, eq, ek, 3, Q_U8)
            vr = torch.ops.hpu.fp8_gemm_v2(qi, False, wv, True, None, torch.bfloat16, None, None, None, False)
            vm_p = pv.abs().amax(dim=(0, 2)).float()
            vm_v = (vr.view(vr.shape[0], 32, 128).abs().amax(dim=2).float() * rsv.unsqueeze(-1)).amax(dim=0)
            vs = (torch.maximum(vm_p, vm_v).clamp_min(1e-12) / 240.0).unsqueeze(-1).expand(32, 64).contiguous()
            vh = torch.ops.p3c_op.v_dq(vr, pv, vs, rsv, 3)
            return qh, kh, vh, vs

        args = (x, sp1, wq, sq, wk, sk, wv, sv, pk, pv, nq, nk, pe_cs)
        cb = torch.compile(pre_base, backend="hpu_backend", dynamic=None, options=opts)
        cqk = torch.compile(pre_raw_qk, backend="hpu_backend", dynamic=None, options=opts)
        cqkv = torch.compile(pre_raw_qkv, backend="hpu_backend", dynamic=None, options=opts)
        mb, ob = bench(lambda: cb(*args))
        mqk, oqk = bench(lambda: cqk(*args))
        mqkv, oqkv = bench(lambda: cqkv(*args))
        print(f"\n--- {tag} (Q={Q}) ---", flush=True)
        print(f"  P_base     : {mb:.3f} ms/L (x32={mb*32:5.1f} ms)", flush=True)
        print(f"  P_raw_qk   : {mqk:.3f} ms/L (x32={mqk*32:5.1f} ms, d={(mqk-mb)*32:+5.1f}) | q={rrmse_cos(oqk[0],ob[0])[0]:.4f}%", flush=True)
        print(f"  P_raw_qkv  : {mqkv:.3f} ms/L (x32={mqkv*32:5.1f} ms, d={(mqkv-mb)*32:+5.1f}) | q={rrmse_cos(oqkv[0],ob[0])[0]:.4f}% vs={rrmse_cos(oqkv[3],ob[3])[0]:.4f}%", flush=True)

    print("\n=== C2: POST1 SPLIT (F0 vs F1a raw_to_out vs F1b raw_mlp_out vs F1ab) ===", flush=True)
    for tag, Q in [("2mp", 8160), ("4mp", 16320)]:
        torch.manual_seed(11)
        x = torch.randn((1, Q, 4096), dtype=torch.bfloat16, device=dev) * 0.5
        o0 = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev) * 20.0
        s0 = torch.full((32, ((Q + 31) // 32) * 32), 100.0, dtype=torch.float32, device=dev)
        vs = torch.full((32, 64), 0.02, dtype=torch.float32, device=dev)
        g1 = (torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        sp2 = (1.0 + torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.1).contiguous()
        g2 = (torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.2).contiguous()
        wo = (torch.randn((4096, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wgu = (torch.randn((24576, 4096), device=dev) * 0.02).to(torch.float8_e4m3fn)
        wout = (torch.randn((4096, 12288), device=dev) * 0.02).to(torch.float8_e4m3fn)
        so = torch.tensor(0.012, dtype=torch.float32, device=dev)
        sgu = torch.tensor(0.011, dtype=torch.float32, device=dev)
        sout = torch.tensor(0.013, dtype=torch.float32, device=dev)

        def f0(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid, q2, s2 = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1); act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3, sout, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        def f1a(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, None, None, None, False)
            mid, q2, s2 = torch.ops.p3_op.res_adaln_dq(x[0].contiguous(), po, g1, sp2, os_, so, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1); act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, s3, sout, None, False)
            return torch.addcmul(mid, fo, g2).unsqueeze(0)

        def f1b(x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout):
            oq, os_ = prod_tpc.qwen_hnd_scale_sum_quant(o0, vs, s0)
            po = torch.ops.hpu.fp8_gemm_v2(oq, False, wo, True, None, torch.bfloat16, os_.unsqueeze(-1), so, None, False)
            mid, q2, s2 = prod_tpc.qwen_res_adaln_quant(x[0].contiguous(), po, g1, sp2, 1, 1e-6)
            gu = torch.ops.hpu.fp8_gemm_v2(q2, False, wgu, True, None, torch.bfloat16, s2.unsqueeze(-1), sgu, None, False)
            g_, u_ = gu.chunk(2, dim=-1); act = F.silu(g_) * u_
            s3 = act.abs().amax(-1, keepdim=True).float().clamp_min(1e-12) / 240.0
            q3 = torch.ops.hpu.cast_to_fp8_v2(act, s3.reciprocal(), False, False, torch.float8_e4m3fn)[0]
            fo = torch.ops.hpu.fp8_gemm_v2(q3, False, wout, True, None, torch.bfloat16, None, None, None, False)
            return torch.addcmul(mid, fo, (s3 * sout).to(torch.bfloat16) * g2).unsqueeze(0)

        a1 = (x, o0, vs, s0, g1, sp2, g2, wo, so, wgu, sgu, wout, sout)
        cf0 = torch.compile(f0, backend="hpu_backend", dynamic=None, options=opts)
        cf1a = torch.compile(f1a, backend="hpu_backend", dynamic=None, options=opts)
        cf1b = torch.compile(f1b, backend="hpu_backend", dynamic=None, options=opts)
        m0, y0 = bench(lambda: cf0(*a1))
        ma, ya = bench(lambda: cf1a(*a1))
        mb_, yb = bench(lambda: cf1b(*a1))
        print(f"\n--- {tag} (Q={Q}) ---", flush=True)
        print(f"  F0  baseline     : {m0:.3f} ms/L (x32={m0*32:5.1f} ms)", flush=True)
        print(f"  F1a raw to_out   : {ma:.3f} ms/L (x32={ma*32:5.1f} ms, d={(ma-m0)*32:+5.1f}) | rrmse={rrmse_cos(ya,y0)[0]:.4f}%", flush=True)
        print(f"  F1b raw mlp.out  : {mb_:.3f} ms/L (x32={mb_*32:5.1f} ms, d={(mb_-m0)*32:+5.1f}) | rrmse={rrmse_cos(yb,y0)[0]:.4f}%", flush=True)

    print("\n=== C3: 3MP 1-BLK (27K u8_add vs 2-BLK) & 5MP 2-BLK (27K u8_add vs 3-BLK) ===", flush=True)
    rmw = C.CDLL("/tmp/qwen21_fp8_p3_screen/libp3_rmw.so")
    rmw.build_p3_rmw_plan.argtypes = [C.c_char_p, C.c_int, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint,
                                      C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_char_p]
    rmw.build_p3_rmw_plan.restype = C.c_void_p
    rmw.p3_plan_ws.argtypes = [C.c_void_p]; rmw.p3_plan_ws.restype = C.c_uint64
    rmw.p3_launch_plan.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]
    rmw.p3_launch_plan.restype = C.c_int
    rmw.p3_destroy_plan.argtypes = [C.c_void_p]
    addr = lambda t: _data_ptr(t) + t.storage_offset() * t.element_size()

    def run_blocks(Q, vk, blocks, guid):
        kp_tot = sum(b[0] for b in blocks)
        kb = torch.randn((32, kp_tot, 128), dtype=torch.bfloat16, device=dev)
        v128 = torch.randn((32, kp_tot, 128), dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
        qt = torch.randn((32, Q, 128), dtype=torch.bfloat16, device=dev)
        ss = ((Q + 31) // 32) * 32
        plans, ptrs_l, ws_l, bufs = [], [], [], []
        off = 0
        for bi, (bkp, bvk) in enumerate(blocks):
            tile = hpu_attention._rmw_qwen_fp8_expmax_tile(Q, bkp, 2)
            gh = hpu_attention._RMWQwenFP8ExpMaxRuntime._group_heads(32, Q, tile)
            pl = rmw.build_p3_rmw_plan(guid, 1, 128, Q, bkp, bkp, bvk, gh, tile, 2, 4, f"c3_{Q}_{bkp}_{bi}_{guid.decode()}".encode())
            wsb = max(256, int(rmw.p3_plan_ws(pl))); ws = torch.empty(wsb, dtype=torch.uint8, device=dev)
            k_sl = kb[:, off:off+bkp].contiguous(); v_sl = v128[:, off:off+bkp].contiguous()
            ob = torch.empty((32, Q, 128), dtype=torch.bfloat16, device=dev)
            sb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            mb = torch.empty((32, ss), dtype=torch.float32, device=dev)
            ptrs = (C.c_uint64 * 6)(addr(qt), addr(k_sl), addr(v_sl), addr(ob), addr(sb), addr(mb))
            plans.append(pl); ptrs_l.append(ptrs); ws_l.append(ws); bufs.extend([k_sl, v_sl, ob, sb, mb])
            off += bkp
        def go():
            _debug_eager_C.join_pending_pipeline_threads()
            for pl, pt, ws in zip(plans, ptrs_l, ws_l):
                st = rmw.p3_launch_plan(pl, _compute_stream(), pt, addr(ws), 32)
                if st != 0: raise RuntimeError(st)
        ms, _ = bench(go)
        torch.hpu.synchronize()
        for pl in plans: rmw.p3_destroy_plan(pl)
        return ms

    m3_1u8 = run_blocks(12240, 13390, [(13824, 13390)], b"p3c_exp_u8_add_27k")
    m3_2u8 = run_blocks(12240, 13390, [(7168, 7168), (6656, 6222)], b"p3c_exp_u8_add_27k")
    m3_2base = run_blocks(12240, 13390, [(7168, 7168), (6656, 6222)], b"comfy_qwen_expmax_fp8")
    print(f"  3MP pos (Q=12240, kv=13390): base_2blk={m3_2base*32:5.1f} ms | u8_add_2blk={m3_2u8*32:5.1f} ms | u8_add_1blk(27K)={m3_1u8*32:5.1f} ms", flush=True)

    m5_2u8 = run_blocks(20400, 21550, [(11264, 11264), (10752, 10286)], b"p3c_exp_u8_add_27k")
    m5_3base = run_blocks(20400, 21550, [(7680, 7680), (7680, 7680), (6656, 6190)], b"comfy_qwen_expmax_fp8")
    m5_3u8 = run_blocks(20400, 21550, [(7680, 7680), (7680, 7680), (6656, 6190)], b"p3c_exp_u8_add_27k")
    print(f"  5MP pos (Q=20400, kv=21550): base_3blk={m5_3base*32:5.1f} ms | u8_add_3blk={m5_3u8*32:5.1f} ms | u8_add_2blk(27K)={m5_2u8*32:5.1f} ms", flush=True)


if __name__ == "__main__":
    main()
