"""Phase-2 P1 deep hardware screening on Gaudi2:
1. 42-layer numerical accuracy of Schraudolph BF16 exp-max (5.5 VPU ops/128) vs exact exp-max vs P0.
2. Multi-section RMW SRAM probe (2 separate RMW sections: rmw_s + rmw_p, or slot0 + slot1, or p_t non-RMW).
3. Custom 24-core TPC-C moss_expmax_fp8 (Schraudolph, deg-2 pow2, exp_fast_nolut) benchmarked
   directly inside the 24-head Synapse RMW Attention graph (BF16 QK d=128 & FP8 QK d=128) vs P0 (4.61 ms/L)!
"""
import ctypes as C
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.expanduser("~/ComfyUI-Gaudi"))
AUDIT_DIR = Path(os.path.expanduser("~/gaudi2/comfyui-hpu/audit-moss-fp8-dit-p0-2026-11-22"))


def schraudolph_exp240_bf16(delta_bf16):
    import torch
    # z = delta * (128 * log2e) clamped >= -2304.0
    c = torch.tensor(128.0 * 1.4426950408889634, dtype=torch.bfloat16, device=delta_bf16.device)
    z = (delta_bf16 * c).clamp_min(-2304.0)
    zi = z.round().to(torch.int16)
    # 128 * (127 + log2(240) - 0.045) = 17262; exact shift preserves max <= 240
    bits = (zi + 17262).to(torch.int16)
    return bits.view(torch.bfloat16)


def test_part1_schraudolph_accuracy():
    import torch
    import habana_frameworks.torch  # noqa: E402
    from comfy.cli_args import args as comfy_args
    comfy_args.disable_dynamic_vram = True
    comfy_args.disable_pinned_memory = True
    comfy_args.disable_async_offload = True
    comfy_args.disable_xformers = True
    comfy_args.use_pytorch_cross_attention = True
    import comfy.model_management
    import comfy.sd
    from comfy.ldm.modules import hpu_attention
    print("=== PART 1: 42-layer accuracy of Schraudolph BF16 exp-max vs exact exp-max vs P0 ===", flush=True)
    # Quick micro accuracy check first
    d = torch.linspace(-12.0, 0.0, 2048, dtype=torch.bfloat16, device="hpu")
    e_s = schraudolph_exp240_bf16(d).cpu().float()
    e_ref = (240.0 * torch.exp(d.cpu().float()))
    rel = (e_s - e_ref).abs() / e_ref.clamp_min(1e-2)
    print(f"  1D exp240 [-12,0]: max_rel={rel.max():.4f} mean_rel={rel.mean():.4f} at0={e_s[-1]:.2f} (ref=240.0)", flush=True)

    wl = json.loads((AUDIT_DIR / "workload.json").read_text())
    snaps = torch.load(AUDIT_DIR / "snapshots.pt", map_location="cpu", weights_only=False)
    model = comfy.sd.load_diffusion_model(wl["unet_path"], model_options={})
    comfy.model_management.load_models_gpu([model])
    dm = model.model.diffusion_model
    orig_rmw = hpu_attention.rmw_fp8_attention_prepared

    def make_sim(use_schraudolph: bool, fp8_qk: bool = False):
        def sim_rmw(qh, kh, vh):
            H, N, _ = qh.shape
            q = qh[:, :, :128]
            k = kh[:, :N, :128]
            v_bf = vh[:, :N, :].to(torch.bfloat16)
            qk_scale = None
            if fp8_qk:
                k_c = (k.float() - k.float().mean(dim=-2, keepdim=True)).to(k.dtype)
                qs = q.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12) / 240.0
                ks = k_c.abs().amax(dim=(-2, -1), keepdim=True).float().clamp_min(1e-12) / 240.0
                q = torch.ops.hpu.cast_to_fp8_v2(q, qs.reciprocal(), False, False, torch.float8_e4m3fn)[0].to(torch.bfloat16)
                k = torch.ops.hpu.cast_to_fp8_v2(k_c, ks.reciprocal(), False, False, torch.float8_e4m3fn)[0].to(torch.bfloat16)
                qk_scale = qs * ks
            out = torch.empty((H, N, 128), dtype=torch.bfloat16, device=q.device)
            tile = 512
            for s0 in range(0, N, tile):
                s1 = min(N, s0 + tile)
                scores = torch.bmm(q[:, s0:s1, :], k.transpose(1, 2))
                if qk_scale is not None:
                    scores = (scores.float() * qk_scale[:, s0:s1, :]).to(torch.bfloat16)
                m = scores.amax(dim=-1, keepdim=True)
                if use_schraudolph:
                    e240 = schraudolph_exp240_bf16(scores - m)
                else:
                    e240 = (240.0 * torch.exp((scores - m).float())).to(torch.bfloat16)
                inv_sum = 1.0 / e240.float().sum(dim=-1, keepdim=True)
                p_fp8 = torch.ops.hpu.cast_to_fp8_v2(e240, None, False, False, torch.float8_e4m3fn)[0]
                o_raw = torch.bmm(p_fp8.to(torch.bfloat16), v_bf)
                out[:, s0:s1, :] = (o_raw.float() * (128.0 * inv_sum)).to(torch.bfloat16)
            return out
        return sim_rmw

    with torch.inference_mode():
        snap = snaps["pos"]
        x_h, ts_h, ctx_h, pc_h = snap["x"].to("hpu"), snap["timestep"].to("hpu"), snap["context"].to("hpu"), snap["prepared_context"].to("hpu")
        pr_h = dict(snap["prepared_rope"], pe=snap["prepared_rope"]["pe"].to("hpu"), pe_cs=snap["prepared_rope"]["pe_cs"].to("hpu"))
        y_bf = dm._forward(x_h, ts_h, ctx_h, transformer_options={"fp8_attention": False}, prepared_context=pc_h, prepared_rope=pr_h).cpu().float()
        for label, sch, f8 in [
            ("bf16qk_exact_expmax", False, False),
            ("bf16qk_schraudolph_expmax", True, False),
            ("fp8qk_kcenter_schraudolph", True, True),
        ]:
            hpu_attention.rmw_fp8_attention_prepared = make_sim(sch, f8)
            y = dm._forward(x_h, ts_h, ctx_h, transformer_options={}, prepared_context=pc_h, prepared_rope=pr_h).cpu().float()
            diff = y - y_bf
            rrmse = 100.0 * float(diff.pow(2).mean().sqrt() / y_bf.pow(2).mean().sqrt())
            cos = float(torch.nn.functional.cosine_similarity(y.flatten(), y_bf.flatten(), dim=0))
            print(f"  pos {label:28s}: RRMSE={rrmse:6.3f}%  cos={cos:.6f}  MAE={diff.abs().mean():.5f}", flush=True)
        hpu_attention.rmw_fp8_attention_prepared = orig_rmw

    del model
    comfy.model_management.soft_empty_cache()


# Custom TPC-C kernels for moss_expmax_fp8:
# Inputs: S [K_pad, rows] BF16 (TPC dims: d0=K_pad, d1=rows)
# Outputs: P [K_pad, rows] FP8_143, inv_sum [rows] FP32
# Scalar params: valid_keys (int), k_pad (int), rows (int)
KERNEL_SCHRAUDOLPH_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const int n_full = valid_keys & ~127;
    const int rem = valid_keys - n_full;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tail_valid = v_i16_cmp_less_b(lane_id, (short)rem, 0, (bool128){0}, 1, 0);
    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    const bfloat c_scale = (bfloat)184.664965f; // 128 * log2(e)
    const bfloat c_min_z = (bfloat)-2304.0f;   // -18 * 128
    const short c_bias_i16 = (short)17262;     // round(128 * (127 + log2(240) - 0.045))
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int r = r0; r < r1; ++r) {
        // Pass 1: 4-way unrolled BF16 max over [0..valid_keys)
        bfloat128 m0 = (bfloat128)neg_inf;
        bfloat128 m1 = (bfloat128)neg_inf;
        bfloat128 m2 = (bfloat128)neg_inf;
        bfloat128 m3 = (bfloat128)neg_inf;
        int k = 0;
        for (; k + 512 <= n_full; k += 512) {
            bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k,       r, 0, 0, 0}, s_in);
            bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k + 128, r, 0, 0, 0}, s_in);
            bfloat128 s2 = v_bf16_ld_tnsr_b((int5){k + 256, r, 0, 0, 0}, s_in);
            bfloat128 s3 = v_bf16_ld_tnsr_b((int5){k + 384, r, 0, 0, 0}, s_in);
            m0 = v_bf16_max_b(m0, s0, 0, m0, 1, 0);
            m1 = v_bf16_max_b(m1, s1, 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, s2, 0, m2, 1, 0);
            m3 = v_bf16_max_b(m3, s3, 0, m3, 1, 0);
        }
        for (; k < n_full; k += 128) {
            bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in);
            m0 = v_bf16_max_b(m0, s0, 0, m0, 1, 0);
        }
        if (rem > 0) {
            bfloat128 st = v_bf16_ld_tnsr_b((int5){n_full, r, 0, 0, 0}, s_in);
            st = v_bf16_mov_vb((bfloat128)neg_inf, 0, st, tail_valid, 1);
            m0 = v_bf16_max_b(m0, st, 0, m0, 1, 0);
        }
        m0 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        bfloat128 m_vec = v_bf16_reduce_nolut_max(m0);
        // neg_m_scaled = -m * (128 * log2e)
        bfloat128 neg_m_sc = v_bf16_mul_b(m_vec, (bfloat)-184.664965f, 0, m_vec, 1, 0);

        // Pass 2: 2-way (256 elems/iter) Schraudolph BF16 240*exp(s-m) + FP8 store + chunked FP32 sum
        float64 sum_f0 = 0.0f, sum_f1 = 0.0f;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf;
        int flush_cnt = 0;
        int k2 = 0;
        const int n_full256 = valid_keys & ~255;
        for (; k2 < n_full256; k2 += 256) {
            bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k2,       r, 0, 0, 0}, s_in);
            bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k2 + 128, r, 0, 0, 0}, s_in);
            bfloat128 z0 = v_bf16_max_b(v_bf16_mac_b(s0, c_scale, neg_m_sc, 0, 1, 0), c_min_z, 0, s0, 1, 0);
            bfloat128 z1 = v_bf16_max_b(v_bf16_mac_b(s1, c_scale, neg_m_sc, 0, 1, 0), c_min_z, 0, s1, 1, 0);
            short128 i0 = v_convert_bf16_to_i16_b(z0, SW_RHNE, (short128){0}, 1, 0);
            short128 i1 = v_convert_bf16_to_i16_b(z1, SW_RHNE, (short128){0}, 1, 0);
            bfloat128 e0 = (bfloat128)v_i16_add_b(i0, c_bias_i16, 0, i0, 1, 0);
            bfloat128 e1 = (bfloat128)v_i16_add_b(i1, c_bias_i16, 0, i1, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0);
            v_f8_st_tnsr((int5){k2, r, 0, 0, 0}, p_out, q8);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            if (++flush_cnt == 8) {
                float128 fa = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
                sum_f0 = v_f32_add_b(sum_f0, fa.v1, 0, sum_f0, 1, 0);
                sum_f1 = v_f32_add_b(sum_f1, fa.v2, 0, sum_f1, 1, 0);
                acc0 = zero_bf; acc1 = zero_bf; flush_cnt = 0;
            }
        }
        // Handle remaining [n_full256 .. k_pad) (at most 1 vector of 256!)
        if (k2 < k_pad) {
            bfloat128 e0 = zero_bf, e1 = zero_bf;
            if (k2 < valid_keys) {
                bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k2, r, 0, 0, 0}, s_in);
                bfloat128 z0 = v_bf16_max_b(v_bf16_mac_b(s0, c_scale, neg_m_sc, 0, 1, 0), c_min_z, 0, s0, 1, 0);
                e0 = (bfloat128)v_i16_add_b(v_convert_bf16_to_i16_b(z0, SW_RHNE, (short128){0}, 1, 0), c_bias_i16, 0, (short128){0}, 1, 0);
                if (k2 + 128 > valid_keys) {
                    e0 = v_bf16_mov_vb(zero_bf, 0, e0, tail_valid, 1);
                }
                acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            }
            if (k2 + 128 < valid_keys) {
                bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k2 + 128, r, 0, 0, 0}, s_in);
                bfloat128 z1 = v_bf16_max_b(v_bf16_mac_b(s1, c_scale, neg_m_sc, 0, 1, 0), c_min_z, 0, s1, 1, 0);
                e1 = (bfloat128)v_i16_add_b(v_convert_bf16_to_i16_b(z1, SW_RHNE, (short128){0}, 1, 0), c_bias_i16, 0, (short128){0}, 1, 0);
                if (k2 + 256 > valid_keys) {
                    e1 = v_bf16_mov_vb(zero_bf, 0, e1, tail_valid, 1);
                }
                acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            }
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0);
            v_f8_st_tnsr((int5){k2, r, 0, 0, 0}, p_out, q8);
        }
        float128 fa = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        sum_f0 = v_f32_add_b(sum_f0, fa.v1, 0, sum_f0, 1, 0);
        sum_f1 = v_f32_add_b(sum_f1, fa.v2, 0, sum_f1, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(sum_f0, sum_f1, 0, sum_f0, 1, 0));
        float64 inv_s = (float64)128.0f / tot; // multiplied by 128 to match P0 out_scales convention!
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, inv_s, 0, 0);
    }
}
"""

KERNEL_DEG2_C = r"""
void main(tensor s_in, tensor p_out, tensor inv_sum_out, int valid_keys, int k_pad, int rows) {
    const int5 begin = get_index_space_offset();
    const int5 end = begin + get_index_space_size();
    const int r0 = begin[0];
    const int r1 = (end[0] < rows) ? end[0] : rows;
    if (r0 >= r1) return;

    const int n_full = valid_keys & ~127;
    const int rem = valid_keys - n_full;
    const short128 lane_id = (short128)read_lane_id_2b_b();
    const bool128 tail_valid = v_i16_cmp_less_b(lane_id, (short)rem, 0, (bool128){0}, 1, 0);
    const bfloat neg_inf = (bfloat)-3.38953139e38f;
    const bfloat log2e = (bfloat)1.44269504f;
    const bfloat c_min_y = (bfloat)-18.0f;
    const bfloat c0 = (bfloat)0.9974f;
    const bfloat c1 = (bfloat)0.6552f;
    const bfloat c2 = (bfloat)0.3448f;
    const bfloat128 zero_bf = (bfloat128)0.0f;
    const minifloat256 zero_f8 = (minifloat256)0;

    for (int r = r0; r < r1; ++r) {
        bfloat128 m0 = (bfloat128)neg_inf, m1 = (bfloat128)neg_inf, m2 = (bfloat128)neg_inf, m3 = (bfloat128)neg_inf;
        int k = 0;
        for (; k + 512 <= n_full; k += 512) {
            m0 = v_bf16_max_b(m0, v_bf16_ld_tnsr_b((int5){k,       r, 0, 0, 0}, s_in), 0, m0, 1, 0);
            m1 = v_bf16_max_b(m1, v_bf16_ld_tnsr_b((int5){k + 128, r, 0, 0, 0}, s_in), 0, m1, 1, 0);
            m2 = v_bf16_max_b(m2, v_bf16_ld_tnsr_b((int5){k + 256, r, 0, 0, 0}, s_in), 0, m2, 1, 0);
            m3 = v_bf16_max_b(m3, v_bf16_ld_tnsr_b((int5){k + 384, r, 0, 0, 0}, s_in), 0, m3, 1, 0);
        }
        for (; k < n_full; k += 128) m0 = v_bf16_max_b(m0, v_bf16_ld_tnsr_b((int5){k, r, 0, 0, 0}, s_in), 0, m0, 1, 0);
        if (rem > 0) {
            bfloat128 st = v_bf16_mov_vb((bfloat128)neg_inf, 0, v_bf16_ld_tnsr_b((int5){n_full, r, 0, 0, 0}, s_in), tail_valid, 1);
            m0 = v_bf16_max_b(m0, st, 0, m0, 1, 0);
        }
        m0 = v_bf16_max_b(v_bf16_max_b(m0, m1, 0, m0, 1, 0), v_bf16_max_b(m2, m3, 0, m2, 1, 0), 0, m0, 1, 0);
        bfloat128 m_vec = v_bf16_reduce_nolut_max(m0);
        // bias = log2(240) - m * log2e
        bfloat128 bias = v_bf16_mac_b(m_vec, (bfloat)-1.44269504f, (bfloat)7.9068906f, 0, 1, 0);

        float64 sum_f0 = 0.0f, sum_f1 = 0.0f;
        bfloat128 acc0 = zero_bf, acc1 = zero_bf;
        int flush_cnt = 0;
        const int n_full256 = valid_keys & ~255;
        int k2 = 0;
        for (; k2 < n_full256; k2 += 256) {
            bfloat128 s0 = v_bf16_ld_tnsr_b((int5){k2,       r, 0, 0, 0}, s_in);
            bfloat128 s1 = v_bf16_ld_tnsr_b((int5){k2 + 128, r, 0, 0, 0}, s_in);
            bfloat128 y0 = v_bf16_max_b(v_bf16_mac_b(s0, log2e, bias, 0, 1, 0), c_min_y, 0, s0, 1, 0);
            bfloat128 y1 = v_bf16_max_b(v_bf16_mac_b(s1, log2e, bias, 0, 1, 0), c_min_y, 0, s1, 1, 0);
            bfloat128 n0 = v_bf16_nearbyint_b(y0, SW_RD, y0, 1, 0);
            bfloat128 n1 = v_bf16_nearbyint_b(y1, SW_RD, y1, 1, 0);
            bfloat128 f0 = v_bf16_sub_b(y0, n0, 0, y0, 1, 0);
            bfloat128 f1 = v_bf16_sub_b(y1, n1, 0, y1, 1, 0);
            short128 ni0 = v_convert_bf16_to_i16_b(n0, SW_RD, (short128){0}, 1, 0);
            short128 ni1 = v_convert_bf16_to_i16_b(n1, SW_RD, (short128){0}, 1, 0);
            bfloat128 p0 = v_bf16_mac_b(f0, v_bf16_mac_b(f0, c2, c1, 0, 1, 0), c0, 0, 1, 0);
            bfloat128 p1 = v_bf16_mac_b(f1, v_bf16_mac_b(f1, c2, c1, 0, 1, 0), c0, 0, 1, 0);
            bfloat128 e0 = v_bf16_form_fp_num_ie_b((char256)ni0, zero_bf, p0, SW_ADD_BIAS | SW_FORCE_SIGN0 | SW_EXP_IS_NUM, p0, 1, 0);
            bfloat128 e1 = v_bf16_form_fp_num_ie_b((char256)ni1, zero_bf, p1, SW_ADD_BIAS | SW_FORCE_SIGN0 | SW_EXP_IS_NUM, p1, 1, 0);
            minifloat256 q8 = v_convert_bf16_to_f8_all_b((bfloat256){e0, e1}, SW_RHNE | SW_LINEAR | SW_CLIP_FP, zero_f8, 1, 0);
            v_f8_st_tnsr((int5){k2, r, 0, 0, 0}, p_out, q8);
            acc0 = v_bf16_add_b(acc0, e0, 0, acc0, 1, 0);
            acc1 = v_bf16_add_b(acc1, e1, 0, acc1, 1, 0);
            if (++flush_cnt == 8) {
                float128 fa = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
                sum_f0 = v_f32_add_b(sum_f0, fa.v1, 0, sum_f0, 1, 0);
                sum_f1 = v_f32_add_b(sum_f1, fa.v2, 0, sum_f1, 1, 0);
                acc0 = zero_bf; acc1 = zero_bf; flush_cnt = 0;
            }
        }
        if (k2 < k_pad) {
            v_f8_st_tnsr((int5){k2, r, 0, 0, 0}, p_out, zero_f8);
        }
        float128 fa = v_convert_bf16_to_f32_all_b(v_bf16_add_b(acc0, acc1, 0, acc0, 1, 0), 0, (float128){0}, 1, 0);
        sum_f0 = v_f32_add_b(sum_f0, fa.v1, 0, sum_f0, 1, 0);
        sum_f1 = v_f32_add_b(sum_f1, fa.v2, 0, sum_f1, 1, 0);
        float64 tot = v_f32_reduce_nolut_add(v_f32_add_b(sum_f0, sum_f1, 0, sum_f0, 1, 0));
        float64 inv_s = (float64)128.0f / tot;
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, inv_sum_out, inv_s, 0, 0);
    }
}
"""

GLUE_CPP = r"""
#include <tpc_kernel_lib_interface.h>
#include <cstdint>
#include <cstring>

using namespace tpc_lib_api;

struct ExpMaxParams { int32_t valid_keys; };

extern "C" const unsigned char _binary_sch_elf_start[];
extern "C" const unsigned char _binary_sch_elf_end[];
extern "C" const unsigned char _binary_deg2_elf_start[];
extern "C" const unsigned char _binary_deg2_elf_end[];

static GlueCodeReturn copy_elf(HabanaKernelInstantiation* out, const unsigned char* s, const unsigned char* e) {
    const uint32_t cap = out->kernel.elfSize;
    out->kernel.elfSize = static_cast<uint32_t>(e - s);
    if (!out->kernel.kernelElf || cap < out->kernel.elfSize) return GLUE_INSUFFICIENT_ELF_BUFFER;
    std::memcpy(out->kernel.kernelElf, s, out->kernel.elfSize);
    return GLUE_SUCCESS;
}

extern "C" uint64_t GetLibVersion() { return 1; }
extern "C" GlueCodeReturn GetKernelGuids(DeviceId deviceId, uint32_t* kernelCount, GuidInfo* guids) {
    const uint32_t cap = *kernelCount;
    *kernelCount = (deviceId == DEVICE_ID_GAUDI2) ? 2 : 0;
    const char* names[2] = {"probe_moss_expmax_sch_fp8", "probe_moss_expmax_deg2_fp8"};
    if (guids && cap >= 2 && *kernelCount) {
        for (int i = 0; i < 2; ++i) {
            std::memset(&guids[i], 0, sizeof(GuidInfo));
            std::strcpy(guids[i].name, names[i]);
        }
    }
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn GetShapeInference(DeviceId device, const ShapeInferenceParams* p, ShapeInferenceOutput* out) {
    if (device != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const auto& sg = p->inputTensors[0]->geometry;
    auto& o0 = out->outputTensors[0]->geometry;
    o0 = sg; o0.dataType = DATA_F8_143;
    auto& o1 = out->outputTensors[1]->geometry;
    std::memset(&o1, 0, sizeof(TensorGeometry));
    o1.dims = 1; o1.dataType = DATA_F32;
    o1.maxSizes[0] = o1.minSizes[0] = sg.maxSizes[1];
    return GLUE_SUCCESS;
}
extern "C" GlueCodeReturn InstantiateTpcKernel(HabanaKernelParams* p, HabanaKernelInstantiation* out) {
    if (p->deviceId != DEVICE_ID_GAUDI2) return GLUE_NODE_NOT_FOUND;
    const char* name = p->guid.name;
    bool is_sch = !std::strcmp(name, "probe_moss_expmax_sch_fp8");
    bool is_d2  = !std::strcmp(name, "probe_moss_expmax_deg2_fp8");
    if (!is_sch && !is_d2) return GLUE_NODE_NOT_FOUND;
    const auto* prm = static_cast<const ExpMaxParams*>(p->nodeParams.nodeParams);
    const auto& sg = p->inputTensors[0].geometry;
    uint64_t k_pad = sg.maxSizes[0];
    uint64_t rows = sg.maxSizes[1];
    out->indexSpaceRank = 1;
    out->indexSpaceGeometry[0] = rows;
    out->auxiliaryTensorNr = 0;
    out->preferredSplitDim = 0;
    auto& ia = out->inputTensorAccessPattern[0];
    std::memset(&ia, 0, sizeof(TensorAccessPattern));
    ia.allRequired = 0; ia.fullyAccessedOnce = 1;
    ia.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    ia.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o0 = out->outputTensorAccessPattern[0];
    std::memset(&o0, 0, sizeof(TensorAccessPattern));
    o0.allRequired = 0; o0.noRmwAccess = 1; o0.fullyWritten = 1;
    o0.mapping[0] = {0, 0.0f, 0.0f, float(k_pad - 1), true};
    o0.mapping[1] = {0, 1.0f, 0.0f, 0.0f, false};
    auto& o1 = out->outputTensorAccessPattern[1];
    std::memset(&o1, 0, sizeof(TensorAccessPattern));
    o1.allRequired = 0; o1.noRmwAccess = 1; o1.fullyWritten = 1;
    o1.mapping[0] = {0, 1.0f, 0.0f, 0.0f, false};
    uint32_t sp[] = {uint32_t(prm->valid_keys), uint32_t(k_pad), uint32_t(rows)};
    std::memcpy(out->kernel.scalarParams, sp, sizeof(sp));
    out->kernel.paramsNr = 3;
    return copy_elf(out, is_sch ? _binary_sch_elf_start : _binary_deg2_elf_start,
                         is_sch ? _binary_sch_elf_end   : _binary_deg2_elf_end);
}
"""

RMW_CUSTOM_CPP = r"""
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
    ~Plan() {
        if (recipe) synRecipeDestroy(recipe);
        if (graph) synGraphDestroy(graph);
        for (auto s : sections) synSectionDestroy(s);
    }
};
static void chk(synStatus st, const char* op) {
    if (st != synSuccess) { fprintf(stderr, "[RMW_P1] %s failed: %d\n", op, int(st)); throw std::runtime_error(op); }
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

// sram_mode:
//   0: single rmw_sec, s & p non-overlapping (slot_stride = score+prob)
//   1: two separate rmw sections (rmw_s for s, rmw_p for p)
//   2: rmw_s for s, p has sec=nullptr (Synapse auto-SRAM!)
//   3: per-slot separate rmw sections (rmw_s0, rmw_s1, rmw_p0, rmw_p1 -> test >16 MiB total!)
//   4: single rmw_sec, s & p aliased at off (ONLY safe for vendor softmax, NOT custom!)
// sm_kind: 0=vendor SOFTMAX_HF8_1B, 1=probe_moss_expmax_sch_fp8, 2=probe_moss_expmax_deg2_fp8
extern "C" void* build_p1_plan(unsigned queries, unsigned keys, unsigned valid_keys, unsigned qk_dim,
                               unsigned group_heads, unsigned tile, unsigned slots,
                               int qk_fp8, int sm_kind, int sram_mode, const char* rname) {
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
        plan->head_strides[4] = (sm_kind == 0) ? 0 : inv_head_stride;
        plan->head_strides[5] = 0;

        chk(synGraphCreate(&plan->graph, synDeviceGaudi2), "g");
        std::vector<synSectionHandle> io;
        int n_io = (sm_kind == 0) ? 6 : 5;
        for (int i = 0; i < n_io; ++i) io.push_back(mk_sec(*plan, true, false));

        synSectionHandle rmw_s = mk_sec(*plan, false, true);

        unsigned tiles_per_head = (queries + tile - 1) / tile;
        unsigned nops = group_heads * tiles_per_head;
        unsigned axis1 = 1, axis0 = 0;

        synTensor q_full = mk_p(*plan, "q", 0, 0, 2, qk_dim, queries * group_heads, 1, qk_dt, io[0]);
        synTensor k_full = mk_p(*plan, "k", 1, 0, 2, qk_dim, keys * group_heads, 1, qk_dt, io[1]);
        synTensor v_full = mk_p(*plan, "v", 2, 0, 2, 128, keys * group_heads, 1, syn_type_fp8_143, io[2]);
        synTensor o_full = mk_p(*plan, "o", 3, 0, 2, 128, queries * group_heads, 1, syn_type_bf16, io[3]);
        synTensor b4_t = nullptr, b5_t = nullptr;
        std::vector<synTensor> inv_h(group_heads, nullptr);
        if (sm_kind == 0) {
            b4_t = mk_p(*plan, "sin", 4, 0, 1, 1, 1, 1, syn_type_float, io[4]);
            b5_t = mk_p(*plan, "sout", 5, 0, 1, 1, 1, 1, syn_type_float, io[5]);
        } else {
            for (unsigned h = 0; h < group_heads; ++h) {
                inv_h[h] = mk_p(*plan, "inv_h" + std::to_string(h), 4, h * inv_head_stride, 1, queries, 1, 1, syn_type_float, io[4]);
            }
        }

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
                if (sm_kind != 0) inv_t[op] = mk_t(*plan, "inv" + std::to_string(op), 1, rows, 1, 1, syn_type_float, nullptr, 0);
                op_h[op] = h; op_r[op] = rows;
            }
        }
        chk(synNodeCreate(plan->graph, &q_full, q_t.data(), 1, nops, &axis1, sizeof(axis1), "split", "sq", nullptr, nullptr), "sq");
        chk(synNodeCreate(plan->graph, o_t.data(), &o_full, nops, 1, &axis1, sizeof(axis1), "concat", "co", nullptr, nullptr), "co");
        if (sm_kind != 0) {
            for (unsigned h = 0; h < group_heads; ++h) {
                chk(synNodeCreate(plan->graph, &inv_t[h * tiles_per_head], &inv_h[h], tiles_per_head, 1, &axis0, sizeof(axis0), "concat", ("cinv" + std::to_string(h)).c_str(), nullptr, nullptr), "cinv");
            }
        }

        // sram_mode:
        //   0: single rmw_sec, 2*(s+p) non-overlapping (tile<=320)
        //   4: single rmw_sec, s & p aliased at off (tile<=480)
        //   5: single rmw_sec, 2*s + 1*p_shared non-overlapping (tile<=384, av[i-1] -> em[i])
        std::vector<synTensor> s_t(nops), sv_t(nops), pv_t(nops), p_t(nops);
        for (unsigned i = 0; i < nops; ++i) {
            unsigned sl = i % slots;
            std::string suf = std::to_string(i);
            uint64_t soff = 0, poff = 0;
            if (sram_mode == 0) {
                soff = sl * (score_bytes + prob_bytes);
                poff = soff + score_bytes;
            } else if (sram_mode == 5) {
                soff = sl * score_bytes;
                poff = slots * score_bytes;
            } else {
                soff = sl * score_bytes;
                poff = soff;
            }
            s_t[i] = mk_t(*plan, "s" + suf, 2, keys, op_r[i], 1, syn_type_bf16, rmw_s, soff);
            p_t[i] = mk_t(*plan, "p" + suf, 2, keys, op_r[i], 1, syn_type_fp8_143, rmw_s, poff);
            if (sm_kind == 0 || sram_mode == 4) {
                sv_t[i] = mk_t(*plan, "sv" + suf, 3, keys, op_r[i], 1, syn_type_bf16, nullptr, 0);
                pv_t[i] = mk_t(*plan, "pv" + suf, 3, keys, op_r[i], 1, syn_type_fp8_143, nullptr, 0);
            }
        }

        synGEMMParams qk_p(false, true), av_p(false, false);
        ns_Softmax::ParamsV8 sm_p{};
        sm_p.dim = 0; sm_p.dataTypeSize = DATA_32BIT; sm_p.validCountAxis = -1; sm_p.mode = SOFTMAX_HF8_1B;
        ExpMaxParams em_p{int32_t(valid_keys)};

        std::vector<synNodeId> qk_id(nops), sm_id(nops), av_id(nops);
        auto emit_qk = [&](unsigned i) {
            std::string suf = std::to_string(i);
            synTensor in[] = {q_t[i], k_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, in, &s_t[i], 2, 1, &qk_p, sizeof(qk_p), "gemm", ("qk" + suf).c_str(), &qk_id[i], nullptr, nullptr), "qk");
            if (sm_kind == 0) chk(synNodeCreate(plan->graph, &s_t[i], &sv_t[i], 1, 1, nullptr, 0, "reshape", ("r1_" + suf).c_str(), nullptr, nullptr), "r1");
        };
        auto emit_sp = [&](unsigned i) {
            std::string suf = std::to_string(i);
            if (sm_kind == 0) {
                synTensor in[] = {sv_t[i], b4_t, b5_t};
                chk(synNodeCreateWithId(plan->graph, in, &pv_t[i], 3, 1, &sm_p, sizeof(sm_p), "softmax_fwd_hf8", ("sm" + suf).c_str(), &sm_id[i], nullptr, nullptr), "sm");
                chk(synNodeCreate(plan->graph, &pv_t[i], &p_t[i], 1, 1, nullptr, 0, "reshape", ("r2_" + suf).c_str(), nullptr, nullptr), "r2");
            } else {
                const char* guid = (sm_kind == 1) ? "probe_moss_expmax_sch_fp8" : "probe_moss_expmax_deg2_fp8";
                synTensor outs[] = {p_t[i], inv_t[i]};
                chk(synNodeCreateWithId(plan->graph, &s_t[i], outs, 1, 2, &em_p, sizeof(em_p), guid, ("em" + suf).c_str(), &sm_id[i], nullptr, nullptr), "em");
            }
            synTensor ain[] = {p_t[i], v_h[op_h[i]]};
            chk(synNodeCreateWithId(plan->graph, ain, &o_t[i], 2, 1, &av_p, sizeof(av_p), "gemm", ("av" + suf).c_str(), &av_id[i], nullptr, nullptr), "av");
        };
        emit_qk(0);
        for (unsigned i = 1; i < nops; ++i) { emit_qk(i); emit_sp(i - 1); }
        emit_sp(nops - 1);
        for (unsigned i = 0; i < nops; ++i) {
            if (i >= slots) chk(synNodeDependencySet(plan->graph, &av_id[i - slots], &qk_id[i], 1, 1), "slot");
            if (sram_mode == 5 && i >= 1) {
                // p_shared is reused across consecutive tiles: AV(i-1) must finish reading p before EM(i) writes p!
                chk(synNodeDependencySet(plan->graph, &av_id[i - 1], &sm_id[i], 1, 1), "p_reuse");
                // Also EM(i) reads s[i%2], so QK(i+2) only needs EM(i) done (not AV(i))!
                if (i >= slots) chk(synNodeDependencySet(plan->graph, &sm_id[i - slots], &qk_id[i], 1, 1), "s_reuse");
            }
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
extern "C" uint64_t p1_ws(void* h) { return static_cast<Plan*>(h)->workspace; }
extern "C" int p1_launch(void* h, void* st, const uint64_t* base, uint64_t ws, unsigned heads) {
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
extern "C" void p1_destroy(void* h) { delete static_cast<Plan*>(h); }
"""


def build_tpc_and_run_part2(tmp: Path):
    print("\n=== PART 2: Build custom moss_expmax_fp8 TPC-C kernels & benchmark inside RMW Attention ===", flush=True)
    # Compile TPC kernels + glue .so
    (tmp / "sch.c").write_text(KERNEL_SCHRAUDOLPH_C)
    (tmp / "deg2.c").write_text(KERNEL_DEG2_C)
    (tmp / "glue.cpp").write_text(GLUE_CPP)
    tpc_cc = "/opt/habanalabs/bin/tpc-clang"
    for k in ("sch", "deg2"):
        subprocess.run([tpc_cc, "-march=gaudi2", "-O2", "-c", str(tmp / f"{k}.c"), "-o", str(tmp / f"{k}.elf")], check=True)
        subprocess.run(["objcopy", "-I", "binary", "-O", "elf64-x86-64", "-B", "i386:x86-64", f"{k}.elf", f"{k}_bin.o"], cwd=tmp, check=True)
    glue_so = tmp / "libprobe_p1_tpc.so"
    subprocess.run([
        "g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs",
        str(tmp / "glue.cpp"), str(tmp / "sch_bin.o"), str(tmp / "deg2_bin.o"),
        "-o", str(glue_so),
    ], check=True)
    print(f"Built {glue_so}", flush=True)
    # Re-exec child process with GC_KERNEL_PATH including glue_so so Synapse loads our custom TPC kernels!
    env = os.environ.copy()
    env["GC_KERNEL_PATH"] = env.get("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so") + ":" + str(glue_so)
    env["P1_SCREEN_CHILD_DIR"] = str(tmp)
    subprocess.run([sys.executable, __file__, "--part2-child"], env=env, check=True)


def run_part2_child(tmp: Path):
    import torch
    import habana_frameworks.torch  # noqa: E402
    from habana_frameworks.torch.utils import _debug_eager_C
    from habana_frameworks.torch.utils.experimental import _compute_stream, _data_ptr

    cpp = tmp / "rmw_p1.cpp"
    so = tmp / "rmw_p1.so"
    cpp.write_text(RMW_CUSTOM_CPP)
    subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-I/usr/include/habanalabs", str(cpp), "-L/usr/lib/habanalabs", "-lSynapse", "-o", str(so)], check=True)
    lib = C.CDLL(str(so))
    lib.build_p1_plan.argtypes = [C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_uint, C.c_int, C.c_int, C.c_int, C.c_char_p]
    lib.build_p1_plan.restype = C.c_void_p
    lib.p1_ws.argtypes = [C.c_void_p]; lib.p1_ws.restype = C.c_uint64
    lib.p1_launch.argtypes = [C.c_void_p, C.c_void_p, C.POINTER(C.c_uint64), C.c_uint64, C.c_uint]; lib.p1_launch.restype = C.c_int
    lib.p1_destroy.argtypes = [C.c_void_p]; lib.p1_destroy.restype = None

    Q, K, H = 8506, 8576, 24
    inv_stride_elems = ((Q + 31) // 32) * 32
    torch.manual_seed(42)
    sin = torch.tensor([1.0], dtype=torch.float32, device="hpu")
    sout = torch.tensor([128.0], dtype=torch.float32, device="hpu")
    inv_sum = torch.empty((H, inv_stride_elems), dtype=torch.float32, device="hpu")
    out = torch.empty((H, Q, 128), dtype=torch.bfloat16, device="hpu")
    q_bf128 = torch.randn((H, Q, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128 = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.25
    k_bf128[:, Q:, :] = 50.0  # poison padded keys to verify masking works!
    v_bf = torch.randn((H, K, 128), dtype=torch.bfloat16, device="hpu") * 0.5
    v_bf[:, Q:, :] = 100.0
    v_fp8 = torch.ops.hpu.cast_to_fp8_v2(v_bf, None, False, False, torch.float8_e4m3fn)[0]
    q_fp8 = torch.ops.hpu.cast_to_fp8_v2(q_bf128, None, False, False, torch.float8_e4m3fn)[0]
    k_fp8 = torch.ops.hpu.cast_to_fp8_v2(k_bf128, None, False, False, torch.float8_e4m3fn)[0]

    # Exact PyTorch reference for head 0 (BF16 QK d=128 on valid keys 0..Q)
    with torch.inference_mode():
        s_ref = torch.matmul(q_bf128[0, :512].float(), k_bf128[0, :Q].float().T)
        p_ref = torch.softmax(s_ref, dim=-1)
        o_ref = torch.matmul(p_ref, v_fp8[0, :Q].float()).cpu() * 128.0  # matches inv_sum=128/sum

    configs = [
        # (name, qk_fp8, sm_kind, sram_mode, tile, gh)
        ("vendor1B_bf16_m4_t480",   0, 0, 4, 480, 4),
        ("sch_bf16_m0_t320_g4",     0, 1, 0, 320, 4),
        ("sch_bf16_m5_t384_g4",     0, 1, 5, 384, 4),
        ("sch_bf16_m5_t384_g6",     0, 1, 5, 384, 6),
        ("sch_bf16_m5_t384_g8",     0, 1, 5, 384, 8),
        ("sch_bf16_m4_t480_g4",     0, 1, 4, 480, 4),
        ("sch_fp8_m0_t320_g4",      1, 1, 0, 320, 4),
        ("sch_fp8_m5_t384_g4",      1, 1, 5, 384, 4),
        ("sch_fp8_m5_t384_g8",      1, 1, 5, 384, 8),
        ("sch_fp8_m4_t480_g4",      1, 1, 4, 480, 4),
        ("deg2_bf16_m0_t320_g4",    0, 2, 0, 320, 4),
        ("deg2_bf16_m5_t384_g4",    0, 2, 5, 384, 4),
        ("deg2_fp8_m0_t320_g4",     1, 2, 0, 320, 4),
        ("deg2_fp8_m5_t384_g4",     1, 2, 5, 384, 4),
    ]

    for name, qk_fp8, sm_kind, sram_mode, tile, gh in configs:
        plan = lib.build_p1_plan(Q, K, Q, 128, gh, tile, 2, qk_fp8, sm_kind, sram_mode, name.encode())
        if not plan:
            print(f"  {name:26s}: COMPILE FAILED", flush=True)
            continue
        ws_b = max(256, int(lib.p1_ws(plan)))
        ws = torch.empty(ws_b, dtype=torch.uint8, device="hpu")
        qt = q_fp8 if qk_fp8 else q_bf128
        kt = k_fp8 if qk_fp8 else k_bf128
        b4 = sin if sm_kind == 0 else inv_sum
        b5 = sout
        _debug_eager_C.join_pending_pipeline_threads()
        ptrs = (C.c_uint64 * 6)(_data_ptr(qt), _data_ptr(kt), _data_ptr(v_fp8), _data_ptr(out), _data_ptr(b4), _data_ptr(b5))
        st = lib.p1_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        if st != 0:
            print(f"  {name:26s} (ws={ws_b}): LAUNCH FAILED st={st}", flush=True)
            lib.p1_destroy(plan)
            continue
        acc_str = ""
        if sm_kind != 0 and qk_fp8 == 0:
            o_act = (out[0, :512].cpu().float() * inv_sum[0, :512].cpu().unsqueeze(-1))
            rrmse = 100.0 * float((o_act - o_ref).pow(2).mean().sqrt() / o_ref.pow(2).mean().sqrt())
            acc_str = f" | rrmse={rrmse:.2f}% fin={bool(torch.isfinite(o_act).all())}"
        for _ in range(3):
            lib.p1_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
        torch.hpu.synchronize()
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            lib.p1_launch(plan, _compute_stream(), ptrs, _data_ptr(ws), H)
            torch.hpu.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
        med = statistics.median(ts)
        print(f"  {name:26s} (ws={ws_b:9d}): {med:6.3f} ms/L (x42={med*42:6.1f} ms){acc_str}", flush=True)
        lib.p1_destroy(plan)


if __name__ == "__main__":
    if "--part2-child" in sys.argv:
        run_part2_child(Path(os.environ["P1_SCREEN_CHILD_DIR"]))
    else:
        if "--skip-part1" not in sys.argv:
            test_part1_schraudolph_accuracy()
        tmp = Path(tempfile.mkdtemp(prefix="p1_tpc_screen_"))
        try:
            build_tpc_and_run_part2(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
