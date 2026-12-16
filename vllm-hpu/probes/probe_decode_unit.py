#!/usr/bin/env python3
"""Fast single-layer DirectQwen4DecodeEngine exact parity + hang-isolator probe on Card 0."""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

if (Path.home() / "vllm-hpu" / "vllm-gaudi-dev").is_dir():
    sys.path.insert(0, str(Path.home() / "vllm-hpu" / "vllm-gaudi-dev"))

from vllm_gaudi.ops.hpu_direct import (
    configure_scal_env,
    get_runtime,
    kernel_build_dir,
    load_direct_ext,
    tensor_device_ptr,
)

configure_scal_env(force=True)
os.environ.setdefault("PT_HPU_LAZY_MODE", "0")
os.environ.setdefault("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so")

import habana_frameworks.torch as htorch  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to("cpu", dtype=torch.float64).reshape(-1)
    bf = b.detach().to("cpu", dtype=torch.float64).reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def quant_fp8(w: torch.Tensor, fp8_max: float = 224.0):
    wf = w.float()
    sc = (wf.abs().amax(dim=-1) + 1e-8) / fp8_max
    q = (wf / sc.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).contiguous()
    return q, sc.to(torch.float32).contiguous()


def ref_gemma_rmsnorm(x: torch.Tensor, w_p1: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rs = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rs * w_p1.float()).to(x.dtype)


def ref_hc(hyper: torch.Tensor, prev_out, prev_inj, norm_p1, w_down, w_inj, w_up, use_combine: bool):
    if prev_out is not None:
        h = hyper.unflatten(-1, (4, 2048)).float()
        if prev_inj is None:
            h = h + prev_out.float().unsqueeze(-2)
        else:
            h = h + prev_out.float().unsqueeze(-2) * prev_inj.float().unsqueeze(-1)
        hyper = h.flatten(-2).to(torch.bfloat16)
    xn = ref_gemma_rmsnorm(hyper.unflatten(-1, (4, 2048)), norm_p1.unflatten(-1, (4, 2048))).flatten(-2)
    down = F.silu(F.linear(xn.float(), w_down.float()) * 0.25)
    gate = torch.sigmoid(F.linear(down, w_up.float())).unflatten(-1, (4, 2048))
    mixed = (gate * xn.unflatten(-1, (4, 2048)).float()).mean(dim=-2).to(torch.bfloat16)
    inj = (2.0 * torch.sigmoid(F.linear(xn.float(), w_inj.float()) * 0.25)).to(torch.bfloat16) if use_combine else None
    return hyper, mixed, inj


def make_hc_bundle(ext, dev, use_combine=True):
    norm_p1 = (1.0 + 0.05 * torch.randn(8192, device=dev, dtype=torch.bfloat16)).contiguous()
    w_down = (0.02 * torch.randn(256, 8192, device=dev, dtype=torch.bfloat16)).contiguous()
    w_inj = (0.02 * torch.randn(4, 8192, device=dev, dtype=torch.bfloat16)).contiguous()
    w_up = (0.02 * torch.randn(8192, 256, device=dev, dtype=torch.bfloat16)).contiguous()

    w_di = torch.zeros((320, 8192), device=dev, dtype=torch.bfloat16)
    w_di[:256] = w_down
    if use_combine:
        w_di[256:260] = w_inj
    w_di_f8, w_di_sc = quant_fp8(w_di)
    w_di_sc[260:] = 0.0
    w_up_f8, w_up_sc = quant_fp8(w_up)

    hw = ext.DirectHcWeights()
    hw.norm_w_p1 = tensor_device_ptr(norm_p1)
    hw.w_di_fp8 = tensor_device_ptr(w_di_f8)
    hw.w_di_sc = tensor_device_ptr(w_di_sc)
    hw.w_up_fp8 = tensor_device_ptr(w_up_f8)
    hw.w_up_sc = tensor_device_ptr(w_up_sc)
    refs = (norm_p1, w_down, w_inj, w_up, w_di_f8, w_di_sc, w_up_f8, w_up_sc)
    return hw, refs


def make_moe_bundle(dev):
    w_rt = (0.03 * torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)).contiguous()
    w_se_gu = (0.02 * torch.randn(1024, 2048, device=dev, dtype=torch.bfloat16)).contiguous()
    w_se_g = (0.05 * torch.randn(1, 2048, device=dev, dtype=torch.bfloat16)).contiguous()
    w_se_dn = (0.02 * torch.randn(2048, 512, device=dev, dtype=torch.bfloat16)).contiguous()
    w_rs = torch.zeros((1408, 2048), device=dev, dtype=torch.bfloat16)
    w_rs[:256] = w_rt
    w_rs[256:1280] = w_se_gu
    w_rs[1280:1281] = w_se_g
    w_rs_f8, w_rs_sc = quant_fp8(w_rs)
    w_rs_sc[1281:] = 0.0
    w_dn_f8, w_dn_sc = quant_fp8(w_se_dn)

    w13 = (0.02 * torch.randn(256, 1024, 2048, dtype=torch.bfloat16))
    w13_f8_orig, w13_sc = quant_fp8(w13)
    w13_t = w13_f8_orig.view(torch.uint8).transpose(1, 2).contiguous().view(torch.float8_e4m3fn).to(dev)
    w13_sc = w13_sc.to(dev)

    w2 = (0.02 * torch.randn(256, 2048, 512, dtype=torch.bfloat16))
    w2_f8_orig, w2_sc = quant_fp8(w2)
    w2_t = w2_f8_orig.view(torch.uint8).transpose(1, 2).contiguous().view(torch.float8_e4m3fn).to(dev)
    w2_sc = w2_sc.to(dev)
    return {
        "w_rt": w_rt, "w_se_gu": w_se_gu, "w_se_g": w_se_g, "w_se_dn": w_se_dn,
        "w_rs_f8": w_rs_f8, "w_rs_sc": w_rs_sc, "w_dn_f8": w_dn_f8, "w_dn_sc": w_dn_sc,
        "w13_orig": w13, "w13_t": w13_t, "w13_sc": w13_sc,
        "w2_orig": w2, "w2_t": w2_t, "w2_sc": w2_sc,
    }


def ref_moe_cpu(x_cpu: torch.Tensor, mb: dict) -> torch.Tensor:
    xf = x_cpu.float()
    logits = F.linear(xf, mb["w_rt"].to("cpu").float())
    probs = torch.softmax(logits, dim=-1)
    tw, ti = torch.topk(probs, 8, dim=-1)
    tw = tw / tw.sum(dim=-1, keepdim=True)
    routed = torch.zeros_like(xf)
    for t in range(xf.shape[0]):
        for k in range(8):
            e = int(ti[t, k].item())
            gu = F.linear(xf[t:t+1], mb["w13_orig"][e].float())
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            y = F.linear(act, mb["w2_orig"][e].float())
            routed[t] += tw[t, k] * y[0]
    se_gu = F.linear(xf, mb["w_se_gu"].to("cpu").float())
    sg, su = se_gu.chunk(2, dim=-1)
    se_out = F.linear(F.silu(sg) * su, mb["w_se_dn"].to("cpu").float())
    se_gate = torch.sigmoid(F.linear(xf, mb["w_se_g"].to("cpu").float()))
    return (routed + se_out * se_gate).to(torch.bfloat16)


def ref_gdn_cpu(x_cpu: torch.Tensor, w_qkvz, w_ba, w_out, conv_w_t, g_decay, dt_bias, norm_w, B: int, V: int):
    # Exact CPU reference starting from zero conv_state and zero ssm_state!
    M = B * V
    qkvz = F.linear(x_cpu.float(), w_qkvz.to("cpu").float())
    ba = F.linear(x_cpu.float(), w_ba.to("cpu").float())
    qkv = qkvz[:, :8192].reshape(B, V, 8192)
    z = qkvz[:, 8192:].reshape(B, V, 32, 128)
    b_t = ba[:, :32].reshape(B, V, 32)
    a_t = ba[:, 32:].reshape(B, V, 32)
    cw = conv_w_t.to("cpu").float()  # [4, 8192]
    gd = g_decay.to("cpu").float()
    db = dt_bias.to("cpu").float()
    nw = norm_w.to("cpu").float()

    # Causal conv1d (zero initial state) + SiLU
    qkv_c = torch.zeros_like(qkv)
    for bi in range(B):
        win = torch.zeros(3 + V, 8192)
        win[3:] = qkv[bi]
        for ti in range(V):
            acc = cw[0] * win[ti] + cw[1] * win[ti + 1] + cw[2] * win[ti + 2] + cw[3] * win[ti + 3]
            qkv_c[bi, ti] = F.silu(acc)

    # Recurrence + RMSNorm * sigmoid(z)
    out_att = torch.zeros(B, V, 32, 128)
    for bi in range(B):
        S = torch.zeros(32, 128, 128)
        for ti in range(V):
            q = qkv_c[bi, ti, :2048].reshape(16, 128)
            k = qkv_c[bi, ti, 2048:4096].reshape(16, 128)
            v = qkv_c[bi, ti, 4096:8192].reshape(32, 128)
            q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + 1e-6) * (128.0 ** -0.5)
            k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(2, dim=0)
            k = k.repeat_interleave(2, dim=0)
            beta = torch.sigmoid(b_t[bi, ti])
            g = torch.exp(gd * F.softplus(a_t[bi, ti] + db))
            S = S * g[:, None, None]
            pred = torch.einsum("hkv,hk->hv", S, k)
            delta = (v - pred) * beta[:, None]
            S = S + k[:, :, None] * delta[:, None, :]
            y = torch.einsum("hkv,hk->hv", S, q)
            rs = torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)
            out_att[bi, ti] = (y * rs * nw) * torch.sigmoid(z[bi, ti])
    return F.linear(out_att.reshape(M, 4096), w_out.to("cpu").float()).to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="gdn", choices=["gdn", "qsa"])
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--V", type=int, default=1)
    ap.add_argument("--blks", type=int, default=16)
    ap.add_argument("--zero-attn", action="store_true")
    ap.add_argument("--zero-routed", action="store_true")
    ap.add_argument("--zero-se", action="store_true")
    ap.add_argument("--iters", type=int, default=3)
    args = ap.parse_args()

    _ = torch.zeros(1, device="hpu")
    torch.hpu.synchronize()
    ext = load_direct_ext()
    rt = get_runtime()
    kdir = str(kernel_build_dir())

    torch.manual_seed(42)
    dev = torch.device("hpu")
    B, V, max_blks = args.B, args.V, args.blks
    M = B * V
    vocab = 1024
    max_pos = 4096
    embed_w = (0.1 * torch.randn(vocab, 2048, device=dev, dtype=torch.bfloat16)).contiguous()
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    t_pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(t_pos, inv_freq)
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(dev).contiguous()

    cfg = ext.DirectQwen4ModelConfig()
    cfg.num_layers = 1
    cfg.vocab_size = vocab
    cfg.max_pos = max_pos
    cfg.embed_tokens = tensor_device_ptr(embed_w)
    cfg.cos_sin_cache = tensor_device_ptr(cos_sin)

    final_hc, final_refs = make_hc_bundle(ext, dev, use_combine=False)
    cfg.final_hc = final_hc

    lw = ext.DirectLayerWeights()
    lw.attn_hc, ahc_refs = make_hc_bundle(ext, dev, use_combine=True)
    lw.mlp_hc, mhc_refs = make_hc_bundle(ext, dev, use_combine=True)
    mb = make_moe_bundle(dev)
    if args.zero_routed:
        mb["w2_orig"].zero_()
        mb["w2_t"].zero_()
        mb["w2_sc"].zero_()
    if args.zero_se:
        mb["w_se_dn"].zero_()
        mb["w_dn_f8"].zero_()
        mb["w_dn_sc"].zero_()
    lw.moe_w_rt_se_fp8 = tensor_device_ptr(mb["w_rs_f8"])
    lw.moe_w_rt_se_sc = tensor_device_ptr(mb["w_rs_sc"])
    lw.moe_w_se_dn_fp8 = tensor_device_ptr(mb["w_dn_f8"])
    lw.moe_w_se_dn_sc = tensor_device_ptr(mb["w_dn_sc"])
    lw.moe_w13_fp8_t = tensor_device_ptr(mb["w13_t"])
    lw.moe_w13_sc = tensor_device_ptr(mb["w13_sc"])
    lw.moe_w2_fp8_t = tensor_device_ptr(mb["w2_t"])
    lw.moe_w2_sc = tensor_device_ptr(mb["w2_sc"])

    gdn_refs = None
    if args.mode == "gdn":
        lw.is_qsa = False
        w_qkvz = (0.02 * torch.randn(12288, 2048, device=dev, dtype=torch.bfloat16))
        w_ba = (0.02 * torch.randn(64, 2048, device=dev, dtype=torch.bfloat16))
        w_qb = torch.zeros((12416, 2048), device=dev, dtype=torch.bfloat16)
        w_qb[:12288] = w_qkvz
        w_qb[12288:12352] = w_ba
        w_qb_f8, w_qb_sc = quant_fp8(w_qb)
        w_qb_sc[12352:] = 0.0
        w_out = (0.02 * torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16))
        if args.zero_attn:
            w_out.zero_()
        w_out_f8, w_out_sc = quant_fp8(w_out)
        conv_w_t = (0.1 * torch.randn(4, 8192, device=dev, dtype=torch.float32)).contiguous()
        conv_bias = torch.zeros(1, device=dev, dtype=torch.float32)
        g_decay = (-torch.exp(torch.zeros(32, device=dev, dtype=torch.float32))).contiguous()
        dt_bias = torch.zeros(32, device=dev, dtype=torch.float32)
        norm_w = torch.ones(128, device=dev, dtype=torch.float32)
        n_slots = max(16, M + 2)
        conv_st = torch.zeros((n_slots, 3, 8192), device=dev, dtype=torch.bfloat16)
        ssm_st = torch.zeros((n_slots, 32, 128, 128), device=dev, dtype=torch.bfloat16)
        lw.gdn_w_qkvz_ba_fp8 = tensor_device_ptr(w_qb_f8)
        lw.gdn_w_qkvz_ba_sc = tensor_device_ptr(w_qb_sc)
        lw.gdn_w_out_fp8 = tensor_device_ptr(w_out_f8)
        lw.gdn_w_out_sc = tensor_device_ptr(w_out_sc)
        lw.gdn_conv_w_t = tensor_device_ptr(conv_w_t)
        lw.gdn_conv_bias = tensor_device_ptr(conv_bias)
        lw.gdn_g_decay = tensor_device_ptr(g_decay)
        lw.gdn_dt_bias = tensor_device_ptr(dt_bias)
        lw.gdn_norm_w = tensor_device_ptr(norm_w)
        lw.gdn_conv_state = tensor_device_ptr(conv_st)
        lw.gdn_ssm_state = tensor_device_ptr(ssm_st)
        lw.gdn_st_len = 3
        lw.gdn_num_slots = n_slots
        lw.gdn_has_bias = False
        lw.gdn_ssm_is_bf16 = True
        lw.gdn_gate_is_sigmoid = True
        gdn_refs = (w_qkvz, w_ba, w_out, conv_w_t, g_decay, dt_bias, norm_w)
    else:
        lw.is_qsa = True
        w_qkv = (0.02 * torch.randn(9216, 2048, device=dev, dtype=torch.bfloat16))
        w_idx = (0.02 * torch.randn(640, 2048, device=dev, dtype=torch.bfloat16))
        w_qi = torch.cat([w_qkv, w_idx], dim=0).contiguous()
        w_qi_f8, w_qi_sc = quant_fp8(w_qi)
        w_o = (0.02 * torch.randn(2048, 4096, device=dev, dtype=torch.bfloat16))
        w_o_f8, w_o_sc = quant_fp8(w_o)
        qn = torch.zeros(256, device=dev, dtype=torch.bfloat16)
        kn = torch.zeros(256, device=dev, dtype=torch.bfloat16)
        iqn = torch.zeros(128, device=dev, dtype=torch.bfloat16)
        ikn = torch.zeros(128, device=dev, dtype=torch.bfloat16)
        n_blks = max(32, max_blks + 2)
        kc = (0.1 * torch.randn(n_blks * 128, 2, 256, device=dev, dtype=torch.bfloat16)).contiguous()
        vc = (0.1 * torch.randn(n_blks * 128, 2, 256, device=dev, dtype=torch.bfloat16)).contiguous()
        cc = (0.1 * torch.randn(n_blks + 1, 32, 128, device=dev, dtype=torch.bfloat16)).contiguous()
        n_slots = max(16, M + 2)
        rr = torch.zeros((n_slots, 4, 128), device=dev, dtype=torch.bfloat16)
        pr = torch.zeros((n_slots, 4, 3), device=dev, dtype=torch.int32)
        lw.qsa_w_qkv_idx_fp8 = tensor_device_ptr(w_qi_f8)
        lw.qsa_w_qkv_idx_sc = tensor_device_ptr(w_qi_sc)
        lw.qsa_w_o_fp8 = tensor_device_ptr(w_o_f8)
        lw.qsa_w_o_sc = tensor_device_ptr(w_o_sc)
        lw.qsa_q_norm_w = tensor_device_ptr(qn)
        lw.qsa_k_norm_w = tensor_device_ptr(kn)
        lw.qsa_idx_qn_w = tensor_device_ptr(iqn)
        lw.qsa_idx_kn_w = tensor_device_ptr(ikn)
        lw.qsa_key_cache = tensor_device_ptr(kc)
        lw.qsa_value_cache = tensor_device_ptr(vc)
        lw.qsa_comp_cache = tensor_device_ptr(cc)
        lw.qsa_raw_ring = tensor_device_ptr(rr)
        lw.qsa_pos_ring = tensor_device_ptr(pr)
        lw.qsa_num_kv_slots = n_blks * 128
        lw.qsa_num_blks_p1 = n_blks + 1
        lw.qsa_num_ring_slots = n_slots

    cfg.layers = [lw]
    torch.hpu.synchronize()

    eng = ext.DirectQwen4DecodeEngine(rt, kdir, cfg)
    eng.prewarm_decode_mme_shapes()

    in_ids = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
    lpos_val = 2500 if max_blks > 16 else 31
    pos3 = torch.full((3, M), lpos_val, dtype=torch.int32, device=dev)
    slot_map = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
    bt = torch.arange(max_blks, dtype=torch.int32, device=dev).unsqueeze(0).expand(B, max_blks).contiguous()
    lpos = torch.full((B, V), lpos_val, dtype=torch.int32, device=dev)
    ld_b = (torch.arange(0, B, dtype=torch.int32, device=dev) * V + 1).contiguous()
    st_m = torch.arange(1, M + 1, dtype=torch.int32, device=dev)
    sample_out = torch.zeros((M, 2048), dtype=torch.bfloat16, device=dev)
    multi_out = torch.zeros((M, 8192), dtype=torch.bfloat16, device=dev)
    torch.hpu.synchronize()

    dargs = ext.DirectDecodeStepArgs()
    dargs.B = B
    dargs.V = V
    dargs.max_blks = max_blks
    dargs.is_mrope3 = True
    dargs.use_inputs_embeds = False
    dargs.return_multi_hidden = True
    dargs.input_ids = tensor_device_ptr(in_ids)
    dargs.positions = tensor_device_ptr(pos3)
    dargs.slot_mapping = tensor_device_ptr(slot_map)
    dargs.qsa_bt = tensor_device_ptr(bt)
    dargs.qsa_lpos = tensor_device_ptr(lpos)
    dargs.gdn_load_slots = tensor_device_ptr(ld_b)
    dargs.gdn_store_slots = tensor_device_ptr(st_m)
    dargs.qsa_load_slots = tensor_device_ptr(ld_b)
    dargs.qsa_store_slots = tensor_device_ptr(st_m)
    dargs.sample_hidden_out = tensor_device_ptr(sample_out)
    dargs.multi_hidden_out = tensor_device_ptr(multi_out)

    st = eng.run_target_step(dargs)
    torch.hpu.synchronize()
    s_cpu = sample_out.to("cpu").float()
    m_cpu = multi_out.to("cpu").float()
    s_nan = int(torch.isnan(s_cpu).sum().item())
    m_nan = int(torch.isnan(m_cpu).sum().item())

    cos_str = ""
    if args.mode == "gdn" and gdn_refs is not None:
        emb_cpu = embed_w.to("cpu")[in_ids.to("cpu").long()]
        h_cpu = torch.cat([emb_cpu] * 4, dim=-1)
        h_cpu, x_cpu, inj_cpu = ref_hc(h_cpu, None, None, *(t.to("cpu") for t in ahc_refs[:4]), True)
        a_out = ref_gdn_cpu(x_cpu, *gdn_refs, B, V)
        h_cpu, x_cpu, inj_cpu = ref_hc(h_cpu, a_out, inj_cpu, *(t.to("cpu") for t in mhc_refs[:4]), True)
        m_out = ref_moe_cpu(x_cpu, mb)
        ref_multi, ref_sample, _ = ref_hc(h_cpu, m_out, inj_cpu, *(t.to("cpu") for t in final_refs[:4]), False)
        cos_str = f" | cos_sample={cos_sim(s_cpu, ref_sample):.6f} cos_multi={cos_sim(m_cpu, ref_multi):.6f}"

    print(
        f"[{args.mode:3s} B={B} V={V} blks={max_blks:4d}] "
        f"nan=({s_nan},{m_nan}) s_norm={s_cpu.norm().item():.4f} m_norm={m_cpu.norm().item():.4f}"
        f"{cos_str} | 1st={st.exec_us:.1f}us",
        flush=True,
    )
    ts = [eng.run_target_step(dargs).exec_us for _ in range(args.iters)]
    if ts:
        print(f"    steady 1L median = {sorted(ts)[len(ts)//2]:.1f} us (x40 = {sorted(ts)[len(ts)//2]*40/1e3:.2f} ms)", flush=True)


if __name__ == "__main__":
    main()
