import time
import torch
import torch.nn.functional as F
import habana_frameworks.torch as htorch  # noqa: F401
from vllm_gaudi.ops import hpu_qwen4_tpc as qtpc

assert qtpc.available, "qtpc not available!"
dev = torch.device("hpu")

def bench(fn, warmup=3, iters=15):
    for _ in range(warmup):
        out = fn()
    torch.hpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.hpu.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters, out

# ------------------------------------------------------------------
# 1. Test gdn_conv_prefill_silu correctness across edge cases
# ------------------------------------------------------------------
print("=== 1. gdn_conv_prefill_silu correctness ===")
torch.manual_seed(42)
for B, L, C, qlens_list, has_bias in [
    (1, 128, 256, [128], 0),
    (1, 515, 8192, [515], 0),
    (2, 300, 512, [0, 1], 1),
    (3, 600, 512, [2, 3, 257], 1),
    (2, 1024, 1024, [1024, 513], 0),
]:
    x = torch.randn(B * L, C, dtype=torch.bfloat16, device=dev) * 0.5
    init_st = torch.randn(B, 3, C, dtype=torch.bfloat16, device=dev) * 0.5
    w_bf = (torch.randn(4, C, dtype=torch.bfloat16, device=dev) * 0.25)
    w_f32 = w_bf.float().contiguous()
    b_bf = (torch.randn(C, dtype=torch.bfloat16, device=dev) * 0.1) if has_bias else torch.zeros(1, dtype=torch.bfloat16, device=dev)
    b_f32 = b_bf.float().contiguous()
    qlens = torch.tensor(qlens_list, dtype=torch.int32, device=dev)

    out, nst = qtpc.gdn_conv_prefill_silu(x, init_st, w_f32, b_f32, qlens, L, has_bias)
    torch.hpu.synchronize()

    # Reference in BF16-rounded conv + FP32 SiLU -> BF16
    seq_in = torch.cat([init_st, x.view(B, L, C)], dim=1)  # [B, 3+L, C]
    ref_acc = torch.zeros(B, L, C, dtype=torch.float32, device=dev)
    for k in range(4):
        ref_acc = ref_acc + seq_in[:, k:k+L, :].float() * w_bf[k].float().view(1, 1, C)
    if has_bias:
        ref_acc = ref_acc + b_bf.float().view(1, 1, C)
    ref_out = F.silu(ref_acc.to(torch.bfloat16).float()).to(torch.bfloat16).view(B * L, C)
    ref_nst = torch.stack([seq_in[bi, q:q+3, :] for bi, q in enumerate(qlens_list)], dim=0)

    out_diff = (out.float() - ref_out.float()).abs().max().item()
    st_diff = (nst.float() - ref_nst.float()).abs().max().item()
    cos = F.cosine_similarity(out.float().flatten(), ref_out.float().flatten(), dim=0).item()
    print(f"  B={B} L={L} C={C} qlens={qlens_list} bias={has_bias}: max_diff={out_diff:.5f} st_diff={st_diff:.5f} cos={cos:.7f}")
    assert st_diff == 0.0, f"state mismatch: {st_diff}"
    assert out_diff <= 0.02 and cos > 0.99999, f"out mismatch: {out_diff}, {cos}"

# Benchmark compiled gdn_conv_prefill_silu at production shape B=1, L=8192, C=8192
x = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
init_st = torch.randn(1, 3, 8192, dtype=torch.bfloat16, device=dev)
w_f32 = torch.randn(4, 8192, dtype=torch.bfloat16, device=dev).float().contiguous()
b_f32 = torch.zeros(1, dtype=torch.float32, device=dev)
qlens = torch.tensor([8192], dtype=torch.int32, device=dev)
fn_conv_tpc = torch.compile(lambda a, b, c, d, e: qtpc.gdn_conv_prefill_silu(a, b, c, d, e, 8192, 0), backend="hpu_backend", fullgraph=True)
ms_conv, _ = bench(lambda: fn_conv_tpc(x, init_st, w_f32, b_f32, qlens))
print(f"  BENCH B=1 L=8192 C=8192: {ms_conv:.3f} ms/L  (30L = {ms_conv*30:.2f} ms! Baseline was 47.9 ms, HBM floor 3.3 ms)")

# ------------------------------------------------------------------
# 2. Test qsa_prefill_topk_summed correctness (incl. exact lane order!)
# ------------------------------------------------------------------
print("\n=== 2. qsa_prefill_topk_summed correctness ===")
def check_topk_exact(name, sc_all_bf16, vis_list, out_sc, out_gid):
    # sc_all_bf16: [B, L, total_G] non-negative BF16
    B, L, TG = sc_all_bf16.shape
    sc_cpu = sc_all_bf16.float().cpu()
    osc = out_sc.float().cpu()
    ogid = out_gid.int().cpu()
    for b in range(B):
        for l in range(L):
            vis = vis_list[b][l]
            if vis <= 512:
                expected_g = list(range(512))
                assert ogid[b, l].tolist() == expected_g, f"{name} vis<=512 gid mismatch"
                continue
            row_sc = sc_cpu[b, l, :vis].clone()
            row_sc = row_sc.clamp(min=0.0)
            gids = ogid[b, l].tolist()
            scs = osc[b, l].tolist()
            # Unique & in range
            assert len(set(gids)) == 512, f"{name} ({b},{l}) duplicate gids: {len(set(gids))}"
            assert min(gids) >= 0 and max(gids) < vis, f"{name} ({b},{l}) OOB gid: {min(gids)}..{max(gids)} vs vis={vis}"
            # Exact score-to-gid match! (THIS CATCHES ANY LANE PERMUTATION BUG!)
            for g, s in zip(gids, scs):
                ref_s = row_sc[g].item()
                assert s == ref_s, f"{name} ({b},{l}) LANE MISMATCH gid={g}: got {s} expected {ref_s}"
            # Exact 512th threshold!
            ref_top = torch.topk(row_sc, 512).values
            ref_sorted = sorted(ref_top.tolist(), reverse=True)
            got_sorted = sorted(scs, reverse=True)
            assert got_sorted == ref_sorted, f"{name} ({b},{l}) TOP-512 VALUE MISMATCH: diff={max(abs(a-b) for a,b in zip(got_sorted, ref_sorted))}"
    print(f"  PASS {name}")

dummy_ps = torch.zeros(1, 1, 512, dtype=torch.float32, device=dev)
dummy_pg = torch.zeros(1, 1, 512, dtype=torch.int32, device=dev)

# 2a. Single chunk lane-order ramp (strictly unique BF16 values where possible) + causal boundary + vis<=512
for G in (512, 1024, 8192, 16384):
    B, L = 2, 8
    sc = (torch.rand(B, L, G, dtype=torch.float32, device=dev) * 50.0).to(torch.bfloat16)
    # Inject some negative zeros and exact ties and all-zero row
    sc[0, 0, :] = 0.0
    sc[0, 1, :] = 3.5
    sc[1, 2, :10] = -0.0
    vis_list = [
        [G, G, 100, 512, 513, 641, G - 1, G - 73],
        [511, 512, 513, 767, 1023 if G >= 1024 else 512, G, max(513, G // 2 + 19), G - 3],
    ]
    vis_t = torch.tensor(vis_list, dtype=torch.int32, device=dev)
    g0 = torch.tensor([0], dtype=torch.int32, device=dev)
    osc, ogid = qtpc.qsa_prefill_topk_summed(sc, vis_t, g0, dummy_ps, dummy_pg, 0)
    torch.hpu.synchronize()
    check_topk_exact(f"single_G={G}", sc, vis_list, osc, ogid)

# 2b. Multi-chunk merge (4 chunks of G=16384 = 65536 groups = 256K tokens!)
# Including: hit_mask==0 chunk, heavy-update chunk, all-ties chunk, partial causal last chunk, beyond-vis chunk
B, L, G, NC = 1, 10, 16384, 4
full_sc = (torch.randn(B, L, G * NC, dtype=torch.float32, device=dev).abs() * 4.0).to(torch.bfloat16)
# Row 0: chunk 0 has huge scores so chunks 1,2,3 have hit_mask == 0!
full_sc[0, 0, :512] = 100.0
# Row 1: chunk 3 has huge scores so chunk 3 replaces everything!
full_sc[0, 1, 3*G + 100 : 3*G + 700] = 200.0
# Row 2: single element in group 15 of chunk 2 beats prev_min!
full_sc[0, 2, :512] = 50.0
full_sc[0, 2, 512:] = 0.0
full_sc[0, 2, 2*G + 15*1024 + 999] = 80.0
# Row 3: all ties = 7.0 across all chunks
full_sc[0, 3, :] = 7.0
# Row 4: all zeros across all chunks
full_sc[0, 4, :] = 0.0
# Row 5: single element right at local_valid - 1
vis_list = [[G*NC, G*NC, G*NC, G*NC, G*NC, 2*G + 321, G + 1, 512, 513, 3*G + 16383]]
full_sc[0, 5, 2*G + 320] = 500.0
full_sc[0, 5, 2*G + 321] = 999.0  # MUST be masked out!
vis_t = torch.tensor(vis_list, dtype=torch.int32, device=dev)
ps, pg = dummy_ps, dummy_pg
for ci in range(NC):
    gs = torch.tensor([ci * G], dtype=torch.int32, device=dev)
    chunk_sc = full_sc[:, :, ci*G:(ci+1)*G].contiguous()
    ps, pg = qtpc.qsa_prefill_topk_summed(chunk_sc, vis_t, gs, ps, pg, 1 if ci > 0 else 0)
torch.hpu.synchronize()
check_topk_exact("multi_4x16384_edge_cases", full_sc, vis_list, ps, pg)

# ------------------------------------------------------------------
# 3. Benchmark qsa_prefill_topk_summed vs old qsa_prefill_score_topk
# ------------------------------------------------------------------
print("\n=== 3. Benchmark QSA indexer @ L=8192 ===")
L = 8192
q = torch.randn(1, L * 4, 128, dtype=torch.bfloat16, device=dev) * 0.2
vis_full = torch.full((1, L), 65536, dtype=torch.int32, device=dev)
g0 = torch.tensor([0], dtype=torch.int32, device=dev)
g1 = torch.tensor([16384], dtype=torch.int32, device=dev)

for G in (8192, 16384):
    k = torch.randn(1, 128, G, dtype=torch.bfloat16, device=dev) * 0.2
    # Realistic chunk-0 output (so chunk-1 sees realistic prev_scores ~ top-512 of G gaussian sums!)
    def mk_bmm_sum_bf(G_=G):
        def f(q_, k_):
            return F.relu(torch.bmm(q_, k_).view(1, L, 4, G_)).sum(dim=2)
        return torch.compile(f, backend="hpu_backend", fullgraph=True)
    def mk_bmm_sum_f32(G_=G):
        def f(q_, k_):
            return F.relu(torch.bmm(q_, k_).view(1, L, 4, G_)).sum(dim=2, dtype=torch.float32).to(torch.bfloat16)
        return torch.compile(f, backend="hpu_backend", fullgraph=True)
    def mk_topk(hp, G_=G):
        def f(s_, v_, gs_, ps_, pg_):
            return qtpc.qsa_prefill_topk_summed(s_, v_, gs_, ps_, pg_, hp)
        return torch.compile(f, backend="hpu_backend", fullgraph=True)
    def mk_full(hp, G_=G):
        def f(q_, k_, v_, gs_, ps_, pg_):
            s = F.relu(torch.bmm(q_, k_).view(1, L, 4, G_)).sum(dim=2)
            return qtpc.qsa_prefill_topk_summed(s, v_, gs_, ps_, pg_, hp)
        return torch.compile(f, backend="hpu_backend", fullgraph=True)

    f_bs_bf = mk_bmm_sum_bf()
    f_bs_f32 = mk_bmm_sum_f32()
    ms_bs_bf, s0 = bench(lambda: f_bs_bf(q, k), warmup=2, iters=10)
    ms_bs_f32, s0_f32 = bench(lambda: f_bs_f32(q, k), warmup=2, iters=10)
    # Check BF16 vs FP32 top-512 recall
    t_bf = torch.topk(s0[0, :64].float(), 512, dim=-1).indices.cpu()
    t_f32 = torch.topk(s0_f32[0, :64].float(), 512, dim=-1).indices.cpu()
    rec = sum(len(set(t_bf[i].tolist()) & set(t_f32[i].tolist())) for i in range(64)) / (64 * 512)

    f_tk0 = mk_topk(0)
    f_tk1 = mk_topk(1)
    ms_tk0, (ps0, pg0) = bench(lambda: f_tk0(s0, vis_full, g0, dummy_ps, dummy_pg), warmup=2, iters=10)
    # Chunk 1 realistic random k (some hits)
    k1 = torch.randn(1, 128, G, dtype=torch.bfloat16, device=dev) * 0.2
    s1 = f_bs_bf(q, k1)
    # Chunk 2 sparse hits (like 128K-256K: prev is already top of 64K)
    ps_high = ps0 + 2.0
    ms_tk1_rand, _ = bench(lambda: f_tk1(s1, vis_full, g1, ps0, pg0), warmup=2, iters=10)
    ms_tk1_zero, _ = bench(lambda: f_tk1(s1, vis_full, g1, ps_high, pg0), warmup=2, iters=10)
    f_all1 = mk_full(1)
    ms_all1_rand, _ = bench(lambda: f_all1(q, k1, vis_full, g1, ps0, pg0), warmup=2, iters=10)
    ms_all1_zero, _ = bench(lambda: f_all1(q, k1, vis_full, g1, ps_high, pg0), warmup=2, iters=10)
    n256 = (65536 // G) * 10
    print(f"  G={G:5d} (256K={n256}x): bmm+sum_bf={ms_bs_bf:.3f}ms  sum_f32={ms_bs_f32:.3f}ms (recall={rec:.4f}) | "
          f"tk0={ms_tk0:.3f}ms  tk1_rand={ms_tk1_rand:.3f}ms  tk1_0hit={ms_tk1_zero:.3f}ms | "
          f"fused1_rand={ms_all1_rand:.3f}ms (256K={ms_all1_rand*n256:.1f}ms)  fused1_0hit={ms_all1_zero:.3f}ms (256K={ms_all1_zero*n256:.1f}ms)")
