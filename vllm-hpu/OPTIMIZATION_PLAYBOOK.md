# Intel Gaudi2 LLM 推理适配与极限优化工程手册（vLLM / 混合 MoE）

更新于 2026-12-17（Asia/Shanghai）。本文系统沉淀在单卡 **Intel Gaudi2 HL-225（96 GiB HBM2E、`2.45 TB/s` 峰值带宽、BF16 `432 TFLOPS` / FP8 `865 TFLOPS` MME、`24` 核 TPC、`48 MB` SRAM）** + **Habana 1.24.2 / PyTorch 2.13 / `vLLM` + `vllm-gaudi`** 上，将 **`Qwen/Qwen4-35B-A3B`**（30L GDN 线性注意力 + 10L QSA Top-512 稀疏注意力 + 40L 256E top-8 MoE + 81× HyperConnection + 20.5B PLE N-gram 表 + 1L MTP + 27L Vision）从 Phase 1 Eager **`1.78 tok/s`** 推至 **Embedded Direct 三引擎稳态 Greedy `BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`（纯 Decode `838 tok/s`）、多样 Non-Greedy `BS=1 212–241 / BS=12 699–758 tok/s`、`C=1` Prefill `32K–512K 22.5K–23.7K tok/s`、`C=2 32K–524K` Prefill `21.1K–22.2K tok/s`（观测 Decode `278.3 → 108.3 tok/s`，0 Synapse 回退）、单卡原生 1M 上下文（`1,417,857` 无损 BF16 KV = `1.35× 1M` + `10 GiB (1M)` 虚拟映射 FP8 影子池实时回收）、`54/54` GDN 数值校验、356K 3-NIAH 100%、`214/214` 单测全绿与容器化上线** 过程中提炼的可复用工程铁律、**64 枚 0-LUT Direct 核 + 27 枚 Stage 0 TPC-C 核**设计、淘汰路径与故障速查。

- **当前线上状态与历次里程碑**：见 [PROGRESS.md](PROGRESS.md)
- **完整逐阶段实测数据**：见 [BENCHMARKS.md](BENCHMARKS.md)
- **Phase 12 Direct 三引擎架构与 Post-Direct 收口**：见 [PHASE12_DIRECT_SURPASS_PLAN.md](PHASE12_DIRECT_SURPASS_PLAN.md)
- **容器构建与验收发布工作流**：见 [vllm-gaudi-release Skill](../.agents/skills/vllm-gaudi-release/SKILL.md)
- **原始架构解剖与 Roofline 建模**：见 [QWEN4_35B_A3B_ADAPTATION_PLAN.md](QWEN4_35B_A3B_ADAPTATION_PLAN.md)
- **通用底层硬件规格与 ComfyUI 29 核 TPC-C / Synapse RMW 手册**：见 [gaudi2-hardware.md](../gaudi2-hardware.md)、[GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)、[MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md) 与 [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md)

---

## 1. 总体优化方法论与杠杆排序

在单卡 Gaudi2 上适配和压榨新一代 **混合架构 + 大专家数 MoE + 超长上下文 LLM** 时，收益最高的投入顺序**绝不是一上来就手写汇编**，而是按实测贡献从大到小依次推进：

| 优先级 | 优化层级 | 核心手段 | `Qwen4-35B-A3B` 实测杠杆 |
|---:|---|---|---|
| **1** | **消除 Eager 退化与编译图断点** | `PT_HPU_LAZY_MODE=0` + `dynamic=False` 模块化区域编译 + 编译图内原地 `index_copy_` + 消除 `.item()` 同步 | BS=1 **`1.78 → 60.20 tok/s`（`33.8×`）** |
| **2** | **按 `M`（token 数）分流的 MoE 与 FP8** | 256E MoE 三段路由（零拷贝 TPC / 鸽巢 3D FP8 / `HabanaOp`）+ 选择性安全 FP8（`≤224`）+ Prefill 标量 FP8 投影 | HBM `-30.4 GiB`；Decode MoE **`1.86–27×`**；中包 Prefill MoE **`1.35–2.35×`** |
| **3** | **端上状态化与异步投机解码（MTP）** | 20.5B PLE 量化迁入 HBM 解锁 `async_scheduling` + 1L MTP `K=2` 单图融合草案 + 融合非贪心 Top-K/P 拒绝采样 | Host RAM **`45 → 7.2 GiB`（`-83%`）**；BS=1 **`60 → 150–180 tok/s`** |
| **4** | **算法级 Prefill 重构** | Direct-Slice `tc=128` 递归 `2×2` GDN + 稀疏 GQA（Regime-1 + 全 1M 双层 `t_q=32/16` 头共享 Tile-Union）+ MTP Prefill 跳过 | 8K–262K Prefill **`4,140 → 9,751 tok/s`（`2.35×`）**；128K TTFT **`41s → 19.8s`** |
| **5** | **精准 24 核 Gaudi2 TPC-C 算子** | 专攻无 MME 对应、多核碎片、流式散读/基数 Top-K/打包归约热区（19 核），绝不替换已被 SRAM 捆绑的小算子 | 单步 `35.4 → 15.3 ms`；262K 索引器 **`5.1×`**；BS=8 **`295 → 422 tok/s`** |
| **6** | **并发调度、分桶治理与缓存防驱逐** | `VLLM_HPU_MIN_PREFILL_CHUNK=2048` + `MAX_NUM_SEQS=12` 对齐桶 + `INTERVAL=4`（Direct 标定）+ `10 GiB (1M)` 影子池实时回收 + `fadvise(DONTNEED)` | `C=2 32K–524K` Prefill **`21.1–22.2K tok/s`**、TTFT2 **`-36%~-66%`**（`524K -29.4 s`, 0 Synapse 回退） |
| **7** | **Embedded Direct 三引擎与 48 MiB SRAM（Phase 12）** | 同进程 SCAL Direct（`5×EDMA \|\| 2×MME \|\| 24×TPC` + 48 MiB SRAM + 64 枚 0-LUT 核）+ 2 MiB THP Host PMMU PLE + 双缓冲零同步 Async Pipelined Greedy/Non-Greedy Decode + 40L Streaming Direct Prefill | 稳态 Greedy **`BS=1 260.4 / BS=12 787.8–838 tok/s`**；Non-Greedy `BS=12 757.8 tok/s`；Prefill **`22.5K–23.7K tok/s`**（+45–50%）；Host 提交 `0.13–0.31 ms`, `sync=0` |

**两条铁律**：
1. **先做 `torch.hpu.Event` 逐模块拆解 + Roofline 算术**：区分**带宽受限**（Decode、`T_q=1` 稀疏聚合）、**MME 算力受限**（`T≥1024` 宽线性/MoE）、**TPC 向量受限**（索引器 Top-K、逐行量化、HC Norm）与 **Host/调度气泡**（碎块 Pass、零散 DMA、页缓存驱逐 Recipe）。
2. **所有优化必须过完整编译态 A/B 门禁**：孤立 Eager 微基准快不等于端到端快；每项自定义路径必须配套环境变量开关支持无损回退，且通过 CPU/BF16 参考精度 + 长上下文 NIAH + 离线单元测试三重验证。

---

## 2. 27 枚 Stage 0 TPC-C 算子库 + 64 枚 Direct 三引擎核与新硬件发现

### 2.1 单文件代理构建机制（Stage 0 27 核）与 Direct 运行时构建（64 核）

Stage 0 栈内 TPC-C 构建脚本位于 `vllm-gaudi` 的 `tools/build_qwen4_tpc.py`（`--ensure` / `--force` / `--check`），源码位于 `vllm_gaudi/ops/hpu_qwen4_tpc/`（共 **27 个 `.c` 文件** + `params.h` / `glue.cpp` / `bridge.cpp` / `__init__.py`）；Embedded Direct 3-Engine 构建脚本位于 `tools/build_qwen4_direct.py`，源码位于 `vllm_gaudi/ops/hpu_direct/`（含 **64 枚 0-LUT Direct `.c` 内核** + `_vllm_qwen4_direct.so` + `vllm_mme_desc_gen`）：

- **痛点**：Habana `PT_HPU_RECIPE_CACHE_CONFIG` 磁盘持久化缓存要求 `GC_KERNEL_PATH` 指向**单一常规文件**；若用冒号拼接 `libtpc_kernels.so:libcustom.so` 会导致磁盘缓存失效或被忽略。
- **解法（`libvllm_qwen4_tpc_bundle.so`）**：以 `-DVLLM_QWEN4_TPC_BUNDLE=1` 编译单文件代理库，内部对 `vllm_qwen4_*` GUID 直接返回内嵌 `.incbin` ELF，对其余全部官方 GUID 通过 `dlopen("/usr/lib/habanalabs/libtpc_kernels.so")` 透明转发。
- **自动缓存失效**：`glue.cpp` 将全部内嵌内核 ELF 的 **FNV-1a 校验和**混入 `GetLibVersion()`，任意 `.c` 源码改动后 Synapse 自动失效旧 Recipe 并重建；同时为所有自定义 GUID 返回 `"*****"` 通用布局（`*layoutCount=1, GLUE_SUCCESS`）。
- **ABI 与运行期指纹**：`vllm_qwen4_tpc_bridge.so` 链接 eager 的 `libhabana_pytorch2_plugin.so`；`qwen4_tpc.fingerprint` 记录全部源码 SHA-256、Python/Torch/`habana_frameworks` 路径与 `.so` stat 签名，启动前 `--check` 仅需数十毫秒即可校验一致性。
- **总开关**：`VLLM_QWEN4_DISABLE_TPC=1` 一键回退至纯 PyTorch 编译路径；所有 23 核在 `torch.compile(backend="hpu_backend", dynamic=False, fullgraph=True)` 下均为 **0 图断点**。

### 2.2 27 枚 Stage 0 Gaudi2 TPC-C 算子总表

| # | 内核源码（GUID） | 引入阶段 | VLM 静态声明 | 0-LUT | 核心设计要点与实测效果 |
|---:|---|---|---:|:---:|---|
| 1 | `vllm_gdn_conv_silu.c` (`vllm_qwen4_gdn_conv_bf16`) | Ph5 | `0 B` | — | 槽位索引 4-tap 因果 Conv1d + SiLU + 直出完整 `st_len=5`（消除 30 层 `new_zeros + cat`） |
| 2 | `vllm_gdn_rec_norm.c` (`vllm_qwen4_gdn_rec_norm_f32`) | Ph5 | `12 KiB` | 否* | 4×16 分块状态递推 + 分头 RMSNorm + `sigmoid`/`silu` 双门控；拆 Pass 隔离 `rsqrt`/`tanh` 避免 LUT 抖动 |
| 3 | `vllm_gdn_rec_norm_bf16.c` (`vllm_qwen4_gdn_rec_norm_bf16`) | Ph5 | `12 KiB` | 否* | 复用 #2 主体，适配 vLLM BF16 `ssm_state` 存储（HBM 读写减半，VLM 内全 FP32 递推，`out cos=0.999996`） |
| 4 | `vllm_hc_combine_rmsnorm.c` (`vllm_qwen4_hc_combine_norm_bf16`) | Ph5→7 | `12 KiB` | 否* | HyperConnection 残差注入 + 分组 GemmaRMSNorm（单舍入 FP32 FMA）；Ph7 升 **24 核 1D 网格**，81 次 `211 → 117 ms` |
| 5 | `vllm_hc_gate_mix.c` (`vllm_qwen4_hc_gate_mix_bf16`) | Ph5→7 | `0 B` | — | 单波次 `sigmoid(up) * xn` 跨流均值混合；24 核 1D 网格负载均衡 |
| 6 | `vllm_moe_silu_mul_quant.c` (`vllm_qwen4_moe_silu_quant_fp8`) | Ph5 | `4 KiB` | 否* | 单波次 `SiLU(gate)*up` + Gaudi2 Safe（`≤0x76`）逐行动态 FP8 量化 |
| 7 | `vllm_moe_router_topk8.c` (`vllm_qwen4_moe_router_topk_f32`) | Ph5 | `2 KiB` | 否* | 单波次 256 专家 Softmax + Top-8 + 权重归一化 |
| 8 | `vllm_qk_norm_rope.c` (`vllm_qwen4_qk_norm_rope_bf16`) | Ph5→6 | `0 B` | — | Q/Gate 拆分 + Q/K GemmaRMSNorm + NeoX Partial-RoPE64；Ph6 升 2D 网格 `(H_q+H_kv, cdiv(rows,64))` |
| 9 | `vllm_quant_fp8.c` (`vllm_qwen4_quant_fp8`) | Ph5 | `8 KiB` | 否* | VLM 单遍（`K≤4096`）+ 双遍回退（`K>4096`）安全 FP8 行量化；较 `cast_to_fp8_v2` 快 **`1.22–1.29×`**（`4.67 µs`） |
| 10 | `vllm_moe_fp8_w13_silu.c` (`vllm_qwen4_moe_fp8_w13_silu`) | Ph6→10 | `12 KiB` | 否* | 零拷贝流式 FP8 `gate_up` + SiLU + 动态 FP8 量化；Ph10 升 **4 行同时 `dot_4rows_pack` + 4 路交错 `fold16`** 掩盖 4 周期 VPU MAC 延迟，`w13` 再提速 **`1.18×`**（40L MoE `T=3..36` **`1.07–1.13×`**） |
| 11 | `vllm_moe_fp8_w2_reduce.c` (`vllm_qwen4_moe_fp8_w2_reduce`) | Ph6 | `2 KiB` | 是 | 零拷贝流式 FP8 `down` + FP32 加权归约；与 #10 联手在 `T=1..128` 全面胜过 MME Gather（**`1.86–3.38×`**） |
| 12 | `vllm_qsa_compress.c` (`vllm_qwen4_qsa_compress_bf16`) | Ph6 | `0 B` | — | 4-token raw key ring 更新 + 均值 + GemmaRMSNorm + 1D/3D MRoPE64 直写 Layout-B 分页块（**`210 → <5 µs/L`**） |
| 13 | `vllm_qsa_idx_s1.c` (`vllm_qwen4_qsa_idx_s1_bf16`) | Ph6→10 | **`72 KiB`** | **是** | Ph10 升 **2D 网格 `[num_chunks, bsz]` 融合最多 `L=3` 个投机 query 共享单次 HBM 扫描**（`B_TILE=16`、`3 KiB q_slm`）+ 5-pass 128-lane VLM 常驻 BF16 基数筛选；10L `256K BS=12`: **`11.81 → 9.15 ms`（`1.29×`）** |
| 14 | `vllm_qsa_idx_s2.c` (`vllm_qwen4_qsa_idx_s2_f32`) | Ph6 | `0 B` | **是** | Decode QSA 索引器 Stage-2 精确合并 Top-512；`T=3` `8K/64K/256K` 仅 **`51 / 78 / 144 µs`** |
| 15 | `vllm_ple_lookup_fp8.c` (`vllm_qwen4_ple_lookup_fp8`) | Ph6 | `0 B` | **是** | 端上 HPU 64 位符号回绕乘法 N-gram 哈希 + Barrett 精确取模 + `20.48 GB` HBM FP8 直查（零 CPU/H2D） |
| 16 | `vllm_ple_dilated_conv_silu.c` (`vllm_qwen4_ple_dilated_conv_bf16`) | Ph6 | `12.75 KiB` | 否* | 融合 `K=4, dilation=3, st_len=9` 膨胀卷积 + SiLU，零图断点 |
| 17 | `vllm_qsa_prefill_score_topk.c` (`vllm_qwen4_qsa_prefill_topk_bf16`) | Ph7 | **`19 KiB`** | **是** | 24 核 3-bit 基数 Prefill Top-512 + `prefix_sum_64` 精确截断，262K 索引器 **`1,960 → 384.3 ms`（`5.1×`）** |
| 18 | `vllm_moe_bin_pack.c` (`vllm_qwen4_moe_bin_pack_i32`) | Ph8 | `0 B` (+SLM) | **是** | 24 核无竞争输入分片 + 8 路流水 `s_i32_ld_g` + 1 周期 SLM 写指针，双输出 `grid_flat_p1` 与 `orig_slot_flat`（0-`sqz`） |
| 19 | `vllm_moe_unpermute_reduce.c` (`vllm_qwen4_moe_unpermute_reduce_bf16`) | Ph8 | **`30 KiB`** | **是** | 0-LUT（`rcp_nolut_f32` + `silu_nolut_f32`）384 worker 条带反置换 + FP32 加权归约 + 在线精确 FP8 溢出兜底 |
| 20 | `vllm_qsa_prefill_topk_summed.c` (`vllm_qwen4_qsa_prefill_topk_summed_bf16`) | Ph9→11 | **`35 KiB`** (+512B SLM) | **是** | Ph11 升级 v2 SWAR：1 周期 `s_u32_find_first` 位扫描 + 4-way 字节打包 `emit_eq_256_swar`（免 4× `prefix_sum_64`）+ 退化行直接 `st_tnsr` 快路径 + 短行条件 `cache_flush` 根治 SQZ 竞争；`first -17.2%` / `m128 -33.1%`（40/40 极端压力零失误） |
| 21 | `vllm_vocab_topk_bf16.c` (`vllm_qwen4_vocab_topk_bf16`) | Ph10 | `0 B` | **是** | 24 核无拷贝索引行精确 BF16 词表 Top-K（`k=64/256`，7 组极端边界 `max_val_diff=0.0`，消 `index_select` + 慢 `torch.topk`）；编译态非贪心拒绝采样 `BS=1..12`: **`1.32–3.44×`** vs 编译 PT / **`7.6–11.0×`** vs 原 Eager 悬崖 |
| 22 | `vllm_qsa_tile_union_pack.c` (`vllm_qwen4_qsa_tile_union_pack_i32`) | Ph11 | `0 B` | **是** | 24 核全 64-lane SIMD 6 步 Hillis-Steele 分段按位 OR + VPU `rem_v` 精确截断填充 + **1D 连续流 `st_tnsr_sqz`**（每核入口单次 reset、出口单次 flush 彻底消除跨瓦片 SQZ 竞争） |
| 23 | `vllm_qsa_mask_unpack.c` (`vllm_qwen4_qsa_mask_unpack_u8`) | Ph11 | `0 B` | **是** | 与 #22 经 Synapse 硬件同步（根治同核 `st_tnsr_sqz → ld_tnsr` HBM RAW），256B 对齐 `v_u8_st_tnsr` 展开位平面至 `u_mask[nt, t_q, u_cap]`；#22+#23 10L **`38.2–40.3 → 4.0–4.9 ms`（`7.8–9.6×`）** |
| 24–27 | `vllm_moe_{plan256,fp8_w13_trans,fp8_w2_trans,sum_k}.c` | Ph12 S0 | 0-LUT | **是** | 转置 `[E,K,N]` 24-TPC 外积 `SW_L0CS` 去重 FP8 MoE（`1.83–2.06 TB/s`，`T=36 -4.50 ms`、`T=128 1.42×`）；同步重写 #3 为 `76 KiB` VLM 0-LUT 原生 BF16 GDN（`1.37–1.56×`） |

> **Direct 3-Engine 64 枚 0-LUT 核（`vllm_gaudi/ops/hpu_direct/kernels/*.c`，Phase 12 Stages 1–3）**：涵盖 40L Streaming Direct Prefill（Rolling-SRAM FP8 MoE、C128-PP 双缓冲 GDN、Tile-Max QSA）、双缓冲异步流水线 Direct Decode（含 8 路预取 VLM 向量刷写 `direct_moe_plan256_fast.c` 与零同步随机采样 `direct_topkp_reject.c`）及 2 MiB THP Host PMMU PLE 直查，全部通过 `tools/build_qwen4_direct.py` 编译为 `build/hpu/direct_kernels/*.o`，由 `_vllm_qwen4_direct.so` 直接加载执行。

> *\*注：VLM 与 `-vlm 80` 精确规则：`build_qwen4_tpc.py` 统一传 `-vlm 80 -max-tensors 16`，之所以安全是因为 **全部 VLM > 16 KiB 的核（#13 `72 KiB`、#17 `19 KiB`、#19 `30 KiB`、#20 `35 KiB`）均严格做到 0 VPU LUT**，而调用了 LUT 特殊函数的核 VLM 均严格 `≤ 12.75 KiB`（远低于 `16 KiB` 小 VLM 上限）。**任何 VLM > 16 KiB 的核一旦误用 LUT 指令就会触发硬件 DFA `synStatus 31`**。*

### 2.3 本轮新增的 5 条 Gaudi2 TPC-C 底层实战铁律

1. **慎用 `v_i32_st_tnsr_sqz`（硬件 FIFO 偏移携带与流水线冒险）**：
   - 在开发 `vllm_moe_bin_pack.c` 时实测发现：`v_i32_st_tnsr_sqz` 在非零 `coords[0]` 处存在跨迭代 FIFO 偏移携带，且 `s_i32_mov_sqz_lo` 存在流水线延迟冒险，极易导致打包槽位错位。
   - 朴素替代方案“24 核各自全量扫描 `topk_flat`（每核 `65,536` 次 `s_i32_ld_g`）”则因 HBM 标量读放大耗时高达 `~24 ms/L`。
   - **最佳实践（零竞争分片 + SLM + 8 路流水）**：先在 PyTorch 中算出精确的每 `(worker, expert)` 起始写偏移 `worker_starts [24, E]`；24 核各自只读 disjoint 输入切片 `[s_lo, s_hi)`（`T=8192` 每核仅 `~2,731` 项），先将本核的 `E` 个写指针搬入 **1 周期 Scalar Local Memory (`s_i32_ld_l` / `s_i32_st_l`)**，再用 **8 路展开的 `s_i32_ld_g`** 掩盖 HBM 延迟，单遍无锁写出正向 `grid_flat_p1` 与反向 `orig_slot_flat`。
2. **`torch.cumsum(int32)` 静默升级为 `int64` 陷阱**：
   - PyTorch 对 `int32` 张量调用 `torch.cumsum` 默认返回 `int64`；直接传给期望 `INT32` 的 TPC-C bridge 会静默读错步长或崩溃。
   - **铁律**：所有喂给 TPC-C 索引核的 `cumsum` 必须显式写 `dtype=torch.int32`，且在 `bridge.cpp` 中强制 `TORCH_CHECK(t.scalar_type() == at::kInt)`。
3. **0-LUT `rcp_nolut_f32` 与 `silu_nolut_f32` 解锁全量 80 KiB VLM**：
   - 当大融合核（如 #19 `30 KiB` VLM）需要倒数与 SiLU 时，用 **IEEE-754 魔数 `0x7EF127EA` + 3 步 Newton-Raphson**（相对误差 `< 1e-7`）替代 `v_f32_rcp`，用 **范围缩减 `exp(-x)` + 5 阶多项式**（相对误差 `< 2e-7`）替代 `tanh`/`exp` LUT，即可在不触发 `synStatus 31` 的前提下零溢出驻留 `out_vlm + x_vlm + act_vlm + act_f8_vlm`。
4. **3-bit 基数 Top-K 必须配 `prefix_sum_64` 精确截断并列值**：
   - QSA Indexer 面对 `ReLU(Q @ K^T)` 会出现大量全零或同分并列块；仅靠阈值 `>= thresh` 收集会越界写穿 512 槽位缓冲。用纯 VPU 64-lane `prefix_sum_64` 在阈值等值层精确计算每 lane 写入偏移并严格截断至 `k=512`，零分支、零越界。
5. **自定义 `vllm_ple_lookup_fp8` 端上 64 位哈希与 `> 2^32` 字节寻址**：
   - 对单块 `[160,003,584, 128]`（`20.48 GB > 4 GiB`）HBM FP8 张量，无论 PyTorch `index_select` 还是 TPC-C 按 `(head_dim=128, row)` 2D 坐标 `gen_addr` 均实测 **零 int32 偏移回绕**；配合 Barrett 精确取模可将 N-gram 哈希完全留在 HPU 端上，为开启 `async_scheduling` 扫清最后障碍。
6. **Phase 9 新增 4 条 Gaudi2 ISA / Synapse 实战铁律**：
   - **`s_i32_popcnt(x)` 在 Gaudi2 上默认计 0-bit（非 1-bit！）**：解码位掩码切勿直接假设其计 1-bit，小位宽（16-bit）直接用标量移位循环更安全。
   - **禁止核内 `st_tnsr_sqz` 压缩后同核 `s_i32_ld_g` 回读**：即便插 `cache_flush(0); aso(0); cache_invalidate(0)` 仍慢 `+1 ms` 且可能读到旧 `0`；由 Synapse 融合 PyTorch 预先生成只读 `vec_mask` / `row_bounds` 供核内 `s_i32_ld_g` 读取最稳最快；同时注意 `tpc-clang` 禁止 `int64`/`short128` 下标 `v[0]`，`update_sqz_cntr`/`flush_sqz_cntr` 仅 Gaudi3 支持。
   - **原生 BF16 LUT `F.silu` 与 `torch.ops.hpu.rms_norm_fast` 优先于手写 FP32/TPC 核**：大 `T` Prefill 下 `conv_rm + F.silu`（`14.3 ms/30L`）击败手写 2× `float64 tanh` TPC 核（`18.0 ms`）；`rms_norm_fast + F.silu` 将 GDN `RMSNormGated` 30L 从 `55.7` 压至 `13.5 ms`（`4.13×`, `cos=0.999974`）。
   - **静态编译桶量化尾槽复制首个活跃块**：`qsa_block_table[:, :1]` 复制填尾可令 `abs().amax()` 数学逐位等价、免 `torch.where` 与二次 `copy_`，配合单张量 K/V 顺序共享编译图，512K KV 量化从 `114.7 → 21.9 ms`（`5.2×`）且瞬时 BF16 缓冲减半。
   - **`fp8_sdpa_recomp_fwd` 参数约定**：第 19 参 `seq_padding_type` 必须小写 `"none"`，`softmax_mode="fast"` 下 `q_scale_s / d_scale_s` 必须为精确 2 次幂（`128.0 / (1/128)`）。
7. **Phase 10 新增 3 条 Gaudi2 TPC-C / Dynamo / vLLM 实战铁律**：
   - **区分 VPU 流水线受限与 HBM 扫描受限**：Decode TPC MoE（`w13_silu`）的 HBM 权重读已被 VPU `pack4_to_dg + fold16` 掩盖，强行做零拷贝专家分组反而打乱流水线倒慢 `0.40–0.76×`，而同核内 **4 行同步 VPU 流水（`dot_4rows_pack` + 4 路交错 `fold16`）** 立即掩盖 4 周期 MAC 延迟并提速 `1.18×`；相反 QSA Decode Indexer `s1` 是纯 HBM 扫描受限，2D 网格融合 3 个投机 query 单遍扫 `comp_packed`（`72 KiB` VLM 0-LUT）稳赚 `1.29×`。
   - **Python 闭包共享 `PyCodeObject`（`__code__`）导致 TorchDynamo `recompile_limit=8` 悬崖**：即使在字典中按形状键缓存多个 `torch.compile(_impl)` 闭包，由于每个闭包共享同一个 `__code__` 对象的 `co_extra` 槽位，超过 8 种形状仍会静默回退 Eager（采样器 `BS=8/12` 暴涨至 `6.20/6.62 ms`）。**唯一根治方式**：用 `types.FunctionType(fn.__code__.replace(co_name=unique_name), fn.__globals__, unique_name, fn.__defaults__, fn.__closure__)` 为每个分桶克隆独立 `PyCodeObject`（实测 24 档形状 `0` 告警）。
   - **`dataclasses.replace(vllm_config, ...)` 共享可变子对象静默篡改主引擎**：构造 `draft_vllm_config` 若仅浅替换 `model_config`，`VllmConfig.__post_init__` 对 `Qwen4ExpMTP` 触发 `HpuPlatform.check_and_update_config` 时会直接修改共享的 `vllm_config.scheduler_config.async_scheduling = False`，同时绕过 `HPUAsyncScheduler`；必须显式传 `scheduler_config=copy.copy(vllm_config.scheduler_config)`（保留 `speculative_config` 通过 `EngramConfig` 校验）。
8. **Phase 11 新增 5 条 Gaudi2 TPC-C / Synapse / vLLM 实战铁律**：
   - **1D 连续流 `st_tnsr_sqz` + 2 阶段 Synapse 同步拆核**：单核多瓦片若在每瓦片末尾调用 `SW_FLUSH` 后紧接下一瓦片的 `reset_sqz_cntr`，`tpc-clang` 调度与异步 ST 管线会产生竞争（即便插 `cache_flush` 也仅刷 L1 脏行不阻塞 SQZ ST 队列），致第 2 片写偏 `+u_cap`；当每片定长输出 `u_cap` 时（用 VPU `rem_v` 精确控制，禁依赖 `s_i32_mov_sqz_lo` 提前退出），**将单核全部瓦片连续流式写入 1D `[nt * u_cap]` 缓冲，全核仅入口 1 次 `reset_sqz_cntr`、出口 1 次 `SW_FLUSH`**，再零拷贝 `.view(nt, u_cap)` 交独立 Synapse 节点（Kernel #23）读取，彻底根治跨瓦片 SQZ 竞争与同核 HBM RAW 竞争（`39 ms → 4.0–4.9 ms`, `7.8–9.6×`）。
   - **4-way SWAR 字节打包 `emit_eq_256_swar`**：64-lane SIMD 上 4 个 64 元素布尔掩码的字节和最大 `64 ≤ 255` 严格无进位，可打包成单条 `int32` 向量执行 1 次 `prefix_sum_64` 同时算完 256 个元素的等值截断偏移（Kernel #20 v2 省去 4× `prefix_sum_64` 与全部 `v_i32_reduce_nolut_add`，`m128 -33.1%`）。
   - **虚拟影子池解耦 vLLM FIFO `FreeKVCacheBlockQueue`**：vLLM 的空闲块池为 FIFO 轮转，单次 512K 释放后后续 64K 会拿到 `phys_blk ≥ 4096`，令固定范围 FP8 影子缓存命中率骤降至 `<50%`。在 `HPUModelRunner` 维护零拷贝 CPU LUT 虚拟映射池（`phys_blk → shadow_blk`，`<0.05 ms/step`），使所有活跃总 KV `≤512K` 的工作负载**永久保持 100% 影子命中**、超池平滑回落无损 BF16；同时混合模型下计算影子显存务必读 `model_runner.attn_block_size`（`128`）而非被 LCM 放大的 `cache_config.block_size`（`1152`）。
   - **严禁在 `@torch._dynamo.disable` 热路径中放未编译 2D `gather`**：W3.2 虚拟影子槽位解析原以 10 步 Eager 算子执行 `bt_t.gather([512, 8192], [512, 3072])` 独占 `18.56 ms/chunk`；改用独立编译态 2D 位移 `gather`（`>> 5 / & 31 / << 5` + `_clone_fn_with_unique_code`）直降至 **`2.18 ms/chunk`（`8.5×`）**。
   - **孤立微基准胜出 ≠ 全模型编译图胜出（`rms_norm_fast` 反例）**：`torch.ops.hpu.rms_norm_fast` 仅支持 1D `[H]` 权重，用于多流 2D 权重 `HyperConnection` 时必须额外输出 128 MiB `xn_unit` 再乘 `w_p1_bf16`，虽在孤立 norm 微基准快 `-17.5 ms`，但在完整 `combine_and_mix` + `Qwen4DecoderLayer` 中破坏 Synapse SRAM 融合反慢 **`+33.3 ms`（模块）/ `+48 ms/chunk`（全模型）**；所有层内改动必须过完整模型逐开关消融门禁。
9. **Phase 12 Direct 3-Engine 与容器化新增 5 条底层实战铁律**：
   - **SCAL `ARCFARM_0` CCB 单次提交上限 `64 KiB` 与 SM2 4-slot 对齐 Monitor**：2 MiB CCB 环内按 `≤52 KiB` 无等待分片背靠背提交（`VLLM_QWEN4_DIRECT_ASYNC_NOWAIT_SLICE=1`）彻底消除步内 Host 等待；Gaudi2 SM2 多写 Monitor 必须 4-slot 对齐（`term_mon_2w = ((base+size-4)&~3)`），单次原子递增 `hfc_so` 与 `kChainFenceId`。
   - **GDN Direct Prefill 尾块 MME `FENCE` 竞态铁律**：14 步 `G==3` 流水线仅在满 `8+8+8` 波次启用，且对 `Y2/i64/sub1` 无条件发射 MME→MME `FENCE2`；任何尾块 `T∈[1..8192]` 均须通过硬件数值全量校验（`54/54 PASS`）。
   - **`tpc-clang` `v_convert_bf16_to_f8_all_b` 的 `switches` 必为编译期常量**：传入运行期三元变量（如 `direct_hc_gate_mix_quant.c` 旧回退路径 `f8_sw`）会触发 `tpc-clang` 前端 `APInt::countLeadingZerosSlowCase` 空指针崩溃（exit 139）；必须显式 `if/else` 分支写编译期常量 `SW_RHNE` 与 `SW_RHNE | SW_LINEAR`。
   - **Direct 时代重标定 `INTERVAL=4` + `1M` 影子池 Decode-only 及时回收 + 全量 MME 预热**：Direct 8K chunk 降至 `~350 ms` 后，`INTERVAL=48` 会严重饿死并发 Prefill，须降至 `4`；影子池扩至 `8192` 块（`1M / 10 GiB` 自动 HBM 夹紧）并在 `not use_prefix_caching` 时对 Decode-only 请求即时释放影子块，根除 `C=2 524K` Synapse 回退；补齐 QSA Prefill `nt=1..16` 与全量 Decode 桶 MME 预热消除 `+6.5 s` 冷 fork。
   - **容器内持久化 `VLLM_QWEN4_MME_DESC_CACHE`**：容器 `$HOME=/root` 为临时层，必须将 `VLLM_QWEN4_MME_DESC_CACHE` 指向挂载卷 `${CACHE_BASE}/mme_descs`，令容器重启后 Direct 3-Engine 在 **`~180 ms`** 内复用全部 `.mmedesc` 文件。

---

## 3. 大专家数稀疏 MoE 三段自适应路由（`E=256, K=8`）

在真实 `Qwen4-35B-A3B` 权重（Layer 20 `mlp.gate.weight`）上实测 `T=8192` 路由分布，**真实词元存在剧烈幂律偏斜**：最热单专家命中高达 **`1,572–1,588` tokens（均值 `256` 的 `6.2×`）**。朴素定长 `[E=256, C=384, H]` 会丢弃/溢出 `11,052` 次分配。

因此，单卡 Gaudi2 上 **没有任何单一 MoE 实现能在全 `T` 区间通吃**，必须按 token 数 `T` 执行**三段自适应路由**（`HpuGaudi2FP8Experts`）：

| Token 区间 | 典型场景（`K=2` MTP 下 `T=3×BS`） | 路由实现 | 40 层实测耗时与优势 |
|---|---|---|---|
| **`T ≤ 128`** | 全部 Decode（`BS=1..128` 无 MTP / `BS=1..42` 有 MTP）及极短 Prompt | **零拷贝流式 TPC-C FP8**（#10 `w13_silu` + #11 `w2_reduce`） | 免 `index_select` 权重拷贝；`T=18/24`: **`13.7 / 17.7 ms`**（较旧 GatherDense 快 **`1.86–1.87×`**，较 `HabanaOp` 快 **`6.3–8.2×`**）；`T=48`: **`3.38×`**；`T=128`: **`2.11×`** |
| **`128 < T ≤ 2048`** | 中等 Prompt 桶（`512 / 1024 / 2048`）与并发尾块 | **鸽巢零溢出 3D 批处理 `fp8_gemm_v2`**（#18 `bin_pack` + #6 `silu_quant` + #19 `unpermute_reduce`） | `tile_sz=64`（`T≤1024`）/`128`（`T>1024`）；`T=512/1024/2048`: **`96.4 / 128.4 / 165.3 ms`** vs `HabanaOp` `226.9 / 226.9 / 222.6 ms`（**`2.35× / 1.77× / 1.35×`**） |
| **`T > 2048`** | 满载 Prefill 桶（`4096 / 8192`） | **原生 `VllmMixtureOfExpertsOpFP8PerChannel`**（必传 `total_experts=256`） | 大 MME 瓦片吃满 `865 TFLOPS` 阵列，`T=8192` 40L `~321 ms` |

**关键设计细节**：
- **鸽巢原理精确上界（0 同步、0 溢出）**：对总分配数 $N = T \times K$、专家数 $E$、瓦片宽 `tile_sz`，静态分配 $m_{\text{tiles}} \ge \lfloor (N + E \cdot (\text{tile\_sz} - 1)) / \text{tile\_sz} \rfloor$ 个瓦片。**数学保证在任意极端偏斜分布下零溢出**，同时在 #19 `vllm_moe_unpermute_reduce.c` 中仍保留 `orig_slot < 0` 的内联精确 FP8 溢出兜底（人工注入 87.5% 溢出实测 `cos = 1.0000017`）。
- **切忌漏传 `total_experts`**（PR `#2063`）：不传时 `HabanaOp` 默认 256 专家全命中空转。
- **BF16 模式低 BS**：`gather_silu_bf16_moe`（`T≤32`）用零拷贝 `F.linear` 替代 `bmm` 避免转置拷贝 `1.28 GiB/tok`，单层 **`1.458 → 0.054 ms`（`27.0×`）**。
- **零显存纵向融合**：`gate + shared_expert_gate + shared_expert.gate_up` 通过 `.weight.data` 视图重别名消除 82 次独立小 GEMM（含 41 次单列 GEMM），0 字节额外 HBM；但**非 128 对齐**的 `GDN qkvz+ba`（`12352`）融合反慢 `0.98×`，应回退。

---

## 4. Gaudi2 Safe FP8 量化与双精度分流铁律

1. **位编码与安全上限铁律**：
   - 使用 **`torch.float8_e4m3fn`**，按 **`FP8_MAX = 224.0`** 截断量化，使幅值字节严格 **`≤ 0x76`**（远离 Gaudi2 `240` 上限与 `0x78..0x7F` / `0xF8..0xFF` NaN 编码），与 Habana `cast_to_fp8_v2` 逐字节一致（`cos=0.999331`）。
   - **禁止使用 `e4m3fnuz` 位型**（会出 NaN）；**禁止直接按 raw `uint8` 拷贝 OCP `max=448` FP8 权重入 HBM**（必炸 NaN）。离线转换优先从原版 BF16 经 **FP32 直转** Gaudi2 Per-Channel E4M3（`examples/convert_qwen4_gaudi2_fp8.py`），避免双重舍入。
2. **Decode 小矩阵绝不盲目全量化（Selective FP8 完胜 All-Main FP8）**：
   - 小矩阵（`M=1..12`）动态量化每次增加 `~30–45 µs` TPC 固定开销：`HC_down [1,8192→256]` 慢 `2.07×`（80 次多 `3.6 ms`），全主干 FP8 反比 Selective FP8（`--scheme moe_lmhead`）**慢 `10–13 ms/步`**（`47.5` vs `57.2 tok/s`）。
   - 而 **256E MoE**（占权重 90%，省 `30 GiB` HBM）与 **`lm_head [M, 2048→248320]`**（提速 `1.88×`）在 Decode 即获净收益。
3. **双精度按 `M` 分流 + `[1]` 标量尺度内联缩放（Phase 8 P4）**：
   - `GDN in_proj_qkvz`（30L）与 `QSA qkv_proj`（10L）在 Decode（`num_tokens < 1024`）**100% 保持无损 BF16**，在 Prefill（`num_tokens ≥ 1024`）切换 FP8 副本（仅额外 `0.88 GiB` HBM）。
   - **关键反直觉发现**：在这 40 层投影上使用**逐通道 `B_scale [N]`** 会迫使 Synapse 插入独立 TPC 后缩放 pass，实测**反慢 `+0.8..+7.0 ms`**；改用 **`[1]` 标量尺度**后缩放直接内联进 MME 硬件，30L `GDN_qkvz` **`30.25 → 19.32 ms`（`1.57×`, `cos=0.999251`）**，10L `QSA_qkv` **`7.74 → 5.29 ms`（`1.46×`, `cos=0.999249`）**。
4. **权重后处理分配时机**：
   - 双精度预填充 FP8 副本（`prepare_qwen4_hc_weights`）**必须在 `determine_available_memory()` 测算 KV 容量之前分配**，否则运行期会悄悄挤占预留图缓冲触发 OOM。

---

## 5. 原生 1M 长上下文：PLE、GDN 与 QSA 工程实践

| 组件 | 核心瓶颈 | 实测最优方案 | 量化收益 / 精度 |
|---|---|---|---|
| **PLE 20.5B N-gram 表** | BF16 占 `38.15 GiB`；放 Host RAM 虽快（`2.4 µs` 查表），但锁死 45 GiB 内存且**阻断 `async_scheduling`** | 按 128 分片标量量化为 **`19.07 GiB` Safe FP8**（128 个 FP32 scale 仅 `512 B`）全量入驻 HBM + 端上 TPC #15 查表（保留 `VLLM_QWEN4_PLE_MODE=cpu\|hbm\|disk` 三态） | `cos=0.999649`；Host RAM **`45 → 7.2 GiB`（`-83%`）**；解锁全异步投机解码；单步 `0.095–0.136 ms` |
| **30L GDN 线性注意力（显存）** | 开启前缀缓存时 Mamba 状态随块数缩放吃掉 **`~22 GiB`** HBM，1M 装不下 | `>256K` 默认 `--no-enable-prefix-caching` + 放开 `VLLM_COMPACT_GDN=1` 与 MTP 协同（`_compact_gdn_spec_width = 1 + K`） | 30L GDN 固定仅 **`1.58 GiB`**；KV 扩容至 **`1,283,365` tokens（`1.22× @ 1M`）** |
| **30L GDN Prefill（速度）** | 原生分块求逆拷贝多，8K chunk 30L 占 `388.8 ms` | **Direct-Slice `tc=128` 递归 `2×2` 块求逆**（`8→16→32→64→128` 零拷贝切片）+ **FP32 逆/状态 + BF16 MME**（严禁关 `VLLM_GDN_COMPUTE_FP32=1`） | 30L **`388.8 → 121.8 ms`（`3.19×`）**；共线键 `o_cos=0.999769, s_cos=0.999518` |
| **10L QSA 索引器（1M 显存与速度）** | `einsum` + 2D 高级索引触发 Synapse 致命错；异步 eager 分块队列致 1M 显存飙升 `+9.37 GiB` | 紧凑分页 Layout-B 压缩索引缓存（`~3.1%` 主 KV）+ Decode 2 阶段 TPC（#13/#14）+ Prefill TPC #17；`active_blocks > 2048` 每 8 chunk 同步排水 | 262K 索引器 **`5.1×`**；1M 峰值显存 **`+9.37 → +0.98 GiB`** |
| **10L QSA 稀疏 GQA（全 1M 加速）** | 逐 token 散读 KV 带宽低；手动折叠 `fold=True` 使掩码膨胀 `16×`（`50 ms/L`） | **三段式**：① `≤16K` **Regime-1** 单聚合稀疏掩码 `FusedSDPA`（`88.6–143.3 ms`）；② `16K–1M` **Tile-Union**（`≤64K` 用 `t_q=32`，`64K–1M` 用 `t_q=16`），**必须保持 `fold=False` 头共享 `[M, 1, t_q, u_tok]` 掩码**让 `FusedSDPA` 在 SRAM 内折叠 `8:1` GQA + 定步长 `rep_fn` 精确修复溢出瓦片；③ 4-token 组对齐 `index_select`（513 次 4 KiB 突发替代 2176 次 1 KiB 散读） | `≤32K` **`2.0–6.4×`**；`64K–1M` 10L **`507 → 236–354 ms`**；4-tok 组对齐 **`max_err=0.0`** |
| **死稠密 `attn_bias` 跳过** | vLLM 通用 `HPUAttentionMetadataProcessor` 会为 Qwen4 构造从未读取的 512K (`8.26 GiB`) / 1M (`16 GiB`) 稠密掩码 | 对 Qwen4 QSA 直接置 `target_blocks=0` / `block_list=None` 并跳过 `set_attn_bias` 与 `_set_block_mapping` | 消除 512K/1M OOM，同时短文 Decode 顺带提速 **`+5.5%`** |

---

## 6. 编译图治理、异步投机解码与高并发调度

1. **区域编译 `SB=1` 完胜多层 Super-Block（实证反直觉）**：
   - 在 `BS=1, K=2` 上严格 A/B：`SB=1` **`193.2 tok/s` (`15.32 ms`)** > `SB=4` `181.9` > `SB=20` `154.1` > `SB=40` `126.1 tok/s` (`23.47 ms`)。
   - **原因**：`SB=1` 的 CPU 派发（`7.65 ms`）已被 `PT_HPU_EAGER_PIPELINE_ENABLE=1` 与 `async_scheduling` 完全藏在 `15.3 ms` HPU 执行之后，且所有同构层共享单一 Recipe；强合并大图反而破坏 Synapse 调度与 SRAM 复用并拉长冷编译。
2. **杜绝跨上下文重编译与 Dynamo `recompile_limit=8`**：
   - **Decode 全上下文 1 张图**：固定全宽 `qsa_block_table`，`1..1M` 长度全程复用同 1 张 Decode 图（`('decode', 3*bs, 1, 0, 3)`）。
   - **Prefill 收敛 Query 桶**：`block_list=None` 避免随历史块数翻倍（`64/128/255/.../4067`）级联重编译，持久化 Recipe Cache 从 `362 MiB` 缩至 **`93–109 MiB`**。
   - **`_compile` 必须显式继承 `dynamic=False`**：消除 `FutureWarning: var_to_val` 动态图泄漏。
   - **分桶字典缓存 + 唯一 `PyCodeObject`**：对超过 8 档输入形状的编译助手（GDN / QSA TPC / Regime1 / Sort / Scatter / Tile / MTP KV / Decode Prep / Rejection Sampler）统一按桶键缓存独立 `torch.compile` 实例，并**必须用 `types.FunctionType(code.replace(co_name=...), ...)` 克隆唯一 `__code__`**，防止闭包共享 `co_extra` 触发 Dynamo `recompile_limit=8` 静默回退 Eager。
   - **固定容量 Decode Prep**：将 `prev_sampled` / `prev_nv_hpu` / `prev_rv_hpu` / `drafts_hpu` 统一填充至固定 `prev_cap = max(max_num_seqs, ...)`（`12`），消除并发请求增减时的 `218–274 ms` mid-decode 重编译。
   - **长循环移出编译图**：`for q_start in range(0, seq_len, tile)` 留在编译函数内会展开上千份子图（编译 `~35s`）；外层循环加 `@torch._dynamo.disable`、内层复用单张编译瓦片图（编译 `~3s`），Decode 仍 0 断点内联。
3. **Linux Page Cache 驱逐 Synapse Recipe（隐蔽大坑！）**：
   - 加载 `55.7 GiB` 权重后 Linux 页缓存长期驻留，Synapse 内存预算检查会将页缓存误判为已用内存，导致**每插入新 Recipe 就反复驱逐旧 Recipe**、长文压测退化至 `32 tok/s`。
   - **根治**：开启 `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1`（对已加载分片调用异步 `posix_fadvise(POSIX_FADV_DONTNEED)`），实测立即释放 `~56 GiB` 页缓存，Host 可用内存回升至 **`83–86 GiB`**。
4. **高并发调度四板斧（扭转 `C=8` 吞吐倒挂 + 消除长上下文并发 Decode 崩塌）**：
   - **防碎块 Prefill**：混合架构下 `HPUModelRunner` 对每条 Prefill 独立跑 `BS=1` 前向；若剩余 `15` token 预算切出极小首块，会空跑完整 40 层前向。默认设置 **`VLLM_HPU_MIN_PREFILL_CHUNK=2048`**（注：vLLM 0.19 V1 已移除 CLI 参数 `--max-num-partial-prefills`），将 `C=8 × 8K` Prefill 从 `2,096.7` 拉升至 **`8,572.3 tok/s`（`4.09×`）**。
   - **按 Token 比例缩放的 Decode 优先交错 + 单步单 Prefill + 128 对齐（Phase 10 P0）**：混合模型每步 `8192`-tok prefill（`~800 ms`）会令活跃 decode 饥饿 96%+。在 `HPUScheduler`/`HPUAsyncScheduler` 中设置 **`VLLM_HPU_MAX_PREFILLS_PER_STEP=1`**（消灭串行双 prefill `1.6 s` 尖峰与 `2×` TTFT）、**`VLLM_HPU_PREFILL_CHUNK_ALIGN=128`**（消灭 `8189` 混合尾偏移）与 **`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64`**（延迟期间临时清零 `prefill_capacity_bound = False` 修复上游 `C>=3` 失效；新到达短 prompt 按 `((N-1) * min(rem, max_batched)) // max_batched` 比例缩放等待步数，短聊天瞬时爬坡至 `BS=12 550.7 tok/s`，`C=2 512K` Decode 跃升 **`17.3 → 104.8 tok/s` (`6.06×`)**，`C=4 64K` TPOT 降 **`5.6×`**）。
   - **精确批次桶对齐**：`MAX_NUM_SEQS=8/16` 下默认指数分桶 `[1,2,4,6,10,16]` 会把 `BS=8` 补齐到 `10` 白烧 `25%` 算力；设为 **`MAX_NUM_SEQS=12`** 生成 **`[1,2,4,6,8,12]`** 精确命中 `BS=1,2,4,6,8,12`，并同步预热贪心+非贪心双路径。
   - **CPU 线程节流与断连防护**：设 **`OMP_NUM_THREADS=4`**（替代默认 32 线程自旋，单步再省 `0.51 ms`）；API Server 入口及启动脚本强制 `trap '' PIPE` / `SIGPIPE=SIG_IGN` 防止客户端强拆 SSE 触发假 `synStatus 31`。
5. **非主干胶水消除（MTP + 采样 + Prep）**：
   - **单 DMA + 单图异步 Decode Prep**：19 组元数据打包为 **1 个连续 `int32` 张量**（`~184 B` 仅 1 次 H2D DMA），在 1 张编译 HPU 图内完成 `-delta` 修正、槽位选择与草稿拼装；`qsa_block_table_t` 跨步缓存复用（99% 步不变）。
   - **单图融合 `K=2` MTP 草案 + MTP Prefill 快路径**：2 步草稿压入 1 张静态图（`6.43 → 2.28 ms`）；Prefill 非终 chunk 只写 `L40` 缓存、跳过 Attention+MoE+LM head（**`~115 → ~2.5 ms/chunk`，`~40×`**）。
   - **融合非贪心 Top-K/Top-P 拒绝采样**：在 `top_k ≤ 64/256` 子空间一次性完成温度缩放、掩码、采样与精确残差恢复，免去 2 次 248K 全词表排序；贪心路径直接在 BF16 logits 上 `argmax`（`2.43 → 0.25 ms`）。
   - **连续前缀零拷贝采样视图**：`[0..n-1]` 直接切片 `t[:n]`（`0.95 → 0.058 ms`）。

---

## 7. 实机淘汰候选与致命 Bug 速查总表

### 7.1 经实机 A/B 淘汰的优化候选（切勿重复踩坑）

| 淘汰方案 | 实测否决原因 | 重启条件 |
|---|---|---|
| **All-Main FP8（小矩阵全量化）** | HC/GDN/QSA 小矩阵动态量化每次多 `30–45 µs` TPC，BS=1 反慢 **`10–13 ms/步`**（`47.5` vs `57.2 tok/s`） | 仅在大 `M ≥ 1024`（已采用双精度 Prefill FP8）或有静态激活 scale 时考虑 |
| **逐通道 `B_scale [N]` 用于 `GDN/QSA` 预填充** | 触发 Synapse 额外独立 TPC 后缩放 pass，反慢 **`+0.8..+7.0 ms`**；改 `[1]` 标量尺度后净赚 `1.46–1.57×` | 仅当 `fp8_gemm_v2` 支持内联逐通道 scale 时重测 |
| **Decode Super-Block（`SB=4/10/20/40`）** | 降低 Synapse 调度与 SRAM 复用：`193.2 → 181.9 / 154.1 / 126.1 tok/s` | 新版 Synapse 消除大图退化时重测 |
| **手动 GQA 折叠 `fold=True` & 双遍 LSE 拼接** | `fold=True` 令 `attn_bias` HBM 流量暴涨 **`16×`**（`50.0 ms/L`）；双遍 LSE 重读 KV 达 `63.4–102.6 ms/L`（头共享 `fold=False` 仅 `23.6–35.4 ms/L`） | 不建议重测 |
| **Hot-Cold 拆分（`HC64`）** | 真实 Qwen4 权重跨 64 token 的 Top-512 分布不够 Zipf 集中（冷组仍 `445–508 / 513`），净收益为负 | 仅对强局部性/更高稀疏度模型重测 |
| **TPC-C 直算分页稀疏 GQA（`T_q=1`）** | 单层 `275 GFLOPs` 在 TPC VPU（`4.8–9.6 TF/s`）算力下界即 `29–57 ms/L`，远慢于 MME（`0.64 ms/L`） | 永久放弃（算力不匹配） |
| **朴素前 `64K` 词表 MTP Shortlist** | Qwen4（`248K` 词表）常用中文延伸至 ID `~130,560`，前 `64K` 仅覆盖 **`74.51%`**（`131K` 才达 `99.02%`），拉低中文接受率 | 需改用按语料频次重排映射表（非截断前 `N` ID）且验明多语种接受率 `≥95%` |
| **1-Layer MTP `K=3`** | 第 3 位条件接受率仅 `9.8%–27.5%`，吞吐反低于 `K=2`（`73.4` vs `84.7 tok/s`） | 需 2+ 层 MTP 或树状验证权重 |
| **非 128 对齐纵向融合（`GDN qkvz+ba`）** | 输出维 `12352` 非 128 对齐，实测 `0.98×`（`QSA qkv+idx` 仅 `1.01×` 噪声） | 仅当拼接后输出维 128 对齐时融合 |
| **`v_i32_st_tnsr_sqz` 打包 & 全扫 `s_i32_ld_g`** | `sqz` 有跨迭代 FIFO 偏移与流水线冒险；每核全扫 `65K` 标量读耗时 `24 ms/L` | 改用排序鸽巢（Ph9 默认）或 24 核分片 SLM（#18） |
| **自定义 TPC-C `vllm_gdn_conv_prefill_silu.c` (Ph9)** | 2× `float64 tanh` 实测 `18.0 ms/30L`，慢于调用原生 BF16 LUT `F.silu` 的行主序 PyTorch（`14.3 ms/30L`） | 已删除，保留纯 PyTorch 行主序快路径 |
| **`gdn_out/qsa_out/shared/router` 标量 FP8 化 (Ph9)** | `T=8192` 下动态量化 TPC 抵消 MME 收益（净收益 `-3.9..0.0 ms`） | 保持无损 BF16 |
| **MoE 权重标量 scale & `tile_sz=192/256` (Ph9)** | 标量 scale 仅省 `1.3 ms/40L`；`tile_sz=192/256` 为 `180 ms/40L`，慢于 `tile_sz=128, chunk=768`（`161.7 ms`） | 保持逐通道 `scale_inv` + `tile_sz=128, chunk=768` |
| **小瓦片鸽巢 MME（`tile_sz=4/8/16`）用于 `T=3..36` (Ph10)** | `index_select` 权重搬运达 `17.6–32.5 ms`，全面败于流式 TPC（`2.97–24.6 ms`） | 仅当硬件支持无拷贝 grouped GEMM 时重测 |
| **零拷贝专家分组 TPC MoE (`w13_grouped/w2_grouped`, Ph10)** | 精度正确（`cos=0.999998`），但实测反慢 `0.40–0.76×`（`T=36` 偏斜 `32.31` vs `24.61 ms`），因低 `T` TPC MoE 是 VPU 流水线受限而非纯 HBM 受限 | 改用同核内 4 行 VPU 流水（`w13` 赚 `1.18×`） |
| **`w2_reduce` 4 行同步 MAC (Ph10)** | 与已有 4 路 `q0..q3` 叠加引起 VRF 压力，`10.91` vs `10.68 ms` 略慢 | 保持原 4 路 `q0..q3` 展开 |
| **QSA `s1` v2 (`k_vlm[32]`) / v3 (3D) & `s2` BF16 基数 (Ph10)** | v2 `18.92 ms` / v3 `10.75 ms` 均慢于 2D 3-query 融合 `9.15 ms`；`s2` BF16 基数因 1 ULP `0.0625` 破坏精确单测且 `0.0 ms` 收益 | 保留 2D 3-query 融合 `s1` + 精确 FP32 `s2` |
| **平坦（非按 Token 比例）`INTERVAL=64` (Ph10)** | 对 `~100 tok` 并发短聊天施加 63 步等待会把 `BS=4..12` 串行退化为 `BS=1` | 使用按 `min(rem, max_batched)/max_batched` 比例缩放 |
| **HyperConnection `rms_norm_fast` (`HC_FAST_NORM`, Ph11)** | 1D 权重拆乘 `w_p1_bf16` 在完整 `combine_and_mix` 与 `Qwen4DecoderLayer` 内破坏 Synapse SRAM 融合，模块反慢 `+33.3 ms`、全模型反慢 `+48 ms/chunk` | 默认关闭 (`0`)，仅当 `rms_norm_fast` 支持多流 2D 权重且可与残差融合时重测 |
| **自定义 TPC `vllm_moe_pigeonhole_map.c` & 2-Pass MoE 主池 (Ph11)** | 真实路由极端幂律（`ovf256` 中位数 `87.3%`）；路由 TPC 核孤立虽快，进全 MoE 图仅省 `-0.003 ms`（Synapse 已将路由隐藏在 MME/DMA 下） | 仅当硬件支持无拷贝 grouped GEMM 时重测 |
| **QSA Indexer FP8 打分 / Query 聚类 / FP8 R1 扩 32K (Ph11)** | FP8 `fp8_gemm_v2` 比 BF16 慢 `2.15×` 且召回跌至 `96.15%`；Query 聚类反增 `|U|` `+11%~+57%`；FP8 R1 @ 32K `238.1 ms > 192.9 ms` | 不建议重测 |
| **Kernel #22 标量 `s_i32_st_g` 与同核 `st_tnsr_sqz → ld_tnsr` (Ph11)** | 跨行 4B 写穿退化至 `466–1299 ms`；同核 SQZ 后回读触发异步 HBM RAW 竞争 | 采用 1D 连续流 SIMD SQZ + 2 阶段 Synapse 同步 #22+#23（`4.0–4.9 ms`） |
| **MoE 外积 `M=4` 8-ARF 与未分流标量 L0D 读 (Ph12 S0.1)** | Gaudi2 VRF 共 40 槽（仅 8 个 ARF `float256`），`M4_P2` 占满 8 ARF 会令 `tpc-clang` `SIGSEGV`；跨 token 交替 `s_u32_ld_g_inc` 命中 L0D 2 次幂组冲突（`H=2048`/`I=512` 降速 `2.4–12.6×`） | 组长封顶 `M=1..2`（`M1_Q4` 1024B/k-step 达 `1.83–2.06 TB/s`），`M2_P4` 用 `prefetch` + 8 路流水将激活顺序暂存至 1 周期 4 KiB SLM |
| **GDN 状态 `v_convert_f32_to_bf16_all_b(..., SW_LINEAR)` (Ph12 S0.2)** | `SW_LINEAR` 是编译器 34 条无 VLIW 打包串行伪指令宏，令 BF16 状态（半数流量）反而比 FP32 慢 `1.7×` | 在 `pack/unpack_gdn_state_vk` 预排 `[even 64, odd 64]`，核内改 1 周期硬件原生 `convert.bf16/f32 all_lanes` + 0-LUT 76 KiB VLM 预洗牌，提速 `1.37–1.56×` |
| **内置 MTP 之上叠加默认开启的 Eager HPU Suffix 覆盖 (Ph12 S0.4)** | Qwen4 1L MTP 在精确代码复制上已达 ~99.5% 接受率（`281.5 tok/s`），默认开启 Eager HPU 覆盖反而因图断点和 H2D 拷贝降速 `-0.8%..-19.3%` | 保留零同步 `SuffixDraftCache` 作为可选开关（`VLLM_QWEN4_SUFFIX_DRAFT=0` 默认关闭），仅在未来 `K>=4` 或完全融合进单图时重测 |

### 7.2 典型致命 Bug 与秒级定位表

| 现象 / 报错 | 根因 | 修复 |
|---|---|---|
| QSA 输出静默退化、NIAH 0% | 上游 `vllm#51718` 后 `self.attn.kv_cache` 直接为 4 元组而非单元素列表，误取 `[0]` | 按 `isinstance(..., list)` 兼容解包 + `warning_once` |
| 10 层 QSA Decode 独占 `26.2 ms/tok` | `@torch._dynamo.disable` Eager 块中对 588 MiB KV 调 `index_copy_` 触发全张量拷贝 | 移入 `torch.compile` 续接图原生原地执行（**`58.5×`**） |
| MTP 草稿第 2/3 步错乱、16K NIAH `assert` | `propose_eagle_*` 硬编码读 `block_table[0]`（GDN 表）而非 QSA 注意力组表 | 改用 `_get_attention_group_id_for_hybrid()` + 独立草稿 scratch ring |
| 并发 `BS=2/4 256K` 崩溃 / `GDN_COMPACT` 警告 | 并发请求完成时紧凑 GDN 状态槽位回收追踪错位 | 修复 `GDN_COMPACT` 并发完成槽位映射 |
| 8K Prefill CPU 阻塞 `1,328 ms` | 10 层 QSA 各自调用 `visible_groups.max().item()` 触发 10 次 HPU→CPU 同步 | 经 `HPUAttentionMetadataV1.qsa_max_vis_grp_cpu` 传 1 元素 CPU int32 张量 |
| `pytest` 静默跳过全部 `@requires_tpc` 单测 | `GC_KERNEL_PATH` 误指不存在路径 | 必须设为 `$PWD/build/hpu/libvllm_qwen4_tpc_bundle.so` |
| `test_hpu_min_prefill_chunk.py` 卡死 | 上游单测尝试联网拉取 `facebook/opt-125m` | 离线环境执行单测时排除该文件 |
| `--max-num-partial-prefills 1` 启动报错 | vLLM 0.19 V1 已移除该参数 | 改用环境变量 `VLLM_HPU_MIN_PREFILL_CHUNK=2048` |
| NIAH 压测返回安全拒答 | 提示词含 `"CRITICAL VAULT RECORD ... emergency passkey"` 触发模型防注入对齐 | 改用中性业务文本（如 `"Milestone Summary: The release build tag ..."`） |
| MTP 开启后 `async_scheduling` 静默变 `False` 且 `HPUAsyncScheduler` 失效 | `qwen4_moe.py` `replace(vllm_config, model_config=draft)` 共享可变 `scheduler_config`，被 `Qwen4ExpMTP` 的 `check_and_update_config` 篡改 | 显式传 `scheduler_config=copy.copy(vllm_config.scheduler_config)` 隔离（Ph10 修复） |
| 采样器在 `BS=8/12` 突涨至 `6.2–6.6 ms` + `recompile_limit` | 字典缓存的多个 `torch.compile(_impl)` 闭包共享同一 `__code__` (`PyCodeObject`) | 用 `types.FunctionType(code.replace(co_name=...), ...)` 克隆唯一 `PyCodeObject`（Ph10 修复） |
| `--prefill-schedule-interval` 在 `C>=3` 失效 | 上游 `scheduler.py:787` 有 waiting 请求即置 `prefill_capacity_bound=True` 关闭 `defer_prefills` | 在 `HPUScheduler.schedule()` 延迟窗口临时清零 `prefill_capacity_bound=False`（Ph10 P0） |
| 并发数增减时出现 `218–274 ms` 重编译 + `batch_as_strided` | `decode_prep` 编译键含未分桶的实时 `(prev_B, drafts_bsz)` | 固定填充 `[prev_cap=max_num_seqs, 3]` + 唯一 `PyCodeObject`（Ph10 P1） |

---

## 8. 硬件遥测解读与浏览器压测注意事项

- **正确解读 `hl-smi utilization.aip`**：Habana 1.24.2 驱动按**功耗公式**上报 `utilization.aip`（详见 [MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md)）。
  - `BS=1` Decode（`~6 GB/步`，纯 HBM 带宽受限）：`20–28% / 155–175 W` 属正常物理特性；
  - 高并发纯 Decode（`BS=12`, `470 tok/s`）：升至 **`35–45% / 241–271 W`**；
  - 并发长文 Prefill（`C=4/8 × 64K–262K`）：稳定 **`51–55% / 310–334 W`**（HL-225 450W TDP 的 **74%**，已达混合稀疏模型在 Gaudi2 上架构屋顶的 **80–85%**）。
- **并发长文 `Decode tok/s` 口径说明**：当 `C=2/4/8` 同时发起 `64K–262K` 请求时，首条请求进入 Decode 后，后续请求的 Chunked Prefill 仍在串联共享单卡时间片，因此按活跃并集口径统计的有效 `Decode tok/s` 会随输入长度下降；实测纯 Decode 扩展性应使用短输入（如 `256 in / 1024 out`）。
- **浏览器端压测（`llm-api-benchmark.html`）两点限制**：
  1. Chrome 对同一 HTTP/1.1 `host:port` 默认限制 **最多 `6` 条并发连接**（`C=8` 时第 7–8 条会在浏览器本地排队）。
  2. 默认单请求超时 `180 s`：Phase 8 已将 `C=8 × 128K` 压入 `P95 = 168.7 s < 180 s`；但 `C=8 × 262K` 总排队输入达 **`2.08M` tokens（KV 容量的 `1.62×`）**，后 4 条请求必须等前 4 条释放 KV 块，需将页面超时调至 `600 s` 即可稳定测出 `8/8` 全绿。

---

## 9. 核心环境变量与一键回退开关速查表

| 环境变量 | 默认值（生产脚本 / 代码） | 作用与回退语义 |
|---|---|---|
| `PT_HPU_LAZY_MODE` | `0` | 强制 Eager + `torch.compile(backend="hpu_backend")` 区域编译 |
| `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` | `0` | 防止原地状态更新别名损坏 |
| `PT_HPU_RECIPE_CACHE_CONFIG` | `<dir>,false,4096,false` | 4 GiB 持久化磁盘 Recipe Cache（需配单文件 `libvllm_qwen4_tpc_bundle.so`） |
| `GC_KERNEL_PATH` | `build/hpu/libvllm_qwen4_tpc_bundle.so` | 单文件代理 27 核 TPC-C 算子库 |
| `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE` | `1` | 加载后 `posix_fadvise(DONTNEED)` 释放页缓存防 Recipe 驱逐 |
| `VLLM_HPU_MIN_PREFILL_CHUNK` | `2048` | 禁止低于 2048 tok 的残余预算切碎新并发 Prefill |
| `VLLM_HPU_MAX_PREFILLS_PER_STEP` | `1` *(Ph10 新增，库默认空)* | 单步最多调度 `1` 条 Prefill，消灭混合模型串行双 Prefill `1.6 s` 尖峰与 `2×` TTFT |
| `VLLM_HPU_PREFILL_CHUNK_CAP` | `8192` *(Ph11 新增，配 `MNBT=8320`)* | 独立约束单次 Prefill 块上限，为混合步预留 `+128` Decode 裕量，彻底消除 `8192→8064` 截断与额外尾块 |
| `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` | `4` *(Ph12 Post-Direct 标定，Ph11 为 `48`)* | Direct 3-Engine（`~350 ms`/8K chunk）下按剩余 token 比例缩放的 Decode 优先交错周期（`>=2` 或 `-1` 严格 decode-first）；如需更低单流抖动可覆盖为 `8–16` |
| `VLLM_HPU_PREFILL_CHUNK_ALIGN` | `128` *(Ph10 新增，库默认空)* | 非终部分 Prefill chunk 向下对齐至 `128`，消除混合步尾偏移 |
| `MAX_NUM_SEQS` | `12` | 启动脚本参数，对齐精确 Decode 桶 `[1,2,4,6,8,12]` |
| `OMP_NUM_THREADS` | `4` | 避免 32 核 OpenMP 自旋开销 |
| `VLLM_GDN_COMPUTE_FP32` | `1` | 强制 GDN FP32 计算（严禁关闭，否则静默坏输出） |
| `VLLM_COMPACT_GDN` | 自动（无前缀缓存时 `1`） | 紧凑 GDN 固定状态（`1.58 GiB`），支撑原生 1M 上下文 |
| `VLLM_QWEN4_PLE_MODE` | `auto`（可选 `hbm\|cpu\|disk`） | PLE N-gram 驻留位置；FP8 权重下 `auto` 自动选 HBM + 端上 TPC |
| `VLLM_QWEN4_FP8_MOE_GATHER_MAX_TOKENS` | `128` | `HpuGaudi2FP8Experts` 进入低 BS gather/TPC 路径上限 |
| `VLLM_QWEN4_MOE_DIRECT3D_MAX_TOKENS` | `128` | 零拷贝流式 TPC-C FP8 MoE（#10/#11）上限 |
| `VLLM_QWEN4_BATCHED_PREFILL_MOE_MAX_TOKENS` | `16384` *(Ph9 升自 2048)* | 鸽巢 3D 批处理 FP8 MoE 上限（覆盖 `4K/8K/16K` chunk，超出走 `HabanaOp`） |
| `VLLM_QWEN4_MOE_SORT_PIGEONHOLE` | `1` *(Ph9 新增)* | 零同步纯 PyTorch 排序鸽巢 3D FP8 MoE（修复旧 `moe_bin_pack` 边界 bug）；设 `0` 回退旧 TPC #18/#19 |
| `VLLM_QWEN4_MOE_TILE_CHUNK` | `768` *(Ph9 新增)* | 排序鸽巢 MoE 单次子块 tile 数（`T=8192` `m_tiles=768` 免 `torch.cat` 省 `23.5 ms`；可调低如 `256` 换显存） |
| `VLLM_QWEN4_HC_TPC_MAX_TOKENS` | `256` *(Ph9 新增)* | `HyperConnection` TPC 核上限；`>256` 走纯 PyTorch SRAM 融合（省 `56.5 ms/chunk`） |
| `VLLM_QWEN4_QSA_SUMMED_TOPK` | `1` *(Ph9 新增)* | 启用 Kernel #20 `summed` 4× 减流 + 位掩码剪枝 + 512 块（`G=16384`）Top-512；设 `0` 回退 Kernel #17 |
| `VLLM_QWEN4_PREFILL_FP8_QSA` | `1` *(Ph9 新增)* | Prefill QSA 临时 FP8 KV + 原生 `fp8_sdpa_recomp_fwd`（持久 KV 仍为无损 BF16）；设 `0` 全程 BF16 |
| `VLLM_QWEN4_PREFILL_FP8_QSA_MAX_BLOCKS` | `6144` *(Ph9 新增)* | Prefill FP8 KV 量化最大块数（`6144×128 = 768K` tok），超出自动平滑回退无损 BF16 防 OOM |
| `VLLM_QWEN4_FAST_GDN_NORM` | `1` *(Ph9 新增)* | GDN `RMSNormGated` Prefill（`rows>=4096`）启用 `rms_norm_fast` + BF16 LUT `SiLU`；设 `0` 回退 FP32 |
| `VLLM_QWEN4_PREFILL_FP8_PROJ` | `1` | 设 `0` 关闭 40 层 `GDN_qkvz`/`QSA_qkv` 预填充标量 FP8 副本 |
| `VLLM_QWEN4_QSA_DEDUP_MAX_BLOCKS` | `8192` | Tile-Union 稀疏 GQA 覆盖最大块数（`8192 × 128 = 1M` tok） |
| `VLLM_QWEN4_QSA_DEDUP_TQ` | `auto` | `auto`：`≤64K` 用 `32`、`64K–1M` 用 `16`；可手动强制 `16`/`32` |
| `VLLM_QWEN4_FSDPA_MODE` | `fast` | QSA `FusedSDPA` softmax 模式（可选 `fp32` 对照精度） |
| `VLLM_QWEN4_QSA_DEDUP_MIN_SEQ` | `1024` *(Ph11 新增)* | 小于该阈值的极小尾块（`seq=128/512`）绕过 Tile-Union 与全量 KV 量化，直走共享单图 BF16 瓦片消除冷编译 |
| `VLLM_QWEN4_MOE_SCATTER_INV` | `1` *(Ph11 新增)* | MoE 单遍 `scatter_` 替代第二次 65K int32 排序（`-3.8 ms/chunk`, `max_diff=0.0`） |
| `VLLM_GDN_FAST_INV` | `1` *(Ph11 新增)* | GDN `tc=128` 半块 `64×64` BF16 递归求逆 + 2-块前代求解（`-12 ms/chunk`，状态保持 FP32） |
| `VLLM_QWEN4_QSA_EXACT_TAIL` / `RECENCY_SCAN` | `1` / `1` *(Ph11 新增)* | QSA Indexer 精确尾块桶 `{64,128,256,512}` 与逆序（最近+首块优先）扫描 |
| `VLLM_QWEN4_QSA_MACRO_M_OPT` | `1` *(Ph11 新增)* | FP8 Tile-Union 扩容 `macro_m=128/64` + 实测校准 `cap_costs` 与 `fast_accept_ms=26.5` |
| `VLLM_QWEN4_FP8_KV_SHADOW` / `_BLOCKS` | `1` / `8192` *(Ph12 Post-Direct 扩自 `4096`)* | 10L 虚拟映射增量分页 FP8 KV 影子缓存（`10.0 GiB` = `1M` 活跃块，自动按 HBM 预算夹紧且在无前缀缓存时 Decode-only 实时回收，主 KV 保持 `1,417,857` 无损 BF16）；设 `0` 回退按桶重定量 |
| `VLLM_QWEN4_TPC_TILE_UNION_PACK` | `1` *(Ph11 新增)* | 启用 2 阶段 0-LUT SIMD Kernel #22+#23 去重与 256B 位平面展开（`7.8–9.6×`）；设 `0` 回退纯 PyTorch scatter |
| `VLLM_QWEN4_HC_FAST_NORM` | `0` *(Ph11 证伪默认关)* | `HyperConnection` `rms_norm_fast` 实验开关（全图下破坏融合反慢 `+33–50 ms/chunk`，保持默认 `0`） |
| `VLLM_QWEN4_MOE_TRANSPOSED` | `1` *(Ph12 S0.1 新增)* | 加载期原地分片 `uint8` 转置 FP8 路由 MoE 权重为 `[E,K,N]`（零稳态 HBM 增耗），启用 24-TPC 外积 2 TB/s 去重内核 `#24–#27`；设 `0` 回退旧布局 |
| `VLLM_QWEN4_QSA_PREFILL_MODE` / `_QTILE` / `_MSEL` | `tilemax` / `128` / `768` *(Ph12 S0.3 新增)* | `>16K` 长文 QSA Prefill 默认走实测标定 Tile-Max（`64K–256K` 提速 `1.33–1.59×`，3-NIAH `9/9`）；设 `exact` 一键无损回退逐 token Top-512 |
| `VLLM_QWEN4_SUFFIX_DRAFT` | `0` *(Ph12 S0.4 门禁默认关)* | 可选零同步 16-gram 精确后缀草稿覆盖（默认关闭，因内置 1L MTP 已覆盖高接受率场景） |
| `VLLM_QWEN4_DISABLE_TPC` | `0` | 设 `1` 整体关闭全部 27 枚自定义 TPC-C 算子 |
| `VLLM_QWEN4_DISABLE_TPC_{MOE,QSA,PLE,SAMPLER}` | `0` | 分模块单独关闭 MoE / QSA / PLE / 采样器（#21 `vocab_topk_bf16`）自定义 TPC 核 |
| `VLLM_QWEN4_DISABLE_BATCHED_PREFILL_MOE` | `0` | 设 `1` 禁用 `128<T<=2048` 鸽巢 3D 批处理 FP8 MoE |
| `VLLM_QWEN4_DISABLE_QSA_{REGIME1,DEDUP}` | `0` | 分别禁用 `≤16K` Regime-1 与 `16K–1M` Tile-Union 稀疏 GQA |
| `VLLM_QWEN4_DISABLE_FAST_MTP_PREFILL` | `0` | 设 `1` 关闭 MTP `L40` 非终 chunk 跳过快路径 |
| `VLLM_QWEN4_DISABLE_FUSED_DECODE_PREP` | `0` | 设 `1` 关闭单 DMA + 单图异步 Decode Prep |
| `VLLM_QWEN4_DIRECT_ENGINE` | `1` *(Ph12 S1–3 新增)* | 启用 Embedded Direct 3-Engine（`5×EDMA \|\| 2×MME \|\| 24×TPC` + 48 MiB SRAM）Decode 与 2 MiB THP Host PMMU PLE；设 `0` 一键回退 Stage 0 |
| `VLLM_QWEN4_DIRECT_PREFILL` | `1` *(Ph12 S2 新增)* | 启用 Direct 3-Engine 40L Rolling-SRAM Prefill（`8K–512K+` 达 `22.6–23.7K tok/s`）；设 `0` 回退 Stage 0 Prefill |
| `VLLM_QWEN4_PLE_MODE` | `auto` *(Ph12 S1 升级)* | `auto`：Direct 启用时自动选 `thp`（`19.07 GiB` 2 MiB THP Host RAM PMMU，0 HBM 占用，配合 `10 GiB` 影子池保留 `1.42M` 无损 BF16 KV），否则回退 `hbm`；可显式设 `thp`/`hbm`/`cpu` |
| `VLLM_QWEN4_MME_DESC_CACHE` | `${CACHE_BASE}/mme_descs` *(Ph12 Docker 加固)* | Direct 3-Engine MME 描述符磁盘持久化目录（容器内指向 `/cache/vllm-gaudi-qwen4/mme_descs`，重启 `~180 ms` 复用） |
| `SCAL_CFG_FILE_PATH` | `vllm_gaudi/ops/hpu_direct/scal_vllm_direct.json` | Direct 3-Engine SCAL 队列与 48 MiB SRAM 配置文件（启动脚本与 `Dockerfile.gaudi2` 自动导出） |
| `VLLM_QWEN4_DIRECT_ASYNC_PIPE` | `1` *(Ph12 S3 W1 新增)* | 启用双缓冲 Host PMMU 异步流水线 Direct Decode（`0.13–0.31 ms` CPU 提交，`sync=0`）；设 `0` 退回同步 Direct |
| `VLLM_QWEN4_DIRECT_ASYNC_NOWAIT_SLICE` | `1` *(Ph12 S3 W1 新增)* | 在 2 MiB CCB 环内按 `≤52 KiB` 无等待背靠背提交 SCAL `ARCFARM_0` 分片；设 `0` 退回每片等待 |
| `VLLM_QWEN4_DIRECT_FUSED_GREEDY` | `1` *(Ph12 S3 W1 新增)* | 启用 Target+lm_head+Reject+K-step MTP 单链零 PyTorch 融合解码；设 `0` 回退分段 Direct |
| `VLLM_QWEN4_DIRECT_FUSED_NONGREEDY` | `1` *(Ph12 S3 W2B 新增)* | 将 Non-Greedy（`temp>0, top_k≤64, top_p∈(0,1]` 与混合批）纳入同一条零同步异步 Direct 链（`direct_topkp_reject.o`）；设 `0` 回退 PyTorch Top-K 采样器 |
| `VLLM_QWEN4_DIRECT_FAST_PLAN256` | `1` *(Ph12 S3 W2A 新增)* | 启用 8 路预取 + 12 KiB VLM 向量刷写 `direct_moe_plan256_fast.o`（`1.10–1.12×`）；设 `0` 回退 Stage 0 `plan256` |
| `VLLM_QWEN4_DIRECT_MOE_DIRECT_TK` | `24` *(Ph12 S3 W2A 新增)* | 解码 MoE 跳过 planner 直通阈值（`M*K <= threshold`）；默认 `24`（`BS=1 V=3` 直通） |
| `VLLM_QWEN4_DIRECT_PROFILE` | `0` *(Ph12 S3 新增)* | 设 `1` 打印 `[DIRECT_PROF]` 步级提交/等待/缓存命中诊断日志 |

