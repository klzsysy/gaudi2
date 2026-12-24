# 当前状态、优化里程碑与淘汰路径清单（vLLM-Gaudi）

更新于 2026-12-24（Asia/Shanghai）。本文件汇总 `vllm-gaudi` 在单卡 Intel Gaudi2 上的当前线上状态、Phase 1–13 P1 关键演进里程碑、剩余高杠杆方向，以及全部经实机证伪的淘汰路径与重测条件。

---

## 1. 当前线上状态

| 项目 | 当前值 |
|---|---|
| 线上服务与部署形态 | `http://<VLLM_HOST>:8000`（单卡 HL-225 AIP 1 `module_id=6`，Docker 容器 `vllm-gaudi`；AIP 0 `module_id=7` 空闲）· 宿主机洁净代码同步目录 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` · 权重 `<SERVER_HOME>/models/Qwen4-35B-A3B-Gaudi2-FP8` |
| 已验收产品提交与镜像 | **`vllm-gaudi@0ebe0a111d6296392ec51fb67826c538f4869ddc`**（状态：`accepted_committed`，含 `aa66cf6` Phase 13 P0 统一 FP8 KV + Direct-Native 去重与 `0ebe0a1` Phase 13 P1 L1/L2 PMMU 零拷贝稀疏前缀缓存 & 原生 `B=3`）· **`local-llm-server@8cadef7`** · 镜像 **`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4`**（同步 `:gaudi2-1.24.2` / `:latest`，ID `acbcf4e36f81`，`6.78 GB`，public digest `sha256:0ce39f6e85a6a8a5b4c8b0bd9d5ca468d5d73353d2e2954a90db4a8603b19b79`） |
| 运行底座与加速栈 | 纯净上游 `vLLM v0.33.0.dev0`（`937ab3837e`，零 fork）+ `vllm-gaudi` 插件、Habana `1.24.2-481`（容器 Ubuntu 24.04 Python 3.12 / 宿主机 Ubuntu 22.04 Python 3.10）、PyTorch `2.13.0a0`、eager `PT_HPU_LAZY_MODE=0` |
| 核心生产配置 | `max_model_len=1048576`、`max_num_seqs=12`（含 `22` 个原生 `B=3` 解码分桶）、`GPU_MEMORY_UTILIZATION=0.94`、`MNBT=8320` / `PREFILL_CHUNK_CAP=8192`、`INTERVAL=4`、内置 `1L MTP K=2`、保留 27L Vision 多模态、**Embedded Direct 三引擎（0-LUT 核 + 48 MiB SRAM）** + **2 MiB THP Host PMMU PLE**（0 HBM）+ **统一原生逐块 FP8 主 KV `4,255,189 tokens` (`4.06× 1M`)**（含 Path-1 `178.75 MiB` 无损 BF16 活跃尾环池，彻底移除 `10 GiB` 影子池）+ **Phase 13 P1 L1 HBM (`1.016 GiB` 稀疏检查点池) / L2 Host RAM PMMU 零拷贝稀疏前缀缓存**（默认 `50%` 可用内存，预留 `2 GiB` 余量；L3 NVMe 标为 TODO）+ **8 桶轻预热 `VLLM_QWEN4_LIGHT_WARMUP`**；支持 `VLLM_QWEN4_PREFIX_CACHE=0` / `VLLM_QWEN4_UNIFIED_FP8_KV=0` / `VLLM_QWEN4_DIRECT_ENGINE=0` 分层一键回退 |
| 回归与健康门禁 | Qwen4 HPU+CPU 单测 **`328/328 PASS`**（含 `80/80` 前缀缓存单测与 `PMMU=1/0` 硅测），5 枚改动 TPC-C 核 `lookup_insns=0`；**Docker (`10/10`) + 裸机 `qwen4.sh` (`10/10`) 双运行时验收全绿**；全矩阵独占压测 **`545/545` 埋针 100% 命中、`max_rep=0.0000`**、`ERROR=0 / Preemption=0 / FusedGreedy miss=0 / not warmed-up=0`，Thinking OFF/ON、Tool Call、Vision、`/v1/responses` 全绿 |

### 1.1 最新验收交付要点（Phase 13 P0+P1 发布，`aa66cf6 → 0ebe0a1`）
- **Phase 13 P0（`aa66cf6`，单卡显存与真 `4×512K` 底座重构）**：统一 10L Target + 1L MTP 原生逐块（128-tok）逐头 Safe FP8 主 KV + Path-1 `178.75 MiB` 无损 BF16 活跃尾环池，彻底删除 `10 GiB` FP8 影子池与双写路径；Direct-Native 预量化释放冗余 BF16/Stage 0 稠密权重副本（保留 27L Vision），将单卡主 KV 从 `1.42M → 4.34M–4.57M` tokens（`3.06×–3.19×`），首次在单卡解锁真 `C=4 × 522K`（峰值 `2.09M` 活跃 KV）全驻留、零抢占，`C=1 522K` Decode 反超 Legacy `+10.7%`。
- **Phase 13 P1（`0ebe0a1`，L1/L2 PMMU 零拷贝稀疏前缀缓存 + 原生 `B=3` + Docker 兼容）**：① 零 `vllm` fork `Qwen4SparsePrefixConnector`（`BlockPool.unpin_blocks` 尾部降级 + `1.016 GiB` 稀疏循环检查点池 + 可配置 L2 Host RAM 默认 `50%` 扣 `2 GiB` 余量，L3 NVMe 标为 TODO）；② 无锁 2 MiB THP + `hlthunk_host_memory_map` PMMU 零拷贝 L2 Slab + 双 SCAL 流异步后台 D2H + Pybind11 GIL 释放 + 8B EDMA PLE 中途快照，488K L2 恢复压至 **`236.5 ms`（`23.28 GiB/s` / `25.00 GB/s`）**、`512K` 多轮 TTFT **`0.336 s`（`69.5×`）**；③ 零拆分 RAG（`penult_end + diverge_pos` + ChatML 边界）Warm2 提速 **`8.8×–66.5×`**，非阻塞空步轮询，`8` 桶轻预热将首单命中 TTFT 降至 **`0.1167 s`**；④ 修复 `is_active_identity_logits`、Compact-GDN `pad_b > 0` 跨 5 枚 TPC 核防覆写并注入 `22` 个原生 `B=3` 分桶（`C=3` 多轮 `DEC_C` **`+29.8%..+54.0%`**、`C=4 522K` **`408.7 tok/s`**）；⑤ 补齐 Python 3.12 Docker `FxToJitLowering._get_stack_trace` 空行栈帧防护，Docker + 裸机双运行时 `10/10` 验收全绿。
- 历史阶段已归档于 Git 提交历史（`ebabe124` Ph8 → `b3a0e531` Ph9 → `a0f755e1` Ph10 → `4fd3afc` Ph11 → `346c373` Ph12 S0 → `9feb3f7` Ph12 S1–3 → `2142258` Ph12 容器发布 → `aa66cf6` Ph13 P0 → `0ebe0a1` 现行）及服务端 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`。

---

## 2. 优化里程碑总表（Phase 1–13 P1）

按时间顺序记录 `vllm-gaudi` 适配与压榨 `Qwen/Qwen4-35B-A3B` 的关键跃迁（详细实测对照见 [BENCHMARKS.md](BENCHMARKS.md)）：

| 日期 | 阶段 / 产品提交 | 核心突破 | 关键收益与验证结果 | 经验沉淀 |
|---|---|---|---|---|
| 12-05 | 选型与建模 | `vLLM` vs `SGLang` 实证选型、Qwen 全系审计、`Qwen4-35B-A3B` Roofline 建模与 8 大源码陷阱 | 锁定零 `vllm` fork 插件路线与分阶段量化/上下文策略 | [ADAPTATION](ADAPTATION.md) |
| 12-05..06 | Phase 1–2b | HPU 首跑通 → 区域编译、零拷贝 `gather_silu_bf16_moe` (`27×`)、融合 HC、编译图内 QSA 原地 `index_copy_` (`58.5×`)、收敛 GDN 断点 | BS=1 **`1.78 → 40.84 tok/s` (`22.9×`)**；4K–56K NIAH 4/4 | [RUNTIME](optimization/RUNTIME_AND_SCHEDULING.md) |
| 12-06 | Phase 4 / 4.5 | `dynamic=False` 零断点静态图 + Selective Safe FP8 (`≤224`, 省 `30.4 GiB`) + 1L MTP `K=2` + `19.07 GiB` HBM PLE + Compact GDN (`1.58 GiB`) | BS=1 `40.8 → 60.2 → 84.7 tok/s`；Host RAM `-83%`；解锁原生 **1M 上下文 (`1.36M` KV)** | [MOE_AND_FP8](optimization/MOE_AND_FP8.md) · [LONG_CTX](optimization/LONG_CONTEXT_AND_MTP.md) |
| 12-06 | Phase 5–6 | 单文件代理 16 核 TPC-C（流式 MoE / 2 阶段 QSA / 端上 PLE）+ 全上下文 1 张 Decode 图 + 跳过 `16 GiB` 死 `attn_bias` + `fadvise` 防 Recipe 驱逐 | 短文 BS=1 **`130.4–145.0 tok/s`**（`15.3 ms/step`）；消除 8K–262K 退化与驱逐 | [KERNELS](optimization/KERNEL_AND_DIRECT.md) · [RUNTIME](optimization/RUNTIME_AND_SCHEDULING.md) |
| 12-06..07 | Phase 7 | Kernel `#17` QSA Prefill (`5.1×`) + Direct-Slice `tc=128` GDN (`3.19×`) + Regime-1/Tile-Union + MTP 跳算 (`40×`) + 单 DMA/单图 Prep + 融合非贪心采样 | BS=1 贪心 **`163–180`** / 非贪心 **`137–162 tok/s`**；Prefill `4.1K → 9.5K tok/s` | [LONG_CTX](optimization/LONG_CONTEXT_AND_MTP.md) |
| 12-07 | Phase 8 (`ebabe124`) | 19 核 TPC + 零拷贝 MoE 扩至 `T≤128` + `MAX_NUM_SEQS=12` 精确桶 + `MIN_PREFILL_CHUNK=2048` + 鸽巢 3D MoE + 全 1M 头共享 Tile-Union + 标量 FP8 预填充 | 纯 Decode BS=8 `421.8` / BS=12 `470.0 tok/s`；`C=8 8K` Prefill **`4.09×`**；24/24 并发矩阵零失败 | [MOE_AND_FP8](optimization/MOE_AND_FP8.md) · [RUNTIME](optimization/RUNTIME_AND_SCHEDULING.md) |
| 12-08 | Phase 9 (`b3a0e531`) | Kernel `#20` (`summed` 0-LUT) + 排序鸽巢 MoE (`T≤16384`) + 纯 PT HC + 行主序 Conv1d + 16H GDN + `rms_norm_fast` + 单张量编译 FP8 KV + 原生 `fp8_sdpa` | 4K–512K Prefill 跃至 **`14.7K → 8.2K tok/s`**（`+39%..+168%`）；512K TTFT `-41.5 s` | [LONG_CTX](optimization/LONG_CONTEXT_AND_MTP.md) |
| 12-13 | Phase 10 (`a0f755e1`) | 修复 MTP `draft_vllm_config` 篡改 `async_scheduling`；比例缩放 Decode 优先调度（修 `prefill_capacity_bound`）+ 1-Prefill/step + 固定 Prep + 3-Query `s1` + 4 路 `w13` + `#21 vocab_topk` + `PyCodeObject` 隔离 | `C=2 512K` Decode **`17.3 → 104.8 tok/s` (`6.06×`)**；`C=4 64K` TPOT 降 **`5.6×`**；纯 Decode `BS=12 550.7 / 496.1` | [RUNTIME](optimization/RUNTIME_AND_SCHEDULING.md) |
| 12-13 | Phase 11 (`4fd3afc`) | 预算分离（`CAP=8192/MNBT=8320`）+ 极小尾块绕过 + GDN 半块求逆 + 逆序/精确尾块 + `#20` v2 SWAR + 虚拟映射 FP8 影子池 + 编译态 2D 位移解析 + `#22/#23` 1D 流 SQZ 拆核 | `C=1 512K 8,988`（`-7.27 s`）、`C=2` 全档 `+11%..+67.5%`、纯 Decode `BS=12 593.3 / 562.8`；535K NIAH 100% | [KERNELS](optimization/KERNEL_AND_DIRECT.md) · [LONG_CTX](optimization/LONG_CONTEXT_AND_MTP.md) |
| 12-15 | Phase 12 S0 (`346c373`) | 27 核 TPC（`#24–#27` 转置 `[E,K,N]` 2 TB/s 外积 MoE + 0-LUT 76 KiB 原生 BF16 GDN）+ 实测标定 `tilemax (128/768)` QSA Prefill | **`BS=12 700.3 tok/s`**（首破 700）；`64K–262K` Prefill **`16.1–16.4K tok/s` (`+33%..+59%`)** | [KERNELS](optimization/KERNEL_AND_DIRECT.md) · [LONG_CTX](optimization/LONG_CONTEXT_AND_MTP.md) |
| 12-16..17 | Phase 12 S1–3 & Post-Direct (`9feb3f7 → 2142258`) | Embedded Direct 三引擎（64 核 + 48 MiB SRAM）+ 2 MiB THP PLE + 双缓冲零同步 Greedy/Non-Greedy 异步链 + `INTERVAL=4` + `1M` 影子池实时回收 + 全量 MME 预热 + 容器发布闭环 | 稳态 Greedy **`BS=1 260.4 / BS=12 787.8–838 tok/s`**（`3.2× GaudiInfer`）；`32K–512K` Prefill **`22.5–23.7K`**；`C=2 32K–524K` **`21.1–22.2K`**（0 回退）；容器上线全绿 | [KERNELS](optimization/KERNEL_AND_DIRECT.md) · [BENCHMARKS](BENCHMARKS.md) |
| 12-24 | Phase 13 P0 (`aa66cf6`) | 统一原生逐块 FP8 主 KV + Path-1 `178.75 MiB` 无损 BF16 活跃尾环池（删 `10 GiB` 影子池）+ Direct-Native 静态权重去重（保留 Vision）+ `GPU_MEMORY_UTILIZATION=0.94` | 单卡主 KV **`1.42M → 4.34M–4.57M tok` (`3.06–3.19×`)**；真 **`C=4 × 522K` 全驻留 (`4/4`, `389.0 tok/s`, 0 抢占)**；`C=1 522K` Decode `+10.7%`；多轮 512K `61/61` | [PHASE13_PLAN](PHASE13_512K_C4_PLAN.md) · [BENCHMARKS](BENCHMARKS.md) |
| **12-24** | **Phase 13 P1 (`0ebe0a1`)** | **零 fork `Qwen4SparsePrefixConnector`（L1 HBM + 可配置 2 MiB THP PMMU 零拷贝 L2 Host RAM + 双流异步 D2H + 零拆分 RAG / ChatML 边界 + 8 桶轻预热）+ 原生 `B=3` 分桶 & `pad_b>0` 5 核防覆写 + Python 3.12 Docker `FxToJitLowering` 防护** | 488K L2 恢复 **`236.5 ms (23.28 GiB/s)`**；512K 多轮 **`0.336 s (69.5×)`**；RAG Warm2 **`8.8×–66.5×`**；冷启动 **`98.2%–101.6%`** 对齐 P0 (`C=4 522K 408.7 tok/s`)；`C=3` 多轮 **`+29.8%..+54.0%`**；**`328/328`** 单测 + **`545/545`** 埋针 + Docker/裸机双 `10/10` 全绿 | [PHASE13_PLAN](PHASE13_512K_C4_PLAN.md) · [BENCHMARKS](BENCHMARKS.md) |

---

## 3. 剩余高杠杆优化方向与边界

单卡 HL-225 上，Phase 12–13 P1 已将单卡主 KV 扩至 `4.26M` tokens、解锁真 `4×512K` 全驻留与 L1/L2 PMMU 零拷贝稀疏前缀缓存（主力多轮/RAG 场景达 `9×–69×`）。后续高杠杆方向集中在 **Phase 13 P2–P4 单卡深潜与跨卡系统层**：

| 优先级 | 方向 | 现状与剩余空间 | 准入与验证约束 |
|---|---|---|---|
| **已完成** | ~~Host RAM 前缀缓存（`~64 GiB` THP）~~ | **已在 Phase 13 P1（`vllm-gaudi@0ebe0a1`）落地交付**：零 fork L1 HBM + 可配置 PMMU 零拷贝 2 MiB THP L2 Host RAM（默认 `50%` 可用内存、488K 恢复 `236.5 ms / 23.28 GiB/s`）；L3 NVMe 冷池预留 TODO | 已通过 `328/328` 单测、`545/545` 埋针与 Docker/裸机双运行时验收 |
| **P1** | **Phase 13 P4.1 / P4.2 / P4.3（512K 高并发 Decode 加速）** | 异步 CPU 512K 6-gram 混合后缀投机（代码重构/引用 `1.35×–1.75×`）+ 投机验证请求级共享 FP8 KV Gather（`-5×..-6×` 搬运）+ 多语种频次重排 MTP Shortlist（`32K–48K` 无损短表） | 100% 数学无损；6-gram 门控确保未见新代码 `>=1.00×` 零回退 |
| **P2** | **Phase 13 P3（2 级子块均值 QSA 层次索引）** | `sub2_mean`/`sub4_mean` 粗精索引（MVP 已验证 512K 3-NIAH `3/3, KL20=0.00000`），可将 512K Prefill QSA 索引 `44.7 → ~6–8 ms`、`B=4 512K` Decode `idx_s1 6.59 → ~1.0 ms`（`+34%`） | 必须满足 `512K NIAH 100%` + `KL20 < 0.05` 门禁且带独立运行开关 |
| **P3** | **Phase 13 P2 & 可选 P4.4（冷算力极限）** | 跨请求 `T=16K–32K` 合批 + 链式零排空 + 单阶段 SRAM 融合 MoE + GDN 并行扫描（冷 512K Prefill `23K → 52K–68K`）；可选门禁 256E MoE W4A8 | W4A8 须过 `512K NIAH 100%` + `KL<0.05` + MTP 接受率退化 `<2%` 门禁 |
| **P4** | **双卡并行扩展（DP=2 / 1P1D）与 `BS > 12` 扩展** | 服务器 AIP 0 空闲；**DP=2** 可将并发吞吐与长文容量直接翻倍；**1P1D** 可彻底消灭单卡混排 `~380 ms` chunk 间隔；`BS=24..32` 需同步校准 Direct 分桶与 HBM 预算 | 1P1D 需实测双卡 PCIe / RoCE KV 传输延迟与收益；`BS>12` 需 0 回退压力验证 |

---

## 4. 全量实测淘汰路径与重测条件（防重踩总表）

仅当下方**重启条件**满足时才值得重新实验（细节见对应专题手册）：

| 类别 | 已否决方案 | 实测否决原因 | 重启条件 |
|---|---|---|---|
| **量化与 MoE** | **Synapse 下 All-Main FP8 / 外围投影标量 FP8** | 动态量化每层 `+30–45 µs`，`BS=1` 慢 `10–13 ms/步`；外围投影净收益 `-3.9..0 ms` | 仅在 Direct VRF 融合量化或静态 scale 下使用 |
| | **Prefill `GDN/QSA` 逐通道 `B_scale [N]`** | 触发独立 TPC 后缩放 pass 反慢 `+0.8..+7.0 ms`（改 `[1]` 标量赚 `1.46–1.57×`） | 仅当 `fp8_gemm_v2` 内联逐通道 scale 时重测 |
| | **2-Pass 静态主池 / 小瓦片鸽巢 MME (`T≤36`) / 原生 `fp8_fused_weights_dynamic`** | 真实路由 `ovf256=87.3%`；小瓦片权重拷贝 `17.6–32.5 ms`；原生动态 op 慢 `123×` | 仅当硬件支持无拷贝 grouped GEMM 时重测 |
| | **行主序专家分组 TPC (`G_MAX=4`) / `w2` 4 行 MAC / MoE 标量 scale** | 受 VPU 洗牌/VRF 限制反慢（已由转置外积核取代）；标量 scale 仅省 `1.3 ms/40L` | 永久放弃行主序分组 |
| **TPC & Direct 内核** | **破坏 SRAM 捆绑的自写/替换核（`HC_FAST_NORM` `rms_norm_fast`、`vllm_moe_pigeonhole_map`、`vllm_gdn_conv_prefill_silu`）** | `HC_FAST_NORM` 孤立 `-17.5 ms`，进全模型破坏融合反慢 **`+48 ms/chunk`**；路由 TPC 仅省 `-0.003 ms`；手写 Conv1d 慢于行主序 `F.silu` | 必须通过**完整模型编译态 A/B** 门禁，禁止仅凭孤立微基准合入 |
| | **标量写穿 SRAM (`direct_moe_plan256_fast`) / 跨行 `s_i32_st_g` / 同核 `st_tnsr_sqz → ld_tnsr`** | 标量写 SRAM 慢 **`3.7×`**；跨行 4B 写退化至 `466–1299 ms`；同核 SQZ 回读触发 HBM RAW 竞争 | 永久放弃（统一改 SLM+VLM 向量刷写或 1D 流 SQZ + 2 阶段同步） |
| | **GDN `v_convert_f32_to_bf16(..., SW_LINEAR)` & MoE 外积 `M=4` 8-ARF** | `SW_LINEAR` 展开 34 周期串行宏慢 `1.7×`；8 ARF 致 `tpc-clang SIGSEGV` | 永久改 `[even64, odd64]` 1 周期转换与 `M≤2` |
| **长上下文与 MTP** | **QSA `fold=True` / 双遍 LSE / TPC 算分页 GQA / FP8 打分 / Query 聚类 / `HC64` / FP8 R1@32K** | `fold=True` 掩码 `16×`；TPC 算力不匹配；FP8 打分慢 `2.15×` 且召回 `96.15%`；聚类反增 `|U| +11..57%`；`HC64` 冷组 `445–508/513` | 永久放弃（`HC64` 仅对强局部性模型重测） |
| | **朴素前 `64K` Shortlist / 1L MTP `K=3` / 默认 Eager Suffix** | 中文常用词延伸至 `~130K`（前 64K 仅覆 `74.51%`）；Direct 下 `K=3` 19/20 项败于 `K=2`；Suffix 反慢 `-0.8%..-19.3%` | 分别需频次重排映射表、2+ 层 MTP 权重或完全融合单图 |
| **编译与调度** | **Decode Super-Block (`SB=4..40`)** | 破坏 Synapse 调度与 SRAM 复用：`193.2 → 126.1 tok/s` | 新版 Synapse 消除大图退化时重测 |
| | **平坦（非比例）`INTERVAL` & Direct 下沿用 `INTERVAL=48`** | 平坦间隔把短聊天串行退化为 `BS=1`；Direct 下 `IV=48` 饿死 `C=2` Prefill 至 `13K`（重标定为 `4` 最优） | 每次大幅改变 Prefill chunk 耗时后必须重做 Pareto 扫描 |
