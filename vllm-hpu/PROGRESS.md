# 当前状态、优化里程碑与淘汰路径清单（vLLM-Gaudi）

更新于 2026-12-17（Asia/Shanghai）。本文件汇总 `vllm-gaudi` 在单卡 Intel Gaudi2 上的当前线上状态、Phase 1–12 关键演进里程碑、剩余高杠杆方向，以及全部经实机证伪的淘汰路径与重测条件。

---

## 1. 当前线上状态

| 项目 | 当前值 |
|---|---|
| 线上服务与部署形态 | `http://<VLLM_HOST>:8000`（单卡 HL-225 AIP 1 `module_id=6`，Docker 容器 `vllm-gaudi`；AIP 0 `module_id=7` 空闲）· 宿主机洁净代码同步目录 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` · 权重 `<SERVER_HOME>/models/Qwen4-35B-A3B-Gaudi2-FP8` |
| 已验收产品提交与镜像 | **`vllm-gaudi@21422582c63cc2ecb6267bebfe1d97166e5fea72`**（状态：`accepted_committed`，含 `741d064` Post-Direct 修复 + `036a72f/2142258` `Makefile` 打包、常量开关修复与 `MME_DESC_CACHE` 持久化）· **`local-llm-server@8cadef7`**（修复 `llm-api-benchmark` Qwen4 关思考正则）· 镜像 **`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4`**（同步 `:gaudi2-1.24.2` / `:latest`，ID `9f579b03d639`，`6.77 GB`，digest `sha256:f2235314ef3308fd0cf32c2e8bb19a679a1a77fded5e335dedcccb26324d646a`） |
| 运行底座与加速栈 | 纯净上游 `vLLM v0.33.0.dev0`（`937ab3837e`，零 fork）+ `vllm-gaudi` 插件、Habana `1.24.2-481`（容器 Ubuntu 24.04 Python 3.12 / 宿主机 Ubuntu 22.04 Python 3.10）、PyTorch `2.13.0a0`、eager `PT_HPU_LAZY_MODE=0` |
| 核心生产配置 | `max_model_len=1048576`、`max_num_seqs=12`、`MNBT=8320` / `PREFILL_CHUNK_CAP=8192`、`INTERVAL=4`、内置 `1L MTP K=2`、**Embedded Direct 三引擎（64 枚 0-LUT 核 + 48 MiB SRAM）** + **2 MiB THP Host PMMU PLE**（0 HBM）+ 无损 BF16 主 KV **`1,417,857 tokens` (`1.35× 1M`)** + `10.0 GiB`（`8192` 块 `1M`）虚拟映射 FP8 影子池（Decode-only 实时回收）；回退栈为 **27 枚 Stage 0 TPC-C 核**（`VLLM_QWEN4_DIRECT_ENGINE=0` 一键回退） |
| 回归与健康门禁 | Qwen4 HPU+CPU 单测 **`214/214 PASS`**（`85.75 s`），`llm-api-benchmark` **`27/27 PASS`**；容器 `81 s` 就绪（Direct 复用缓存 `180.1 ms`）+ `47.2 s` 全预热；线上压测 `not warmed-up=0 / ERROR=0 / Synapse fallback=0`，Thinking OFF/ON、Tool Call、Vision、`/v1/responses` 全绿 |

### 1.1 最新验收交付要点（Phase 12 Post-Direct + 容器化发布，`741d064 → 2142258`）
- **4 项端到端闭环修复**：① 修复 `llm-api-benchmark` 关思考正则（`qwen.?3 → qwen.?[34]`）；② 经 Card 0 四档 Pareto 扫描将 Direct 时代 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 由 `48 → 4`（`C=2 32K–524K` Prefill 升至 `21.1–22.2K tok/s`、TTFT2 降 `36%–66%`）；③ FP8 KV 影子池由 `4096 → 8192` 块（`1M / 10 GiB` 自动 HBM 夹紧）并增加无前缀缓存时的 Decode-only 实时释放（彻底消除 `C=2 524K` Synapse 回退，TTFT2 `-29.4 s`）；④ 补齐 Direct QSA `nt=1..16` 与全量 Decode 桶 MME 预热、持久化 `VLLM_QWEN4_MME_DESC_CACHE`、修复 `direct_hc_gate_mix_quant.c` 常量 `switches` 并固化 `Makefile` 与 [vllm-gaudi-release Skill](../.agents/skills/vllm-gaudi-release/SKILL.md)。
- 历史阶段已归档于 Git 提交历史（`ebabe124` Ph8 → `b3a0e531` Ph9 → `a0f755e1` Ph10 → `4fd3afc` Ph11 → `346c373` Ph12 S0 → `9feb3f7` Ph12 S1–3 → `2142258` 现行）及服务端 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`。

---

## 2. 优化里程碑总表（Phase 1–12）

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
| **12-16..17** | **Phase 12 S1–3 & Post-Direct (`9feb3f7 → 2142258`)** | **Embedded Direct 三引擎（64 核 + 48 MiB SRAM）+ 2 MiB THP PLE + 双缓冲零同步 Greedy/Non-Greedy 异步链 + `INTERVAL=4` + `1M` 影子池实时回收 + 全量 MME 预热 + 容器发布闭环** | 稳态 Greedy **`BS=1 260.4 / BS=12 787.8–838 tok/s`**（`3.2× GaudiInfer`）；`32K–512K` Prefill **`22.5–23.7K`**；`C=2 32K–524K` **`21.1–22.2K`**（0 回退）；容器上线全绿 | [KERNELS](optimization/KERNEL_AND_DIRECT.md) · [BENCHMARKS](BENCHMARKS.md) |

---

## 3. 剩余高杠杆优化方向与边界

单卡 HL-225 上，Direct 三引擎已将稳态纯 Decode、`32K–512K` 长文 Prefill 与单卡并发混排（`C=2 524K` 达单卡物理下限 `93–99.7%`）全面推近硬件屋顶。后续实质性增益集中在**跨卡与系统层**：

| 优先级 | 方向 | 现状与剩余空间 | 准入与验证约束 |
|---|---|---|---|
| **P1** | **双卡并行扩展（DP=2 或 1P1D 分离）** | 服务器 AIP 0 空闲；**DP=2** 接入成本最低、立即可将并发吞吐与长文容量翻倍；**1P1D（专卡 Prefill + 专卡 Decode）**可彻底消灭单卡混排时 `~380 ms` chunk 间隔 | 1P1D 需先实测双卡 PCIe / RoCE KV 传输延迟与收益 |
| **P2** | **Host RAM 前缀缓存（`~64 GiB` THP）** | 现行 1M 配置关闭前缀缓存以保单卡 HBM，宿主机尚余 `~65 GiB` RAM；多轮超长对话接入 Host 前缀缓存可实现秒级 TTFT | 需同步管理紧凑 GDN + QSA 压缩索引 + PLE 三套状态快照一致性 |
| **P3** | **按语料频次重排的 MTP Shortlist** | 248K `lm_head` 在 Decode/MTP 中仍占主要带宽；此前证伪朴素前 `64K` 截断（丢中文高频词），需离线构造多语种频次映射表 | 需实测中英代码接受率损失 `<1%` 且不改变目标验证分布 |
| **P4** | **更高并发批次（`BS > 12`）Direct 扩展** | 当前 `MAX_NUM_SEQS=12`（`T≤36`）由 Direct 全预热覆盖；扩至 `BS=24..32` 需同步校准 Direct MoE/QSA 分桶与 HBM 预算 | 需通过长文高并发压力矩阵与 0 回退验证 |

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
