# `Qwen/Qwen4-35B-A3B` 单卡 Intel Gaudi2 实机基准档案

更新于 2026-12-24（Asia/Shanghai）· 现行已验收版本：**`vllm-gaudi@0ebe0a1`** / Docker **`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4`**（ID `acbcf4e36f81`，digest `sha256:0ce39f6e85a6a8a5b4c8b0bd9d5ca468d5d73353d2e2954a90db4a8603b19b79`，状态：`accepted_committed`）。

本档案聚焦**现行 SOTA 全维度基准（含 Phase 13 P0+P1 统一 FP8 KV 与 L1/L2 PMMU 零拷贝前缀缓存）、Phase 1–13 P1 关键演进账本、Prefill Roofline MFU 审计与 `GaudiInfer` 结构对账，以及支撑核心工程决策的标定 A/B 数据**；Phase 13 完整矩阵详见 [PHASE13_512K_C4_PLAN.md](PHASE13_512K_C4_PLAN.md)，运行环境与配置明细见 [ENVIRONMENT.md](ENVIRONMENT.md)，各阶段经验沉淀见 [optimization/](optimization/RUNTIME_AND_SCHEDULING.md)。

---

## 1. 现行线上 SOTA 全维度实机基准（Phase 12 Direct 三引擎 + Phase 13 P0/P1）

> 测试环境：单卡 HL-225（`98,304 MiB` HBM2E，AIP 1 `module_id=6`），Habana `1.24.2-481`，`Qwen4-35B-A3B-Gaudi2-FP8`（内置官方 1L MTP `K=2`，保留 27L Vision），`MAX_MODEL_LEN=1048576`、`MAX_NUM_SEQS=12`（含原生 `B=3` 分桶）、`GPU_MEMORY_UTILIZATION=0.94`、`INTERVAL=4`、Direct 三引擎（0-LUT 核 + 48 MiB SRAM）+ 2 MiB THP PLE + 统一原生逐块 FP8 主 KV（Path-1 无损 BF16 尾环池）+ Phase 13 P1 L1/L2 PMMU 零拷贝稀疏前缀缓存（默认 `50%` 可用 Host RAM）。

### 1.1 显存与内存画像演进（单卡 96 GiB HBM + 94 GiB Host RAM）

| 典型形态 | HBM 权重 | HBM 缓存与预留 | 主 KV 容量 | HBM 总占用 | Host RAM | 启动就绪 |
|---|---:|---:|---:|---:|---:|---:|
| Phase 3 全量 VLM (BF16, 64K) | `66.60 GiB` | `20.29 GiB` | `502,442` (`7.7×` @ 64K) | `87.2 GiB` | `45.4 GiB` (BF16 PLE) | `116 s` |
| Phase 4.5–11 Selective FP8 + HBM PLE (1M) | `56.16 GiB` *(含 19.1G PLE)* | `31.35 GiB` *(Ph11 含 5G 影子)* | `1,058,833` (`1.01× 1M`) | `88–94 GiB` | `6.9–7.4 GiB` | `55–95 s` |
| Phase 12 容器 Direct + THP PLE + `1M` 影子池 (`2142258`) | `37.09 GiB` *(含 0.85G MTP; PLE 0 HBM)* | `30.08 GiB` 主 KV + `10.0 GiB` 影子 + `1.45 GiB` QSA + `4.0 GiB` Direct | `1,417,857 tokens` (`1.35× 1M`) | `88.7 GiB` *(预热后 90.9G)* | `~25 GiB` *(含 19.1G THP PLE)* | 容器 `81 s` *(Direct `180 ms` + 预热 `47.2 s`)* |
| **⭐ 现行 Phase 13 P0+P1 Direct-Native 统一 FP8 KV + L1/L2 PMMU 前缀缓存 (`0ebe0a1`)** | **`~35.5 GiB`** *(静态稠密去重，净回收 `1.57 GiB`；保留 27L Vision)* | 统一 FP8 主 KV + `178.75 MiB` Path-1 BF16 尾环池 + **`1.016 GiB` L1 稀疏检查点池** + `1.47 GiB` Direct（删 `10 GiB` 影子池） | **`4,255,189 tokens` (`4.06× 1M`)** *(生产默认；关前缀池 `4.34M–4.57M`)* | **`91.3 GiB`** *(跑满全矩阵稳态 `93.5 / 96 GiB`，余 `4.71 GiB`)* | `~25 GiB` 基础 + **可配 `50%` L2 PMMU 零拷贝池**（扣 `2 GiB` 余量） | 8 桶轻预热首单命中 **`0.1167 s`** |

### 1.2 纯 Decode 并发扩展性（512 tok 输出，Greedy & Non-Greedy，Host 提交 `0.13–0.31 ms` / `sync=0`）

| 场景 / 批大小 | `BS=1` | `BS=2` | `BS=4` | `BS=8` | `BS=12` | 关键结论 |
|---|---:|---:|---:|---:|---:|---|
| **稳态 Greedy（单 Prompt, 512 tok）** | **`260.4 tok/s`** | `373.6` *(256t)* | **`556.0 tok/s`** | **`719.8 tok/s`** | **`787.8 tok/s`** *(纯 Decode **`838`**)* | `BS=1` 超 `GaudiInfer` (`228–240`)，`BS=12` 达 **`3.2× GaudiInfer`** |
| **多样 4-Prompt Greedy（纯 Decode, 512 tok）** | `216.6–242.1` | `384.8` | `523.2–569.6` | `731.0` | `756.8–818.3` | 跨 BS 线性扩展，零卡顿 |
| **多样 4-Prompt Non-Greedy (`t=0.7, k=20, p=0.95`)** | **`211.6–240.6`** | **`370.8`** | **`486.9–512.1`** | **`675.1`** | **`699.1–757.8`** | 零同步 `direct_topkp_reject` 追平 Greedy |

### 1.3 长上下文 Prefill 与并发混排（线上 `:8000` 全预热 `/v1/responses`，`out=2048` 除标注项）

| 并发 × 长度档位 | 修复前（`9feb3f7`, `IV=48` / `5G` 影子） | **现行线上（`IV=4` + `1M` 影子回收）** | 关键变化（Prefill / Decode / TTFT2） |
|---|---:|---:|---|
| **`C=1 · 4K`** | `3,266` / `198.5 tok/s` (`1.25 s` 冷桶) | **`15,321`** / **`209.4 tok/s`** (`0.24 s`) | Prefill **`+369%`**，TTFT `-81%` |
| **`C=1 · 32K / 64K / 128K / 256K`** *(纯 Prefill)* | — | **`22.9K / 23.4K / 23.6K / 23.3K tok/s`** | 全面领先 Stage 0 **`+44–50%`**，长文 Decode `64K 204.8 / 256K 182.4 tok/s` |
| **`C=1 · 524K`** (`out=512`) | `22,418 tok/s` (`23.37 s`) | **`22,540`** / **`208.6 tok/s`** (`23.07 s`) | 较 Ph11 (`58.3 s`) 缩短 **`-35.2 s`** |
| **`C=2 · 32K`** | `13,677` / `262.2` (`TTFT2 4.62 s`) | **`21,096`** / **`278.3 tok/s`** (`2.76 s`) | Prefill `+54%` · Decode `+6%` · TTFT2 **`-40%`** |
| **`C=2 · 64K`** | `8,119` / `221.0` (`15.78 s`, 冷 fork) | **`21,836`** / **`253.6 tok/s`** (`5.32 s`) | Prefill **`+169%`** · Decode `+15%` · TTFT2 **`-66% (-10.5 s)`** |
| **`C=2 · 131K`** | `13,409` / `159.9` (`18.87 s`) | **`22,242`** / **`215.7 tok/s`** (`10.44 s`) | Prefill `+66%` · Decode **`+35%`** · TTFT2 **`-45%`** |
| **`C=2 · 262K`** | `15,168` / `133.4` (`33.41 s`) | **`21,828`** / **`163.2 tok/s`** (`21.26 s`) | Prefill `+44%` · Decode `+22%` · TTFT2 **`-36%`** |
| **`C=2 · 524K`** | `13,838` / `86.7` (`73.11 s`, Synapse 回退) | **`21,211`** / **`108.3 tok/s`** (`43.75 s`) | Prefill `+53%` · Decode **`+25%`** · TTFT2 **`-40% (-29.4 s)`**，**0 回退**（达单卡物理上限 `93%`） |
| **`C=4 · 64K`** (`out=512`) | — | **`20,364`** / **`153.2 tok/s`** (`2.51..11.41 s`) | `maxGap = 385 ms`，`not warmed-up = 0` |

### 1.4 精度、稳定性与自动化回归摘要
- **数值与长文召回**：Direct GDN 全尾块数值校验 **`54/54 PASS`**（`mean_err=1e-5, max_err≤3.1e-4`）；3-Needle NIAH（变化底稿，`88K / 175K / 356K` 含 8 组历史失败尾块）**`9/9` 精确命中**；线上单针 535K / 711K NIAH `100%` 命中；Phase 13 多轮长文门禁（`S1-128K` + `S2-512K`）**`61/61 (100%)`**，P1 全矩阵 **`545/545 (100%)`** 埋针命中、`max_rep=0.0000`。
- **功能与回归**：Thinking OFF/ON、Tool Call (`0.25 s`)、Vision、`/v1/responses`、SIGPIPE 断连恢复、CORS 全绿；Qwen4 HPU+CPU 单测 **`328/328 PASS`**（含 `80/80` 前缀缓存单测）+ `llm-api-benchmark` **`27/27 PASS`** + Docker (`10/10`) & 裸机 `qwen4.sh` (`10/10`) 双运行时验收全绿；压测后日志 `ERROR=0 / Preemption=0 / FusedGreedy miss=0 / not warmed-up=0 / Synapse fallback=0`。

### 1.5 Phase 13 P0+P1 核心实测亮点（`4K..522K × C=1..4` 单卡独占全矩阵，详表见 [PHASE13_512K_C4_PLAN.md](PHASE13_512K_C4_PLAN.md)）

| 验收维度 | 核心实机实测结果（`vllm-gaudi@0ebe0a1` / Docker `acbcf4e36f81`） | 关键对照与意义 |
|---|---|---|
| **22 点独立冷启动（`4K..522K × C=1..4`）** | Prefill **`98.2%–101.6%`** 对齐 P0 基线；**`C=4 522K` 达 `4/4 (2093K)` 全驻留、`0` 抢占、稳态 `DEC_C = 408.7 tok/s`**（`C=1 522K` `22.2K PF / 202.9 tok/s`） | Legacy 仅能同驻 `2/4` 溢出排队；P1 异步双流 D2H 消除冷保存停顿并较 P0 (`389.0`) 再提 **`+5.1%`** |
| **原生 `B=3` 与 `pad_b > 0` 硅验证** | `C=3` 22 个原生解码桶使 4K–512K 多轮 `DEC_C` 升至 **`322.2–423.8 tok/s` (`+29.8%..+54.0%`)**；`C=5 @ 32K`（`B=6, pad_b=1`）达 **`511.0 tok/s`**、`15/15` 针、`max_rep=0.0000` | 根除 Compact-GDN `pad_b > 0` 5 核取模覆写，全并发线性扩展零退化 |
| **488K PMMU 零拷贝 L2 Host RAM 恢复** | 跨 44 张离散 QSA 张量恢复 `488,448` tok（`5.507 GiB`）仅 **`236.5 ms`（`23.28 GiB/s` / `25.00 GB/s`）**，`0` fallback；`C=4 × ~500K` 强制 L2 整批 **`3.23 s` (`34.6×`)** | 较早期 Pinned 拷贝（`552.7 ms`）提速 **`2.34×`**，`4/4` 与 L1 逐比特一致 |
| **512K 多轮 L1 命中 & 零拆分 RAG** | `512K` 多轮 `C=1` 命中 TTFT **`0.336 s` (`69.5×`)**（`C=4` `0.464..0.928 s`）；8 场景非对齐 RAG `Warm1 3.7×–23.1×` / **`Warm2 8.8×–66.5×`**；8 桶轻预热首单命中 **`0.1167 s`** | `penult_end + diverge_pos` + ChatML 边界根除 RAG 命中悬崖且零额外冷拆分 |
| **质量完整性与双运行时验收** | 全套 **`545/545 (100%)`** 埋针命中、**`max_rep = 0.0000`**；`328/328` Qwen4 单测 PASS；Docker (`10/10`) + 裸机 `qwen4.sh` (`10/10`) 全绿 | 单卡 HBM 稳态 `93.5 / 96 GiB`（余 `4.71 GiB`），宿主机余 `32.31 GiB` RAM |

---

## 2. Phase 1 → Phase 13 P1 端到端性能演进账本

| 阶段 | 核心架构跃迁 | BS=1 Decode (`tok/s`) | 高并发 Decode (`tok/s`) | 长文 Prefill (`tok/s`) | 相对 Ph1 倍率 |
|---|---|---:|---:|---:|---:|
| **Phase 1 Eager** | 原生 BF16 首次跑通（64K） | `1.78` | — | — | `1.0×` |
| **Phase 2a–2b** | 区域编译 + 零拷贝 BF16 MoE + 编译态原地 QSA KV | `24.7 → 40.8` | `BS=16: 280.3` | `4K–56K: 1.9K–4.0K` | `22.9×` |
| **Phase 4 / 4.5** | `dynamic=False` + Selective FP8 + 1L MTP `K=2` + 1M HBM PLE | `60.2 → 88.4` | `BS=32(K=0): 387.6` | `550K NIAH: 1.8K` | `49.6×` |
| **Phase 5–6** | 16 核 TPC-C + 零拷贝 MoE + 1 图 Decode + `fadvise` | `130.4–145.0` | `BS=4: 384.6` | `8K–262K: 4.1K–2.6K` | `81.5×` |
| **Phase 7–8 (`ebabe124`)** | 19 核 TPC + GDN `tc=128` + 鸽巢 MoE + `MIN_PREFILL=2048` + 标量 FP8 | `163–180` | `BS=8: 421.8 / BS=12: 470.0` | `8K–262K: 9.8K–5.8K` | `264×` (agg) |
| **Phase 9 (`b3a0e531`)** | `#20 summed` + 排序鸽巢 `16K` + `fp8_sdpa` + 单张量编译 KV 量化 | `182.2` | `BS=8: 507.0` | `8K–512K: 14.7K–8.2K` | `285×` (agg) |
| **Phase 10–11 (`4fd3afc`)** | 23 核 TPC + 比例调度 + 虚拟 FP8 影子池 + `#21/#22/#23` | `211.8` (`NG 188.1`) | `BS=12: 593.3` (`NG 562.8`) | `16K–512K: 13.9K–9.0K` | `333×` (agg) |
| **Phase 12 S0 (`346c373`)** | 27 核 TPC（转置 2 TB/s MoE + 0-LUT BF16 GDN）+ `tilemax` | `202–281.5` *(Copy)* | **`BS=12: 700.3`** (`NG 659.5`) | `32K–262K: 15.3K–16.4K` | `393×` (agg) |
| Phase 12 Direct (`2142258`) | 64 核 Direct 三引擎 + 48 MiB SRAM + THP PLE + `IV=4` + `1M` 影子池 | `260.4` (`NG 212–241`) | `BS=12: 787.8–838` (`NG 758`) | `32K–512K: 22.6K–23.7K` | `471×` (agg) |
| **🏆 Phase 13 P0+P1 (`0ebe0a1`)** | **统一 FP8 主 KV (`4.26M tok`) + Direct-Native 去重 + L1/L2 PMMU 零拷贝稀疏前缀缓存 + 原生 `B=3` + 8 桶轻预热** | **`260.4`** *(522K `202.9` `+10.7%`)* | **`C=4 522K: 408.7`** *(真 `4/4 [2093K]`)* · `BS=12: 788–838` | **冷 `22.2K–23.1K` · 512K 多轮 `0.336s (69.5×)` · L2 `236.5ms`** | **`471×` / 前缀 `69.5×`** |

---

## 3. Prefill Roofline MFU 审计与 `vllm-gaudi` vs `GaudiInfer` 结构对账

单卡 HL-225（BF16 `432 TF/s`、FP8 `865 TF/s`、持续 HBM `~2.0 TB/s`）在 `T=8,192 @ 256K` 下的逐子阶段物理对账，直观揭示了**为何 Synapse 路线止步 `~10–16K tok/s` 而 Direct 三引擎一举跃至 `~23.6K tok/s`**：

| `T=8,192 @ 256K` 子模块 | 有效算量 (`TFLOPs`) | 物理下界 (`PhysLB`) | Synapse Ph11 实测 (MFU) | `GaudiInfer` (`9bc3e7f`) | 结构瓶颈根因（已由 Direct 三引擎突破） |
|---|---:|---:|---:|---:|---|
| **40L MoE (+HC+Router/SE)** | `24.51` | `~38.0 ms` | `~240 ms` (`~12%`) | `96.1 ms` | Synapse 无无拷贝 grouped MME，显式拷贝 `~270 GB`（`8.8×` 放大）；Direct 改用 44 MiB Rolling-SRAM + `5×EDMA` |
| **30L GDN (+aHC)** | `18.97` | `~30.2 ms` | `~205 ms` (`~4.4%` core) | `123.1 ms` *(Synapse pre+post `91 ms`)* | Synapse `16 MiB` RMW 墙致 `134 MiB` 中间态全溢 HBM；Direct 改 C128-PP 双缓冲 SRAM |
| **10L QSA Indexer + Sparse GQA** | `12.93` | `~23.2 ms` | `~390–455 ms` (`<6%`) | `93.4 ms` | 逐 token Tile-Union 并集膨胀 `6–8×`；改 `tilemax (128/768)` + Direct SRAM FP8 FlashAttention 消除膨胀与冷编 |
| **Embed + PLE + MTP + OH** | `~0.4` | `1.5 ms` | `~12 ms` *(MTP `2.5`)* | `11.9 ms` *(MTP `8.7`)* | 我们保留非终块 MTP 跳算（`2.5 ms`）并引入 2 MiB THP PMMU PLE |
| **── 合计单 8K 块耗时 / 吞吐** | **`56.81`** | **`~93 ms`** | **`~850–910 ms`** (`9.6–10.2K`, **MFU `9.3%`**) | **`324.6 ms`** (`25.2K`) | **Phase 12 Direct 实测达 `~345 ms` (`23.3–23.7K tok/s`)，且并发 Decode 以 `788–838 tok/s` 领先 `GaudiInfer` `3.2×`** |

---

## 4. 关键工程决策标定 A/B 数据汇总

### 4.1 量化策略（Ph4 `64K`）：Selective FP8 完胜 All-Main FP8
| 指标 | BF16 (`dynamic=False`) | All-Main FP8 | **Selective FP8 (`moe_lmhead`)** | 结论 |
|---|---:|---:|---:|---|
| HBM 权重 / KV 容量 | `66.6 GiB` / `461K` | `33.2 GiB` / `~1.2M` | **`36.2 GiB` / `1,161K`** | 仅量化 MoE+`lm_head` 即释放 91% 权重显存 |
| `BS=1` / `BS=8` / `BS=32` | `60.2` / `199.4` / `282 (BS16)` | `47.5` / — / `279 (BS16)` | **`57.2` / `244.0` / `387.6 tok/s`** | 小 `M` 动态量化致 All-Main 慢 `10–13 ms/步` |

### 4.2 编译粒度与线程（Ph6 `BS=1, K=2`）：`SB=1, OMP=4` 全局最优
- **`SB=1, OMP=4`**：**`193.2 tok/s` (`15.32 ms`)** > `SB=1, OMP=8` (`189.3`) > `SB=1, OMP=32` (`187.0`) > `SB=4` (`181.9`) > `SB=20` (`154.1`) > `SB=40` (`126.1 tok/s`, `23.47 ms`)。

### 4.3 QSA Prefill `tilemax` 帕累托标定（Card 0 真实模型，`64K / 128K / 256K`）
| 配置 | `64K / 128K / 256K` Prefill (`tok/s`) | 3-NIAH | 平均 KL / 最大 KL (vs `exact`) | 结论 |
|---|---:|---:|---:|---|
| `exact`（基线） | `11,409 / 10,548 / 9,965` | `9/9` | `0.000 / 0.000` | 严格无损对照开关 |
| `tm_256_640` (`GaudiInfer`) | `16,458 / 16,598 / 16,182` | `9/9` | `0.906 / 1.215` | 128K KL 偏高 |
| **`tm_128_768`（默认胜出）** | **`16,432 / 16,624 / 16,342`** | **`9/9`** | **`0.540 / 0.633`** | **平均 KL `-40.4%`、最差 KL `-2.0×` 且同速更准** |

### 4.4 Direct 时代 `INTERVAL` Pareto 标定（Card 0，`8192` 影子池 + `enable_thinking=False`）
| 场景 (`C=2 out=2048`, `C=4 out=512`) | `IV=48`（旧 Synapse 默认） | `IV=12` | `IV=8` | **`IV=4`（新默认胜出）** | `maxGap` (`IV=4`) |
|---|---:|---:|---:|---:|---:|
| **`C=2 · 64K`** | `8.1K / 221.0` (`15.78 s`) | `19.7K / 254.1` (`5.88 s`) | `20.7K / 256.5` (`5.61 s`) | **`21.9K / 260.3` (`5.29 s`)** | `378 ms` |
| **`C=2 · 131K`** | `13.4K / 159.9` (`18.87 s`) | `20.0K / 209.8` (`11.62 s`) | `21.1K / 216.5` (`11.02 s`) | **`22.3K / 220.2` (`10.41 s`)** | `384 ms` |
| **`C=2 · 524K`** | `13.8K / 86.7` (`73.11 s`) | `18.4K / 100.4` (`50.37 s`) | `19.6K / 104.2` (`47.38 s`) | **`20.7K / 116.6` (`44.82 s`)** | `421 ms` |
| **`C=4 · 64K`** | — | `16.0K / 128.2` (`14.57 s`) | `17.6K / 135.0` (`13.22 s`) | **`19.4K / 145.9` (`11.94 s`)** | `385 ms` |

### 4.5 核心组件微基准提速速查
| 组件 | 优化前 → 优化后 | 提速 / 精度 |
|---|---|---|
| 编译图内 QSA KV 原地 `index_copy_` (`588 MiB`) | `2.20 → 0.0375 ms/L` | **`58.5×`**（消除 Eager 全量拷贝） |
| 256E 转置 `[E,K,N]` 24-TPC 外积 FP8 MoE (`#24–#27`) | 40L `T=36: 549 → 436.5 µs/L`；`T=128: 1905 → 1339 µs/L` | **`1.26–1.42×`**（`1.83–2.06 TB/s`） |
| 0-LUT 76 KiB VLM 原生 BF16 GDN Decode (`#3` 重写) | 30L `B=1..12 S=3`: `37.1..259.6 → 25.8..166.0 µs/L` | **`1.37–1.56×`**（`B=12 -2.81 ms`） |
| 10L QSA Tile-Union `#22+#23` (1D SQZ + 拆核) & 2D 位移槽位解析 | `38.2–40.3 → 4.0–4.9 ms` · `18.56 → 2.18 ms` | **`7.8–9.6×`** · **`8.5×`**（比特精确） |
| 非贪心拒绝采样（`V=248K`：`#21` / Direct `direct_topkp_reject`） | Eager 悬崖 `6.2–6.6 ms` / PT `2.73 ms` → **`0.475–1.185 ms`** | **`3.0–11.0×`**（Direct 零同步入链） |
| `direct_moe_plan256_fast`（8 路 SLM + VLM 256B 向量刷写） | `M=12..48`: `23.5..55.9 → 21.7..49.9 µs` | **`1.08–1.12×`**（100% bit-exact） |
| Direct `MTP=2` vs `MTP=3`（4-Prompt, `BS=1..12` Greedy+NG） | **`MTP=2` 在 19/20 项领先 `+6.5% ~ +17.4%`** | 锁定生产默认 `MTP_TOKENS=2` |

---

## 5. 可复现探针脚本索引（`probes/`）

| 类别 | 探针脚本 | 用途 |
|---|---|---|
| **Direct 硅级与端到端** | `probe_stage1_silicon.py` · `probe_direct_{fp8_dense,gdn_prefill,moe_prefill,qsa_prefill}.py` · `probe_direct_qwen4_{decode,prefill}.py` | Card 0 上验证 `5×EDMA/2×MME/24×TPC`、各 Direct 模块数值精度与 40L 端到端速度 |
| **Stage 0 & QSA 标定** | `probe_s01_moe_trans.py` · `probe_qsa_tilemax_eval.py` · `probe_stage0_e2e.py` · `probe_decode_unit.py` | 转置外积 MoE A/B、QSA `tilemax` 吞吐/KL/3-NIAH 标定、HTTP SSE 端到端回归 |
| **Prefill 剖析与真实统计** | `qwen4_prefill_prof.py` · `phase11_{eval,microbench,real_stats,stage_breakdown}.py` · `real_model_stats.py` · `prefill_microbench{,2,3,4}.py` | 逐模块 Prefill 拆解、真实 MoE 幂律与 Tile-Union `|U|` 采样、在线全矩阵基准评估 |
| **Phase 13 512K×4 与前缀缓存** | `probe_p13_fp8_kv_and_hier_idx.py` · `probe_p13_prefix_io.py` · `probe_p13_suffix_and_moe32k.py` · `probe_p13_multiturn_longctx.py` · `probe_p13_speed_matrix.py` · `probe_p13_p1_prefix_cache.py` | 统一 FP8 KV & 2 级 QSA 索引门禁、L1/L2/L3 带宽与稀疏状态校验、CPU 后缀 & MoE `32K` 合批、`128K/512K` 10 轮多轮精度门禁、`4K..522K × C=1..4` 全并发测速与 L1/L2 PMMU 端到端验证 |
| **MoE / TPC 微基准与启动器** | `moe_bench.py` · `moe_cap_candidate.py` · `bench_moe_{sort,tiered}.py` · `bench_new_tpc.py` · `run_dev.sh` | MoE 路由候选对比、TPC-C 算子独立微基准、空闲开发卡运行包装器 |
