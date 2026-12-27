# Intel Gaudi2 LLM 推理优化知识库（vLLM / Qwen 系列）

面向单卡 **Intel Gaudi2 HL-225（96 GiB HBM2E、48 MiB SRAM、96 GiB Host RAM、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的 vLLM 推理引擎选型、大模型适配方法、底层性能优化手册与实测基准档案。

当前最新已双模验证并正式发布版本为 **Phase 13 P3-A + P4' 单卡完结版（`2026-12-27`，`vllm-gaudi@3b12c78`，含 P3-A `ba498af` + P4' `3b12c78`；已发布镜像 `docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2` / `:gaudi2-1.24.2-qwen4` / `:latest`，ID `361033c1242e`，大小 `6.78 GB`，公开 digest `sha256:21dc98168d357e7a6edd16d1df3ddd36756d1a8b79d89e234a789bf406f5e9f2`）**，零 `vllm` fork，源码模式（Ubuntu 22.04 Py3.10）与 `docker compose up -d` + `warmup` 容器模式（Ubuntu 24.04 Py3.12）双模 `10/10 PASS`，详见 [PROGRESS.md](PROGRESS.md) 与 [PHASE13_512K_C4_PLAN.md](PHASE13_512K_C4_PLAN.md)。底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)，通用 BMON 校准与交付流程见 [comfyui-hpu/optimization/MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md)。

---

## 核心基准速查（`Qwen4-35B-A3B` 单卡 HL-225 最新硅上实测）

| 场景 / 维度 | 规格 | 优化前基线 | 当前已发布 (`3b12c78` / Phase 13 P0–P4') | 关键亮点 | 详细数据 |
|---|---|---:|---:|---|---|
| **稳态 Greedy Decode** | `BS=1 / 4 / 8 / 12`（512 tok, 1L MTP `K=2`） | `1.78 tok/s` (Ph1 Eager) | **`260.4 / 556.0 / 719.8 / 787.8 tok/s`**（纯 Decode **`838 tok/s`**） | `BS=1` 反超 `GaudiInfer` `+8.5–14%`，`BS=12` 达 **`3.2× GaudiInfer`**，Host 提交 `0.13–0.31 ms` (`sync=0`) | [BENCHMARKS](BENCHMARKS.md) |
| **多样 Non-Greedy Decode** | `BS=1 / 4 / 8 / 12` (`t=0.7, k=20, p=0.95`) | `134.4` (Ph9 `BS=1`) | **`211.6–240.6 / 486.9–512.1 / 675.1 / 699.1–757.8 tok/s`** | `direct_topkp_reject` 零同步入链追平 Greedy | [BENCHMARKS](BENCHMARKS.md) |
| **单路与并发冷启 Prefill** | `C=1..4 · 64K..522K`（空闲 `16K / 4-Prefill` 合批） | `1.9K–4.1K` (Ph2–6) / `9.0K` (Ph11 `512K`) | **`C=1 522K: 23.7K` · `C=4 128K–256K: 24.1–25.4K` · `C=4 522K: 23,944 tok/s`** | `DirectChainSink` 跨层零排空 + HC `T_slot=720`，混合态 `p95=357.0 ms`、`maxGap=409.9 ms` | [BENCHMARKS](BENCHMARKS.md) |
| **超长上下文 2 级 QSA + P4' 融合 Decode** | `C=1..4 · 4K–522K` & 40L 硅上 `B=4/8 @ 512K/1M` | P2 `C=4 522K: 404.1`；P3-A `486.6` | **`C=4 522K DEC_C: 548.6 (+12.7% vs P3-A / +35.8% vs P2)`**（warm `534.7`） / **`DEC_agg: 536.0 (+12.3% / +35.4%)`**；`C=4 4K..256K: 560.5 / 531.3 / 538.9 / 535.0`；`C=3/2/1 522K: 441.6 (+14.1%) / 348.0 (+9.0%) / 230.2 (+17.9%)`；40L `B=4 V=3 @ 512K/1M: 15.74 ms (+11.9%) / 16.58 ms (+14.7%)`、`B=4 V=4 @ 512K: 18.17 ms (+18.3%)`、`B=8 V=3 @ 512K: 23.53 ms (+14.6%)` | `C=4 522K` 保持 `4K 560.5` 的 **`97.9%`**；Request-Shared Top-512 (`Nk=2048`) + 0-LUT 融合 FP8 MoE `w13+w2` (`-960` monitor/40L) + `lm_head+argmax`；`<=64K` 100% 逐比特无损 | [PHASE13](PHASE13_512K_C4_PLAN.md) |
| **L1/L2 前缀缓存与多轮加速** | `MT 64K / 256K / 512K C=4` & `500K L1/L2`（`50%` RAM） | 冷启 `22.6 s` / P3-A `MT 512K C=4: 460.5` | **`MT 64K / 256K / 512K C=4 DEC_C: 557.8 / 527.2 / 526.2 (+14.3%)`** · `512K C=1 TTFT` **`0.337 s (63.7×)`** · `500K L1` **`0.948 s (24.3×)`** / `L2` **`1.358 s`** | Option B 在片重建摘要（`0` 额外 L2 RAM/PDMA），强制 L2 与 L1 **`100%` 逐比特一致** | [PHASE13](PHASE13_512K_C4_PLAN.md) |
| **单卡 KV 容量与双模全量回归** | `max_model_len=1,048,576`, `MAX_NUM_SEQS=12`, Vision+MTP=2 | Legacy 仅 `1.42M`（装不下 `4×512K`） | 统一 FP8 主 KV **`4,142,438 tok` (`3.95× 1M / 7.90× 512K`)**（稳态 **`93,416 / 98,304 MiB`**，`+0 MiB` 漂移，余 `4.77 GiB`） | **`83/83`** Direct `0-LUT` 核 + **`27`** Stage 0 核 · **`357/357`** 单测 PASS（`test_hpu_qwen4_direct.py` `35/35`）· **`162/162`** 埋针 & 10 轮 **`61/61`** 满分（`max_rep=0.000`，MTP `65.8%` `+0.7 pp`）· 源码+容器双模 **`10/10 PASS`** | [BENCHMARKS](BENCHMARKS.md) |

---

## 文档导航（按用途快速查询）

### 1. 状态、环境与适配方法
| 文档 | 核心内容 |
|---|---|
| [当前状态、里程碑与淘汰清单](PROGRESS.md) | 线上容器部署状态、Phase 1–13 P4' 演进总表、剩余高杠杆方向（DP=2/1P1D/双卡部署）与全量实测淘汰路径重测条件 |
| [Phase 13：`512K × 4 并发` 重构与极限方案](PHASE13_512K_C4_PLAN.md) | 单卡 HL-225 物理屋顶算账、6 大历史包袱审计、Phase 13 P0–P4' 全量完结架构（统一 FP8 KV / L1+L2 稀疏前缀缓存 / 链式合批 Prefill / 2 级 QSA + Request-Shared Top-512 + 融合 FP8 MoE `w13+w2` & `lm_head+argmax`）与实测闭环 |
| [环境、构建、容器运维与环境变量](ENVIRONMENT.md) | 服务器/双卡约束、离线 Safe FP8 转换、TPC/Direct 构建、容器 `Makefile` 与热启预热、验证复现命令及全量环境变量速查 |
| [框架选型、Qwen 覆盖与新模型适配](ADAPTATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 选型实证、Habana `1.24.2` 版本边界、新模型 Roofline/显存建模方法论与 8 大源码适配陷阱 |
| [Qwen4-35B-A3B 实机基准档案](BENCHMARKS.md) | 现行 SOTA 全维度基准、Phase 1–13 P4' 单表演进账本、Prefill Roofline MFU 审计、`vllm-gaudi` vs `GaudiInfer` 解剖与关键标定表 |

### 2. Gaudi2 LLM 可复用优化工程手册（`optimization/`）
| 文档 | 核心内容 |
|---|---|
| [TPC-C 内核与 Direct 三引擎手册](optimization/KERNEL_AND_DIRECT.md) | 单文件代理 27 核 TPC-C 构建与总表、TPC-C 硅级铁律（0-LUT VLM / SQZ 1D 流 / SWAR / `SW_LINEAR` 陷阱 / VRF 与 L0D 冲突）、Embedded Direct 三引擎（83 枚 0-LUT Direct 核、`5×EDMA \|\| 2×MME \|\| 24×TPC`、48 MiB SRAM、SCAL `ARCFARM_0`/SM2、GDN `FENCE` 竞态、2 MiB THP PMMU） |
| [稀疏 MoE 路由与 Gaudi2 Safe FP8](optimization/MOE_AND_FP8.md) | Gaudi2 Safe FP8 (`≤224/0x76`)、Selective vs All-Main FP8、`[1]` 标量 vs `[N]` 逐通道 scale 反直觉规律、256E MoE 极端幂律现实与全 `T` 多段自适应路由 |
| [1M 长上下文与内置 MTP 投机解码](optimization/LONG_CONTEXT_AND_MTP.md) | 1M 显存算术与三大显存税、PLE 三态演进（CPU→HBM→2 MiB THP）、GDN FP32 与 `tc=128` 加速、QSA 索引器/`tilemax (128/768)` 标定/`1M` 虚拟 FP8 影子池实时回收、内置 1L MTP `K=2` 与零同步 Non-Greedy 采样 |
| [编译图治理、高并发调度与排错手册](optimization/RUNTIME_AND_SCHEDULING.md) | 7 级 LLM 优化杠杆排序、`SB=1` vs Super-Block、`PyCodeObject` 防 `recompile_limit=8`、页缓存 `fadvise` 防 Recipe 驱逐、混合模型并发调度五板斧、致命 Bug 秒级定位表与压测口径陷阱 |

### 3. 发布与交付规范
- **验收后容器发布闭环**：[vllm-gaudi-release Skill](../.agents/skills/vllm-gaudi-release/SKILL.md)（`make build verify` → 内部暂存仓 → 实机容器验证 → Docker Hub → 提交推送并洁净同步服务端目录）。

---

## 资产目录与仓库边界

- `probes/`：26 个可复现离线剖析、微基准、硅级验证、Tile-Max/INTERVAL 标定与端到端评估脚本（清单见 [BENCHMARKS.md](BENCHMARKS.md#5-可复现探针脚本索引probes)）。
- **仓库分工**：所有选型审计、优化经验手册、淘汰路径、基准数据与探针脚本归本仓库；产品代码、TPC/Direct 源码、构建脚本与单元测试归 [`klzsysy/vllm-gaudi`](https://github.com/klzsysy/vllm-gaudi)（零 `vllm` fork）。
- **隐私与部署边界**：私有内网 IP、SSH 目标、内部镜像仓凭证与绝对 `<SERVER_HOME>` 路径统一保存在本地 `.gitignore` 忽略的 `comfyui-hpu/deployment/gaudi.env`（模板见 [gaudi.env.example](../comfyui-hpu/deployment/gaudi.env.example)），严禁写入受跟踪文件。
