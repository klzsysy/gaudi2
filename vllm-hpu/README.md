# Intel Gaudi2 LLM 推理优化知识库（vLLM / Qwen 系列）

面向单卡 **Intel Gaudi2 HL-225（96 GiB HBM2E、48 MiB SRAM、96 GiB Host RAM、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的 vLLM 推理引擎选型、大模型适配方法、底层性能优化手册与实测基准档案。

当前线上服务（`http://<VLLM_HOST>:8000`，Card 1 `module_id=6`）运行容器化已验收版本 **`vllm-gaudi@2142258`**（镜像 `docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4` / ID `9f579b03d639`，零 `vllm` fork，详见 [PROGRESS.md](PROGRESS.md)）。底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)，通用 BMON 校准与交付流程见 [comfyui-hpu/optimization/MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md)。

---

## 核心基准速查（`Qwen4-35B-A3B` 单卡 HL-225 最新已验收热态）

| 场景 / 维度 | 规格 | 优化前基线 | 当前已验收 (`2142258` / Direct 三引擎) | 关键亮点 | 详细数据 |
|---|---|---:|---:|---|---|
| **稳态 Greedy Decode** | `BS=1 / 4 / 8 / 12`（512 tok, 1L MTP `K=2`） | `1.78 tok/s` (Ph1 Eager) | **`260.4 / 556.0 / 719.8 / 787.8 tok/s`**（纯 Decode **`838 tok/s`**） | `BS=1` 反超 `GaudiInfer` `+8.5–14%`，`BS=12` 达 **`3.2× GaudiInfer`**，Host 提交 `0.13–0.31 ms` (`sync=0`) | [BENCHMARKS](BENCHMARKS.md) |
| **多样 Non-Greedy Decode** | `BS=1 / 4 / 8 / 12` (`t=0.7, k=20, p=0.95`) | `134.4` (Ph9 `BS=1`) | **`211.6–240.6 / 486.9–512.1 / 675.1 / 699.1–757.8 tok/s`** | `direct_topkp_reject` 零同步入链追平 Greedy | [BENCHMARKS](BENCHMARKS.md) |
| **单路长文 Prefill** | `C=1 · 4K / 32K / 64K / 128K / 256K / 512K` | `1.9K–4.1K` (Ph2–6) / `9.0K` (Ph11 `512K`) | **`15.3K / 22.9K / 23.4K / 23.6K / 23.3K / 22.6K tok/s`** | 领先 Stage 0 **`+45–50%`**，`512K` TTFT `58.3 → 22.6 s` | [BENCHMARKS](BENCHMARKS.md) |
| **并发长文混排** | `C=2 · 32K / 64K / 131K / 262K / 524K` (`out=2048`) | `8.1K–15.2K` / `524K` Synapse 回退 | Prefill **`21.1K–22.2K tok/s`** · Decode **`278.3 → 108.3 tok/s`** | `INTERVAL=4` + `1M` 影子池实时回收，`524K TTFT2 -29.4 s`，0 回退 | [BENCHMARKS](BENCHMARKS.md) |
| **四路长文混排** | `C=4 · 64K` (`out=512`) | `8.1K` / `TPOT 12.5 ms` (Ph11) | Prefill **`20.4K tok/s`** · Decode **`153.2 tok/s`** | 单 chunk `maxGap = 385 ms`，`not warmed-up = 0` | [BENCHMARKS](BENCHMARKS.md) |
| **1M 上下文与质量回归** | `max_model_len=1,048,576`, `MAX_NUM_SEQS=12` | BF16 64K 仅 `502K` KV | 无损 BF16 主 KV **`1,417,857` (`1.35× 1M`)** + `10 GiB` 影子池 | `54/54` GDN 数值、356K 3-NIAH `9/9` & 535K NIAH `100%`、`214/214` 单测全绿 | [BENCHMARKS](BENCHMARKS.md) |

---

## 文档导航（按用途快速查询）

### 1. 状态、环境与适配方法
| 文档 | 核心内容 |
|---|---|
| [当前状态、里程碑与淘汰清单](PROGRESS.md) | 线上容器部署状态、Phase 1–12 演进总表、剩余高杠杆方向（DP=2/1P1D/Host 前缀缓存）与全量实测淘汰路径重测条件 |
| [Phase 13：`512K × 4 并发` 重构与极限方案](PHASE13_512K_C4_PLAN.md) | 单卡 HL-225 物理屋顶算账、6 大历史包袱审计、五大重构支柱（统一 FP8 KV / 可配置三级稀疏前缀缓存 / 链式合批 Prefill / 2 级索引 / CPU 512K 后缀投机）与 MVP 探针实测 |
| [环境、构建、容器运维与环境变量](ENVIRONMENT.md) | 服务器/双卡约束、离线 Safe FP8 转换、TPC/Direct 构建、容器 `Makefile` 与热启预热、验证复现命令及全量环境变量速查 |
| [框架选型、Qwen 覆盖与新模型适配](ADAPTATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 选型实证、Habana `1.24.2` 版本边界、新模型 Roofline/显存建模方法论与 8 大源码适配陷阱 |
| [Qwen4-35B-A3B 实机基准档案](BENCHMARKS.md) | 现行 SOTA 全维度基准、Phase 1–12 单表演进账本、Prefill Roofline MFU 审计、`vllm-gaudi` vs `GaudiInfer` 解剖与关键标定表 |

### 2. Gaudi2 LLM 可复用优化工程手册（`optimization/`）
| 文档 | 核心内容 |
|---|---|
| [TPC-C 内核与 Direct 三引擎手册](optimization/KERNEL_AND_DIRECT.md) | 单文件代理 27 核 TPC-C 构建与总表、TPC-C 硅级铁律（0-LUT VLM / SQZ 1D 流 / SWAR / `SW_LINEAR` 陷阱 / VRF 与 L0D 冲突）、Embedded Direct 三引擎（`5×EDMA \|\| 2×MME \|\| 24×TPC`、48 MiB SRAM、SCAL `ARCFARM_0`/SM2、GDN `FENCE` 竞态、2 MiB THP PMMU） |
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
