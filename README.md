# Intel Gaudi2 适配与性能优化记录

本仓库用于沉淀单卡 **Intel Gaudi2（HL-225）** 的模型适配、底层性能优化经验、校准硬件基准数据、失败路径复盘及可复现测试资产（验证环境：Habana 1.24.2、PyTorch `2.13.0a0+git2469d18`、eager `PT_HPU_LAZY_MODE=0`）。

- **仓库定位与分工**：本仓库集中存放硬件能力核验、优化专题文档、工程手册、结构化硬件证据（`evidence/`）、探针脚本（`probes/`）、工作流模板（`workflows/`）与代表性补丁（`patches/`）；底层驱动、产品代码、便携脚本与单元测试分别位于以下三个独立仓库：
  - **[`klzsysy/gaudi2-single-card-driver`](https://github.com/klzsysy/gaudi2-single-card-driver)**：脱离原厂 8 卡整机（HLS-2 / OAM 基板），在普通 PC / 通用服务器上运行单卡 **Intel Gaudi2（HL-225）** 的内核驱动与底层适配方案
  - **[`klzsysy/vllm-gaudi`](https://github.com/klzsysy/vllm-gaudi)**：面向 Intel Gaudi2 的 vLLM HPU 插件（原生 `Qwen4-35B-A3B` VLM + MTP + **Embedded Direct 三引擎 64 核** + **27 枚 Stage 0 TPC-C 核** + 48 MiB SRAM + 2 MiB THP Host PMMU PLE + 1M 上下文优化与 `Makefile` 容器化一键打包）
  - **[`klzsysy/ComfyUI-Gaudi`](https://github.com/klzsysy/ComfyUI-Gaudi)**：面向 Intel Gaudi2 的 ComfyUI HPU 适配（**ComfyUI `v0.49.0` 基线** + **33 枚生产 TPC-C 算子** + Krea2 / Qwen-Image 2.1 / MOSS DiT / Wan 2.2 VAE / Qwen3.5 & Qwen3-VL HPU 加速 + 离线 FP8 转换工具 + Docker Compose 容器化部署 `docker.io/klzsysy/comfyui-gaudi:v0.49.0` / `latest`）

---

## 目录导航

| 路径 | 内容说明 |
|---|---|
| [comfyui-hpu/README.md](comfyui-hpu/README.md) | **ComfyUI Gaudi2 优化知识库总入口**（最新全量性能速查表与按专题导航） |
| [comfyui-hpu/PROGRESS.md](comfyui-hpu/PROGRESS.md) | 当前线上已验收状态、全历史优化里程碑总表、剩余机会与失败候选重测条件 |
| [comfyui-hpu/ENVIRONMENT.md](comfyui-hpu/ENVIRONMENT.md) | 服务器目录约束、Docker Compose 与裸机双环境运维（`init-hpu.sh`/`start-hpu.sh`）、模型存储/离线转换与复现命令 |
| [vllm-hpu/README.md](vllm-hpu/README.md) | **Gaudi2 LLM 推理（vLLM / Qwen 系列）知识库总入口**（含 [当前状态与淘汰清单](vllm-hpu/PROGRESS.md)、[环境与运维](vllm-hpu/ENVIRONMENT.md)、[框架选型与适配方法](vllm-hpu/ADAPTATION.md)、[实机基准档案](vllm-hpu/BENCHMARKS.md) 与 `optimization/` 专题手册） |
| [gaudi2-hardware.md](gaudi2-hardware.md) | Gaudi2 HL-225 实测硬件边界（MME/TPC/HBM/SRAM/VLM、FP8 范围、原生 INT8 MME 阴性结论） |
| [Qwen-Image-2.1-Turbo/README.md](Qwen-Image-2.1-Turbo/README.md) | 独立 Diffusers 流程在 Gaudi2 上运行 `Qwen-Image-2.1-Turbo` 的实数域 RoPE 补丁与指南 |
| [AGENTS.md](AGENTS.md) | 优化交付流程（暂存 → 部署验证 → 人工验收 → 提交）与仓库/服务器操作边界；`vllm-gaudi` 验收后容器发布闭环见 [vllm-gaudi-release Skill](.agents/skills/vllm-gaudi-release/SKILL.md) |

---

## 核心优化专题速达

深入查阅硬件工程经验与模型实测数据时，可直接从以下专题进入：

- **底层工程与测量方法**
  - [Gaudi2 TPC-C / Synapse RMW / 编译工程手册](comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)：ComfyUI **33 枚生产 TPC-C 核**总表、0-LUT 解锁 80 KiB VLM、Synapse 16 MiB 单 `rmw_s` 铁律、避免破坏 MME↔TPC SRAM 捆绑原则及外部参考源码快照。
  - **Gaudi2 vLLM / 混合 MoE 优化手册**（[TPC-C 与 Direct 三引擎](vllm-hpu/optimization/KERNEL_AND_DIRECT.md) · [MoE 路由与 Safe FP8](vllm-hpu/optimization/MOE_AND_FP8.md) · [1M 长上下文与 MTP](vllm-hpu/optimization/LONG_CONTEXT_AND_MTP.md) · [编译治理、高并发调度与排错](vllm-hpu/optimization/RUNTIME_AND_SCHEDULING.md)）：**Embedded Direct 三引擎（64 枚 0-LUT Direct 核）+ 27 枚 Stage 0 TPC-C 核**（与 ComfyUI 33 核合计 **124 枚 Gaudi2 定制核**）、48 MiB SRAM 零同步异步流水线、2 MiB THP Host PMMU PLE、`10 GiB (1M)` 虚拟映射 FP8 KV 影子池与 Decode-only 实时回收、`INTERVAL=4` 并发调度与容器化发布经验。
  - [性能测量、硬件校准与交付规范](comfyui-hpu/optimization/MEASUREMENT.md)：AXI 返回 beat BMON 字节校准公式、`hl-smi utilization.aip` 功率公式、四维效率口径与 12 类测量陷阱。
  - [运行时与故障定位手册](comfyui-hpu/optimization/RUNTIME.md)：Eager/Lazy/HPUGraph 边界，以及 RMW 异步 UAF NaN、`SIGPIPE`、55s 动态容量冷编译、ComfyUI-Manager `uv.toml` 防护等故障根因速查。
- **分模型优化数据与淘汰路径**
  - [DiT Attention 数据流与精度](comfyui-hpu/optimization/ATTENTION.md) · [Krea2 FP8 DiT（Phase 1–4、多格式自动晋升/转码流水线与离线转换，1MP–3MP）](comfyui-hpu/optimization/KREA2_DIT.md) · [Qwen-Image 2.1 DiT（BF16 & FP8，1MP–5MP）](comfyui-hpu/optimization/QWEN21_DIT.md) · [MOSS DiT（BF16 & FP8）](comfyui-hpu/optimization/MOSS_DIT.md)
  - [文本量化与原生 INT8 核验](comfyui-hpu/optimization/TEXT_PRECISION.md) · [Qwen3.5 解码、GDN 与 MTP 投机（7.2 → 280 tok/s）](comfyui-hpu/optimization/TEXT_DECODE_MTP.md)
  - [Wan 2.2 / Qwen2.1 VAE 优化（2.45–2.64×，0 ms 冷启）](comfyui-hpu/optimization/VAE_WAN22.md) · [HPU 后端与正确性修复](comfyui-hpu/ADAPTATION.md)

---

## 主要已验收成果一览

| 模块 | 代表工作负载 | 优化前 → 优化后 | 硬件与质量亮点 |
|---|---|---|---|
| **Krea2 FP8 DiT（Phase 1–4 + 多格式自动晋升/转码）** | `1MP / 2MP / 3MP`（8 步）与裸 FP8 / INT8 / ConvRot INT8 衍生模型 | `45.17 / 55.19 / — s` (DiT) · `45.43 / 57.31 s` (`8189`) → **`2.36 / 4.81 / 8.64 s`** (DiT) · **`2.93 / 5.85 / 10.00 s`** (`8189`)；衍生模型 `12.8–14.2` → **`~3.0 s`**（1MP）/ **`~6.1 s`**（2MP） | **`19.17× / 11.47×`**（DiT），4 枚定制 TPC-C 核 + 原生 4:1 GQA RMW FP8 SRAM，MME 占空比 **`82.9–88.0%`**，OpenMP + 双缓冲 pinned 流水线自动晋升/转码并支持离线 FP8 转换，已发布 `docker.io/klzsysy/comfyui-gaudi:v0.49.0` |
| **Qwen-Image 2.1 FP8 DiT** | 2MP / 3MP / 4MP（8 步 CFG1.2） | `8.98 / 17.38 / 29.80 s` → **`6.59 / 11.36 / 17.47 s`** | `1.36–1.71×`（较 BF16 快 `1.59–1.66×`），4MP 显存 `-86%`、冷启 `4.3×`，PSNR 反升 `+1.26 dB` |
| **Qwen-Image 2.1 BF16 DiT** | 2MP / 3MP / 4MP（8 步 CFG1.2） | `16.83 / 33.88 / 54.02 s` → **`10.46 / 18.86 / 28.16 s`** | `1.61–1.92×`（5MP `41.12 s`），4MP 显存 `-60.5 GiB`，MME 占空比 `80–82%` |
| **Qwen3.5 9B PE（FP8+MTP）** | 4096 自然扩写（`thinking=True`） | `20.92 s` (`100 tok/s`) → **`5.97 s`** (`237–280 tok/s`) | `3.51×`，同 shape 下界效率 `83.4%`，`4.72 GB/tok`，8189 整图 `32.2 → 17.1 s` |
| **Qwen3-VL 8B（FP8 / BF16）** | WF#11 2778-tok 扩写（已验收 `11dcfcc6`） | `3.95 / 5.95` → **`169.4 / 122.6 tok/s`** | **`42.9× / 20.6×`**（BF16 持续 `1.931 TB/s`），BMON 零溢写，贪婪 `32/32` 精确一致 |
| **Qwen4-35B-A3B（[vllm-gaudi](https://github.com/klzsysy/vllm-gaudi), 1M）** | 单卡原生 1M 上下文 + `BS=1..12` Decode + `C=1/2/4 × 4K–512K`（Phase 12 Direct + Post-Direct，已验收 `2142258` / Docker `9f579b03d639`） | Eager `1.78 tok/s` → 稳态 Greedy **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**），Non-Greedy `BS=1 212–241 / BS=12 699–758 tok/s`；长文 Prefill **`32K–512K 22.5K–23.6K tok/s`**、`C=2 32K–524K` Prefill **`21.1K–22.2K tok/s`** / Decode **`278.3 → 108.3 tok/s`**（`C=4 64K 20.4K / 153.2 tok/s`） | **Embedded Direct 三引擎（`5×EDMA \|\| 2×MME \|\| 24×TPC` + 48 MiB SRAM + 64 枚 0-LUT Direct 核 + 27 枚 Stage 0 核）+ 2 MiB THP Host PMMU PLE** + `10 GiB (1M)` FP8 影子池实时回收（无损 BF16 主 KV **`1.42M` = `1.35× 1M`**）、`54/54` GDN 数值、356K 3-NIAH 100%、`214/214` 单测、`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4` 实机容器上线 |
| **Wan 2.2 / Qwen2.1 VAE** | 2MP / 4MP BF16 解码 | `1,098 / 2,189 ms` → **`415.6 / 892.2 ms`** | `2.64× / 2.45×`，0 ms 冷启，HBM 写 `-78.3%`，对 CPU FP32 PSNR 反升 `+2.48 dB` |
| **MOSS FP8 DiT（V5.5）** | `1088×1936`（15 步 CFG3.0） | `17.18 s` (DiT) / `18.83 s` (8189) → **`10.95 / 12.33 s`** | `1.57× / 1.53×`，MME 活跃 `60 → 76.7%`，显存 `-79%`，47/47 压测零 NaN |

---

## 目录与配置说明

当前文档已按专题整理以方便快速检索与经验复用。私人服务器地址、SSH 目标、内网域名与绝对目录路径统一保存在本地 `.gitignore` 忽略的 `comfyui-hpu/deployment/gaudi.env` 中（模板见 [comfyui-hpu/deployment/gaudi.env.example](comfyui-hpu/deployment/gaudi.env.example)）。大型原始 trace、日志与样张存于服务器 `$SERVER_EVIDENCE_ROOT`（`<SERVER_HOME>/gaudi2/comfyui-hpu/`），本地 `comfyui-hpu/results/` 由 `.gitignore` 忽略。
