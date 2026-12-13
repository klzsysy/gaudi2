# Intel Gaudi2 适配与性能优化记录

本仓库用于沉淀单卡 **Intel Gaudi2（HL-225）** 的模型适配、底层性能优化经验、校准硬件基准数据、失败路径复盘及可复现测试资产（验证环境：Habana 1.24.2、PyTorch `2.13.0a0+git2469d18`、eager `PT_HPU_LAZY_MODE=0`）。

- **仓库定位与分工**：本仓库集中存放硬件能力核验、优化专题文档、工程手册、结构化硬件证据（`evidence/`）、探针脚本（`probes/`）、工作流模板（`workflows/`）与代表性补丁（`patches/`）；产品代码、便携脚本与单元测试分别位于以下两个独立仓库：
  - **[`klzsysy/vllm-gaudi`](https://github.com/klzsysy/vllm-gaudi)**：面向 Intel Gaudi2 的 vLLM HPU 插件（原生 `Qwen4-35B-A3B` VLM + MTP + 23 枚 TPC-C 算子 + 1M 上下文优化）
  - **[`klzsysy/ComfyUI-Gaudi`](https://github.com/klzsysy/ComfyUI-Gaudi)**：面向 Intel Gaudi2 的 ComfyUI HPU 适配（DiT / VAE / Qwen3.5 / Qwen3-VL 与 29 枚 TPC-C 算子）

---

## 目录导航

| 路径 | 内容说明 |
|---|---|
| [comfyui-hpu/README.md](comfyui-hpu/README.md) | **ComfyUI Gaudi2 优化知识库总入口**（最新全量性能速查表与按专题导航） |
| [comfyui-hpu/PROGRESS.md](comfyui-hpu/PROGRESS.md) | 当前线上已验收状态、全历史优化里程碑总表、剩余机会与失败候选重测条件 |
| [comfyui-hpu/ENVIRONMENT.md](comfyui-hpu/ENVIRONMENT.md) | 服务器目录约束、`init-hpu.sh`/`start-hpu.sh` 运维、模型存储清单与复现命令 |
| [vllm-hpu/README.md](vllm-hpu/README.md) | **Gaudi2 LLM 推理（vLLM / Qwen 系列）知识库入口**（含 [框架选型调查](vllm-hpu/FRAMEWORK_EVALUATION.md)、[Qwen4-35B-A3B 适配计划](vllm-hpu/QWEN4_35B_A3B_ADAPTATION_PLAN.md)、**[vLLM 优化工程手册](vllm-hpu/OPTIMIZATION_PLAYBOOK.md)** 与 [实机优化基准](vllm-hpu/BENCHMARKS.md)） |
| [gaudi2-hardware.md](gaudi2-hardware.md) | Gaudi2 HL-225 实测硬件边界（MME/TPC/HBM/SRAM/VLM、FP8 范围、原生 INT8 MME 阴性结论） |
| [Qwen-Image-2.1-Turbo/README.md](Qwen-Image-2.1-Turbo/README.md) | 独立 Diffusers 流程在 Gaudi2 上运行 `Qwen-Image-2.1-Turbo` 的实数域 RoPE 补丁与指南 |
| [AGENTS.md](AGENTS.md) | 优化交付流程（暂存 → 部署验证 → 人工验收 → 提交）与仓库/服务器操作边界 |

---

## 核心优化专题速达

深入查阅硬件工程经验与模型实测数据时，可直接从以下专题进入：

- **底层工程与测量方法**
  - [Gaudi2 TPC-C / Synapse RMW / 编译工程手册](comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)：ComfyUI 29 枚生产 TPC-C 核总表、0-LUT 解锁 80 KiB VLM、Synapse 16 MiB 单 `rmw_s` 铁律、避免破坏 MME↔TPC SRAM 捆绑原则及外部参考源码快照。
  - [Gaudi2 vLLM / 混合 MoE 优化工程手册](vllm-hpu/OPTIMIZATION_PLAYBOOK.md)：vLLM 23 枚生产 TPC-C 核（与 ComfyUI 合计 **52 核**）与单文件代理构建、256E MoE 三段路由、双精度标量 FP8、原生 1M 长上下文、虚拟映射 FP8 KV 影子缓存、页缓存驱逐 Recipe 修复及 Decode 优先并发调度经验。
  - [性能测量、硬件校准与交付规范](comfyui-hpu/optimization/MEASUREMENT.md)：AXI 返回 beat BMON 字节校准公式、`hl-smi utilization.aip` 功率公式、四维效率口径与 12 类测量陷阱。
  - [运行时与故障定位手册](comfyui-hpu/optimization/RUNTIME.md)：Eager/Lazy/HPUGraph 边界，以及 RMW 异步 UAF NaN、`SIGPIPE`、55s 动态容量冷编译、ComfyUI-Manager `uv.toml` 防护等故障根因速查。
- **分模型优化数据与淘汰路径**
  - [DiT Attention 数据流与精度](comfyui-hpu/optimization/ATTENTION.md) · [Qwen-Image 2.1 DiT（BF16 & FP8，1MP–5MP）](comfyui-hpu/optimization/QWEN21_DIT.md) · [MOSS DiT（BF16 & FP8）](comfyui-hpu/optimization/MOSS_DIT.md)
  - [文本量化与原生 INT8 核验](comfyui-hpu/optimization/TEXT_PRECISION.md) · [Qwen3.5 解码、GDN 与 MTP 投机（7.2 → 280 tok/s）](comfyui-hpu/optimization/TEXT_DECODE_MTP.md)
  - [Wan 2.2 / Qwen2.1 VAE 优化（2.45–2.64×，0 ms 冷启）](comfyui-hpu/optimization/VAE_WAN22.md) · [HPU 后端与正确性修复](comfyui-hpu/ADAPTATION.md)

---

## 主要已验收成果一览

| 模块 | 代表工作负载 | 优化前 → 优化后 | 硬件与质量亮点 |
|---|---|---|---|
| **Qwen-Image 2.1 FP8 DiT** | 2MP / 3MP / 4MP（8 步 CFG1.2） | `8.98 / 17.38 / 29.80 s` → **`6.59 / 11.36 / 17.47 s`** | `1.36–1.71×`（较 BF16 快 `1.59–1.66×`），4MP 显存 `-86%`、冷启 `4.3×`，PSNR 反升 `+1.26 dB` |
| **Qwen-Image 2.1 BF16 DiT** | 2MP / 3MP / 4MP（8 步 CFG1.2） | `16.83 / 33.88 / 54.02 s` → **`10.46 / 18.86 / 28.16 s`** | `1.61–1.92×`（5MP `41.12 s`），4MP 显存 `-60.5 GiB`，MME 占空比 `80–82%` |
| **Qwen3.5 9B PE（FP8+MTP）** | 4096 自然扩写（`thinking=True`） | `20.92 s` (`100 tok/s`) → **`5.97 s`** (`237–280 tok/s`) | `3.51×`，同 shape 下界效率 `83.4%`，`4.72 GB/tok`，8189 整图 `32.2 → 17.1 s` |
| **Qwen3-VL 8B（FP8 / BF16）** | WF#11 2778-tok 扩写（已验收 `11dcfcc6`） | `3.95 / 5.95` → **`169.4 / 122.6 tok/s`** | **`42.9× / 20.6×`**（BF16 持续 `1.931 TB/s`），BMON 零溢写，贪婪 `32/32` 精确一致 |
| **Qwen4-35B-A3B（[vllm-gaudi](https://github.com/klzsysy/vllm-gaudi), 1M）** | 1M 原生上下文 + `C=1/2/4 × 4K–512K`（Phase 11） | Eager `1.78 tok/s` → **`BS=1 188–212 / BS=12 593.3 tok/s`**；`C=1` Prefill **`13,914–8,988`**、`C=2` **`7,790–9,494 tok/s`** | **23 核 TPC-C** + `5 GiB` 虚拟 FP8 KV 影子（主 KV `1.06M` 无损 BF16）、Host RAM `6.9 GiB`、64K/135K/535K NIAH 100%、`221/221` 单测 |
| **Wan 2.2 / Qwen2.1 VAE** | 2MP / 4MP BF16 解码 | `1,098 / 2,189 ms` → **`415.6 / 892.2 ms`** | `2.64× / 2.45×`，0 ms 冷启，HBM 写 `-78.3%`，对 CPU FP32 PSNR 反升 `+2.48 dB` |
| **MOSS FP8 DiT（V5.5）** | `1088×1936`（15 步 CFG3.0） | `17.18 s` (DiT) / `18.83 s` (8189) → **`10.95 / 12.33 s`** | `1.57× / 1.53×`，MME 活跃 `60 → 76.7%`，显存 `-79%`，47/47 压测零 NaN |

---

## 目录与配置说明

当前文档已按专题整理以方便快速检索与经验复用。私人服务器地址、SSH 目标、内网域名与绝对目录路径统一保存在本地 `.gitignore` 忽略的 `comfyui-hpu/deployment/gaudi.env` 中（模板见 [comfyui-hpu/deployment/gaudi.env.example](comfyui-hpu/deployment/gaudi.env.example)）。大型原始 trace、日志与样张存于服务器 `$SERVER_EVIDENCE_ROOT`（`<SERVER_HOME>/gaudi2/comfyui-hpu/`），本地 `comfyui-hpu/results/` 由 `.gitignore` 忽略。
