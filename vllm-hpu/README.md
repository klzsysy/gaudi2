# Intel Gaudi2 LLM 推理适配知识库（vLLM / Qwen 系列）

更新于 2026-12-17（Asia/Shanghai）。本目录记录面向 **Intel Gaudi2（HL-225，96 GiB HBM2E、修复后 96 GiB Host RAM、PCIe Gen4 x16、企业级 NVMe、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的大语言模型推理引擎选型调查、Qwen 全系列支持审计、原生 `Qwen4-35B-A3B` 全栈适配、**Embedded Direct 三引擎优化**以及实机基准与容器化发布记录。

底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)；过往在 Qwen3.5（GDN + MTP）、Qwen3-VL（MRoPE + DeepStack）及 29 枚 Gaudi2 TPC-C 内核上沉淀的通用工程铁律见 [comfyui-hpu/README.md](../comfyui-hpu/README.md)。

---

## 文档索引

| 文档 | 核心内容 | 状态 |
|---|---|---|
| [⭐ 当前状态、优化里程碑与调查交付记录](PROGRESS.md) | 线上 Card 1 `:8000` 容器化运行状态（`vllm-gaudi` `klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4`）、Phase 1–12 演进总表、验收与镜像指纹及后续方向 | 已验收提交并容器上线（`vllm-gaudi@2142258` / Docker `9f579b03d639`） |
| [🚀 Phase 12+ 对比 GaudiInfer 根因解剖与全面超越方案](PHASE12_DIRECT_SURPASS_PLAN.md) | 同机双卡实测 `vllm-gaudi` vs `GaudiInfer@9bc3e7f` 逐子阶段毫秒对账、6 大超越突破口、**Stage 0 → Stage 1–3 嵌入式 Direct 三引擎（`5×EDMA \|\| 2×MME \|\| 24×TPC` + 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Direct）** 与 **§10 Post-Direct 收口**（纯内置官方 1L MTP `K=2`） | 全部完成验收并上线（2026-12-17，`vllm-gaudi@2142258`） |
| [Qwen4-35B-A3B 实机优化基准与验收记录](BENCHMARKS.md) | 单卡 Gaudi2 HL-225 Phase 1–12 全套实机指标（§1–§19）：稳态 Greedy **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**，3.2× `GaudiInfer`）；多样 Non-Greedy **`BS=1 212–241 / BS=12 699–758 tok/s`**；`32K–512K` Prefill **`22.5K–23.6K tok/s`**；Post-Direct `INTERVAL=4` + `1M (10 GiB)` 影子池回收后 `C=2 32K–524K` Prefill **`21.1K–22.2K tok/s`**、Decode **`278.3 → 108.3 tok/s`**（`C=2 524K TTFT2 -29.4 s`, 0 Synapse 回退）、`C=4 64K` **`20.4K / 153.2 tok/s`**；`54/54` GDN 数值、356K 3-NIAH 100%、`214/214` 单测与容器实机验证全绿 | 已验收提交（`vllm-gaudi@2142258` / Docker `9f579b03d639`） |
| [⭐ Gaudi2 vLLM / 混合 MoE 优化工程手册](OPTIMIZATION_PLAYBOOK.md) | **Phase 1–12 可复用适配与极限调优工程手册**：**64 枚 0-LUT Direct 核 + 27 枚 Stage 0 TPC-C 核**（单文件代理构建）、48 MiB SRAM 零同步双缓冲异步流水线、2 MiB THP Host PMMU PLE、SCAL `ARCFARM_0` 分片与 SM2 4-slot Monitor 铁律、Dynamo `PyCodeObject` 隔离、`1M` 虚拟映射 FP8 影子池实时回收、`INTERVAL=4` 并发调度、实机淘汰路径与全量环境变量速查 | 持续维护（2026-12-17） |
| [Phase 11 Prefill 算力审计与 500K 优化计划](PHASE11_PREFILL_PLAN.md) | Phase 10 Prefill 下滑 4 大代码根因复盘、单卡 HL-225 逐模块 Roofline MFU 审计（`9.3%–14.4%`）及 W0–W3 分批优化与实测记录 | 已完成验收（2026-12-13） |
| [Qwen4-35B-A3B Gaudi2 适配计划](QWEN4_35B_A3B_ADAPTATION_PLAN.md) | `Qwen/Qwen4-35B-A3B` 精确参数/带宽 Roofline 建模、8 大源码陷阱审计与双轨落地路线 | Phase 1–8 全部完成（2026-12-08） |
| [推理框架选型与 Qwen 支持调查](FRAMEWORK_EVALUATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 实证对比、Habana `1.24.2 / 1.24.3` 与 `vllm-gaudi` 版本边界、Qwen 全系列支持审计 | 已完成（2026-12-05） |
| [容器发布与验收工作流 Skill](../.agents/skills/vllm-gaudi-release/SKILL.md) | `vllm-gaudi` 人工验收后发布闭环：`make build verify`（三标签含 `-qwen4`）→ 推内部暂存仓 → 服务器停旧拉新实机容器验证 → 推 Docker Hub → 提交推送并洁净同步服务器目录 | 现行标准流程（2026-12-17） |

---

## 当前架构与选型结论速查

- **推理底座（零 `vllm` fork）**：基于纯净上游 **`vLLM v0.33.0.dev0`（`937ab3837e`）** + 维护分支 **[`klzsysy/vllm-gaudi`](https://github.com/klzsysy/vllm-gaudi)**（基于上游 `90f4499`，最新已验收 `2142258`），通过标准 `entry_points` 插件注入运行在 **Habana `1.24.2` + PyTorch `2.13.0`**（注：上游 `v0.30.0` 是官方最后声明支持 Gaudi2 的版本，本分支将 `v0.33.0` 能力完整向下兼容并持续维护于 Gaudi2）。
- **加速架构（双层可一键回退）**：默认启用 **Embedded Direct 三引擎（`5×EDMA || 2×MME || 24×TPC` + 48 MiB SRAM + 64 枚 0-LUT Direct 核 + 2 MiB THP Host PMMU PLE + Async Pipelined Greedy/Non-Greedy Direct Decode + 40L Streaming Direct Prefill）**；设 `VLLM_QWEN4_DIRECT_ENGINE=0` 可一键无损回退至 **27 核 Stage 0 TPC-C**，设 `VLLM_QWEN4_DISABLE_TPC=1` 可回退至编译态 PyTorch。
- **线上部署与镜像分发**：线上 `:8000` 运行容器 `vllm-gaudi`（`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4`，同步 `:gaudi2-1.24.2` 与 `:latest`，ID `9f579b03d639`，`6.77 GB`，`linux/amd64`）；本地提供 `Makefile` 一键构建、离线自检与分阶段推送（`make build verify` / `make push-staging` / `make push-public`），服务器源码目录 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` 与 `origin/main` 保持洁净同步。
