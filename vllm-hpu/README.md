# Intel Gaudi2 LLM 推理适配知识库（vLLM / Qwen 系列）

本目录记录面向 **Intel Gaudi2（HL-225，96 GiB HBM2E、修复后 96 GiB Host RAM、PCIe Gen4 x16、企业级 NVMe、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的大语言模型推理引擎选型调查、Qwen 全系列支持审计，以及新模型适配与性能优化计划。

底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)；过往在 Qwen3.5（GDN + MTP）、Qwen3-VL（MRoPE + DeepStack）及 29 枚 Gaudi2 TPC-C 内核上沉淀的通用工程铁律见 [comfyui-hpu/README.md](../comfyui-hpu/README.md)。

---

## 文档索引

| 文档 | 核心内容 | 状态 |
|---|---|---|
| [⭐ 当前状态、优化里程碑与调查交付记录](PROGRESS.md) | 线上 Card 1 `:8000` 部署状态、Phase 1–11 演进总表与验收指纹 | 已验收提交（`vllm-gaudi` `4fd3afc`） |
| [🚀 Phase 12+ 对比 GaudiInfer 根因解剖与全面超越方案](PHASE12_DIRECT_SURPASS_PLAN.md) | 同机双卡实测 `vllm-gaudi` vs `GaudiInfer@9bc3e7f` 逐子阶段毫秒对账、6 大超越突破口及 **Stage 0 (Phase 12) → Stage 1–3 嵌入式 Direct 三引擎 (`5×EDMA \|\| 2×MME \|\| 24×TPC` + 48 MiB SRAM)** 完整路线（纯内置 MTP） | 方案已归档，待确认 QSA 模式开工（2026-12-15） |
| [Phase 11 Prefill 算力审计与 500K 优化计划](PHASE11_PREFILL_PLAN.md) | Phase 10 Prefill 下滑 4 大代码根因复盘、单卡 HL-225 逐模块 Roofline MFU 审计（`9.3%–14.4%`）、保住 Decode 下的单卡 **Pre / W0–W3 分批优化计划与逐批实测记录** | 已完成验收（2026-12-13） |
| [推理框架选型与 Qwen 支持调查](FRAMEWORK_EVALUATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 实证对比、Habana `1.24.2 / 1.24.3` 与 `vllm-gaudi v0.30.0 / v0.33.0` 版本边界、Qwen 全系列官方验证清单与代码级架构覆盖、过往 Gaudi2 经验复用映射 | 已完成（2026-12-05） |
| [Qwen4-35B-A3B Gaudi2 适配计划](QWEN4_35B_A3B_ADAPTATION_PLAN.md) | `Qwen/Qwen4-35B-A3B` 精确参数/带宽 Roofline 建模、8 大源码陷阱审计与双轨落地路线 | Phase 1–8 全部完成（2026-12-06） |
| [⭐ Gaudi2 vLLM / 混合 MoE 优化工程手册](OPTIMIZATION_PLAYBOOK.md) | **Phase 1–10 可复用适配与调优经验总集**：**21 枚 TPC-C 算子总表**（含 Kernel #21 `vocab_topk_bf16`、3-query 融合 QSA `s1`、4 路流水 `w13_silu`）与单文件代理构建、Dynamo 闭包共享 `PyCodeObject` 铁律、`replace(vllm_config)` 可变 `scheduler_config` 陷阱、按 Token 比例缩放 Decode 优先调度、排序鸽巢 3D FP8 MoE、原生 `fp8_sdpa`、双精度标量 FP8 分流、原生 1M 上下文、淘汰路径与全量环境变量速查 | 持续维护（2026-12-13） |
| [Qwen4-35B-A3B 实机优化基准与验收记录](BENCHMARKS.md) | 单卡 Gaudi2 HL-225 Phase 1–10 实机全套指标：**Phase 10 并发 Decode 全栈优化（21 枚 TPC-C + MTP 异步调度篡改修复 + P0 比例缩放 Decode 优先调度 + P1 固定容量 Decode Prep + P2a/b/c 3 项内核优化）**：线上 `:8000` **`C=2 128K/256K/512K` Decode 跃升至 `110.7 / 111.9 / 104.8 tok/s`（较原报告 `1.60× / 3.11× / 6.06×`，512K TPOT `62.41 → 12.16 ms`、`wall -66.8 s`）**；**`C=4 64K` TPOT `53.98 → 9.62 ms`（`5.6×`）**；纯并发 Decode 创新高 **Greedy `BS=1 197.7` / `BS=12 550.7 tok/s`（`+17.2%`）**、**Non-Greedy `BS=1 176.5`（`+31.3%`） / `BS=12 496.1 tok/s`**（`0` 卡顿）；Phase 9 预热 Prefill 保持 4K–512K `13,477 / 14,657 / 10,862 / 10,046 / 9,177 / 8,172 tok/s`；7/7 功能+NIAH 全绿 + **`211/211` 单测全绿** | 已验收提交（`vllm-gaudi` `a0f755e1`） |

---

## 核心选型结论速查

- **推理底座**：选 **`vLLM` + `vllm-project/vllm-gaudi`**（插件化架构），不选 `SGLang`（主线无 HPU 后端，`HabanaAI/sglang-fork` 自 2025-09 起停更）。
- **Gaudi2 稳定基线**：**`Habana 1.24.2 + PyTorch 2.13 + vLLM v0.30.0 + vllm-gaudi v0.30.0`**（官方最后声明支持 Gaudi2 的 `vllm-gaudi` 版本；Habana `1.24.3` 仅本版跳过 Gaudi2，后续软件栈版本计划恢复）。
- **演进策略**：基于 `vllm-gaudi v0.30.0` 维护轻量级自有插件分支，定向合入 `v0.33.0` / `main` 中的 Qwen 纯算法修复，并按需挂接已验证的 Gaudi2 TPC-C 算子库（GDN 递推、分块精确 Top-K、融合量化与采样）。
