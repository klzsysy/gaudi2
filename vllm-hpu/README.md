# Intel Gaudi2 LLM 推理适配知识库（vLLM / Qwen 系列）

本目录记录面向 **Intel Gaudi2（HL-225，96 GiB HBM2E、修复后 96 GiB Host RAM、PCIe Gen4 x16、企业级 NVMe、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的大语言模型推理引擎选型调查、Qwen 全系列支持审计，以及新模型适配与性能优化计划。

底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)；过往在 Qwen3.5（GDN + MTP）、Qwen3-VL（MRoPE + DeepStack）及 29 枚 Gaudi2 TPC-C 内核上沉淀的通用工程铁律见 [comfyui-hpu/README.md](../comfyui-hpu/README.md)。

---

## 文档索引

| 文档 | 核心内容 | 状态 |
|---|---|---|
| [推理框架选型与 Qwen 支持调查](FRAMEWORK_EVALUATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 实证对比、Habana `1.24.2 / 1.24.3` 与 `vllm-gaudi v0.30.0 / v0.33.0` 版本边界、Qwen 全系列官方验证清单与代码级架构覆盖、过往 Gaudi2 经验复用映射 | 已完成（2026-12-05） |
| [Qwen4-35B-A3B Gaudi2 适配计划](QWEN4_35B_A3B_ADAPTATION_PLAN.md) | `Qwen/Qwen4-35B-A3B` 精确参数/带宽 Roofline 建模、8 大源码陷阱审计与双轨落地路线 | Phase 1–8 全部完成（2026-12-06） |
| [⭐ Gaudi2 vLLM / 混合 MoE 优化工程手册](OPTIMIZATION_PLAYBOOK.md) | **Phase 1–9 可复用适配与调优经验总集**：20 枚 TPC-C 算子总表与单文件代理构建、`st_tnsr_sqz` FIFO 冒险/`s_i32_popcnt` 计 0-bit/SLM 8 路流水/0-LUT VLM/cumsum `int64` 铁律、256E MoE 排序鸽巢 3D FP8（`T<=16384`）、单张量静态编译 FP8 KV 桶量化与原生 `fp8_sdpa`、双精度标量 FP8 分流、原生 1M 上下文、Linux Page Cache 驱逐 Recipe 修复、并发防碎块调度、淘汰路径总表与全量环境变量速查 | 持续维护（2026-12-08） |
| [Qwen4-35B-A3B 实机优化基准与验收记录](BENCHMARKS.md) | 单卡 Gaudi2 HL-225 Phase 1–9 实机全套指标：**Phase 9 Prefill 极限优化（20 枚 TPC-C 新增 Kernel #20 `vllm_qsa_prefill_topk_summed` + 排序鸽巢 3D FP8 MoE `T<=16384`/`chunk=768` + 纯 PyTorch HC + 行主序 `Conv1d+SiLU` + 16H GDN + `rms_norm_fast` GDN Norm + 原生 FP8 `FusedSDPA` 单张量静态编译 KV 桶量化 `<=768K`）**：线上 `:8000` 预热 Prefill 跃升至 **4K `13,477`（`2.68×`）、8K `14,657`（`+43.6%`）、64K `10,862`（`+47.8%`）、128K `10,046`（`+54.6%`）、256K `9,177`（`+59.3%`）、512K `8,172 tok/s`（`+64.9%`，TTFT `105.8 → 64.3 s`）**；135K NIAH **`9,521 tok/s`**、534K NIAH **`7,526 tok/s`** 100% 召回，Decode 零回退（BS=1 `182.2 / 151.5 / 134.4 tok/s`），Vision/Tools/Reasoning/CORS/SIGPIPE + **`198/198` 单测全绿** | 已验收提交（`vllm-gaudi` `b3a0e531`） |

---

## 核心选型结论速查

- **推理底座**：选 **`vLLM` + `vllm-project/vllm-gaudi`**（插件化架构），不选 `SGLang`（主线无 HPU 后端，`HabanaAI/sglang-fork` 自 2025-09 起停更）。
- **Gaudi2 稳定基线**：**`Habana 1.24.2 + PyTorch 2.13 + vLLM v0.30.0 + vllm-gaudi v0.30.0`**（官方最后声明支持 Gaudi2 的 `vllm-gaudi` 版本；Habana `1.24.3` 仅本版跳过 Gaudi2，后续软件栈版本计划恢复）。
- **演进策略**：基于 `vllm-gaudi v0.30.0` 维护轻量级自有插件分支，定向合入 `v0.33.0` / `main` 中的 Qwen 纯算法修复，并按需挂接已验证的 Gaudi2 TPC-C 算子库（GDN 递推、分块精确 Top-K、融合量化与采样）。
