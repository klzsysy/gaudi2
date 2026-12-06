# Intel Gaudi2 LLM 推理适配知识库（vLLM / Qwen 系列）

本目录记录面向 **Intel Gaudi2（HL-225，96 GiB HBM2E、修复后 96 GiB Host RAM、PCIe Gen4 x16、企业级 NVMe、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的大语言模型推理引擎选型调查、Qwen 全系列支持审计，以及新模型适配与性能优化计划。

底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)；过往在 Qwen3.5（GDN + MTP）、Qwen3-VL（MRoPE + DeepStack）及 29 枚 Gaudi2 TPC-C 内核上沉淀的通用工程铁律见 [comfyui-hpu/README.md](../comfyui-hpu/README.md)。

---

## 文档索引

| 文档 | 核心内容 | 状态 |
|---|---|---|
| [推理框架选型与 Qwen 支持调查](FRAMEWORK_EVALUATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 实证对比、Habana `1.24.2 / 1.24.3` 与 `vllm-gaudi v0.30.0 / v0.33.0` 版本边界、Qwen 全系列官方验证清单与代码级架构覆盖、过往 Gaudi2 经验复用映射 | 已完成（2026-12-05） |
| [Qwen4-35B-A3B Gaudi2 适配计划](QWEN4_35B_A3B_ADAPTATION_PLAN.md) | `Qwen/Qwen4-35B-A3B` 精确参数/带宽 Roofline 建模与双轨路线（Phase 1–3 无损原版 BF16 主干 HBM + Host RAM PLE；Phase 4 静态编译 + Selective Gaudi2 FP8 + 1L MTP + 预热与 Recipe Cache）与源码级审计 | Phase 1–4 全部落地实施（2026-12-05） |
| [Qwen4-35B-A3B 实机优化基准与验收记录](BENCHMARKS.md) | 单卡 Gaudi2 HL-225 Phase 1–7 实机全套指标：**17 枚原生 Gaudi2 TPC-C 算子（新增 24 核融合 Prefill QSA Top-512 + 24 核 HC）+ Direct-Slice `tc=128` Rec2×2 GDN + Regime-1 稀疏 FusedSDPA + 自适应 Tile-Union 稀疏 GQA + MTP L40 Prefill 快路径 + 单 DMA/单图异步 Decode Prep + 融合非贪心 Top-K 拒绝采样 + 原生 1M 上下文（`1,351,751` KV tokens = `1.29× @ 1M`, Host RAM `6.2 GiB` / 余 `84 GiB`）；8K–256K Prefill 达 `9,487–5,536 tok/s`（`1.8–2.4×` vs Ph6，256K TTFT `47.67 s`，532K NIAH `4,859 tok/s` 100% 召回），`temp=1.0, top_k=20, top_p=0.95` BS=1 1024-out Decode `137–162 tok/s`（贪心 `163–180 tok/s`，纯 Decode BS=4 `351.4 / 375.6 tok/s`），24/24 BS=1/2/4 8K–256K 零失败（含 BS=4 256K `1.055M` 并发 token），Vision + Tool Calling + Reasoning + CORS + SIGPIPE + `210/210` 全量单测全通** | 已验收提交（`vllm-gaudi` `07ebcd39`） |

---

## 核心选型结论速查

- **推理底座**：选 **`vLLM` + `vllm-project/vllm-gaudi`**（插件化架构），不选 `SGLang`（主线无 HPU 后端，`HabanaAI/sglang-fork` 自 2025-09 起停更）。
- **Gaudi2 稳定基线**：**`Habana 1.24.2 + PyTorch 2.13 + vLLM v0.30.0 + vllm-gaudi v0.30.0`**（官方最后声明支持 Gaudi2 的 `vllm-gaudi` 版本；Habana `1.24.3` 仅本版跳过 Gaudi2，后续软件栈版本计划恢复）。
- **演进策略**：基于 `vllm-gaudi v0.30.0` 维护轻量级自有插件分支，定向合入 `v0.33.0` / `main` 中的 Qwen 纯算法修复，并按需挂接已验证的 Gaudi2 TPC-C 算子库（GDN 递推、分块精确 Top-K、融合量化与采样）。
