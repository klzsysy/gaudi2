# Intel Gaudi2 LLM 推理适配知识库（vLLM / Qwen 系列）

本目录记录面向 **Intel Gaudi2（HL-225，96 GiB HBM2E、修复后 96 GiB Host RAM、PCIe Gen4 x16、企业级 NVMe、Habana 1.24.2、PyTorch 2.13、eager `PT_HPU_LAZY_MODE=0`）** 的大语言模型推理引擎选型调查、Qwen 全系列支持审计，以及新模型适配与性能优化计划。

底层硬件实测边界见 [gaudi2-hardware.md](../gaudi2-hardware.md)；过往在 Qwen3.5（GDN + MTP）、Qwen3-VL（MRoPE + DeepStack）及 29 枚 Gaudi2 TPC-C 内核上沉淀的通用工程铁律见 [comfyui-hpu/README.md](../comfyui-hpu/README.md)。

---

## 文档索引

| 文档 | 核心内容 | 状态 |
|---|---|---|
| [推理框架选型与 Qwen 支持调查](FRAMEWORK_EVALUATION.md) | `vLLM (vllm-gaudi)` vs `SGLang` 实证对比、Habana `1.24.2 / 1.24.3` 与 `vllm-gaudi v0.30.0 / v0.33.0` 版本边界、Qwen 全系列官方验证清单与代码级架构覆盖、过往 Gaudi2 经验复用映射 | 已完成（2026-12-05） |
| [Qwen4-35B-A3B Gaudi2 适配计划](QWEN4_35B_A3B_ADAPTATION_PLAN.md) | `Qwen/Qwen4-35B-A3B` 精确参数/带宽 Roofline 建模、8 大源码陷阱审计与双轨落地路线 | Phase 1–8 全部完成（2026-12-06） |
| [⭐ Gaudi2 vLLM / 混合 MoE 优化工程手册](OPTIMIZATION_PLAYBOOK.md) | **Phase 1–8 可复用适配与调优经验总集**：19 枚 TPC-C 算子总表与单文件代理构建、`st_tnsr_sqz` FIFO 冒险/SLM 8 路流水/0-LUT VLM/cumsum `int64` 铁律、256E MoE 三段路由（零拷贝 TPC + 鸽巢 3D FP8 + `HabanaOp`）、双精度标量 FP8 分流、原生 1M 上下文（PLE/GDN/QSA Tile-Union）、Linux Page Cache 驱逐 Recipe 修复、并发防碎块调度、淘汰路径总表与全量环境变量速查 | 持续维护（2026-12-06） |
| [Qwen4-35B-A3B 实机优化基准与验收记录](BENCHMARKS.md) | 单卡 Gaudi2 HL-225 Phase 1–8 实机全套指标：**19 枚原生 Gaudi2 TPC-C 算子（新增 `vllm_moe_bin_pack` + `vllm_moe_unpermute_reduce`）+ 零拷贝并发 Decode MoE `T<=128`（`MAX_NUM_SEQS=12` 精确分桶 `[1,2,4,6,8,12]`，纯 Decode 贪心 `BS=8/12` `421.8 / 470.0 tok/s`、非贪心 `BS=8` `383.3 tok/s`）+ `VLLM_HPU_MIN_PREFILL_CHUNK=2048` 消除并发碎块 Pass + 鸽巢零溢出 3D FP8 Prefill MoE + 全 1M 双层自适应 `t_q=32/16` 原生头共享 GQA `FusedSDPA` Tile-Union + 双精度标量 FP8 预填充投影 + 原生 1M 上下文（`1,283,365` KV tokens = `1.22× @ 1M`, Host RAM `7.2 GiB` / 余 `83 GiB`）；`C=1` 8K–262K Prefill 升至 `9,751–5,844 tok/s`（135K NIAH `6,673 tok/s`、534K NIAH `4,993 tok/s` 100% 召回），`C=1→2→4→8` 全矩阵 24/24 100% 零失败且并发总吞吐严格单调递增（`C=8 8K` Prefill `4.09×`、Decode `307.8 tok/s`；`C=8 128K` 总吞吐 `5,547.4 tok/s` `2.53×`），Vision + Tool Calling + Reasoning + CORS + SIGPIPE + `193/193` 离线全量单测全通** | 已验收提交（`vllm-gaudi` `ebabe124`） |

---

## 核心选型结论速查

- **推理底座**：选 **`vLLM` + `vllm-project/vllm-gaudi`**（插件化架构），不选 `SGLang`（主线无 HPU 后端，`HabanaAI/sglang-fork` 自 2025-09 起停更）。
- **Gaudi2 稳定基线**：**`Habana 1.24.2 + PyTorch 2.13 + vLLM v0.30.0 + vllm-gaudi v0.30.0`**（官方最后声明支持 Gaudi2 的 `vllm-gaudi` 版本；Habana `1.24.3` 仅本版跳过 Gaudi2，后续软件栈版本计划恢复）。
- **演进策略**：基于 `vllm-gaudi v0.30.0` 维护轻量级自有插件分支，定向合入 `v0.33.0` / `main` 中的 Qwen 纯算法修复，并按需挂接已验证的 Gaudi2 TPC-C 算子库（GDN 递推、分块精确 Top-K、融合量化与采样）。
