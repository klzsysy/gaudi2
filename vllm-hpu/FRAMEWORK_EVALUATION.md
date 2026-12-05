# Gaudi2 适配 Qwen 系列大模型：推理框架选型与 `vllm-gaudi` 支持全景调查

更新于 2026-12-05（Asia/Shanghai）。本报告综合两类一手依据给出框架选型结论：
1. 本仓库在单卡 **Intel Gaudi2 HL-225（96 GiB HBM、Habana 1.24.2、PyTorch 2.13、eager）** 上适配 Qwen3.5-9B（GDN + MTP）与 Qwen3-VL-8B 的实机数据与硬件约束；
2. 对 `vllm-project/vllm-gaudi`、`HabanaAI/sglang-fork`、`sgl-project/sglang` 及 Intel Gaudi 官方文档的源码级与版本级核查（核查基准日：2026-12-05）。

---

## 1. 核心结论

> **针对“在 Intel Gaudi2 上主力支持 Qwen 系列大模型（Dense / MoE / VL / 3.5 GDN 混合架构 / 4.0 QSA+PLE）”这一目标，应明确选择 `vLLM`（基于 `vllm-project/vllm-gaudi` 插件架构），不建议选择 `SGLang`。**

- **稳态基线**：锁定 **`Habana 1.24.2 + PyTorch 2.13 + vLLM v0.30.0 + vllm-gaudi v0.30.0`**，并建立轻量级自有插件分支，按需 cherry-pick `v0.33.0` / `main` 中的 Qwen 算法修复。
- **性能抓手**：在 `vllm-gaudi` 提供的连续批处理、PagedAttention、分桶编译与 OpenAI API 之上，仅对热点路径（如低并发 GDN 递推、QSA 长上下文分块 Top-K、FP8 动态量化与 MTP 采样）按需注入本仓库已验证的 Gaudi2 TPC-C 核。

---

## 2. `vLLM (vllm-gaudi)` vs `SGLang` 实证对比

### 2.1 仓库与生态现状（截至 2026-12-05 核查）

| 维度 | `vLLM` + `vllm-project/vllm-gaudi` | `SGLang`（主线 / `HabanaAI/sglang-fork`） |
|---|---|---|
| **官方维护活跃度** | **高度活跃**：插件仓库 `pushed_at: 2026-12-04`，持续跟踪上游 vLLM V1 引擎，最新 `v0.33.0`（2026-12-04），Gaudi2 最后官方版 `v0.30.0`（2026-10-09） | **实质停滞**：主线 `sgl-project/sglang` 的 `platforms/`（12 文件）、`hardware_backend/`（9 目录）与 `layers/attention/`（59 文件）均**无任何 `hpu` 实现**；`HabanaAI/sglang-fork` 停留在 **2025-09-04** 单次 `1.22.0` 压缩提交（1 star，基于 2025-03 上游） |
| **底层解耦方式** | **硬件插件化**：通过 `ModelRegistry`、`HPUPlatform`、`HPUWorker` 外挂接入标准 vLLM，维护面集中在 ~190 个插件文件 | **侵入式全量 Fork**：`HabanaAI/sglang-fork` 仅含 6 个 HPU 文件，且 `hpu_attn_backend.py` 甚至依赖 `import vllm_hpu_extension`；若基于主线从零适配需重写整套 HPU 平台、注意力、量化与调度层 |
| **Qwen 新架构覆写** | 已内置 `qwen2_5_vl`、`qwen3_moe`、`qwen3_vl_moe`、`qwen3_next`、`qwen3_5`（GDN + Compact Prefix Caching + `VLLM_HPU_MOE_GATHER`），并已有社区/官方 PR `#1829` 推进 Qwen4Exp（QSA + PLE + HC） | `sglang-fork` 仅到 Qwen2 / 早期 Qwen3；主线 Qwen3.5 / Qwen4 深度绑定 `sgl-kernel`、FlashInfer 与 Triton GPU 内核，在 HPU 上无法直接运行 |
| **与 Gaudi2 编译特性契合度** | **高度同构**：默认区域编译（`regional_compilation=True, fullgraph_compilation=False`）+ `block_size=128` + 指数/线性/视觉分桶 + `VLLM_CONTIGUOUS_PA` | **架构冲突**：SGLang 核心优势（细粒度 token 级 RadixTree、高度动态 ragged batch、FlashInfer/Triton 零开销变长索引）在 Gaudi2 静态图编译与 128 对齐约束下难以发挥，强行桶化后会抵消其差异化优势 |

### 2.2 与本仓库过往 Gaudi2 实机经验的映射

我们在适配 **Qwen3.5-9B（24L GDN + 8L Full Attn + MTP，7.2 → 280 tok/s）** 与 **Qwen3-VL-8B（FP8/BF16，3.95 → 169.4 tok/s）** 时验证的 4 条底层铁律，直接决定了 `vllm-gaudi` 的工程优势：

1. **区域/模块化编译胜过单片大图与 Lazy HPUGraph**（见 [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) 与 [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md)）：
   - Habana 1.24.2 在 32 层单片编译图上会出现严重调度退化（单 verify `34.4 ms`、冷编译 `74 s`），拆分模块化编译后提速 `3.09×`、编译快 `20×`；Lazy HPUGraph 热态弱于模块化 eager 编译。
   - `vllm-gaudi` 的 `vllm_gaudi/extension/features.py` 默认即启用 `VLLM_T_COMPILE_REGIONAL_COMPILATION=True`、`VLLM_T_COMPILE_FULLGRAPH=False`，完全吻合实机结论。
2. **静态分桶与连续 KV 布局是防 55s 重编译悬崖的生命线**（见 [TEXT_DECODE_MTP.md](../comfyui-hpu/optimization/TEXT_DECODE_MTP.md)）：
   - 精确长度 KV 缓存会导致“改一个字触发 53 s 重编译”；非连续 KV 切片拷贝会反慢；`FusedSDPA` 的 `valid_seq_len` 存在 ~100% 数值错误，必须走 `("fp32", False)` + 显式有效前缀掩码。
   - `vllm-gaudi` 已完整实现 `exponential / linear / padding_aware / vision` 分桶策略、`block_size=128` 硬件对齐及连续化 PagedAttention。
3. **Gaudi2 量化硬边界：无原生 INT8 MME，生产主力只能是 FP8 E4M3（上限 240）+ BF16**（见 [gaudi2-hardware.md](../gaudi2-hardware.md) 与 [TEXT_PRECISION.md](../comfyui-hpu/optimization/TEXT_PRECISION.md)）：
   - 反汇编 `libSynapse.so`（1.24.2）已确认 `Gaudi2HalReader::getSupportedMmeTypes() = 0x7906`（INT8 位为 0），`_int_mm` 触发 CPU fallback，W4A8/GPTQ 需先解包。
   - `vllm-gaudi` 已有成熟 `hpu_fp8.py`、`hpu_compressed_tensors.py`、`vllm-gaudi-calibrate` 与权重/scale 转换路径（本仓库曾在 [kernel-audit-2026-11-10/sources.json](../comfyui-hpu/kernel-audit-2026-11-10/sources.json) 审计复用其 `apply_fp8_linear_hpu` 契约）。
4. **现有 29 枚生产级 Gaudi2 TPC-C 核可直接嫁接**（见 [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)）：
   - 已验证的 `gdn_recurrence.c`（`33.5–42.5 µs/L`，4×16 打包 FP32 乒乓状态）、`gdn_conv_silu.c`、`rmsnorm_quant.c`、`qk_norm_rope.c` / `qwen3vl_qk_norm_rope.c`、3 段精确分块 `topk_s1..s3`、无分支片上采样核 `sample_tree_accept.c` / `qwen3vl_sample_step.c` 均采用 `hpu_custom_op_pt2` + `libhabana_pytorch2_plugin.so`，可在 `vllm_gaudi/ops/` 中低侵入挂接（社区 `1CatAI/1Cat-vLLM-Gaudi` 亦验证了该插件扩展路径）。

### 2.3 仅在何种例外条件下才考虑 SGLang？

仅当同时满足：（1）业务强绑定 SGLang 独有前端 DSL 或深度多分支共享状态机且 vLLM APC + Guided Decoding 无法满足；（2）团队愿意投入数人月从零构建并长期维护独立 HPU 后端（重写 attention/GDN/MoE/FP8/bucketing/spec decode）并承担与上游持续分叉的代价。

---

## 3. 软件栈与版本兼容性边界（重要核正）

2026-12-05 经核查官方原始页面，**Habana 底层软件栈与 `vllm-gaudi` 插件对 Gaudi 2 的口径存在关键差异，必须区分**：

| 组件 | 当前最新状态 | 对 Intel Gaudi 2 的官方口径 | 官方链接 |
|---|---|---|---|
| **Intel Gaudi Software Suite (`1.24.3`)** | 升级至 PyTorch 2.14.1 | **仅 `v1.24.3` 单版本只支持 Gaudi 3，后续版本计划恢复 Gaudi 2**；原文：*"Intel Gaudi Software Suite v1.24.3 supports only Intel Gaudi 3. For Intel Gaudi 2 systems, use v1.24.2. Support for Intel Gaudi 2 will return in a future release."* | [v1.24.3 Release Notes](https://docs.habana.ai/en/v1.24.3/Release_Notes/GAUDI_Release_Notes.html) |
| **`vllm-project/vllm-gaudi` (`v0.33.0`)** | 2026-12-04 发布，对接 vLLM `v0.33.0` + Gaudi SW `1.24.3` | **明确宣布移除 Gaudi 2 支持，最后支持版本为 `v0.30.0`**；原文：*"Dropped Intel® Gaudi® 2 support: this release supports Intel® Gaudi® 3 only. The last release that supports Intel® Gaudi® 2 is v0.30.0."* | [v0.33.0 Release](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.33.0) · [PR #2033](https://github.com/vllm-project/vllm-gaudi/pull/2033) · [Compatibility Matrix](https://github.com/vllm-project/vllm-gaudi/blob/v0.33.0/docs/getting_started/compatibility_matrix.md) |
| **`vllm-project/vllm-gaudi` (`v0.30.0`)** | 2026-10-09 发布，对接 vLLM `v0.30.0` + Gaudi SW **`1.24.2`（PyTorch 2.13）** | **Gaudi 2 官方最后验证版本，与当前主机 `1.24.2` 精准对齐** | [v0.30.0 Release](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.30.0) |

**工程策略结论**：
1. 底层保持 **`Habana 1.24.2`** 不动，完全符合 Intel 官方指引；
2. 推理引擎以 **`vLLM v0.30.0 + vllm-gaudi v0.30.0`** 为主基线（或评估在 `1.24.2` 上跟踪上游兼容层），并从 `v0.33.0` / `main` 定向 cherry-pick 与硬件无关的 Qwen 修复（见第 4.4 节）。

---

## 4. `vllm-gaudi` 对 Qwen 系列模型支持全景

### 4.1 官方验证清单（`v0.30.0` `validated_models.md`）

来源：[v0.30.0 `validated_models.md`](https://github.com/vllm-project/vllm-gaudi/blob/v0.30.0/docs/getting_started/validated_models.md)

| 系列 | 官方验证模型 | 验证卡数 (TP) | 验证精度 | 官方标注验证硬件 |
|---|---|---:|---|---|
| **Qwen2** | `Qwen/Qwen2-72B-Instruct`（CI 另含 `Qwen2-7B-Instruct`） | 8 | BF16 | **Gaudi 2** |
| **Qwen2.5** | `Qwen/Qwen2.5-{7B, 14B, 32B}-Instruct` | 1 | BF16 | Gaudi 3 |
| | `Qwen/Qwen2.5-72B-Instruct` | 4, 8 | BF16 | Gaudi 3 |
| | `Qwen/Qwen2.5-VL-7B-Instruct` | 1 | BF16 | Gaudi 3 |
| **Qwen3** | `Qwen/Qwen3-0.6B` | 1 | BF16 | Gaudi 3 |
| | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 4, 8 | **BF16, FP8** | **Gaudi 2, Gaudi 3** |
| **Qwen3-VL** | `Qwen/Qwen3-VL-32B-{Instruct, Thinking}` | 1 | **BF16, FP8** | Gaudi 3 |
| | `Qwen/Qwen3-VL-235B-A22B-{Instruct, Thinking}` | 8 (BF16) / 4 (FP8) | **BF16, FP8** | Gaudi 3 |
| **Qwen3.5 / 3.6** | `Qwen/Qwen3.5-35B-A3B` | 1 | BF16 | Gaudi 3 |
| | `Qwen/Qwen3.6-35B-A3B` | 1 | BF16 | Gaudi 3 |

> **注意**：后期新模型仅标注 Gaudi 3 主要是官方 CI 硬件资源倾斜所致，并不等于代码无法在 Gaudi 2 运行；但在 Gaudi 2 上跑社区 FP8 权重必须独立完成 E4M3 `240` 上限缩放校验。

### 4.2 代码级架构覆盖（按 HuggingFace `architectures` 分类）

| 类别 | 架构标识 | `vllm-gaudi` 实现方式 | 覆盖 Qwen 家族 |
|---|---|---|---|
| **Dense 标准文本** | `Qwen2ForCausalLM` / `Qwen3ForCausalLM` | 走上游原生 vLLM 模型 + HPU Attention/FP8（`main` 新增 `qwen2.py` 防上游迁入 Transformers backend） | Qwen2 / Qwen2.5（0.5B–72B、Coder、Math）、Qwen3 Dense（0.6B–32B） |
| **Dense 多模态** | `Qwen3VLForConditionalGeneration` | 走上游原生模型 + HPU MM Attention/FP8（官方已验 32B BF16/FP8） | Qwen3-VL Dense（4B / 8B / 32B） |
| **定制 VL** | `Qwen2_5_VLForConditionalGeneration` | 专属 `vllm_gaudi/models/qwen2_5_vl.py`：静态 shape ViT + 长序列 HPU Attention + 视觉分桶 | Qwen2.5-VL（3B / 7B / 32B / 72B） |
| **定制 MoE** | `Qwen3MoeForCausalLM`（`main` 另含 `Qwen2MoeForCausalLM`） | 专属 `vllm_gaudi/models/qwen3_moe.py`：3D `[B, S, H]` 安全 MoE 封装 + `hpu_fused_moe` | Qwen3-30B-A3B / 235B-A22B、Qwen3-Coder-480B-A35B、Qwen2-MoE |
| **定制 VL-MoE** | `Qwen3VLMoeForConditionalGeneration` | 专属 `vllm_gaudi/models/qwen3_vl_moe.py`：替换语言侧 MoE + 修复 HPU 3D padded prefill 下 DeepStack 切片维度错位 | Qwen3-VL-30B-A3B / 235B-A22B |
| **定制混合 GDN** | `Qwen3NextForCausalLM` / `Qwen3_5ForConditionalGeneration` / `Qwen3_5MoeForConditionalGeneration` | 专属 `vllm_gaudi/models/qwen3_next.py` + `qwen3_5.py`：替换 `QwenGatedDeltaNetAttention`、`Qwen3NextAttention`、`Qwen3NextSparseMoeBlock` 与 `residual=zeros`；配套 TPC `causal_conv1d`、`hpu_gdn_pytorch`、Compact GDN Prefix Caching（自动设 `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`）、`block_size=128` 与 `VLLM_HPU_MOE_GATHER` | Qwen3-Next、Qwen3-Coder-Next、Qwen3.5（Dense & MoE，9B–397B）、Qwen3.6-35B-A3B |
| **实验推进中** | `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` / `Qwen4MoeForConditionalGeneration` | 上游 `vllm#71659` 已于 2026-12-04 合入（`937ab3837e`，含 `qwen4_moe`、`qwen4` parser 与 `engram` PLE CPU/Disk Offload）；`vllm-gaudi` 开放 PR [`#1829`](https://github.com/vllm-project/vllm-gaudi/pull/1829)（`qwen4_exp.py`，eager-only、纯文本） | Qwen3.8-Flash-Next、**Qwen4-35B-A3B**（`#1829` 存在 Gaudi2 FP8 PLE NaN、QSA FP32 `einsum` / $O(N^2)$ 重建表及 `#1843/#1991` 缺陷，详见适配计划） |
| **未专门适配** | Qwen2-Audio / Qwen2.5-Omni / Qwen3-Omni / Pooling | 无专属 HPU 音频/全模态补丁；Embedding/Reranker 在 `v0.33.0` (`#1883`) 才补齐 warmup 编译；显式拒绝上游 Transformers modeling backend | 音频/全模态需另立适配；Embedding 需 cherry-pick `#1883` |

### 4.3 单卡 Gaudi2（96 GiB HBM）部署档位建议

- **BF16 单卡舒适区**：Qwen2.5（7B/14B/32B）、Qwen3（0.6B–32B、30B-A3B）、Qwen3-VL（8B/32B）、Qwen3.5（9B/27B）；`Qwen3.5-35B-A3B` BF16 权重约 ~70 GB，单卡 96 GiB 可跑但长上下文余量偏紧。
- **FP8 单卡主力区**：`Qwen3-30B-A3B-FP8`、`Qwen3-VL-32B-FP8`、`Qwen3.5-27B / 35B-A3B FP8`（权重约 ~18–36 GB，可留 50+ GiB 给 KV/GDN 缓存与并发）。

### 4.4 面向 `v0.30.0` 基线必搬的 `v0.33.0` / `main` 修复与避坑清单（源码精确核对）

经核对 `v0.30.0` tag 提交历史，**`v0.30.0` 已自带** `#1731`（`VLLM_HPU_MOE_GATHER`）、`#1760`（DSA 稀疏索引器）、`#1817`（长上下文 RoPE 修复）、`#1815/#1827/#1842`（GDN Prefix Caching 修复）；以下为**尚未进入 `v0.30.0`、需从 `main` / 开放 PR 精准 cherry-pick 的关键补丁**：

1. **已合入 `main` 的必搬修复**：
   - `#1895`：修复 GDN prefill 初始状态非有限值掩码污染输出与缓存；
   - `#1890`：修复 Qwen3.5/GDN 开 prefix caching 时偏离 Mamba chunk grid 恢复 prefill 崩溃；
   - `#1906`：修复 sliced `FusedSDPA` 全掩码块产生 NaN；
   - **`#1931`（Gaudi2 专属）**：修复 Gaudi2 上 FP8 KV decode softmax sums 数值错误；
   - `#1948`：修复 CPU 构建 RoPE 表不可复现；
   - `#2019`：修复 compact GDN prefix caching 状态布局浪费；
   - `#2061`：修复 HPU 上 spec decode drafts 与 seeded sampling 行错位；
   - `#2064`：修复 HPU 上 KV 释放、encoder cache 内存与 P/D M-RoPE delta；
   - `#1883`（若跑 Qwen3-Embedding/Reranker）：warmup 预编译 pooling bucket。
2. **开放 PR 中的高价值必搬补丁**：
   - **`#2063`（单卡 256 专家 MoE 命脉）**：始终向 `torch.ops.hpu.mixture_of_experts` 传入 `total_experts`，令固件跳过空专家尾块，避免 248 个空专家在 MME/TPC 上空转；
   - `#1879`：修复 GDN padded decode batch 的真实 token 计数；
   - `#1829` 中的 `_effective_moe_block_size` 修复（`vllm_gaudi/extension/ops.py`）：修复 block-FP8 MoE 在切分不对齐时错读 scale grid。
3. **Gaudi2 运行时硬避坑规则（结合 `vllm-gaudi` 源码审计与本仓库实机经验）**：
   - **Block-FP8 MoE 必须开 `VLLM_HPU_FORCE_CHANNEL_FP8=1`**：默认 `=0` 时 `VllmMixtureOfExpertsOpFP8` 每步在线反量化全部 256 专家回 BF16（直接 OOM 且慢 10×）；另须改造 `hpu_moe_combine.py`（`VLLM_HPU_MOE_GATHER=1`）消除其 DOWN 投影的 FP32 `bmm` 4× 退化；
   - **FP8 安全范围**：Gaudi2 E4M3FNUZ 最大有限值 **`240`（安全缩放 `224`，`0x78/0xF8` 为 NaN）**；`vllm-gaudi` 已对 `Fp8LinearMethod`/`HPUFp8MoEMethod` 自动挂载 CPU 端 `gaudi_weight_wrapper`（`×0.5 / scale×2.0`），但**任何绕过标准 loader 的 FP8 权重（如 PLE N-gram 表）必须独立在 CPU 端完成 `≤224` 重缩放或 LUT 解码**；
   - **GDN 计算精度与长上下文 FSDPA**：严禁关闭 `VLLM_GDN_COMPUTE_FP32`（`#1859` 证实 BF16 计算会静默损坏输出）；长上下文 prefill 开启 `VLLM_HPU_FSDPA_Q_TILE_ENABLE=1` 规避 `2^31 B` bias 平面 int32 溢出 NaN；
   - **禁止误入 Gaudi3 分支**：检查 `vllm_gaudi/extension/features.py` 中 `Hardware('gaudi3')` 特性（如 `block_softmax_adjustment`、原生 INT4/MXFP4 MoE）；
   - **小 `M` FP8 权重不盲目拼接 & 保护 SRAM 捆绑**：动态行 scale + 逐通道权重 scale 拼接易触发 `synStatus 26` 且反慢（见 [TEXT_PRECISION.md](../comfyui-hpu/optimization/TEXT_PRECISION.md)）；不要用自定义 TPC 替换已被 Synapse 与 MME SRAM 捆绑的 PyTorch 算子；
   - **恢复 `SIGPIPE = SIG_IGN` & 锁依赖**：API 服务启动后显式恢复 `SIGPIPE = SIG_IGN` 防假 `synStatus 31`（见 [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md)）；用 `uv.toml` 排除 `torch / torchvision / torchaudio / triton / xformers`。
