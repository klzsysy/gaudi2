# `Qwen/Qwen4-35B-A3B` 单卡 Intel Gaudi2（96 GiB HBM / 96 GiB RAM）适配与极限性能优化计划

更新于 2026-12-05（Asia/Shanghai）。本计划面向在单卡 **Intel Gaudi2 HL-225（96 GiB HBM2E + 修复恢复后的 96 GiB Host RAM + PCIe Gen4 x16 + 2.9 TB 企业级 PCIe 4.0 NVMe）** 环境下，基于 **`vLLM + vllm-project/vllm-gaudi`** 完整适配并充分发挥 Gaudi2 硬件性能地运行 **`Qwen/Qwen4-35B-A3B`**（含纯文本、128K–1M 长上下文、多模态 Vision 与 MTP 投机解码）。

> **实施进展更新（2026-12-08）**：**本计划已全部落地并演进至 Phase 8**（已通过人工验收并提交：**`vllm-gaudi@ebabe124`**，状态 `accepted_committed`，线上 `:8000` 原生 1M 服务运行中）。实机成果已大幅超越原计划目标：**19 枚原生 Gaudi2 TPC-C 算子 + 20.5B Safe FP8 PLE 全常驻 HBM（Host RAM 仅 `7.2 GiB`）+ 原生 1M 上下文（`1,283,365` KV tokens）+ 1L MTP `K=2` 异步投机解码 + `BS=1` `150–180 tok/s` / `BS=8` `421.8 tok/s` / `BS=12` `470.0 tok/s` + 8K–262K Prefill `9,751–5,844 tok/s` + `C=1/2/4/8 × 8K–262K` `24/24` 100% 零失败 + 135K/534K NIAH 100% 命中**。本文保留原始 Roofline 建模与源码差距审计；提炼后的可复用优化经验见 **[OPTIMIZATION_PLAYBOOK.md](OPTIMIZATION_PLAYBOOK.md)**，全阶段实测数据见 **[BENCHMARKS.md](BENCHMARKS.md)**。

> **双轨演进核心策略（96 GiB HBM + 96 GiB RAM 兼得无损快速落地与极限性能）**：
> - **Phase 1–3 主力落地（方案 1 — 无损 BF16 主干 + Host RAM PLE）**：利用恢复后的 `96 GiB` 主机内存，将 **20.5B BF16 PLE N-gram 表（`38.15 GiB`）放入 Host Pinned RAM**（仍留 `~54 GiB` 给 OS + vLLM + Habana Synapse 编译器），**原版 BF16 主干（`66.09 GiB` 不含 MTP / `67.74 GiB` 含 MTP）常驻 96 GiB HBM**，剩余 **`~19–22 GiB` HBM**（足以支撑单路 `512K–768K` 或 `6–8` 路 `128K` 并发）。零量化损失、最快跑通，且由精确 Roofline 证实：`BS=1` 单路延迟与官方 FP8 仅差 **8%**。
> - **Phase 4 性能与容量全开（TPC-C + 1L MTP + 方案 2A/2B Gaudi2 安全 FP8）**：先在无损 BF16 上注入 30L GDN TPC-C 核（100% 维度同构复用）、QSA 3 段精确 Top-512 TPC-C 核与 1L MTP 投机解码；随后针对 **高并发（`BS=8..64`，吞吐 `+43%..+55%`）**、**原生 1M 上下文（`20.7 GiB` 缓存）** 与 **超长 Prefill（`<1 ms` PLE）** 接入 **方案 2A（FP8 主干 + 安全 FP8 PLE 全常驻 HBM `55.16 GiB`，剩 `~31–33 GiB` HBM）** 与 **方案 2B（FP8 主干 `36.09 GiB` HBM + OCP FP8 PLE 放 Host RAM `19.07 GiB`，释放 `~50–52 GiB` HBM 且 PLE 零重缩放损）**；若需突破 `BS=1..4` Dense 带宽墙，按需开启 **方案 3（全主干 Gaudi2 FP8）**。

配套背景见 [FRAMEWORK_EVALUATION.md](FRAMEWORK_EVALUATION.md)（`vllm-gaudi` 插件深度架构解析与版本边界）；硬件边界与过往 29 枚 Gaudi2 TPC-C / Synapse / Dynamo / BMON 实战铁律见 [gaudi2-hardware.md](../gaudi2-hardware.md)、[GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)、[TEXT_DECODE_MTP.md](../comfyui-hpu/optimization/TEXT_DECODE_MTP.md)、[TEXT_PRECISION.md](../comfyui-hpu/optimization/TEXT_PRECISION.md) 与 [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md)。

---

## 1. 目标实机硬件画像与 `vllm-gaudi` 底座边界

### 1.1 实机目标资源边界（修复内存故障至 96 GiB 后）

| 硬件/软件维度 | 实机目标规格 | 对 `Qwen4-35B-A3B` 适配的关键含义 |
|---|---|---|
| **加速卡** | 1× Intel Gaudi2 HL-225：`96 GiB` HBM2E（`2.45 TB/s` 峰值，实测 BF16 持续 `1.93 TB/s` / FP8 突发 `2.27 TB/s`）、`48 MB` SRAM（Synapse 单图 RMW 硬上限 `16 MiB`）、`2` MME（BF16 `432 TF/s` / FP8 `865 TF/s`，**无原生 INT8 MME**）、`24` TPC（0-LUT 解锁 `80 KiB` VLM） | 扣除 `~7–9 GiB` Synapse 工作区/编译缓冲与激活后，权重 + KV/GDN/QSA 缓存可用上限约 **`~87–89 GiB`**；Gaudi2 E4M3FNUZ 最大有限值 **`240`（安全缩放 `224`，`0x78/0xF8` 为 NaN）** |
| **主机互连** | **PCIe Gen4 x16**（`16.0 GT/s × 16`，实测单向 ~25–28 GB/s） | Host RAM PLE 单 token 仅传 `4 KB` (BF16) / `2 KB` (FP8)，`BS=32` 整批仅 `128 KB`（`< 5 µs`）；`32K` Prefill 传 `128 MB` 仅 `~5 ms` |
| **主机 CPU & 内存** | 32 核 / 64 线程单 NUMA CPU；**修复后 `96 GiB` Host RAM（可用 `~90–94 GiB`，Swap `8 GiB`）** | 足以安全将 **`38.15 GiB` BF16 PLE** 或 **`19.07 GiB` FP8 PLE** 常驻 Host Pinned RAM，同时保留 **`~54–73 GiB`** 给 OS + vLLM + Habana Synapse 编译器，彻底杜绝 Host OOM；32 核并行查表可与 Layer 0 重叠 |
| **本地存储** | 2.9 TB 企业级 PCIe 4.0 NVMe SSD（数据盘可用 **`~1.1 TB`**） | 足够并存原版 BF16（`105.84 GiB`）、官方 FP8（`56.03 GiB`）及离线 Gaudi2 FP8 转换产物；同时支持 `disk` offload 兜底测试 |
| **底层软件栈** | Habana **`1.24.2-481`**、PyTorch **`2.13.0a0+git2469d18`**、Python 3.10、eager（`PT_HPU_LAZY_MODE=0`） | 与 **`vllm-gaudi v0.30.0` + `vLLM v0.30.0`**（`VLLM_STABLE_COMMIT = ced6857afa`）精准对齐；必须配 `uv.toml` 隔离 CUDA `torch/triton/xformers` |

### 1.2 `vllm-gaudi` 插件机制与本模型必改点

`vllm-project/vllm-gaudi` 通过 Python `entry_points`（`vllm.platform_plugins` + `01..04` `vllm.general_plugins`）以零侵入方式接管 vLLM V1 引擎的平台探测、分桶调度、Attention、MoE、FP8 量化、GDN 线性注意力、模型 OOT 注册与 Speculative Decoding：
- **执行模式定调**：`vllm-gaudi v0.30.0` 同时保留了 `PT_HPU_LAZY_MODE=1`（HPU Graphs）与 `PT_HPU_LAZY_MODE=0`（eager + `torch.compile(backend="hpu_backend")` 区域编译）。结合我们在 Habana 1.24.2 上的实机结论（见 [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md)），**强制锁定 `PT_HPU_LAZY_MODE=0` + `PT_HPU_EAGER_PIPELINE_ENABLE=1` + 模块化区域编译（`VLLM_T_COMPILE_REGIONAL_COMPILATION=1`, `VLLM_T_COMPILE_FULLGRAPH=0`）**：① 模块化 eager 编译热态与冷启均优于 Lazy HPUGraph；② 规避 Lazy 原地状态更新 `target node not found` 与 40 层单片大图调度退化；③ 与本仓库 29 枚 `libhabana_pytorch2_plugin.so`（eager ABI）TPC-C 算子库完全兼容。
- **Gaudi2 官方版本断层与精准补丁集**：`vllm-gaudi v0.33.0`（2026-12-04）因 Habana `1.24.3` 临时跳过 Gaudi2 而在 `PR #2033` 中从文档移除 Gaudi2 并升级至 PyTorch `2.14.1`。我们锁定 **`v0.30.0`** 为主基线（其 release 分支已内置 `#1731` `VLLM_HPU_MOE_GATHER`、`#1760` DSA 稀疏索引器、`#1817` 长上下文 RoPE 修复、`#1815/#1827/#1842` GDN 前缀缓存修复），在其上建立自有轻量插件分支，**精准 cherry-pick 尚未进入 `v0.30.0` 的 10 项关键补丁**：
  - **已合入 `main` 的必搬修复**：`#1890`（GDN 偏离 mamba chunk grid 恢复崩溃）、`#1895`（GDN prefill 初始状态非有限值掩码）、`#1906`（sliced FusedSDPA 全掩码块 NaN）、**`#1931`（Gaudi2 专属：FP8 KV decode softmax sum 修复）**、`#1948`（CPU 构建 RoPE 表不可复现）、`#2019`（compact GDN prefix caching 布局浪费）、`#2061`（spec decode drafts & seeded sampling）、`#2064`（KV 释放 / encoder cache / M-RoPE delta）。
  - **开放 PR 必搬补丁**：**`#2063`（始终向 `mixture_of_experts` 传 `total_experts` 令固件丢弃空专家尾块——单卡 256 专家命脉！）**、`#1879`（GDN padded batch 真实 decode 计数修复）、`#1829` 中的 `_effective_moe_block_size`。
  - **运行时硬约束**：严禁关闭 `VLLM_GDN_COMPUTE_FP32`（`#1859` 证实 GDN 用 BF16 计算会静默损坏输出）；`features.py` 将 `qwen4_moe` / `qwen4_moe_text` 加入 `flatten_input`；长上下文开启 `VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`（防 `FusedSDPA` bias 单平面达到 `2^31 B` 时 int32 偏移回绕静默出 NaN）。

---

## 2. `Qwen/Qwen4-35B-A3B` 精确解剖与 Gaudi2 物理 Roofline 建模

数据全部核验自 `Qwen/Qwen4-35B-A3B` 与 `Qwen/Qwen4-35B-A3B-FP8` 实采 `config.json`、`model.safetensors.index.json` 及已合入主线的 `vllm#71659`（commit `937ab3837e`）。

### 2.1 全组件精确参数与体积账本（与 HF 索引误差 `< 0.05%`）

| 组件 | 精确结构（`config.json` + 权重索引） | 参数量 (B) | 原版 BF16 (GiB) | 官方 FP8 (GiB) | Gaudi2 适配要点 |
|---|---|---:|---:|---:|---|
| **Embed + LM Head** | `vocab=248320, H=2048`, `tie=false` | `1.017` | `1.89` | `1.89` (BF16) | `lm_head` 单步仅 `1.02 GB`（仅为 Qwen3.5-9B `H=4096` 的一半） |
| **GDN 线性注意力（30L）** | `16 QK / 32 V`, `hd=128`, `conv=4`, `FP32 state`, `gqa_interleaved=False` | `1.012` | `1.88` | `1.88` (BF16) | **与本仓库 `Qwen3.5-9B` `gdn_recurrence.c` 维度 100% 同构**（`16QK/32V/128/conv4`）！每请求状态仅 `60 MiB` |
| **QSA + Indexer（10L）** | `16Q / 2KV` (GQA 8:1), `hd=256`, `RoPE=64` (交错 MRoPE `[11,11,10]`, `θ=10M`), `sigmoid` gate；Indexer MQA `4Q/1K, hd=128, ratio=4, budget=2048` (`512 blocks`) | `0.286` | `0.53` | `0.53` (BF16) | `hd=256 / RoPE=64` 与本仓库 `qk_norm_rope.c` 同构；输出门控与 `sig_mul_quant.c` 同构；**原生 1M 上下文仅扫描压缩索引，单步注意力长度硬封顶 `2048+3`** |
| **MoE 路由专家（40L）** | `256` 专家, `top-8`, `I=512`, `SiLU` 门控；**双权重格式**：BF16 为堆叠 3D `gate_up_proj`/`down_proj`（80 张量），FP8 为分立 2D（61,440 张量，`[128,128]` block-FP8） | **`32.212`** | **`60.00`** | **`30.00` (FP8)** | 占主干权重 **90.8%**！`512` 与 `2048` 均 128 对齐；必须用 **低 BS Gathered MoE + `total_experts=256`**（FP8 时必开 `VLLM_HPU_FORCE_CHANNEL_FP8=1`） |
| **MoE Shared + Router（40L）** | `1` 共享专家（`I=512` + `shared_expert_gate`）+ `256×2048` router | `0.147` | `0.27` | `0.27` (BF16) | 保留 BF16，单卡 TP=1 可紧凑编译 |
| **HyperConnection（81×）** | `hc_count=4`, `hc_lowrank=256`（`40×2` 层内 + `1` 全局 mixer），`hc_per_branch_norm=True`（Grouped GemmaRMSNorm） | `0.343` | `0.64` | `0.64` (BF16) | 每步 81 次 `8192→256→8192`；上游采用延迟 `combine_and_mix` 融合，后期适合写 0-VLM `hc_combine_norm.c` |
| **PLE 投影与短卷积（Layer 1）** | `key_proj (8192×2048)`, `value_proj (2048×2048)`, `conv1d (8192, k=4, d=3)`, 3× 组 Norm | `0.021` | `0.04` | `0.04` (BF16) | 挂于 `layers[1]`（`ple_layer_ids=[2]` 为 1-indexed），上游在 Layer 0 执行前即启动 `_start_layer_ple_prefetch` 与 Layer 0 异步重叠 |
| **Vision Encoder（27L）** | `h=1152, inter=4304, 16H, patch=16, merge=2, t_patch=2, out=2048`, **`deepstack=[]`** | `0.446` | `0.83` | `0.83` (BF16) | 无 DeepStack；与 `32d3c526` 已提速 `2.56×` 的 `Qwen35VisionModel` 结构完全一致 |
| **MTP 投机头（1L）** | **实采权重确认**：`mtp.layers.0` 是 **1 层完整 QSA（含 `self_attn.indexer.*`）+ 256 专家 MoE + HC + 双流 `fc_embedding/fc_hidden`（Scheme A）**，复用主词表 | `0.884` | **`1.65`** | **`0.90`**（路由 FP8） | 不重复存词表，仅增 `1.65 GiB` (BF16) / `0.90 GiB` (FP8)，性价比极高 |
| **PLE N-gram 表（Layer 1）** | `ngram_size=3`（2-gram + 3-gram）× `8 heads` = **16 heads**, `head_dim=128`, `10M/head`（`~160M` 行，128 分片 + `ngram_heads_offsets/vocab_sizes`） | **`20.480`** | **`38.15`** | **`19.07` (FP8)** | 单 token 仅查 16 行（BF16 `4 KB` / FP8 `2 KB`）；**注意官方 FP8 表是 OCP E4M3FN (`max=448`)，放 HBM 前必在 CPU 端重缩放至 `≤224`，放 Host RAM 则直接 CPU 查 256 项 LUT 无损还原 BF16** |
| **总计（全量含 PLE+MTP）** | 实采 HF `index.json`: BF16 `105.84 GiB` / FP8 `56.03 GiB` | `56.848` | `105.89` | `56.06` | 主干（不含 PLE/MTP）：BF16 **`66.09 GiB`** / 官方 FP8 **`36.09 GiB`** |

### 2.2 单卡 96 GiB HBM + 96 GiB Host RAM 全谱系部署形态矩阵

单请求 **128K 上下文** 的混合缓存极省显存：
- **30 层 GDN 固定态**：`30 × (32 × 128 × 128 × 4B + conv)` ≈ **`61 MiB`**（常数，与长度无关）；
- **10 层 QSA BF16 KV**：`10 × 128K × (2 × 256 × 2 × 2B)` = **`2.50 GiB`**；
- **10 层 QSA 压缩索引 Key**：`10 × (128K/4) × (1 × 128 × 2B)` = **`80 MiB`**；
- **合计**：单请求 **128K 上下文仅需 `~2.64 GiB`**（**原生 1M 上下文仅 `~20.7 GiB`！**）。

在 **`96 GiB HBM + 96 GiB Host RAM（可用 ~92 GiB）`** 条件下，4 套合法形态按场景清晰分工：

| 部署方案 | HBM 权重 (不含/含 MTP) | 可用 HBM 缓存余量 | Host RAM 常驻（余量） | 32K Prefill PLE 耗时 | 定位与推荐阶段 |
|---|---:|---:|---:|---:|---|
| **⭐ 方案 1（Phase 1–3 首选无损主力）：原版 BF16 主干 HBM + BF16 PLE Host Pinned RAM** | **`66.09 / 67.74 GiB`** | **`~19–22 GiB`**（单路 `512K–768K` 或 `6–8` 路 `128K` / `25+` 路 `32K`） | `38.15 GiB`（**剩余 `~54 GiB`，充裕安全**） | `~35–55 ms`（32 核查表 + PCIe4 H2D，Decode 与 Layer 0 重叠后 `<0.2 ms`） | **⭐ 最快无损落地 + 低并发生产主力**：零量化损、免离线转换，且 `BS=1` 带宽下界与官方 FP8 仅差 8% |
| **⭐ 方案 2A（Phase 4 高并发 / 1M 上下文首选）：Gaudi2 FP8 主干 + 安全 FP8 PLE 全常驻 HBM** | **`55.16 / 56.06 GiB`** | **`~31–33 GiB`**（直接装下 **单路原生 1M 上下文** 或 **10–12 路 128K**！） | **`0 GiB`**（`~92 GiB` 全闲置） | **`< 1 ms`**（2.45 TB/s HBM 查表） | **⭐ 兼顾超长 Prefill、1M 上下文与高并发吞吐（`+43%..+55%`）的最均衡 FP8 形态** |
| **⭐ 方案 2B（Phase 4 极限显存并发档）：Gaudi2 FP8 主干 HBM + OCP FP8 PLE Host Pinned RAM** | **`36.09 / 36.99 GiB`** | **`~50–52 GiB`**（**16–18 路 128K** 或超大并发/多帧长视频） | `19.07 GiB`（剩余 `~73 GiB`） | `~25–30 ms`（且 CPU 侧直接 256 项 OCP LUT 解码，**PLE 零 `448→224` 缩放损**） | **高并发多路超长上下文与多帧视频终极扩容档位** |
| **🔬 方案 3（Phase 4 极限单路低延迟探索）：全主干 Gaudi2 FP8（含 GDN/QSA/Shared/LMHead）+ FP8 PLE + MTP** | **`~52.2 GiB`**（PLE HBM） / `~33.1 GiB`（PLE RAM） | **`~35–55 GiB`** | `0` 或 `19.07 GiB` | `< 1 ms` / `~28 ms` | **专攻 `BS=1..4` 极致单路吐字速度**（突破 BF16 Dense 80% 流量墙，叠 MTP 冲 `300–450 tok/s`） |
| *（备选开关：`VLLM_QWEN4_PLE_MODE=disk`）* | 同方案 1/2B | 同方案 1/2B | `0 GiB` 锁定 | 冷盘慢，仅作极低内存降级兜底 | 96 GiB RAM 下默认关闭，保留开关防极端主机资源受限场景 |

### 2.3 Gaudi2 带宽 Roofline 建模（`BS = 1..64`）——定量指导优化优先级

每步 Decode 必读的 **Dense 非路由权重 = `2.317 B` 参数 = `4.63 GB` (BF16)**（`GDN 2.02 GB` + `lm_head 1.02 GB` + `HC 0.69 GB` + `QSA 0.57 GB` + `Shared+Router 0.29 GB` + `PLE proj 0.04 GB`）；256 选 8 路由专家的期望激活并集为 $E_{\text{eff}}(B) = 256 \times \bigl(1 - (248/256)^B\bigr)$（每专家 × 40 层 = `0.252 GB` BF16 / `0.126 GB` FP8），叠加每请求状态读/写（30L GDN FP32 态读写 `0.120 GB` + 10L QSA 稀疏 KV 读 `0.041 GB` = `0.161 GB/req`）：

| 并发 `BS` | 期望命中专家数 / 256 | 方案 1 BF16 流量 (GB/步) | 方案 2 官方 FP8 流量 (GB/步) | 方案 3 全主干 FP8 流量 (GB/步) | BF16 带宽下界 (`1.90 TB/s`) | 官方 FP8 带宽下界 (`1.75 TB/s`) | 全主干 FP8 下界 (`1.65 TB/s`) | 关键工程决策 |
|---:|---:|---:|---:|---:|---|---|---|--|
| **1** | `8.0` | `6.81` | `5.80` | **`3.97`** | `3.58 ms` (`279 t/s`) | `3.32 ms` (`302 t/s`, **+8%**) | **`2.41 ms` (`415 t/s`, +49%)** | **`BS=1` 时 BF16 Dense 占 80%！** 因此 Phase 1–3 用方案 1 无损 BF16 在单路上几乎不亏；单路提速主抓手是 **低 BS Gathered MoE + 30L GDN TPC-C + 1L MTP**（以及可选方案 3） |
| **4** | `30.5` | `12.96` | `9.12` | **`7.29`** | `6.82 ms` (`586 agg`) | `5.21 ms` (`768 agg`, **+31%**) | `4.42 ms` (`905 agg`) | 专家并集权重开始占大头，FP8 MoE 红利显性化 |
| **8** | `57.4` | `20.37` | `13.15` | **`11.32`** | `10.72 ms` (`746 agg`) | `7.51 ms` (`1,065 agg`, **+43%**) | `6.86 ms` (`1,166 agg`) | 方案 2 相对方案 1 提速 **+43%** |
| **16** | `102.0` | `32.87` | `20.04` | **`18.21`** | `17.30 ms` (`925 agg`) | `11.45 ms` (`1,397 agg`, **+51%**) | `11.04 ms` (`1,449 agg`) | 命中 >40% 专家，自动切回带 `total_experts=256` 的融合 `mixture_of_experts` |
| **32** | `163.3` | `50.89` | `30.34` | **`28.51`** | `26.78 ms` (`1,195 agg`) | `17.33 ms` (`1,846 agg`, **+55%**) | `17.28 ms` (`1,852 agg`) | 高并发下 Dense 占比 `<15%`，方案 2 达到吞吐与精度最优平衡 |
| **64** | `222.4` | `70.92` | `42.93` | **`41.10`** | `37.32 ms` (`1,715 agg`) | `24.53 ms` (`2,609 agg`, **+52%**) | `24.91 ms` (`2,569 agg`) | 87% 专家激活，彻底由 MoE 权重带宽主导 |

---

## 3. 源码级差距审计：`vllm#71659`、`vllm-gaudi#1829` 与 8 大致命陷阱

经实读已合入主线的 `vllm#71659`（`937ab3837e`）、开放 PR `vllm-gaudi#1829`（`f7c3d885`，2,440 行）、`vllm-gaudi v0.30.0` 源码与 `#1843`/`#1991`/`#2063`，以下 **8 处源码级陷阱必须在设计阶段彻底规避，绝不可照搬 `#1829`**：

| # | 陷阱类别 | 源码实证位置 | 在单卡 Gaudi2 上的后果 | 根治方案 |
|---:|---|---|---|---|
| **1** | **256 专家缺 `total_experts` 致空专家尾块空转** | `vllm_gaudi/extension/ops.py` `_get_extra_kwargs`（对比 PR `#2063`） | `v0.30.0` 未设 `VLLM_MOE_CHUNK` 时不传 `total_experts=256`，Synapse 编译器假设 256 专家全命中，`BS=1` 时 **248 个空专家跑空转等待与同步** | Cherry-pick **`#2063`** 始终传入 `total_experts=256`，并按 `BS` 区间实测调优 `VLLM_MOE_CHUNK` / `VLLM_MOE_TOKEN_BOUNDARY` |
| **2** | **低并发 MoE 缺 BF16 Gather 路径 & FP8 Gather 的 FP32 DOWN 4× 退化** | `vllm_gaudi/ops/hpu_moe_combine.py` `gather_silu_fp8_moe` | ① 目前 `VLLM_HPU_MOE_GATHER=1` **完全不支持 BF16**；② 其 FP8 路径虽在 `BS=1..8` 仅 gather `min(256, BS*8)` 个专家，但 DOWN 投影把 `w2` 反量化到 **FP32 做 `bmm`**（Gaudi2 上 FP32 MME 慢 4×、流量 4×！） | **Phase 2 实现 `gather_silu_bf16_moe`**（静态 gather `g=min(256, BS*8)` → 1 次宽 BF16 `mm` + SiLU*mul + BF16 `bmm` → FP32 加权归约）；**Phase 4C 改造 `gather_silu_fp8_moe`** 将 DOWN 改为 BF16/FP8 `bmm`（仅归约 FP32）；按拐点（约 `BS≤8` vs `BS≥16`）自动切换 |
| **3** | **Block-FP8 MoE 默认每步在线反量化 256 专家（启用 FP8 时）** | `vllm_gaudi/extension/ops.py` `VllmMixtureOfExpertsOpFP8.forward` | 默认 `VLLM_HPU_FORCE_CHANNEL_FP8=0` 时，每层对 `0..255` 专家逐个 `get_dequant_weight()`，每步把 `30 GiB` 膨胀成 `60 GiB` BF16 → **直接 OOM 且慢 10×** | Phase 4C 启用 FP8 时强制 **`VLLM_HPU_FORCE_CHANNEL_FP8=1`** 走原生 `VllmMixtureOfExpertsOpFP8PerChannel`；更优做法是离线从原版 BF16 经 FP32 **直转** Gaudi2 Per-Channel E4M3（`≤224`），消除 `BF16→block-FP8→dequant→channel-FP8` 双重舍入！ |
| **4** | **`#1829` FP8 PLE 表在 Gaudi2 上直出 NaN（启用 FP8 HBM PLE 时）** | `#1829` `HpuQwen4ExpNGramEmbedding.copy_shard_` | `gaudi_weight_wrapper` 只包裹标准 Linear/MoE；`#1829` 直接把 OCP E4M3FN (`max=448`) PLE 表按 raw `uint8` 拷入 HPU 再 `.view(float8_e4m3fn)`，**Gaudi2 遇到 `0x78..0x7F`/`0xF8..0xFF` 必炸 NaN** | 方案 1（BF16 Host RAM）天然免疫；方案 2B（FP8 Host RAM）在 CPU 用 256 项 OCP LUT 解码成 BF16 天然免疫；方案 2A（FP8 HBM）必须在 CPU 端重缩放至 `≤224`（`×0.5`、`scale × 2.0`）并逐字节验零 `0x78..0x7F`/`0xF8..0xFF` |
| **5** | **`#1829` QSA Attention 用 FP32 双 `einsum` + $O(N^2)$ `block_groups` 扫描** | `#1829` `hpu_qsa_sparse_paged_attention` L880–940 | ① 全 FP32 `einsum` 在 Gaudi2 上比 BF16 MME `FusedSDPA` 慢 `3.5–4.2×`；② `r_of_entry.unsqueeze(1) == r_of_entry.unsqueeze(0)` 是 $O(N_{\text{blocks}}^2)$ 矩阵（128K/多并发爆内存）；③ 拒绝 `VLLM_CONTIGUOUS_PA` | 直接从 HPU runner 透传 `[num_reqs, max_blocks]` `block_table` 彻底消灭 $O(N^2)$ 扫描；gather 出的 `[T, K_sel≤2051, 2, 256]` 对齐 128 倍数（`2048` / `2176`）喂给 **原生 BF16 MME `FusedSDPA("fp32", False)` + 显式有效掩码**（禁用有 bug 的 `valid_seq_len`），预计单层从 `~96 ms` 压至 `< 0.5 ms`！ |
| **6** | **QSA Indexer 长上下文截断/Synapse 致命错（`#1991`）与编译崩溃（`#1843`）** | `#1991` / `#1843` `HpuQSAIndexer._select_blocks` | 截断在 512 组致 `>2K` 失明；放大 `einsum` + 2D 高级索引 `merged_idx[row_ix, top.indices]` 触发 **Synapse 设备致命错误（需重启卡）**；动态编译 `Reshape` 报 `tensor_shape_kernels.cpp:544`；`.item()` 导致具体图回放读脏 padding 出 NaN | 彻底淘汰 `einsum` 与 2D 高级索引！改用 **按请求连续存放 BF16 压缩索引 `[slots, max_groups, 128]`**（128K 仅 8 MB/层）+ **分块 BF16 MME `bmm`**（`chunk=4096`）+ **1D `torch.gather` 迭代 Top-512**（Phase 2），并在 Phase 4A 升级为我们已验证的 **3 段 0-spill TPC-C `topk_s1..s3` 核**（支持 262K 组一次性精确出 Top-512）；全路径禁用 `.item()` 宿主整数特化 |
| **7** | **模型配置/权重双格式/GDN 头数/MTP 差异** | `Qwen4-35B-A3B` `config.json` & `index.json` vs `#1829` | ① `architectures=["Qwen4MoeForConditionalGeneration"]`, `model_type="qwen4_moe"`, `layer_types` 用 `full_attention`；② GDN 为 **`32V/16QK`**（非 `#1829` 的 `48V/16QK`）；③ BF16 专家权重为堆叠 3D，FP8 为分立 2D；④ PLE 含 `ngram_heads_offsets/vocab_sizes`；⑤ `mtp.layers.0` 含 **QSA Indexer + 256E MoE + 双流 Scheme A** | 在 `vllm_gaudi/models/qwen4_moe.py` 完整适配 `qwen4_moe` 配置/OOT 注册、动态按 `linear_num_value_heads / linear_num_key_heads` 算 GDN 分组、双格式 MoE `load_weights`、直接复用 `vllm#71659` 的 Python tokenizer / `qwen4` reasoning & tool parser |
| **8** | **Habana 编译与运行时已知雷区** | [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) · [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md) | 40 层单片大图调度退化、RoPE 切片 `.clone()` 触发 55s 重编译、自定义 TPC 破坏 MME↔TPC SRAM 捆绑、客户端断连 `SIGPIPE` 触发假 `synStatus 31`、`uv` 覆盖 Habana PyTorch | 4 层同构 10 模块区域编译；RoPE 切片 `clone(memory_format=torch.contiguous_format)`；`PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`；服务端强制 `SIGPIPE=SIG_IGN`；`uv.toml` 排除 `torch/triton/xformers`；任何自定义 TPC 均须过**完整编译态子图 + BMON** 净收益门禁 |

---

## 4. 分阶段工程落地计划（Phase 0 → Phase 4）

> **通用测量与验收纪律**（继承自 [MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md)）：单卡任务严格串行占卡（跑独立实验前先停线上 8189 ComfyUI 服务并确认设备释放）；每个 Phase 必须依次通过 **① 数值正确性门控（对 CPU/BF16 参考真值）→ ② 128K+ 长上下文反截断针测 → ③ 真实 32 端口 AXI BMON + 时间线拆解**；所有自定义优化与 TPC-C 核均配环境变量开关支持无损回退。

### Phase 0：硬件核验、独立环境底座与插件分支搭建（1–2 天）

- **目标**：确认主机内存修复到位，在服务器建立完全独立于 `ComfyUI-Gaudi`（8189）的 `vllm-hpu` 运行环境与自有 `vllm-gaudi` 插件分支。
- **核心任务**：
  1. **前置硬件门禁核验**：确认主机内存修复后 `free -h` 显示总内存 `~96 GiB`（可用 `≥ 90 GiB`）、双通道正常、PCIe Gen4 x16 与 `hl-smi` 96 GiB HL-225 状态健康。
  2. **构建隔离虚拟环境**：基于 `/opt/gaudi-install/venv-1.24.2-481-ubuntu2204`（Habana `1.24.2` + PyTorch `2.13.0a0`）创建独立 `.venv` + `.pth`，配套 **`uv.toml`**（`exclude-dependencies = ["torch", "torchvision", "torchaudio", "triton", "xformers"]`）防止破坏厂商 PyTorch；安装固定基线 **`vLLM v0.30.0`**（commit `ced6857afa`）与可编辑安装的 **`vllm-gaudi v0.30.0`** 自有分支。
  3. **精准 cherry-pick 10 项补丁**：合入 `#1890, #1895, #1906, #1931, #1948, #2019, #2061, #2064, #2063, #1879` 及 `#1829` 的 `_effective_moe_block_size`；API Server 入口显式恢复 `signal.signal(signal.SIGPIPE, signal.SIG_IGN)`；在 `features.py` 将 `qwen4_moe` / `qwen4_moe_text` 加入 `flatten_input`。
  4. **低侵入引入 `qwen4` 配置/分词/解析器**：从已合入的 `vllm#71659` 移植轻量 `Qwen4MoeConfig` 适配（`qwen4_moe* → qwen4_exp*` 字段映射）、Python 版 `qwen4` renderer/tokenizer 与 `qwen4` reasoning/tool parser，**不强升 `transformers 5.26.0.dev0`** 避免污染 `v0.30.0` 依赖树。
  5. **下载原版 BF16 权重**：按共享模型存储规则优先使用服务器已有 `HF_ENDPOINT` / `HF_TOKEN` 下载 **`Qwen/Qwen4-35B-A3B`**（`105.84 GiB`，磁盘余 `1.1 TB` 充足）；私有目录记录于本地忽略 env 文件，不入库。
- **退出门槛**：主机内存确认 `~96 GiB`；单卡 Gaudi2 用该环境能无报错拉起已有参考模型（如 `Qwen3-VL-8B` 或 `Qwen3.5-9B`），确认 `PT_HPU_LAZY_MODE=0`、`GC_KERNEL_PATH`、区域编译与 `mixture_of_experts` 全通。

---

### Phase 1：方案 1（原版 BF16 主干 HBM + BF16 PLE Host Pinned RAM）无损 Eager 跑通（3–4 天）

- **目标**：一步到位以 **方案 1（原版 BF16 主干 `66.09 GiB` 常驻 HBM + BF16 PLE `38.15 GiB` 常驻 Host Pinned RAM）** 在 `--enforce-eager` 下跑通 `Qwen4-35B-A3B` 纯文本推理，并锁定黄金无损精度真值。
- **核心任务**：
  1. **实现 `vllm_gaudi/models/qwen4_moe.py`（OOT 注册 `Qwen4MoeForConditionalGeneration`）**：
     - 参考 `#1829` 与 `vllm#71659`，但**从第一天就彻底清理历史包袱**：① `load_weights` 同时兼容 BF16 堆叠 3D 专家与 FP8 分立 2D 专家，支持加载 `ngram_heads_offsets/vocab_sizes`；② GDN 适配 `32V/16QK/128` 复用 `HPUGatedDeltaNetAttention`（强制 `VLLM_GDN_COMPUTE_FP32=1`、`PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`）；③ HyperConnection 对齐 `vllm#71659` 精确舍入边界与延迟 `combine_and_mix` 接口；Phase 1 暂跳过 `mtp.*` 与 `model.visual.*`。
  2. **实现 3 档可切换 PLE 存储后端（`VLLM_QWEN4_PLE_MODE=cpu|hbm|disk`，BF16 默认 `cpu`）**：
     - **`cpu`（方案 1 / 2B）**：权重加载阶段直接将 128 个 `ngram_embedding.shard_*.weight` 装入 **Host Pinned RAM**（BF16 `38.15 GiB` / FP8 `19.07 GiB`，绝不进入 HPU 显存分配流程）；CPU 32 核多线程 `index_select` 查表聚合（若为 OCP FP8 则查 256 项 LUT 无损转 BF16），仅将 `[T, 2048]` BF16 结果（`4 KB/tok`）非阻塞 H2D 送入 HPU 接续 `ple.conv1d` 与 `kv_proj`；
     - **`hbm`（供 Phase 4C 方案 2A）** 与 **`disk`（移植上游 `os.preadv` 低内存兜底）** 同步预留接口。
  3. **QSA 基础正确性重写（避免 `#1829` 的 FP32 与 $O(N^2)$ 灾难）**：
     - 彻底移除 `block_groups` $O(N^2)$ occurrence scan，直接从 runner 透传 `block_table`；
     - Gather 稀疏 KV 后直接走 **原生 BF16 `FusedSDPA("fp32", False)` + 显式有效掩码**（先在 `≤ 4K` 上下文与 CPU 参考实现逐层对齐），并内置 `#1843` 非有限 logits 诊断守卫。
- **退出门槛**：
  - 单卡 96 GiB HBM + 96 GiB Host RAM 零 OOM 拉起：HBM 权重稳态 `~66.1 GiB`（剩余 `~20–22 GiB` 可用缓存），Host 剩余可用内存 `≥ 45 GiB`；
  - 短/中提示词（64 / 512 / 2048 tok）与 CPU 参考实现逐层误差对齐（`min_cos ≥ 0.999`，贪婪前 32 tok 精确一致），生成流畅无乱码与 NaN；
  - OpenAI `/v1/chat/completions` 跑通流式输出、`reasoning_effort` (`off/low/high/xhigh`)、`preserve_thinking` 与基础 `tool_calls`。

---

### Phase 2：原版 BF16 生产化——QSA 128K–512K+ 根治、双模 256E MoE 与模块化区域编译（5–7 天）

- **目标**：保持无损 **方案 1（BF16 主干 + Host RAM PLE）**，彻底消灭 `#1991` 与 `#1843`，把长上下文拉通至 `128K–512K+`，解锁 4 层同构模块化区域编译与低/高并发双模 MoE，达到可直接投产的 BF16 稳态性能。
- **核心任务**：
  1. **根治 QSA 长上下文索引扫描（彻底终结 `#1991`）**：
     - **连续请求级压缩索引缓存**：为 10 层 QSA 分配 `[num_slots, max_groups, 128]` BF16 连续压缩 Key 缓存（单请求 128K 仅 `8 MB/层`、512K 仅 `32 MB/层`），避免跨请求碎片化 gather；
     - **纯 HPU 安全分块 MME 扫描 + 1D 归约**：以固定块宽 `chunk = 4096` 组（`16K` token）循环执行 **BF16 MME `torch.bmm`**（`[B, 4, 128] × [B, 128, 4096]`，绝不用触发 `#1843` Reshape 报错的 `einsum`）→ `relu().sum(dim=1)` → 显式 `col >= visible` 掩码 `-inf` → 维护 `best_val/best_idx [B, 512]` 用 **`torch.gather(..., dim=1)`**（严禁未下沉的 2D 高级索引 `merged_idx[row_ix, top.indices]`！），线性扩展至 `65,536` 组（256K）乃至 `131,072+` 组（512K+）零截断、零 Synapse 设备致命错；
     - **QSA 稀疏 Attention 128 对齐 + `FusedSDPA`**：选中 `512` 组展开为 `2048` 历史 token + 最多 `3` 个当前未满组尾 token，统一 pad 至 `2176`（`17 × 128`，避开非 128 对齐 MME 写放大）走 **`FusedSDPA("fp32", False)`**；Prefill 开启 `VLLM_HPU_FSDPA_Q_TILE_ENABLE=1` 防 `2^31 B` bias 平面 int32 溢出 NaN。
  2. **256 专家 BF16 MoE 全并发区间调优**：
     - **低并发路径（`BS ≤ 8`）**：在 `vllm_gaudi/ops/hpu_moe_combine.py` 新增 **`gather_silu_bf16_moe`**——静态 gather `g = min(256, BS*8)` 个活跃专家（`BS=1` 仅读 `8/256` 专家），执行 1 次宽 BF16 `mm` (`w13`) + `silu(gate)*up` + BF16 `bmm` (`w2`) + FP32 加权归约，彻底甩掉 248 个空专家的调度负担；
     - **中高并发路径（`BS ≥ 16`）**：验证已 cherry-pick 的 `#2063`（`total_experts=256`）在 `BS=16/32/64` 与 Prefill 下的 `VLLM_MOE_CHUNK` / `VLLM_MOE_TOKEN_BOUNDARY` 最优梯度，实测确定低/高并发自动切换拐点。
  3. **解锁模块化区域编译 + PLE CPU 异步预取重叠（绕过 `#1843` + 规避 55s 冷编译）**：
     - 全模型清零 `.item()` 宿主整数切片特化（改用 0-dim 设备张量 + `torch.where` 固定网格，参考 `#1843 §1`）；
     - 遵循 [TEXT_DECODE_MTP.md](../comfyui-hpu/optimization/TEXT_DECODE_MTP.md) 的 6 模块经验：**严禁 40 层单片大图编译**，采用 **4 层一组的 10 模块结构**（每组恰好是 `3×GDN + 1×QSA + 4×MoE + 8×HC` 同构单元！），压低冷编译耗时并避免 Habana 1.24.2 大图调度退化；
     - QSA Indexer 若在 `VLLM_T_COMPILE_DYNAMIC_SHAPES=1` 下仍触发 `Reshape` 符号 bug，将其封装在独立 `@torch._dynamo.disable` 或静态 `DS=0` 分桶子图内（RoPE 切片用 `clone(memory_format=torch.contiguous_format)` 且不在禁用边界前残留视图，根治 `hpu::batch_as_strided` 与 55s 重编译）；
     - **Layer 0 ↔ Layer 1 PLE 流水重叠**：利用 HPU 异步执行队列与上游 `_start_layer_ple_prefetch` 时机，在 Layer 0 执行期间由 CPU 后台线程并行完成 Layer 1 PLE 查表与异步 H2D 拷贝，将 Decode 侧 PLE 外露耗时压至 **`< 0.2 ms/步`**。
- **退出门槛**：
  - **长上下文反截断门禁（Needle-in-a-Haystack / Passkey）**：在 **`4K / 16K / 32K / 64K / 128K / 256K`**（并验证 `512K` 可用边界）的首/中/尾位置实现 **100% 召回**，零 Synapse 设备错、零 NaN；
  - **精度与性能门禁**：与 Phase 1 Eager 真值保持无损对齐（贪婪前 32 tok 与 GSM8K 无退化）；32 端口 AXI BMON 零异常 HBM 溢写，目标达 **`BS=1 ~95–140 tok/s`**、**`BS=16..32 ~550–900+ agg tok/s`**，切换 prompt 长度无 50s 级重编译悬崖。

---

### Phase 3：原生多模态 Vision Encoder + 完整 Agent 服务化验收（2–3 天）

- **目标**：在无损 **方案 1（BF16 主干 + Host RAM PLE）** 上打通图像与视频三模态、混合 Prefix Caching 与高并发长稳服务，完成生产可用验收。
- **核心任务**：
  1. **无缝接入 `qwen4_moe_vision`（`~0.83 GiB` BF16，无 DeepStack）**：
     - 结构（27L, `h=1152, inter=4304, 16H, patch=16, merge=2`）与本仓库 `32d3c526` 已提速 `2.56×` 的 `Qwen35VisionModel` 一致；直接平移 **零同步 `fast_pos_embed_interpolate` + CPU 预计算 `lengths`（消灭 27× `.tolist()`）+ 原生 RoPE + `FusedSDPA` + `vllm-gaudi` 视觉分桶**；
     - 启用 `#2064` 的 M-RoPE delta 与 encoder cache 修复，并配置合理的 `mm_processor_kwargs.max_pixels` / 视频帧数上限防瞬时激活 OOM。
  2. **多轮 Agent 协议与混合 Prefix Caching 全联调**：
     - 联调 Compact GDN Prefix Caching + QSA KV Prefix Caching + PLE `ngram_history` / `conv_state` 槽位一致性（防多轮跨请求串话）；
     - 完整验证 `reasoning_effort` (`xhigh/high/low/off`)、`preserve_thinking`、`tool_calls`、结构化输出与多模态混排对话。
  3. **长稳压测与故障注入**：
     - 混合短/长上下文（`512 ↔ 128K`）并发切换压测、客户端中途强制断连（验 `SIGPIPE=SIG_IGN` 防护）、多图/视频+文本混跑（验零显存泄漏、零 NaN、零重编译告警）。
- **退出门槛**：单卡 96 GiB HBM + 96 GiB RAM 上原版无损 BF16 实现文本/图像/视频三模态 + 128K–512K 长上下文 + Agent Tool-Calling 全通，长稳压测 0 崩溃、0 NaN、0 显存泄漏。

---

### Phase 4：压榨 Gaudi2 物理极限——TPC-C 算子注入、1L MTP 投机与 Gaudi2 FP8 全谱系扩展（6–10 天）

> **先测量后动手**：对 Phase 2/3 稳态运行采集 **32 端口 AXI BMON + 原生设备时间线**，拆出 `MME / TPC / EDMA / Host 空档` 四段占比，按实测热点依次推进；每枚 TPC-C 核严守 [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) 铁律（**0-LUT 解锁 80 KiB VLM、禁 `-vlm 80`、`tpc-clang -S` 核查 `st_l_v=0`、绝不破坏 MME↔TPC SRAM 捆绑、必须以完整编译态子图 A/B + BMON 验收**）。

#### Phase 4A：复用 & 定制 Gaudi2 TPC-C 算子套件（BF16 与 FP8 通用收益）

| 优先级 | 目标热点 | 复用自 `ComfyUI-Gaudi` 29 核资产 | 面向 `Qwen4-35B-A3B` 的改造要点 | 预期收益 |
|---|---|---|---|---|
| **T1** | **30 层 GDN 核心递推**（`16QK/32V, hd=128, conv=4, FP32`） | **`gdn_recurrence.c`**（`33.5–42.5 µs/L`，4×16 打包 FP32 乒乓态，对 FP64 `out_rrmse=1.77e-7`）+ **`gdn_conv_silu.c`**（`4.3–6.6 µs/L`） | **维度 100% 同构！** 扩展支持 `vllm-gaudi` 变 batch 槽位索引 `ssm_state_indices[B]`（同时合并 `in_proj_a + in_proj_b` 为单个 BF16 Linear），以 `hpu_custom_op_pt2` 接入 `HPUGatedDeltaNetAttention` | 30 层 GDN 核心压至 **`~1.1–1.3 ms/步`**（较 PyTorch 递推直省 **`~3–6 ms/tok`**，且全 FP32 精度无损） |
| **T2** | **10 层 QSA Indexer 分块精确 Top-512**（`32K–262K` 组） | **`topk_s1_bmax / s2_blocks / s3_extract.c`**（0 spill，已验证支持 `248,320` 宽精确 Top-K） | 接在分块 BF16 MME `Q@K_comp^T` 之后，融合 `relu + 4-head sum + visible mask` 与 3 段精确分块提取 `Top-512` 块 ID（零 2D gather、零迭代拼接） | 128K–1M 长上下文下 10 层 Indexer 总计压至 **`< 1–2 ms/步`**，彻底根治长上下文退化 |
| **T3** | **10 层 QSA QK-Norm+RoPE64 & Sigmoid Gate** | **`qk_norm_rope.c`**（原本即 `hd=256, partial-RoPE64`！）+ **`sig_mul_quant.c`**（`out * sigmoid(gate)`） | 适配 GQA `16Q/2KV` + 交错 MRoPE `[11,11,10]` + `pos_i32` 查表，支持纯 BF16（`store_norm=2` 风格）与可选 FP8 量化输出 | 10 层 QSA 前后处理再省 `~0.5–1.0 ms/步` |
| **T4** | **81 处 HyperConnection `combine_and_mix`**（按时间线占比决定） | 参考 `rmsnorm_quant.c` (`store_norm=2` 0-VLM 融合模式) | 若时间线证实 81 处 HC 占 TPC > 5%，编写 0-VLM **`hc_combine_norm.c`** 融合残差回注与 Grouped GemmaRMSNorm，省去 80 次 `[T, 8192]` HBM 往返；**严禁破坏与 `down_proj` 的 SRAM 捆绑** | 视时间线实测，若编译态净胜则合入，反慢则果断弃用 |
| **T5** | **无分支片上采样核** | **`topk_s1..s3` + `qwen3vl_sample_step.c` / `sample_tree_accept.c`** | 接入 `vllm-gaudi` 采样/拒绝采样路径，压缩采样与 MTP 校验步的 Host 同步空档 | 省 `~0.2–0.5 ms/步` |

#### Phase 4B：接入 1 层 MTP 投机解码（BF16 仅 `+1.65 GiB` / FP8 仅 `+0.90 GiB`，单路低并发倍增器）

- **架构对齐**：`Qwen4-35B-A3B` 的 `mtp.layers.0` 是 **1 层 QSA（带 Indexer）+ 256E MoE + HC + 双流 Scheme A（`fc_embedding + fc_hidden`，输出单流 `[T, 2048]` 进 `lm_head` + 多流 `[T, 8192]` 喂下一步 draft）**；方案 1 加载后总 HBM 仅 `67.74 GiB`，仍留 `~18–20 GiB` 缓存。
- **落地路径**：
  1. 在 `vllm_gaudi/v1/spec_decode/hpu_eagle.py`（已合入 `#2061`）扩展 `Qwen4MoeMTP` 适配器：正确传递双流 `hidden_states [T, 8192]`、维护 MTP 层自身的 1 层 QSA KV & 压缩索引槽位，并为 30 层 GDN 引入未接受 token 的状态回滚（`RecoverSSM` / 乒乓快照，参考本仓库 `gdn_recurrence.c` 已实现的**延迟提交 + 树校验状态提交机制**）；
  2. 启用 `K = 2..3` 步多步草稿投机，Verify 步一次处理 `K+1 = 3..4` 个 token，将 `4.63 GB` Dense 权重读量摊薄 `~2.2–2.8×`，目标将无损 BF16 单路推向 **`~200–320+ tok/s`**；
  3. **进阶选做（吸收 M4 经验）**：若多步 draft 中全词表 `lm_head`（`1.02 GB × K`）成为主要开销，按 [TEXT_DECODE_MTP.md](../comfyui-hpu/optimization/TEXT_DECODE_MTP.md) M4 思路引入 **32K–64K 高频词表 Draft Shortlist**（零改变目标验证分布）。

#### Phase 4C：Gaudi2 安全 FP8 扩展（方案 2A/2B 高并发 & 1M 上下文 + 可选方案 3 极限单路）

- **触发目标**：解锁 **高并发吞吐 `+43%..+55%`（`BS=8..64` 目标 `~900–2,000+ agg tok/s`）**、**单路原生 1M 上下文（方案 2A）**、**50+ GiB 超大显存缓存池（方案 2B）**，或进一步突破 `BS=1..4` Dense 带宽墙（方案 3）。
- **核心任务**：
  1. **离线高精度 Gaudi2 FP8 直转脚本 `scripts/convert_qwen4_gaudi2_fp8.py`**：
     - 直接从原版 **BF16 经 FP32 一次性量化** 256 个路由专家至 Gaudi2 Per-Channel E4M3 **`≤224`**（消除 `BF16→block-FP8→dequant→channel-FP8` 双重舍入，全部 809 项敏感层保 BF16），并同步产出可选的 Gaudi2 安全 FP8 PLE 表（`≤224`，逐字节断言零 `0x78..0x7F`/`0xF8..0xFF`）；
     - 配套启用 `VLLM_HPU_FORCE_CHANNEL_FP8=1` 走原生 `VllmMixtureOfExpertsOpFP8PerChannel`（彻底规避每步反量化 60 GiB BF16 的陷阱）。
  2. **修复 `hpu_moe_combine.py`（`VLLM_HPU_MOE_GATHER=1`）**：将 `gather_silu_fp8_moe` 的 DOWN 投影从 **FP32 `bmm`** 改为 **BF16 `bmm`（或动态 FP8 `fp8_gemm_v2`，经精度对比择优）**，仅在最终加权归约保 FP32，消除 4× 退化。
  3. **双形态上线（方案 2A & 2B）**：
     - **方案 2A（`VLLM_QWEN4_PLE_MODE=hbm`，`55.16 / 56.06 GiB` HBM）**：单卡原生 1M 上下文 + `< 1 ms` 32K–128K Prefill PLE；
     - **方案 2B（`VLLM_QWEN4_PLE_MODE=cpu`，`36.09 / 36.99 GiB` HBM + `19.07 GiB` Host RAM）**：释放 `50+ GiB` HBM 给 16–18 路 128K 或多帧长视频，且 CPU 直接 256 项 OCP LUT 解码 PLE 零缩放损。
  4. **（按需选做）方案 3 全主干 Gaudi2 FP8**：若需进一步把 `BS=1` 单路推向 **`~350–450 tok/s`**，沿用 `Qwen3.5-9B` / `Qwen3-VL-8B` 已验证安全边界量化 GDN `in_proj_qkv/z/out_proj`、QSA `q/k/v/o_proj`、Shared Expert 与 `lm_head`（**仅共享激活量化、绝不拼接小 `M` FP8 权重**，防 `synStatus 26` 与 `-37%` 退化；`norm / conv1d / router / in_proj_a/b / HC / Vision` 严格保留 BF16）。以 Phase 2 BF16 真值做 GSM8K 与长文回归（目标偏差 `≤ 1.5 pt`）。

> **Phase 4 实机落地结论（2026-12-05，详单见 [BENCHMARKS.md](BENCHMARKS.md)）**：
> - **已落地四支柱**：① 零断点静态图编译（`dynamic=False`：BF16 BS=1 `40.84 → 60.20 tok/s`）；② **Selective Gaudi2 FP8（`--scheme moe_lmhead`，`FP8_MAX=224.0`）**——实测全主干 FP8 因小矩阵动态量化 TPC 额外开销慢 `10–13 ms/步`，选择性量化 256E MoE + `lm_head` 既释放 `30.36 GiB` HBM（KV 扩容至 `1.16M` tokens），又将 BS=8/20/32 推至 `244.0 / 337.4 / 387.6 tok/s`；③ **原生 1-Layer MTP 投机解码（`K=2` 默认，`+0.85 GiB` HBM）** 将 BS=1 推至 `68.1–84.7 tok/s`（实测 SSE decode `63.7–86.1 tok/s`）、BS=4 `171.7–184.5 tok/s`、4K/16K/32K NIAH 100%；④ **持久化 4 GiB Synapse Recipe Cache + 目标预热脚本 `warmup_qwen4_server.py`** 将常见 1–4K 对话 TTFT 从 `10–40 s` 压降至 **`152–177 ms`**。
> - **TPC-C 算子延后评估**：实测编译态 PyTorch FP32 GDN（30L）合计仅 `1.68 ms`，ROI 远低于上述四支柱，留作后续独立内核冲刺项。

---

## 5. 核心风险矩阵与兜底预案

| 风险等级 | 风险描述 | 触发征兆 | 预防与兜底预案 |
|---|---|---|---|
| **高（P0）** | **主机内存未恢复至 96 GiB 前误启 BF16 Host PLE** | 仍为 46 GiB 故障状态时进程被 Linux OOM-Kill（`SIGKILL`） | Phase 0 硬门禁校验 `free -h ≥ 90 GiB`；若硬件维修延期，可临时切 `VLLM_QWEN4_PLE_MODE=disk`（方案 1）或直接先跑方案 2A（FP8 PLE 常驻 HBM，`0 GiB` Host 锁存） |
| **高（P0）** | **QSA 长上下文索引触发 Synapse 致命错（`#1991`）或 `2^31 B` bias 溢出** | 上下文 `>2K` 失明、长上下文 decode 触发 device critical error 需重启卡、或超长 prefill 静默全 NaN | 禁用 `einsum` 与 2D 高级索引，改连续压缩缓存 + 分块 BF16 MME `bmm` + 1D `gather`（Phase 4A 升 TPC-C 3 段精确 Top-K）；开启 `VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`；强制 `4K–256K` Needle 测试为上线门禁 |
| **高（P0）** | **256 专家 MoE 性能坍塌（空专家空转 / 在线反量化 / FP32 DOWN）** | `BS=1` 仅 `1–15 tok/s` 或 FP8 模式启动/运行期 OOM | Cherry-pick `#2063`（`total_experts=256`）+ Phase 2 新增 `gather_silu_bf16_moe`；Phase 4C 启用 FP8 时强制 `VLLM_HPU_FORCE_CHANNEL_FP8=1` 并修复 `gather_silu_fp8_moe` FP32 DOWN 退化 |
| **高（P0，Phase 4C）** | **Gaudi2 E4M3 `240` 上限静默出 NaN** | 启用 FP8 后 PLE 或 MoE 输出 `NaN`/乱码 | 路由专家与 HBM PLE 统一经 CPU FP32 直转/重缩放至 `≤224` 并逐字节验零 `0x78..0x7F`/`0xF8..0xFF`；方案 2B 的 Host RAM PLE 直接 CPU 查 OCP 256 值 LUT 还原 BF16；启用非有限 logits 诊断守卫 |
| **中（P1）** | **编译态 `Reshape` 报错 / `.item()` 计划回放错位 / 55s 冷编译悬崖（`#1843`）** | `tensor_shape_kernels.cpp:544`、短请求出 NaN、换长度停顿 ~55s | 4 层同构 10 模块区域编译；零 `.item()` 宿主特化；RoPE 切片 `clone(memory_format=torch.contiguous_format)`；QSA Indexer 必要时隔离 `@torch._dynamo.disable` 或静态 `DS=0` 桶文件 |
| **中（P1）** | **GDN 状态损坏或 Prefix Caching 错乱** | 多轮/并发串话或长文退化 | 保持 `VLLM_GDN_COMPUTE_FP32=1`（`#1859`）与 `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`，合入 `#1890/#1895/#2019/#1879`，状态写回置入 dynamo-disabled 安全包装 |
| **低（P2）** | **客户端断连引发假 `synStatus 31 Host malloc failed`** | 前端取消请求后服务不可恢复 | API Server 启动后显式恢复 `SIGPIPE = SIG_IGN`；遇 `synStatus 31` 首查最早 DFA 日志 |

---

## 6. 已有 `comfyui-hpu` 核心资产复用总图

| 已有验证资产 / 工程铁律 | 来源文档 | 在 `Qwen4-35B-A3B` 中的直接落点 |
|---|---|---|
| `gdn_recurrence.c` + `gdn_conv_silu.c`（`16QK/32V/hd=128`, 4×16 打包 FP32 态, `33.5 µs/L`） | [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) · [TEXT_DECODE_MTP.md](../comfyui-hpu/optimization/TEXT_DECODE_MTP.md) | **Phase 4A-T1**：100% 维度同构，扩 `ssm_state_indices[B]` 后直接替换 30 层 GDN PyTorch 递推 |
| 3 段精确分块 `topk_s1_bmax / s2_blocks / s3_extract.c`（`0 spill`，`248K` 宽） | [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) | **Phase 4A-T2 & T5**：彻底替代 QSA Indexer 长上下文 Top-512 扫描与全词表采样 |
| `qk_norm_rope.c`（`hd=256, RoPE64`）+ `sig_mul_quant.c` + `rmsnorm_quant.c` (`store_norm=2`) | [GAUDI2_KERNEL_PLAYBOOK.md](../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md) | **Phase 4A-T3 & T4**：加速 10 层 QSA 前后处理与 81 处 HyperConnection 融合 |
| 256 值 OCP E4M3FN 无 NaN 解码表 + FP32 直转 `224` 安全缩放 + 不拼小 `M` FP8 权重 | [ADAPTATION.md](../comfyui-hpu/ADAPTATION.md) · [TEXT_PRECISION.md](../comfyui-hpu/optimization/TEXT_PRECISION.md) | **Phase 4C**：Gaudi2 安全 FP8 离线直转（方案 2A/2B/3）与 CPU 侧 PLE 无损 LUT 解码 |
| `Qwen35VisionModel` BF16 零同步加速（`32d3c526`，`2.56×`） | [PROGRESS.md](../comfyui-hpu/PROGRESS.md) | **Phase 3**：无缝平移至同结构 27 层 `qwen4_moe_vision` |
| 模块化编译 / `contiguous_format` RoPE / `FusedSDPA("fp32")` / `SIGPIPE` / `uv.toml` / 32 端口 AXI BMON | [MEASUREMENT.md](../comfyui-hpu/optimization/MEASUREMENT.md) · [RUNTIME.md](../comfyui-hpu/optimization/RUNTIME.md) | **全阶段**：零重编译悬崖、零 SRAM 捆绑破坏、零溢写硬件定标与生产高可用保障 |
