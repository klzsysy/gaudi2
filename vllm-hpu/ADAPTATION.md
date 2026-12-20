# 推理框架选型、Qwen 生态边界与 Gaudi2 新模型适配方法论

本文沉淀在单卡 **Intel Gaudi2 HL-225（Habana 1.24.2 / PyTorch 2.13）** 上选择 LLM 推理引擎的实证依据、软件栈版本策略、Qwen 全系代码支持边界，以及以 `Qwen/Qwen4-35B-A3B` 为范本提炼的**新模型 Roofline 建模与源码级避坑清单**，供后续适配新模型直接复用。

---

## 1. 框架选型实证：为什么选 `vLLM + vllm-gaudi` 而非 `SGLang`

| 维度 | `vLLM` + `vllm-gaudi` 插件架构 | `SGLang`（主线 / `HabanaAI/sglang-fork`） |
|---|---|---|
| **生态与解耦方式** | **零 `vllm` fork 插件化**：通过 `vllm.platform_plugins` / `vllm.general_plugins` 外挂接管平台、调度、Attention、MoE、FP8、GDN 与 OOT 模型注册，上游 vLLM V1 演进可直接消费 | **侵入式停滞**：主线无任何 HPU 平台/注意力实现；`HabanaAI/sglang-fork` 停在 2025-09 旧快照（仅 6 个 HPU 文件），新架构强绑定 `sgl-kernel` / FlashInfer / Triton GPU 核 |
| **与 Gaudi2 硬件契合度** | **高度同构**：原生支持 `PT_HPU_LAZY_MODE=0` 区域编译（`regional_compilation=True, fullgraph=False`）、`block_size=128` 硬件对齐、多维静态分桶及 `hpu_custom_op_pt2` 自定义算子/SCAL 直连扩展 | **架构冲突**：核心优势（细粒度 token 级 RadixTree、高度动态 ragged batch、零开销变长 Triton 核）与 Gaudi2 静态图编译及 128 对齐约束天然冲突，强行桶化反而抵消优势 |
| **Qwen 新架构覆盖** | 已内置 `qwen2_5_vl`、`qwen3_moe`、`qwen3_vl_moe`、`qwen3_next`、`qwen3_5`（GDN + Compact Prefix Caching）与我们的原生 `qwen4_moe`（QSA + PLE + HC + MTP + Direct 三引擎） | 仅覆盖早期 Qwen2/3；Qwen3.5/Qwen4 需从零重写整套 HPU 后端 |

> **例外条件**：仅当业务强绑定 SGLang 独有前端 DSL 且团队愿意承担数人月从零重写并长期分叉维护全套 HPU 后端时，才考虑 SGLang。

---

## 2. Habana 1.24.2 / `vllm-gaudi` 版本策略与 Qwen 支持全景

### 2.1 Gaudi2 版本断层与实测破局策略
- **官方口径边界**：Habana `v1.24.3` 临时仅支持 Gaudi 3（文档明确要求 Gaudi 2 停留在 **`v1.24.2`**）；上游 `vllm-project/vllm-gaudi v0.33.0`（2026-12-04）随之宣布最后官方支持 Gaudi 2 的版本为 `v0.30.0`。
- **实测验证的工程策略**：底层坚定保持 **`Habana 1.24.2 + PyTorch 2.13.0`**，但**无需把 vLLM 冻结在老旧的 `v0.30.0`**——通过维护自有插件分支 **`klzsysy/vllm-gaudi`**（向下兼容 Gaudi 2 并规避 `Hardware('gaudi3')` 分支），可直接对接**纯净上游 `vLLM v0.33.0.dev0`（零 `vllm` fork）**，免费获得最新模型注册、Tokenizer、Reasoning/Tool Parser 与 V1 调度改进。

### 2.2 Qwen 家族在 `vllm-gaudi` 上的支持格局与单卡 96 GiB 档位
| 模型系列 | 接入路径 | 单卡 96 GiB HBM 建议档位 |
|---|---|---|
| **Qwen2 / 2.5 / 3 Dense & Qwen3-VL Dense** | 上游原生 vLLM + HPU Attention / FP8（`qwen2_5_vl` 走定制静态 ViT） | BF16 舒适区 `≤32B`；`32B` 长文/高并发推荐 Safe FP8 |
| **Qwen3-MoE / Qwen3-VL-MoE** | `qwen3_moe.py` / `qwen3_vl_moe.py`（3D 安全封装 + 修复 3D padded DeepStack 切片） | `30B-A3B` 推荐 Safe FP8（权重 ~18 GB，留 60+ GiB KV） |
| **Qwen3-Next / Qwen3.5 / 3.6（GDN 混合）** | `qwen3_next.py` / `qwen3_5.py` + `causal_conv1d` + `hpu_gdn_pytorch` + Compact GDN | `9B/27B` BF16 舒适；`35B-A3B` 必走 Safe FP8（BF16 权重 ~70 GB 偏紧） |
| **Qwen4-35B-A3B（GDN+QSA+PLE+HC+MTP）** | 原生 `qwen4_moe.py` + 27 核 Stage 0 + 64 核 Embedded Direct 三引擎 + 2 MiB THP PLE | **Safe FP8 主干 (`37.1 GiB` HBM) + THP PLE (`0 HBM`)**，单卡留 **`1.42M`** 无损 BF16 KV |
| **Qwen Audio / Omni / Embedding** | 无专属音频/全模态 HPU 补丁；Embedding 需确保包含 `#1883` pooling bucket warmup | 需单独评估立项 |

---

## 3. 新模型适配前置方法论：先算账、先建模，再写代码

在动手适配任何新架构（以 `Qwen4-35B-A3B` 为范本）前，必须先完成**三张静态账本**，它们直接决定部署形态与优化优先级：

### 3.1 精确参数与内存账本（例：`Qwen4-35B-A3B` 56.85B 总参）
- **主干 Dense（`2.32B` = `4.63 GB` BF16）**：`GDN 30L (1.88 GiB)` + `Embed/LMHead (1.89 GiB)` + `HC 81× (0.64 GiB)` + `QSA 10L (0.53 GiB)` + `Shared+Router (0.27 GiB)` + `PLE proj (0.04 GiB)`；另含 `Vision 27L (0.83 GiB)` 与 `1L MTP (1.65 GiB BF16 / 0.85 GiB FP8)`。
- **路由专家（`32.21B`, 占主干 90.8%）**：`40L × 256E top-8 (I=512)` = `60.00 GiB` BF16 / `30.00 GiB` FP8（唯一最值得优先量化的权重）。
- **巨型稀疏外挂表（`20.48B`）**：16-head × 10M PLE N-gram 表 = `38.15 GiB` BF16 / `19.07 GiB` FP8，每 token 仅查 16 行（`2–4 KB`），天然适合 **2 MiB THP Host PMMU 零拷贝直查**（0 HBM 占用、0 CPU 阻塞）。
- **长上下文 KV/状态账本**：单请求 128K 仅 `~2.64 GiB`（30L GDN 固定 `61 MiB` + 10L QSA KV `2.50 GiB` + 压缩索引 `80 MiB`），因此单卡 96 GiB 物理上可承载 **原生 1M 上下文（`~20.7 GiB`）**。

### 3.2 带宽 Roofline 建模公式（决定 BF16 vs FP8 与低/高 BS 拐点）
对于 $E$ 选 $K$ 的稀疏 MoE，并发批大小 $B$ 下的期望活跃专家并集为：
$$E_{\text{eff}}(B) = E \cdot \left(1 - \left(1 - \frac{K}{E}\right)^B\right)$$
由此立刻得到两个指导整个项目决策的定量结论：
1. **`BS=1` 由 Dense 权重主导（占 80%）**：`Qwen4` 在 `BS=1` 仅命中 `8/256` 专家（FP8 仅 `1.01 GB`），而 BF16 Dense 占 `4.63 GB`——所以单路加速的核心抓手是 **消除编译断点 → 零拷贝低 BS MoE → 1L MTP 摊薄 Dense 读量 → Direct 融合量化全稠密 FP8**。
2. **`BS ≥ 8` 由 MoE 专家并集主导**：`BS=8/16/32` 时 $E_{\text{eff}}$ 迅速攀升至 `57 / 102 / 163` 专家，FP8 MoE 带来 `43%–55%` 的硬带宽红利，且 MoE 实现必须随 `T` 分段切换（见 [MOE_AND_FP8.md](optimization/MOE_AND_FP8.md)）。

---

## 4. 新模型接入 `vllm-gaudi` 的 8 大源码级避坑清单

以下 8 条陷阱源自对上游 `vllm` / `vllm-gaudi`（含 `#1829`、`#1843`、`#1991`、`#2063`）的源码审计与真机排错，适配任何新模型时均应作为首日检查单：

| # | 陷阱类别 | 在单卡 Gaudi2 上的致命后果 | 必须执行的前置规范 |
|---:|---|---|---|
| **1** | **大专家数 MoE 缺 `total_experts`** | Synapse 假设 256 专家全命中，`BS=1` 时 248 个空专家空转 | 始终传入 `total_experts`（`#2063`），并在低 `T` 切换零拷贝 TPC/Gather 路径 |
| **2** | **Block-FP8 MoE 未开 `VLLM_HPU_FORCE_CHANNEL_FP8=1`** | 每步把 256 专家在线反量化成 60 GiB BF16 → 直接 OOM 且慢 10× | 强制 `VLLM_HPU_FORCE_CHANNEL_FP8=1` 或离线经 FP32 直转 Gaudi2 Per-Channel E4M3 (`≤224`) |
| **3** | **FP8 Gather MoE 的 FP32 DOWN 投影** | 原 `hpu_moe_combine.py` 把 `w2` 反量化到 FP32 做 `bmm`，慢 4×、流量 4× | 计算层用 BF16/FP8 `bmm` 或零拷贝 TPC，仅在最终加权归约保留 FP32 |
| **4** | **自定义 FP8 权重绕过 `gaudi_weight_wrapper`** | 社区 OCP E4M3 (`max=448`) 的 `0x78..0x7F`/`0xF8..0xFF` 进入 Gaudi2 HBM 直接炸 NaN | 任何非标准 Linear/MoE 的 FP8 张量（如 PLE/自定义表）必须在 CPU 端重缩放至 `≤224` 并逐字节验零 `>0x76` |
| **5** | **`einsum`、2D 高级索引与 $O(N^2)$ 扫描** | FP32 `einsum` 慢 4× 且触发动态 `Reshape` 崩溃；2D 高级索引 `merged_idx[row_ix, top.indices]` 触发 **Synapse 设备致命错（需重启卡）** | 禁用 `einsum` 与 2D 高级索引；直接从 runner 透传 `block_table`，改用连续缓冲 + BF16/FP8 `bmm` + 1D `torch.gather` 或 0-LUT TPC |
| **6** | **长上下文 `FusedSDPA` 陷阱与死掩码 OOM** | ① `valid_seq_len` 存在 ~100% 数值错误；② 稠密 bias 单平面达 `2^31 B` 时 int32 回绕静默出 NaN；③ 通用 metadata 为稀疏注意力分配 `8–16 GiB` 死 `attn_bias` | 禁用 `valid_seq_len` 改用显式掩码；长文开 `VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`；稀疏注意力跳过通用 `set_attn_bias` |
| **7** | **GDN 精度、状态复用与前缀缓存边界** | 关 `VLLM_GDN_COMPUTE_FP32` 静默坏输出；开 `SYNAPSE_INPUT_REUSE` 触发原地别名损坏；偏离 mamba chunk grid 崩溃 | 锁死 `VLLM_GDN_COMPUTE_FP32=1` 与 `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`；确认包含 `#1890/#1895/#1906/#1931/#2019/#2061/#2064/#1879` 类正确性修复 |
| **8** | **热路径 `.item()`、RoPE 视图与 `uv` / `SIGPIPE`** | `.item()` 导致编译回放读脏 padding 或秒级同步墙；普通 `.clone()` 留步长引发重编译；`uv` 覆盖 Habana PyTorch；客户端断连引发假 `synStatus 31` | 热路径零 `.item()`（改 CPU 标量张量透传）；RoPE 切片用 `contiguous_format`；`features.py` 注册 `flatten_input`；配置 `uv.toml` 与 `SIGPIPE=SIG_IGN` |
