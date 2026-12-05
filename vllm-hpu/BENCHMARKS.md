# `Qwen/Qwen4-35B-A3B` 单卡 Intel Gaudi2 实机适配与优化基准记录

记录日期：2026-12-05（Asia/Shanghai）  
部署状态：`accepted_and_committed`（`vllm-gaudi` 提交 `6ee308eb`；已完成 **Phase 4 全四支柱 + Phase 4.5 HBM FP8 PLE 与单卡原生 1M 上下文优化**，并在单卡 Gaudi2 HL-225 实机部署 **Selective Gaudi2 FP8 + HBM FP8 PLE (`19.07 GiB`) + Compact GDN + 1-Layer MTP (`K=2`) + 原生 1M 上下文 (`max_model_len=1048576`, `1.30×` 并发) + 持久化 Recipe Cache + 预热多模态 OpenAI 服务**，已通过人工验收并提交双仓库）。

---

## 1. 硬件与软件栈环境

| 项目 | 实测规格 |
|---|---|
| **加速器** | 1× Intel Gaudi2 HL-225 (`98,304 MiB` / `96 GiB` HBM2E) |
| **主机配置** | 64 线程 CPU、修复后 `94 GiB` Host RAM（可用 `~90–91 GiB`）、NVMe SSD |
| **Habana 软件栈** | `1.24.2-52a555d`（基础环境 `venv-1.24.2-481-ubuntu2204`，`torch 2.13.0a0+git2469d18`，`transformers 5.20.2`） |
| **vLLM 底座** | 上游 `vllm@937ab3837e`（含 `#71659` Qwen4 MoE 架构及原生 `qwen4` tokenizer / reasoning / tool parser） |
| **vllm-gaudi 分支** | `feat/gaudi2-qwen4-35b-a3b`（基于 `main`，已定向移植 `#2063 / #2062 / #1879 / #1829` 并实现原生 HPU `Qwen4-35B-A3B` 全栈适配与优化） |
| **模型权重** | 原版无损 BF16 `Qwen/Qwen4-35B-A3B`（`105.84 GiB`，33 分片） + Phase 4.5 离线直转 **Selective Gaudi2 FP8 + FP8 PLE** `Qwen4-35B-A3B-Gaudi2-FP8`（`--scheme moe_lmhead --quantize-ple`，`FP8_MAX=224.0`，逐字节验证 `<= 0x76` 零 NaN，211 张权重张量量化 + 1 片未改分片硬链，`55.67 GiB` 磁盘 / `56.16 GiB` HBM 含 19.07 GiB PLE 与 0.85 GiB 1L MTP） |
| **核心运行参数** | `PT_HPU_LAZY_MODE=0`、`PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`、`PT_HPU_RECIPE_CACHE_CONFIG=<cache>,false,4096,false`、`VLLM_QWEN4_PLE_MODE=hbm`（`auto` 自动识别 `fp8_ple`）、`VLLM_GRAPH_RESERVED_MEM=0.05`、`VLLM_GDN_COMPUTE_FP32=1`、`VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`、`VLLM_HPU_BF16_MOE_GATHER=1`、`--max-model-len 1048576`、`--no-enable-prefix-caching`、`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` |

---

## 2. 显存与主机内存实测画像（`max_model_len=65536`, `gpu_memory_utilization=0.82`）

| 部署形态 | HBM 模型权重 | HBM KV+GDN 缓存 | KV 缓存容量（64K 并发倍数） | HBM 总占用 / 可用 | Host RAM 占用（含 38.15 GiB PLE） | 启动至就绪（跳过全量预热） |
|---|---:|---:|---:|---:|---:|---:|
| **纯文本模式** (`--language-model-only`) | `65.76 GiB` | `20.96 GiB` | **`519,086` tokens (`7.92×` @ 64K)** | `87.05 / 94.62 GiB` | `44.37 / 94.01 GiB`（余 `~50 GiB`） | `98.3 s` |
| **全量多模态 VLM（BF16）**（Phase 3，`gpu_mem=0.82`） | `66.60 GiB` | `20.29 GiB` | `502,442` tokens (`7.67×` @ 64K) | `87.21 / 94.62 GiB` | `45.43 / 94.01 GiB`（余 `~48.6 GiB`） | `116 s` |
| **全量多模态 VLM（Selective FP8, `K=0`）**（Phase 4，`gpu_mem=0.90`） | **`36.24 GiB`** | **`45.10 GiB`** | **`1,160,923` tokens (`17.71×` @ 64K)** | `81.8 / 94.62 GiB` | `~45 GiB / 94.01 GiB` | `~95 s` |
| **全量多模态 VLM（Selective FP8 + 1L MTP `K=2`，64K Host PLE）**（Phase 4，`gpu_mem=0.90`） | `37.09 GiB`（含 `0.85 GiB` MTP） | `44.94 GiB` | `897,479` tokens (`13.69×` @ 64K) | `84.55 / 96.00 GiB`（`86,580 MiB`） | `~45 GiB / 94.01 GiB` | `~95 s` + 预热 |
| **⭐ 全量多模态 VLM（Selective FP8 + HBM FP8 PLE + 1L MTP `K=2`，原生 1M 默认线上）**（Phase 4.5，`gpu_mem=0.88`, `--no-enable-prefix-caching`） | **`56.16 GiB`**（含 `19.07 GiB` FP8 PLE + `0.85 GiB` MTP） | **`31.35 GiB`**（含 `1.58 GiB` Compact GDN + `1.05 GiB` QSA） | **`1,364,288` tokens (`1.30×` @ 1M / `20.8×` @ 64K)** | **`88.01 / 94.62 GiB`**（预热后 `91,912 / 98,304 MiB`） | **`7.42 / 94.01 GiB`（降 `83%`！）** | `~55 s` + 持久化缓存复用 |

- 20.5B BF16 PLE N-gram 查表（`160,003,584 × 128`，`38.15 GiB`）作为未注册 CPU 张量常驻 Host RAM，通过单后台线程与 Layer 0 异步重叠，单步仅传 `[T, 2048]` BF16（BS=1 仅 `4 KB`），CPU 16 行查表耗时 **`2.3–2.4 µs`**。
- HPU 侧为 QSA 额外自管理紧凑分页压缩索引缓存 `[num_blocks+1, 32, 128]` BF16（约主 KV 的 3.1%）及每槽位 4-token raw key ring。

---

## 3. Decode 吞吐与延迟演进（原版无损 BF16，`max_model_len=65536`）

### 3.1 优化阶段单路（`BS=1`）演进

| 优化阶段 | 关键改动 | BS=1 Decode 速度 | 单步延迟 | 相对 Eager 倍率 |
|---|---|---:|---:|---:|
| **Phase 1 Eager 基线** | 原生 HPU 模型首次跑通（含 `gather_silu_bf16_moe` 替代 `130 ms/L` eager `mixture_of_experts`） | `1.78 tok/s` | `561.8 ms` | `1.0×` |
| **Phase 2.0 初始区域编译** | `PT_HPU_LAZY_MODE=0` + `torch.compile(backend="hpu_backend")` 区域编译 | `23.03 tok/s` | `43.4 ms` | `12.9×` |
| **Phase 2a（MoE + HC + QSA 分块）** | ① `gather_silu_bf16_moe` 改用零拷贝 `F.linear`（免转置 `1.28 GiB/tok`）；② 启用 `install_inline_moe_forward_entry` + `prime_moe_runners_for_compile` 消 40 处 MoE 断点 + 编译 `hyper_connection_mixer`；③ 融合 `HpuGatedResidual` `down+inject` 投影（`0.182 → 0.050 ms/次`，81 次省 `10.7 ms`）；④ 去展开 QSA 长 Prefill 稀疏 GQA 瓦片循环（4K 编译 `~35s → ~3s`） | `24.73 tok/s` | `40.44 ms` | `13.9×` |
| **Phase 2b（编译态 QSA 原地写 + GDN 断点收敛）** | 经逐层剖析定位 **10 层 QSA 占 `3.78 ms/L`**（其中 eager `@dynamo.disable` 下对 588 MiB `key_cache/value_cache` 做 `index_copy_` 会触发全缓存拷贝，`2.62 ms/L × 10 = 26.2 ms/tok`！）；将其移入 `torch.compile` 续接图原生原地执行（**实测 `2.20 ms → 0.0375 ms/L`，提速 `58.5×`** 且跨步持久化实测验证通过），同时为 `HPUGatedDeltaNetAttention._extract_metadata` 补 `@torch._dynamo.disable` 消除 30 处多余 `Tensor.item()` 断点 | `40.84 tok/s` | `24.48 ms` | `22.9×` |
| **Phase 4 Pillar 1（零断点静态编译 `dynamic=False`）** | 为全部 40 层预绑定 KV/GDN/PLE/QSA 缓存与张量元组，全面切换 `dynamic=False` 静态图编译，消除 `dynamic=True` 动态守护及残留图断点 | `60.20 tok/s` | `16.61 ms` | `33.8×` |
| **Phase 4 Pillar 2（Selective Gaudi2 FP8 `moe_lmhead`）** | 256E MoE（双 GEMM 原生 `fp8_gemm_v2`）+ `lm_head` 量化至 Gaudi2 Safe FP8（`FP8_MAX=224.0`），小矩阵 HC/GDN/QSA/Shared 保持 BF16 避开动态量化 TPC 额外开销；HBM 权重降 `30.36 GiB`（`66.60 → 36.24 GiB`），KV 扩容 `2.3×` 至 `1.16M` tokens，BS=8 `+22.4%`（`244.04 tok/s`），BS=32 达 **`387.56 tok/s`** | `57.23 tok/s` | `17.47 ms` | `32.2×` |
| **⭐ Phase 4 Pillar 3（Selective FP8 + 1-Layer MTP `K=2`）** | 原生 HPU 1 层 QSA+MoE MTP 投机解码（`0.85 GiB` HBM，Scheme A 双流 hidden，GDN/PLE/QSA 精确按 token 状态回滚，修复混合 `block_table` 组索引与 `attn_block_size`，全区域编译 pre-FC/层/HC/LM head）；BS=1 Code **`84.72 tok/s`**（`2.70` tok/step），Prose **`68.35 tok/s`**，ZH **`68.08 tok/s`** | **`68.1–84.7 tok/s`** | `31.9–32.6 ms`/step（有效 `11.8–14.7 ms`/tok） | **`38.3–47.6×`** |

### 3.2 多并发批处理 Decode 扩展性（Phase 2b，128 output tokens 稳态，`reasoning_effort=off`）

| 并发 `BS` | Phase 2a 聚合吞吐 (单步) | **Phase 2b 聚合吞吐** | **单用户速率** | **单步延迟** | Phase 2b 增益 |
|---:|---:|---:|---:|---:|---:|
| **BS=1** | `24.73 tok/s` (`40.44 ms`) | **`40.84 tok/s`** | **`40.84 tok/s`** | **`24.48 ms`** | **`+65.1%`** |
| **BS=4** | `80.16 tok/s` (`49.90 ms`) | **`116.79 tok/s`** | **`29.20 tok/s`** | **`34.25 ms`** | **`+45.7%`** |
| **BS=8** | `123.82 tok/s` (`64.61 ms`) | **`196.20 tok/s`** | **`24.53 tok/s`** | **`40.77 ms`** | **`+58.5%`** |
| **BS=16** | `194.95 tok/s` (`82.07 ms`) | **`280.34 tok/s`** | **`17.52 tok/s`** | **`57.07 ms`** | **`+43.8%`** |

---

## 4. 长上下文 Prefill 与 QSA Top-512 大海捞针（NIAH）实测

所有测试均在原版 BF16 实机运行，超过 2,048 tokens 自动触发 **QSA 分块 BF16 MME `bmm` 索引器（`relu(Q@K_comp^T).sum(head)`，无 `1/sqrt(d)` 缩放）+ Top-512 组（2,048 tokens）+ 开放组因果尾 + 原生 `FusedSDPA`**。

### 4.1 离线引擎全预热线性 Prefill + NIAH（4/4 100% 精确命中）

| 档位 | 实测 Prompt Tokens | 生成 Tokens | 预热态端到端 Wall | 有效 Prefill 吞吐 | 埋点深度 | 目标校验码 | 命中结果 |
|---|---:|---:|---:|---:|---:|---|---|
| **4K** | `3,680` | `9` | `1.92 s` | `1,919 tok/s` | `50%` | `LIB-7392-ZETA` | **PASS (`100%`)** |
| **16K** | `14,560` | `10` | `4.37 s` | `3,332 tok/s` | `45%` | `CAT-4819-OMEGA` | **PASS (`100%`)** |
| **32K** | `30,137` | `10` | `8.02 s` | `3,759 tok/s` | `52%` | `ARC-9421-SIGMA` | **PASS (`100%`)** |
| **56K** | `52,982` | `11` | `13.37 s` | **`3,964 tok/s`** | `35%` | `VLT-5803-DELTA` | **PASS (`100%`)** |

- Phase 2b 编译态 QSA 原地写启用后，4K / 16K / 32K / 56K 全部 **4/4 再次 100% 精确命中**，验证编译态原地更新在多 chunk 跨块压缩与长上下文检索下零漂移。
- 实机在线服务补充测试 **32K 前缀缓存命中（Prefix Cache Hit ~11K tokens 后切新埋点 `MUSE-6142-KAPPA`）**：**PASS (`100%`)**，验证 GDN + PLE + QSA 压缩索引三套状态在前缀缓存恢复时完全一致。

---

## 5. 多模态 OpenAI API 服务实机验收（Phase 3）

通过可移植脚本 [`examples/serve_qwen4_35b_a3b_gaudi2.sh`](../../vllm-gaudi/examples/serve_qwen4_35b_a3b_gaudi2.sh) 启动全量多模态 `vllm serve`（`--tool-call-parser qwen4 --reasoning-parser qwen4`，`max_model_len=65536`）：

| 验证项 | 实测结果 |
|---|---|
| `/health` & `/v1/models` | `200 OK`，返回 `['Qwen4-35B-A3B']`，冷启耗时 `116 s` |
| **SSE 流式推理 + `reasoning-parser qwen4`** (`reasoning_effort=low`) | 准确拆分 `reasoning='17*23 = 391, +19 = 410.'`（`20` reasoning tokens）与 `content='**410**...'` |
| **稳态中文 SSE 流式 (`BS=1`, `reasoning_effort=off`)** | **`TTFT = 117.7 ms`**，**实时解码 `40.96 tok/s`**，输出流畅准确 |
| **OpenAI Function / Tool Calling (`--tool-call-parser qwen4`)** | 精确输出结构化 `tool_calls`: `get_weather({"city": "Tokyo", "unit": "celsius"})` |
| **多模态 Vision (`Qwen3_VisionTransformer`, `448×224` PNG)** | 耗时 `2.81 s`（`149` prompt tokens），精确回答 `'There is a red circle on the left and a blue square on the right.'` |
| **多路并发 HTTP SSE 压测** | **4 并发：`131.45 tok/s`**（均 `TTFT=375 ms`）；**8 并发：`184.67 tok/s`**（均 `TTFT=796 ms`） |
| **客户端中途断连 (`SIGPIPE=SIG_IGN`) 韧性** | 流式响应中途强拆 TCP socket 后服务无崩溃，后续请求立即 `200 OK` 返回 `'SERVER_ALIVE'` |

---

## 6. 核心组件微基准与关键踩坑记录

### 6.1 Gaudi2 实机组件微基准（编译态 `BS=1`）

| 组件 | 优化前 | 优化后 | 提速 / 精度 |
|---|---:|---:|---|
| **256E BF16 MoE (`E=256, H=2048, I=512, K=8`)** | Habana `mixture_of_experts`: `1.458 ms/L`（`58.3 ms`/40L；Eager `130 ms/L`） | 零拷贝 `F.linear` `gather_silu_bf16_moe`: **`0.054 ms/L`（`2.2 ms`/40L）** | **`27.0×`**（vs 编译 stock op），`max_diff=0.00195`（1 ULP） |
| **HyperConnection (`HpuGatedResidual`, 81 次/步)** | 拆分 `down` + `inject` + `unflatten`: `0.182 ms/次`（`14.77 ms`） | 融合 `[w_down; w_inject]` + 缓存 `(1+w_norm)`: **`0.050 ms/次`（`4.08 ms`）** | **`3.6×`**（单步省 **`10.7 ms`**），`diff_inj=0.0` |
| **QSA KV Cache 原地写入 (`574K × 2 × 256`, 588 MiB)** | Eager `@dynamo.disable` `index_copy_`: `2.20 ms/L`（`22–26 ms`/10L） | 编译图内原生 `index_copy_`: **`0.0375 ms/L`（`0.37 ms`/10L）** | **`58.5×`**（整机 BS=1 从 `24.7 → 40.8 tok/s`） |
| **GDN 递推 Decode (`16QK/32V, d=128`, 30L)** | — | 编译态纯 PyTorch FP32: **`0.056 ms/L`（`1.68 ms`/30L）** | 已逼近理论带宽，验证 TPC-C 优先级低于图断点消除 |
| **Host RAM PLE 查表（16 行 × 128 BF16）** | — | CPU `index_select`（后台线程与 Layer 0 重叠）: **`2.3–2.4 µs`** | 端到端开销可忽略 |

### 6.2 关键问题定位与修复总结

1. **上游 vLLM `#51718` 后 `self.attn.kv_cache` 解包语义变化**：`self.attn.kv_cache` 直接绑定为 `(key_cache, value_cache, None, None)` 四元组而非单元素列表，原先取 `kv_cache[0]` 导致 QSA 静默退化回全零输出；改为按 `isinstance(..., list)` 兼容解包并加 `warning_once` 护栏后立刻恢复精确推理与 100% NIAH。
2. **Gaudi2 Eager `index_copy_` 全张量拷贝陷阱**：对 588 MiB 大 KV 张量在 `@torch._dynamo.disable` Eager 块中调用 `index_copy_` 会触发全量 HBM 读写（23.6 GB/步 = 26.2 ms）；移入 `torch.compile` 续接图后 Synapse 编译为真正原地 scatter（`0.37 ms`/10L）且实测跨步持久化正常。
3. **256 专家 Eager / 低 BS 性能悬崖**：Habana `mixture_of_experts` 在 `E=256`、`BS=1..4` 时因 512 份权重视图与固定流水线带来 `58 ms` 编译态 / `5.0 s` Eager 开销；实现零拷贝 `F.linear` 活跃专家 gather（`gather_silu_bf16_moe`，`T <= 32` 自动启用）将 40L MoE 压至 `2.2 ms`。
4. **长 Prefill 稀疏 GQA 展开导致编译爆炸**：将 `for q_start in range(0, seq_len, 32)` 留在编译函数内会令 4K Prefill 在 10 层 QSA 中展开 1,280 份图（编译 `~35s`）；将长 Prefill 瓦片循环移至 `@torch._dynamo.disable` 并复用单个编译态 `_sparse_gqa_tile`（Decode 仍保持 0 断点内联），同时保持 53K Prefill `3,964 tok/s`。
5. **Qwen4 原生编码与异步调度**：模型自带 `encoding_qwen4.py` 需 `--trust-remote-code`；在 `platform.py` 为 Qwen4 Host/Disk PLE 自动关闭 `async_scheduling`，保证 CPU N-gram 查表始终读取准确的第 `t` 步 token ID。

---

## 7. 自动化回归测试

在实机 CPU + Gaudi2 HPU 双设备通过全部 **64 项** 单元测试（`11.48 s`）：
- `tests/unit_tests/test_hpu_qwen4_moe.py`（23 项：HyperConnection 数学及融合权重等价性、PLE N-gram 哈希与异步预取、PLE 膨胀卷积全量/分块/Decode、QSA 非 4 对齐分块压缩、超 8192 组 / 36K 令牌分块 Top-512 召回、原生 `FusedSDPA` 稀疏与短上下文精确对照、多瓦片长 Prefill 稀疏 GQA、零拷贝 `gather_silu_bf16_moe`）
- `tests/unit_tests/test_hpu_gdn_decode_count.py`（28 项）
- `tests/unit_tests/test_linear_apply_flattened_patch.py`（13 项）

---

## 8. Phase 4 全四支柱实测对比与工程剖析（2026-12-05）

### 8.1 全配置离线引擎横向对比（单卡 Gaudi2 HL-225，`max_model_len=65536`）

| 指标 | Phase 3 BF16 (`dynamic=True`) | Pillar 1 BF16 (`dynamic=False`) | Pillar 2 All-Main FP8 | Pillar 2 Selective FP8 (`K=0`) | **Pillar 3 Selective FP8 + MTP `K=1`** | **⭐ Pillar 3 Selective FP8 + MTP `K=2`（默认线上）** | Pillar 3 Selective FP8 + MTP `K=3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HBM 权重** | `66.60 GiB` | `66.60 GiB` | `33.24 GiB` | **`36.24 GiB`** | `37.09 GiB` | **`37.09 GiB`** | `37.09 GiB` |
| **KV 容量 (64K 并发)** | `502K (7.7×)` | `461K (7.0×)` | `~1.2M` | **`1,161K (17.7×)`** | **`897K (13.7×)`** | **`897K (13.7×)`** | `897K (13.7×)` |
| **BS=1 Code** | `40.84 tok/s` | `60.20 tok/s` | `47.5 tok/s` | `57.23 tok/s` | `74.57 tok/s` (`1.94` acc) | **`84.72 tok/s`** (`2.70` acc, **`+107%` vs Ph3**) | `73.36 tok/s` (`2.90` acc) |
| **BS=1 Prose** | `~40.8 tok/s` | `~60.2 tok/s` | `~47.5 tok/s` | `~57.2 tok/s` | `68.01 tok/s` (`1.82` acc) | **`68.35 tok/s`** (`2.19` acc, **`+67%` vs Ph3**) | `56.58 tok/s` (`2.13` acc) |
| **BS=1 中文** | `~40.8 tok/s` | `~60.2 tok/s` | `~47.5 tok/s` | `~57.2 tok/s` | `66.50 tok/s` (`1.75` acc) | **`68.08 tok/s`** (`2.21` acc, **`+67%` vs Ph3**) | `57.48 tok/s` (`2.17` acc) |
| **BS=4 聚合 (单用户)** | `116.79 (29.2)` | `157.02 (39.3)` | `143.6 (35.9)` | `155.64 (38.9)` | **`184.49 (46.1)`** | **`171.70 (42.9)`** | `147.82 (37.0)` |
| **BS=8 聚合 (单用户)** | `196.20 (24.5)` | `199.38 (24.9)` | — | **`244.04 (30.5)`** | `221.13 (27.6)`* | `204.57 (25.6)`* | `124.35 (15.5)` |
| **BS=20 / BS=32 聚合** | — | `281.95` (BS=16) | `278.8` (BS=16) | **`337.39` / `387.56`** | — | — | — |
| **NIAH (4K / 16K / 32K)** | `4/4` (含 56K) | `4/4` (含 56K) | — | **`4/4` (含 56K)** | **`3/3 PASS`** | **`3/3 PASS`** | `32K PASS` (16K 触发安全拒答) |

*\*注：`BS=8` 在 `K=1/2` 下因默认指数分桶 `bs=[1,2,4,6,10,16]` 自动补齐至 `10`（`T=20/30`）。*

### 8.2 Phase 4 实机微剖析与关键工程发现

1. **Gaudi2 FP8 位编码实证**：`torch.float8_e4m3fn` 按 `FP8_MAX=224.0` 截断（幅值字节严格 `<= 0x76`，低于 Gaudi2 240/NaN 阈值 `0x77..0x7F`）与 Habana `cast_to_fp8_v2(..., float8_e4m3fn)` 逐字节完全一致（`cos=0.999331`，`mean_abs_ratio=1.001000`，零 NaN）；不可使用 `e4m3fnuz` 位型（会出 NaN）。
2. **为何 Selective FP8（`moe_lmhead`）完胜 All-Main FP8（省 `10–13 ms/步`）**：
   - 实测编译态算子耗时：小矩阵动态量化（`abs → amax → div → cast_to_fp8_v2`）每次增加 `~30–45 µs` TPC 开销，导致 `HC_down [1,8192→256]` 从 `0.0421 → 0.0870 ms`（慢 `2.07×`，80 次多 `3.6 ms`）、`HC_up` 多 `2.5 ms`、`GDN_qkvz/out` 各多 `~16 µs`；
   - 而占权重 90% 的 **256E MoE**（`T=8`: `12.69 → 8.19 ms` `1.55×`；`T=16`: `23.29 → 13.11 ms` `1.78×`；`T=20`: `29.92 → 17.36 ms` `1.72×`）与 **`lm_head [1,2048→248320]`**（`0.4367 → 0.2318 ms` `1.88×`）在 FP8 下大幅提速并释放 `30.36 GiB` HBM。
3. **1-Layer MTP 关键根因修复**：
   - 混合模型下 `propose_eagle_decode` / `propose_eagle_prefill` 原硬编码读取 `block_table[0]`（GDN Mamba 表）而非 `block_table[self._get_attention_group_id_for_hybrid()]`（QSA 注意力表），导致草稿第 2/3 步读错 KV 且 16K NIAH 触发 `assert len(seq_block_table) == n`；同步修复 `hpu_eagle.py` `attn_block_size`、非终止分块 Prefill 跳过多余草稿步、MTP QSA 索引器独立草稿 scratch ring 槽位及 drafter `_project_inputs` + `compute_logits` 区域编译后，BS=1 Code 从 `57.4 → 84.7 tok/s`，4K/16K/32K NIAH 100% 通过。
   - 单层 MTP 在 `K=3` 时第 3 位条件接受率自然衰减（`pos-2 = 9.8%–27.5%`），反不如 `K=2`（Code `94.6% / 75.7%`，`mean_acc=2.70`，`84.72 tok/s`）与 `K=1`（BS=4 `184.49 tok/s`，BS=8 `221.13 tok/s`）；因此线上默认启用 `MTP_TOKENS=2`，并保留 `MTP_TOKENS=0/1/2/3` 环境变量一键切换。

### 8.3 Phase 4 预热后在线 OpenAI 服务实机验收（Selective FP8 + 1L MTP `K=2` + 4 GiB Recipe Cache）

使用 [`examples/serve_qwen4_35b_a3b_gaudi2.sh`](../../vllm-gaudi/examples/serve_qwen4_35b_a3b_gaudi2.sh) 启动服务并运行 [`examples/warmup_qwen4_server.py`](../../vllm-gaudi/examples/warmup_qwen4_server.py) 预热 `128..4096` 全量聊天 prompt 桶、`BS=1/2/4` decode 与 Vision 后，实测全套 HTTP/SSE 验收指标：

| 验收项 | Phase 3（BF16, 无预热） | **Phase 4（Selective FP8 + MTP `K=2` + 预热 + Recipe Cache）** | 提升 / 状态 |
|---|---|---|---|
| `/health` & CORS | `200 OK` | `200 OK`，`access-control-allow-origin: *`，`--disable-access-log-for-endpoints /health,/metrics` | **PASS** |
| **冷请求首字延迟 TTFT（1–4K 常见聊天）** | `10–40 s`（首遇新桶冷编译） | **`152–177 ms`**（`Code 177ms` / `Prose 155ms` / `ZH 160ms` / `Reasoning 152ms`） | **消除冷编译停顿** |
| **BS=1 Live SSE Decode 速度（Code / Prose / ZH / Reasoning）** | `40.96 tok/s` | **`83.23 / 63.74 / 72.82 / 86.10 tok/s`**（E2E `77.5 / 60.7 / 68.8 / 77.6 tok/s`） | **`+56%` 至 `+110%`** |
| **Reasoning Parser (`--reasoning-parser qwen4`)** | PASS | `17 × 23 = 391`，精确拆分 `reasoning_content` 与 `content`，decode `86.10 tok/s` | **PASS** |
| **Tool Calling (`--tool-call-parser qwen4`)** | PASS | 精确输出 `get_weather({"city": "Tokyo"})` | **PASS** |
| **多模态 Vision (`320×224` PNG)** | `2.81 s` | **`0.36 s`**，精确回答 `'The image shows a red circle on the left and a blue square on the right.'` | **`7.8×` 提速** |
| **并发 HTTP 吞吐（BS=4）** | `131.45 tok/s` | **`151.52 tok/s`**（`37.88 tok/s/user` E2E） | **`+15.3%`** |
| **SIGPIPE 断连韧性** | PASS | 流式强拆 TCP socket 后服务零崩溃，立即返回 `'ALIVE'` | **PASS** |
| **磁盘持久化 Synapse Recipe Cache** | — | 已持久化落盘（重启免重编译） | **已验证** |
| **自动化单元测试（CPU + HPU）** | 64 passed | **82 passed**（`test_hpu_qwen4_moe.py` + `test_hpu_gdn_decode_count.py` + `test_linear_apply_flattened_patch.py`） | **100% PASS** |

---

## 9. Phase 4.5：HBM FP8 PLE + 单卡原生 1M 上下文（`max_model_len=1048576`）实测

### 9.1 架构与关键突破

1. **PLE 20.5B N-gram 查表全量入驻 HBM（`38.15 GiB BF16 → 19.07 GiB Gaudi2 Safe FP8`）**：
   - `convert_qwen4_gaudi2_fp8.py --scheme moe_lmhead --quantize-ple` 对全部 128 片 `ngram_embedding.shard_{0..127}.weight` 执行按分片标量 Gaudi2 Safe FP8 量化（`FP8_MAX=224.0`，逐字节验证 `<= 0x76` 零 NaN，128 个 FP32 scale 仅 `512 B`），实测 FP64 精度 **`cos = 0.999649`、`rrmse = 0.0265`**（几乎等同逐行 BF16 scale 的 `0.999669`，省下 `305 MiB`）。整模型磁盘体积由 `105.84 GiB` 降至 **`55.67 GiB`**（节省 `50.18 GiB`）。
   - 实机 HPU 实测 `torch.index_select` 直接对 `[160,003,584, 128]`（`20.48 GB > 2^32` 字节寻址）单块 HBM FP8 张量查表：**零 int32 偏移回绕**，100% 逐位对齐，单步 gather 耗时仅 **`0.095–0.136 ms`**（`T=1..8192`），同时将 Host RAM 进程占用由 **`~45 GiB` 骤降至 `7.42 GiB`**（整机可用内存 `81 GiB`），并消除 CPU 查表与 PCIe H2D 传输开销。
2. **Compact GDN + 投机解码解耦 48.2% 混合前缀缓存显存税**：
   - 放开 `VLLM_COMPACT_GDN=1` 在 `--no-enable-prefix-caching` 下与 1-Layer MTP 协同运行，引入 `_compact_gdn_spec_width = 1 + K`（`3` 槽/请求），30 层 GDN 固定状态仅占 **`1.583 GiB`**（`max_num_seqs=8, K=2`），替代开启前缀缓存时的 `~22 GiB` 块缩放 Mamba 状态。
   - 同步在 `hpu_worker.py` 精确扣除固定 Compact GDN 与 `3.5%` QSA 压缩索引缓存（`1.05 GiB`），单卡可用 Attention KV Cache 达 **`1,364,288 tokens`**（`gpu_memory_utilization=0.88`，**`1.30×` @ `1,048,576` tokens**；`0.92` 下可达 **`1,429,254 tokens` / `1.36×`**）。
3. **1M 级别 QSA 索引器分块、零碎片显存控制与稠密 `attn_bias` OOM 根治**：
   - `HPUAttentionMetadataProcessor` 针对 Qwen4 QSA 跳过通用稠密 `attn_bias` 与 `_set_block_mapping` 构造（Qwen4 QSA 仅基于 `qsa_block_table` 自建稀疏掩码，从不读取 `attn_metadata.attn_bias / block_mapping`），彻底消除 512K 桶 **`8,663,334,912 B`（`8,262 MiB`）** 与 1M 桶 **`16 GiB`** 死掩码分配导致的 OOM，并顺带将短文本实时解码再提速 `+5.2%–5.7%`（Code `83.98 → 88.35 tok/s`、ZH `73.31 → 77.47 tok/s`）。
   - `HpuQSAIndexer.select_topk_groups` 在 Decode（`L<=8`）采用 `chunk_blocks=512`（1M 仅 16 次迭代）；在长 Prefill（`L>8, max_blocks>256`）通过 `@torch._dynamo.disable` 分块扫描，改用 `F.relu(logits).sum(dim=2, dtype=torch.float32)`、`L>2048` 设 `chunk_blocks=64`，并按 `visible_groups.max()` 截断尾块 + 每 2 块执行一次 `torch.hpu.synchronize()` 排空异步 eager 队列，将满 1M（`8128` blocks）Top-K 显存峰值从 **`+9.37 GiB` 压至 `+0.98 GiB`**（`679.8 ms`），整套 550K–1M 在线压测实测 **`Defrag warnings: 0`、`ERROR: 0`**。

### 9.2 单卡原生 1M 上下文实机验收汇总（Selective FP8 + HBM FP8 PLE + 1L MTP `K=2`）

| 验收维度 | 离线引擎验证（`gpu_mem=0.92`） | **⭐ 在线 HTTP 服务实测（`gpu_mem=0.88`, `:8000`）** | 备注 |
|---|---|---|---|
| **最大上下文 & KV 容量** | `max_model_len=1,048,576`，**`1,429,254 tokens` (`1.36×`)** | `max_model_len=1,048,576`，**`1,364,288 tokens` (`1.30×`)** | `/v1/models` 实测返回 `1048576` |
| **HBM / Host RAM** | `89.43 / 94.62 GiB` / **`7.44 GiB`** | `88.01 / 94.62 GiB`（550K 压测后 `91,918 MiB`）/ **`7.42 GiB`**（整机用 `9.1 GiB`，余 `81 GiB`） | **Host RAM 降 `83%`**，日志 **0 defrag / 0 ERROR** |
| **BS=1 Code / Prose / ZH / Reasoning** | Code `80.29` / ZH `72.23 tok/s` | **Code `88.35` / Prose `72.03` / ZH `77.47` / Reasoning `85.27 tok/s`** | `TTFT = 150.9–169.6 ms`；跳过无用 `_set_block_mapping` 再提 `+5.5%` |
| **多模态 Vision (`320×224` PNG)** | PASS | **`0.33 s`**，精确识别红圆蓝方 | **PASS** |
| **Tool Calling & Reasoning Parser** | — | `get_weather({"city":"Tokyo","unit":"celsius"})` + `17*23+19=410` 精准拆分 | **PASS** |
| **并发 HTTP（BS=4）** | — | **`136.70 tok/s`**（`34.18 tok/s/user` E2E） | **PASS** |
| **长上下文 NIAH 32K / 128K / 550K（满 1M 桶）** | 32K (`30,826 tok`) `QNT-9104-DELTA` **PASS**；128K (`123,663 tok`, `9.3%` KV) `HYPER-5582-ORION` **PASS** (`1,316 tok/s`) | **在线 128K NIAH (`123,285 tok`) `GALAXY-8841-APEX` PASS**（`81.13 s`, `1,520 tok/s`）；**在线 550K NIAH (`550,092 tok`, `40.7%` KV) `TITAN-9942-NOVA` PASS**（`310.56 s`, **`1,771 tok/s`**，实机打穿 `4067` 512K 桶 + `8128` 满 1M 桶 + `qsa_blk_bucket=8192` 满 1M Decode 图） | **100% 精确命中，零 OOM / 零碎片** |
| **CORS / SIGPIPE / Recipe Cache** | — | `CORS=*`，断连后返回 `'ALIVE'`，持久化缓存 `613 MiB`（含 1M 长文桶） | **ALL PASS** |
| **自动化单元测试（CPU + HPU）** | **83 passed, 0 failed** (`12.04 s`) | 含 `test_gaudi2_fp8_ple_hbm_and_cpu_parity` 与 `test_qwen4_metadata_processor_skips_dense_attn_bias` | **100% PASS** |
