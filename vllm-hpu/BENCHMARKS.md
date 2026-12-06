# `Qwen/Qwen4-35B-A3B` 单卡 Intel Gaudi2 实机适配与优化基准记录

记录日期：2026-12-06（Asia/Shanghai）  
部署状态：`accepted_and_committed`（已通过人工实机验收并提交双仓库，`vllm-gaudi` 提交 `07ebcd39` 已全量部署至单卡 Gaudi2 HL-225 `:8000` 原生 1M 上下文服务并完成全桶持久化预热；已完成 **Phase 7：Prefill 2×+ 与非贪心真实工作负载 Decode 深度优化 — 17 枚 Gaudi2 TPC-C 内核（新增 24 核融合 Prefill QSA Top-512 + 24 核 HC）+ Direct-Slice `tc=128` Rec2×2 GDN + Regime-1 稀疏掩码 FusedSDPA + 自适应 Tile-Union 稀疏 GQA + MTP L40 Prefill 快路径 + 单 DMA 单图编译态异步投机 Decode Prep + 融合单图 `K=2` MTP 草案 + 融合非贪心 Top-K 拒绝采样**，8K–256K Prefill 跃升至 **`9,487–5,536 tok/s`（提速 `1.8–2.4×`，256K TTFT `102.6 s → 47.67 s`，532K NIAH `4,859 tok/s` 100% 召回）**，`temp=1.0, top_k=20, top_p=0.95` 真实工作负载 `BS=1` 1024-out Decode 达 **`137–162 tok/s`（贪心 `163–180 tok/s`）**，24/24 `BS=1/2/4 × 8K–256K` 全通零失败，含 `BS=4 256K` `1.055M` 并发 token）。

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
| **核心运行参数** | `PT_HPU_LAZY_MODE=0`、`PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`、`PT_HPU_RECIPE_CACHE_CONFIG=<cache>,false,4096,false`、`GC_KERNEL_PATH=<build>/libvllm_qwen4_tpc_bundle.so`（17 枚 TPC-C 算子）、`VLLM_QWEN4_PLE_MODE=auto`（端上 HBM FP8 TPC PLE）、`VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1`、`OMP_NUM_THREADS=4`、`VLLM_GRAPH_RESERVED_MEM=0.05`、`VLLM_GDN_COMPUTE_FP32=1`、`VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`、`VLLM_HPU_BF16_MOE_GATHER=1`、`--max-model-len 1048576`、`--no-enable-prefix-caching`、`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`（默认开启 `async_scheduling` + `async_spec_decode`） |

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
| **Phase 4 Pillar 3（Selective FP8 + 1-Layer MTP `K=2`）** | 原生 HPU 1 层 QSA+MoE MTP 投机解码（`0.85 GiB` HBM，Scheme A 双流 hidden，GDN/PLE/QSA 精确按 token 状态回滚，修复混合 `block_table` 组索引与 `attn_block_size`，全区域编译 pre-FC/层/HC/LM head）；BS=1 Code **`84.72 tok/s`**（`2.70` tok/step），Prose **`68.35 tok/s`**，ZH **`68.08 tok/s`** | `68.1–84.7 tok/s` | `31.9–32.6 ms`/step（有效 `11.8–14.7 ms`/tok） | `38.3–47.6×` |
| **⭐ Phase 5（9 枚 Gaudi2 TPC-C 算子 + 单图融合 MTP + Wave-2 优化，原生 1M）** | ① 单文件代理 TPC-C 库 `libvllm_qwen4_tpc_bundle.so`（内置 FNV-1a 版本哈希 + 完整兼容持久化 Recipe Cache）封装 **9 枚原生 Gaudi2 TPC-C 内核**；② 单图零同步融合 Qwen4 MTP 草案器（`6.43 → 2.28 ms`）+ 单图编译态 BF16 贪心拒绝采样（`2.43 → 0.25 ms`）；③ QSA 4-Token 组对齐稀疏 KV 聚合 + MoE `gate+SE` 纵向融合（注：长上下文 8K–262K 压测暴露出固定长度外重编译、同步调度、Page Cache 驱逐 Recipe 与 QSA/PLE/MoE 算子瓶颈，仅 `32.9–43.0 tok/s`） | 短文 `116.9–145.0`；长文 8K–262K `32.9–43.0 tok/s` | 短文 `19.5–20.2 ms`/step；长文 `23.3–30.4 ms`/tok | `18.5–81.4×` |
| **🚀 Phase 6（16 枚 TPC-C 算子 + 零拷贝 TPC FP8 MoE + 端上 HBM PLE + Layout-B 2 阶段 QSA + 异步投机解码 `K=2` + 零重编译 Prefill/Decode）** | 针对 8K–262K `llm-api-benchmark` 低利用率与慢 Decode 逐毫秒拆解并逐项根治：① 新增 **7 枚 Gaudi2 TPC-C 内核**（共 16 枚：`vllm_moe_fp8_w13_silu` + `vllm_moe_fp8_w2_reduce` 零拷贝流式 FP8 MoE、`vllm_qsa_compress` 单波次 Layout-B 压缩、`vllm_qsa_idx_s1/s2` 24 核 VLM 2 阶段 Top-512 精确索引器、`vllm_ple_lookup_fp8` 端上 HPU N-gram 哈希与 20.5 GiB HBM FP8 直查、`vllm_ple_dilated_conv_silu` 融合膨胀卷积、2D 网格 `vllm_qk_norm_rope`）；② 启用 Qwen4 **`async_scheduling` + `async_spec_decode` (`K=2`)**、关闭无用 `use_contiguous_pa`、启用 `hpu_weight_page_cache` 自动 `fadvise(DONTNEED)`（释放 `~56 GiB` 页缓存防止 Recipe 驱逐）及 `_compile` 保留 `dynamic=False`（消除 `var_to_val` 动态图警告）；③ Decode 固定全宽 `qsa_block_table`（1..1M 全上下文共享 **1 张 Decode 图**），Prefill 对 Qwen4 置空无用 `block_list`/`attn_bias` 并收敛至 5 个粗粒度 Query 桶（`128/512/2048/4096/8192`，彻底消除跨上下文重编译与 4–16 GiB 死掩码），以 CPU 标量张量替代 10× `.item()` 同步并编译 QSA Prefill 打分 + 提升 `q_tile=256`；④ `OMP_NUM_THREADS=4` + 向量化 `_create_decode_input_data` | 贪心 `130.4–140.8 tok/s`（非贪心 `temp=1.0` `~114–128 tok/s`；Prefill `2,550–4,140 tok/s`） | `~15.3 ms`/step（非贪心 `~16.7 ms`） | `73.3–85.8×`（Prefill 仍为长上下文瓶颈） |
| **⚡ Phase 7（17 枚 TPC-C + Prefill 2×+ 全栈重构 + 单 DMA/单图 Decode Prep + 融合非贪心 Top-K 拒绝采样 + 并发稳定性修复，默认线上）** | 针对 `llm-api-benchmark.html`（`8K–262K`, `1024 out`, `BS=1/2/4`, `temp=1.0, top_k=20, top_p=0.95`）逐毫秒拆解并攻克 Prefill 与真实非贪心 Decode 全链路瓶颈：① **Kernel #17 `vllm_qsa_prefill_score_topk.c`**（24 核 3-bit 基数 Top-512 + `prefix_sum_64` 精确截断，262K 索引器 `1,960 → 384.3 ms` **`5.1×`**）+ **24 核 `HpuGatedResidual`**（81 次 `211.1 → 117.4 ms`）；② **Direct-Slice `tc=128` Rec2×2 FP32-inv + BF16-MME + FP32-state GDN Prefill**（30L `388.8 → 121.8 ms` **`3.2×`**，共线键稳定 `cos>0.9995`）；③ **Regime-1 单聚合稀疏掩码 `FusedSDPA`**（`<=16K`: 10L `88.6 / 143.3 ms`）+ **自适应 Tile-Union 稀疏 GQA**（`16K–128K` 精确溢出修复，`32K` 10L `286 ms`）；④ **MTP `L40` Prefill 快路径**（`~115 → ~2.5 ms`，非终 chunk 跳过 Attention+MoE+LM head）；⑤ **单 DMA + 单图编译态异步投机 Decode Prep**（消除 `22× H2D + 35× Eager` `4.13 ms/step` 气泡）+ **缓存 `qsa_block_table`** + **单图融合 `K=2` MTP 草案** + **融合非贪心 Top-K/Top-P 拒绝采样**（`temp=1.0, top_k=20, top_p=0.95` 从 `114 → 151+ tok/s`）+ **全量 `torch.compile` 分桶字典缓存** + 修复 `BS=2/4 256K` 并发 `GDN_COMPACT` 槽位回收与长上下文全桶预热 | **非贪心 `137–162 tok/s`**（`8K–256K` 稳态）；**贪心 `163–180 tok/s`**（短文 **`180.1 tok/s`**）；纯 Decode BS=4 **`351.4 / 375.6 tok/s`**；**Prefill `9,487–5,536 tok/s`** | **非贪心 `6.16–7.30 ms`/tok；贪心 `5.55–6.12 ms`/tok**（8K–256K 零衰减） | **Decode `91–101×` vs Ph1（真实非贪心 `+25–41%` vs Ph6）；Prefill `1.8–2.4×` vs Ph6** |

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

---

## 10. Phase 5：Gaudi2 TPC-C 算子移植、单图融合 MTP 与 Wave-2 极致优化（2026-12-06）

### 10.1 架构突破与全部 9 枚 Gaudi2 TPC-C 自定义算子

1. **单文件代理 TPC-C 算子库（`libvllm_qwen4_tpc_bundle.so`）与持久化 Recipe Cache 兼容**：
   - `tools/build_qwen4_tpc.py` 并行编译 9 枚 Gaudi2 TPC-C 内核并打包为 `libvllm_qwen4_tpc_bundle.so`（动态 `dlopen` 转发 `/usr/lib/habanalabs/libtpc_kernels.so`），使 `GC_KERNEL_PATH` 保持单一常规文件路径，彻底兼容 `PT_HPU_RECIPE_CACHE_CONFIG` 磁盘持久化缓存；
   - `glue.cpp` 为所有 `vllm_qwen4_*` GUID 返回 `"*****"` 通用布局（`*layoutCount=1, GLUE_SUCCESS`），并将全部内嵌 ELF 的 FNV-1a 校验和混入 `GetLibVersion()`，确保内核源码变动时自动失效并重建缓存；
   - 全部 9 枚自定义算子在 `torch.compile(backend="hpu_backend", dynamic=False, fullgraph=True)` 下实测 **0 图断点**。
2. **9 枚实机验证 Gaudi2 TPC-C 算子清单**（均位于 `vllm_gaudi/ops/hpu_qwen4_tpc/`，支持 `VLLM_QWEN4_DISABLE_TPC=1` 一键回退）：
   - `vllm_qwen4_gdn_conv_bf16`（`vllm_gdn_conv_silu.c`）：槽位索引 4-tap 因果 Conv1d + SiLU + 直出完整 `st_len`（Qwen4 `st_len=5` 零前缀直写，消除 30 层 `new_zeros + torch.cat`）；
   - `vllm_qwen4_gdn_rec_norm_f32` / **`vllm_qwen4_gdn_rec_norm_bf16`**（`vllm_gdn_rec_norm.c` + `vllm_gdn_rec_norm_bf16.c`）：4×16 分块状态递推 + RMSNorm + 门控融合，原生支持 vLLM 默认 BF16 `ssm_state`（HBM 读写减半，VLM 内全 FP32 递推，`out cos=0.999996` / `state cos=1.000000`）及 Qwen4 `output_gate_type="sigmoid"` 与 `silu/swish` 双门控，全部 **30 层 GDN TPC-C 激活**；
   - `vllm_qwen4_hc_combine_norm_bf16`（`vllm_hc_combine_rmsnorm.c`）：单波次 HyperConnection 残差注入 + 分组 GemmaRMSNorm（单舍入 FP32 FMA）；
   - `vllm_qwen4_hc_gate_mix_bf16`（`vllm_hc_gate_mix.c`）：单波次 `sigmoid(up) * xn` 跨流均值混合；
   - `vllm_qwen4_moe_silu_quant_fp8`（`vllm_moe_silu_mul_quant.c`）：单波次 `SiLU(gate) * up` + Gaudi2 Safe 动态 FP8 量化（幅值字节严格 `<= 0x76`、零 NaN）；
   - `vllm_qwen4_moe_router_topk_f32`（`vllm_moe_router_topk8.c`）：单波次 256 专家 Softmax + Top-8 + 归一化；
   - `vllm_qwen4_qk_norm_rope_bf16`（`vllm_qk_norm_rope.c`）：单波次 Q/Gate 拆分 + Q/K GemmaRMSNorm + NeoX Partial-RoPE64；
   - `vllm_qwen4_quant_fp8`（`vllm_quant_fp8.c`）：单波次 VLM 缓存（`K<=4096`）+ 双遍回退（`K>4096`）Gaudi2 Safe（`<= 0x76`）逐行动态 FP8 量化，实测较 PyTorch `cast_to_fp8_v2` 提速 **`1.22–1.29×`**（`5.95 → 4.67 µs/op`）。
3. **Stage B.2：端到端非主干胶水消除（单步再压 `-15.3 ms`！）**：
   - **单图零同步融合 Qwen4 MTP 草案器**（`HpuQwen4MoeMTP.propose_qwen4_decode_fused` + `hpu_eagle.py:prepare_decode_tensors`）：将 `embed_tokens + _project_inputs + layer[0] + hyper_connection_mixer + lm_head + argmax + RoPE` 压入每步 1 张静态编译图，97.7% 非跨块步全程在 HPU 完成 `slot_mapping` / `qsa_logical_positions` 递推（零 HPU→CPU 同步），跨 128 块边界无缝回退 CPU，`5_mtp_drafter_propose` 由 **`6.43 ms`（含同步 `10.60 ms`）降至 `2.28–2.40 ms`（`2.7–4.5×`）**；
   - **单图编译态 BF16 贪心拒绝采样**（`hpu_rejection_sampler.py:_greedy_rejection_sample_fused`）：直接在 BF16 logits 上 `argmax` 并缓存 `num_drafts` 设备张量，免去 FP32 转换与 248K 词表拷贝，`3b_rejection_sampler` 由 **`2.425 → 0.250 ms`（`9.7×`）**；
   - **连续前缀视图采样元数据**（`hpu_input_batch.py`）：对 `[0..n-1]` 连续前缀使用零拷贝切片 `t[:n]`，`3a_prepare_sampling` 由 **`0.946 → 0.058 ms`（`16.3×`）**；
   - **编译态 RoPE 表生成**（`qwen4_moe.py:_compute_rope_cs128`）：`2a_build_step_metas` 由 **`1.034 → 0.281 ms`（`3.7×`）**。
4. **Wave-2 实证筛选（严格 A/B 门控，仅保留实测胜出项）**：
   - **保留 — QSA 4-Token 组对齐稀疏 KV 聚合**（`_sparse_gqa_tile`）：将 `key_cache/value_cache` 按 `[total_groups, 4, 2, 256]` 视图一次 `index_select` 聚合 512 选中组 + 1 开放尾组（513 次 4 KiB 连续突发替代 2176 次 1 KiB 散读，取消 124 列冗余填充），实测与逐 token 参考 **`max_err = 0.00e+00` 逐位等价**、10L 16K 提速 `1.085×`、16K 全步降至 **`21.04 ms min`**；
   - **保留 — 零额外 HBM MoE `gate + shared_expert_gate + shared_expert.gate_up` 纵向融合**：通过 `.weight.data` 视图重别名消除 82 次独立小 MME GEMM（含 41 次单列 GEMM），0 字节额外显存；
   - **保留 — Qwen4 Decode Runner 跳过无用稠密分页缓冲**（`hpu_model_runner.py`）：跳过 `block_tables_list` 构造、`get_habana_paged_attn_buffers` 及 3 次 H2D 拷贝，直接 C++ 切片构造 `qsa_block_table`；
   - **已回退验证项**：Decode Super-Block（`SB=4: 15.22 ms`, `SB=10: 15.39 ms` 均弱于 `SB=1: 14.38 ms`，因区域编译共享单一 GDN/QSA Recipe 且 `EAGER_PIPELINE` 完美重叠启动开销）；GDN `qkvz+ba`（`12352` 非 128 对齐，`0.98×`）与 QSA `qkv+idx`（`1.01×` 噪声）纵向融合已回退保持代码精简。

### 10.2 Phase 5 离线引擎单步剖析与吞吐对比（`Qwen4-35B-A3B-Gaudi2-FP8`）

| 剖析阶段（BS=1, `K=2`） | Phase 4.5 基线 | **Phase 5（TPC-C + 融合 MTP + Wave-2）** | 提速 |
|---|---:|---:|---:|
| `1_prepare_inputs` | `2.24 ms` | **`1.143 ms`**（min `1.044 ms`） | **`1.96×`** |
| `2a_build_step_metas`（RoPE cs128） | `1.034 ms` | **`0.349 ms`**（min `0.281 ms`） | **`2.96×`** |
| `2_target_model_forward`（短上下文） | `21.10 ms` | **`14.584 ms`**（min `14.181 ms`） | **`1.45×`** |
| `3a_prepare_sampling` | `0.946 ms` | **`0.065 ms`**（min `0.058 ms`） | **`14.6×`** |
| `3b_rejection_sampler` | `2.425 ms` | **`0.292 ms`**（min `0.250 ms`） | **`8.3×`** |
| `5_mtp_drafter_propose`（2 步草案） | `6.43 ms` | **`2.402 ms`**（min `2.277 ms`） | **`2.68×`** |
| **`9_TOTAL_sample_tokens`（短上下文）** | `35.42 ms`（min `32.38 ms`） | **`20.162 ms`（min `19.477 ms`）** | **`1.76×`** |
| **`9_TOTAL_sample_tokens`（16K 上下文）** | `43.02 ms`（target `26.92 ms`） | **`21.715 ms`（min `21.040 ms`；target `15.35 ms`）** | **`1.98–2.04×`** |
| 离线无同步 `K=0` BS=1（Prose256 / Code128） | `~52 tok/s` | **`83.39 / 80.56 tok/s`** | **`+60.4%`** |
| 离线无同步 `K=2` BS=1（Code128 / Prose256） | `~78.5 / 73.2 tok/s` | **`121.78 / 99.44 tok/s`** | **`+55.1% / +35.8%`** |
| 离线无同步 `K=2` BS=4 混合聚合 | `171.70 tok/s`（`42.9`/req） | **`192.53 tok/s`（`48.13 tok/s/req`）** | **`+12.1%`** |

### 10.3 Phase 5 线上 1M 原生上下文服务实机验收（`:8000`, `gpu_mem=0.88`, `MTP K=2`）

| 验收维度 | Phase 4.5 线上实测 | **⭐ Phase 5 线上实测（TPC-C + 融合 MTP + Wave-2）** | 相对 Phase 4.5 提升 |
|---|---|---|---|
| **最大上下文 & KV 容量** | `1,048,576` / `1,364,288` (`1.30×`) | `1,048,576` / **`1,351,751 tokens` (`1.29×` @ 1M)** | 保持原生 1M |
| **HBM / Host RAM（622K 压测后）** | `91,918 MiB` / `7.42 GiB` | **`91,972 / 98,304 MiB`**（Engine `91,204 MiB`）/ **`9.2 GiB` 用（余 `81 GiB`）** | 0 额外权重显存 |
| **BS=1 Live SSE — Code** | `88.35 tok/s` | **`122.97 tok/s` decode**（E2E `109.89 tok/s`, `TTFT=163.0 ms`） | **`+39.2%`** |
| **BS=1 Live SSE — Prose** | `72.03 tok/s` | **`116.88 tok/s` decode**（E2E `105.08 tok/s`, `TTFT=162.2 ms`） | **`+62.3%`** |
| **BS=1 Live SSE — 中文 (ZH)** | `77.47 tok/s` | **`117.57 tok/s` decode**（E2E `105.81 tok/s`, `TTFT=159.8 ms`） | **`+51.8%`** |
| **BS=1 Live SSE — Reasoning (`17*23+19=410`)** | `85.27 tok/s` | **`144.95 tok/s` decode**（E2E `131.10 tok/s`, `TTFT=157.8 ms`；精准拆分 `reasoning_content` 与 `content`） | **`+70.0%`** |
| **并发 HTTP BS=4（4 路混合 SSE 稳态）** | `136.70 tok/s`（`34.18`/user） | **`244.24 tok/s`（`61.06 tok/s/user` E2E**，`avg_TTFT=502.0 ms`） | **`+78.7%`** |
| **Tool Calling (`--tool-call-parser qwen4`)** | PASS | `0.49 s`，精准输出 `get_weather({"city": "Tokyo", "unit": "celsius"})` | **PASS** |
| **多模态 Vision (`320×224` PNG)** | `0.33 s` | **`0.31 s`**，精准回答红圆在左蓝方在右 | **PASS (`9.1×` vs Ph3)** |
| **在线 128K HTTP NIAH (`139,483` prompt tok)** | `123K PASS` | **`PHASE5-8841-APEX` PASS (`100%`)**（含首遇 128K 桶编译 `140.0 s`） | **PASS** |
| **在线 622K 满 1M 桶 HTTP NIAH (`622,283` prompt tok)** | `550K PASS` (`1,771 tok/s`) | **`PHASE5-9942-NOVA` PASS (`100%`)**（`350.0 s`, **`1,778 tok/s`**，打穿 512K 与满 1M 桶） | **PASS** |
| **CORS / SIGPIPE / 持久化 TPC-C 缓存 / 日志健康** | PASS | `CORS=*`，断连后立即 `'ALIVE'`，磁盘缓存 **`362 MiB`**（含 1M 桶），**`0 defrag` / `0 ERROR`** | **ALL PASS** |
| **自动化单元测试（CPU + Gaudi2 HPU）** | 83 passed | **`139 passed, 0 failed` (`17.29 s`)**（新增 `test_hpu_qwen4_tpc.py` 56 项全内核精度/FP8 安全/零断点/回退测试） | **100% PASS** |

---

## 11. Phase 6：8K–262K 端到端耗时拆解与 16 枚 TPC-C 算子极致优化（2026-12-06）

### 11.1 问题根因拆解（为何 Phase 5 长上下文 Decode 跌至 `32.9–43.0 tok/s` 且 `hl-smi` 利用率仅 `28–49%`）

复现 `llm-api-benchmark.html`（8K→262K，`max_tokens=512`）并对线上 `EngineCore` 进行逐阶段（`torch.hpu.Event` + `cProfile` + `TORCH_LOGS="graph_breaks"`）剖析，定位到 **6 大核心瓶颈**：

1. **Host Page Cache 触发 Synapse Recipe 反复驱逐 + 动态图泄漏**：
   - 55.7 GiB 权重加载后滞留 Linux 页缓存，导致 Synapse 将页缓存计为已用内存并在每次插入新 Recipe 时驱逐旧缓存；叠加 `_compile(module, **config_overrides)` 未继承 `dynamic=False` 触发动态图与 `FutureWarning: var_to_val`。
   - **修复**：在 `hpu_weight_page_cache.py` 为 Qwen4 开启异步 `posix_fadvise(POSIX_FADV_DONTNEED)`（实测 33 分片全清，Host 可用内存升至 **`84–86 GiB`**）；修复 `_compile` 继承 `dynamic=False`（日志 `var_to_val = 0`）。
2. **Decode / Prefill 随上下文增长触发级联重编译 + 死 `attn_bias` 分配**：
   - Decode 原按 `qsa_blk_bucket` 分级且 MTP 仅看当前步块数导致跨块频繁编译与 CPU 回退；Prefill 原向 `attn_metadata` 传递无用 `block_list=context_blocks_t`，不仅令每个上下文翻倍档位（`64/128/255/510/1018/2035/4067`）重编 30s，还触发 `set_attn_bias()` 分配 4–16 GiB 死掩码张量。
   - **修复**：Decode 固定全宽 `qsa_block_table`（`1..1M` 全上下文复用 **1 张 Decode 图** `('decode', 3*bs, 1, 0, 3)`）并彻底移除 MTP CPU 回退路径；Prefill 对 Qwen4 置 `target_blocks=0` / `block_list=None` 并收敛至 5 档粗粒度 Query 桶（`128/512/2048/4096/8192`），整套 8K–711K 压测全周期仅编译 **4 张 Prompt 图 + 3 张 Decode 图**，磁盘 Recipe Cache 体积由 `362 MiB` 骤降至 **`93 MiB`**。
3. **MoE、QSA、PLE 仍有高带宽/多核碎片开销（新增 7 枚 Gaudi2 TPC-C 内核，共 16 枚）**：
   - `vllm_moe_fp8_w13_silu.c` + `vllm_moe_fp8_w2_reduce.c`：零拷贝流式 FP8 MoE（免 `index_select` 权重拷贝，`T=1..12` 全覆盖，实测较 MME `fp8_gemm_v2` 全档提速：`T=1: 57.4 vs 65.4 µs`、`T=3: 80.5 vs 100.0 µs`、`T=6: 121.3 vs 165.9 µs`、`T=12: 218.3 vs 263.1 µs`），并释放 MME 与 `shared_expert` 并发执行；
   - `vllm_qsa_compress.c`：单波次完成 4-token raw key ring 更新 + 均值 + GemmaRMSNorm + NeoX RoPE64（1D 文本与交错 3D MRoPE）并直写 Layout-B 分页块（`210 µs/L → <5 µs/L`）；
   - `vllm_qsa_idx_s1.c` + `vllm_qsa_idx_s2.c`：24 核 VLM 常驻 2 阶段精确 Top-512 索引器（3-bit 基数搜索 + 纯 VPU 64-lane `prefix_sum_64` 精确 512 截断防全零并列跨行溢出 + `vis<=512` 秒退），实测 `T=3` 耗时 **`8K: 51.1 µs` / `64K: 77.8 µs` / `128K: 100.1 µs` / `256K: 144.4 µs`**；
   - `vllm_ple_lookup_fp8.c` + `vllm_ple_dilated_conv_silu.c`：100% 端上 HPU 64 位符号回绕乘法 N-gram 哈希 + Barrett 精确取模/分片 + 20.5 GiB HBM FP8 直查 + 融合 `K=4, dilation=3, st_len=9` 膨胀卷积与 SiLU（零 CPU 哈希、零 H2D、零图断点）；
   - `vllm_qk_norm_rope.c` 升级为 2D 网格 `(num_heads + num_kv_heads, cdiv(rows, 64))` 提升 Prefill/大 Batch 并行度。
4. **同步调度导致的跨步气泡**：
   - 因 PLE 已 100% 端上 HPU 执行，在 `platform.py`、`features.py`、`hpu_model_runner.py` 开启 Qwen4 **`async_scheduling` + `async_spec_decode` (`K=2`)**，关闭 Qwen4 无用 `use_contiguous_pa` / `defrag`，补齐 `uses_mrope` 与 `qsa_logical_positions` 异步 `-delta` 修正及 `_copy_mamba_spec_boundary_states_async`（GDN + PLE + QSA 端上状态边界拷贝）。
5. **Prefill QSA 10× `.item()` HPU→CPU 同步墙与小瓦片碎片**：
   - `cProfile` 定位 `10` 层 QSA Prefill 占 8K Chunk 的 `47%`（`1,073 ms` / `2,266 ms`），且 `visible_groups.max().item()` 导致 `1,328 ms` CPU 阻塞。
   - **修复**：经 `HPUAttentionMetadataV1.qsa_max_vis_grp_cpu` 传递 1 元素 CPU int32 标量张量（消除全部 `.item()` 同步且不触发重编），将 `_score_and_topk_chunk_static` 与 `_merge_topk_pair` 编译为静态图（64/128 块固定步长 + 尾块零填充掩码），并将 `_sparse_gqa_prefill_loop` 瓦片 `q_tile` 从 `64` 升至 **`256`**（4× 减启动次数、HPU 降 `25%`：`384.8 → 291.2 ms`/10L）。
6. **CPU 预处理与 OpenMP 线程开销**：
   - `OMP_NUM_THREADS=4`（替代默认 `32` 线程自旋，实测 BS=1 Decode `187.0 → 193.2 tok/s`，`-0.51 ms/step`）+ `_create_decode_input_data` 跳过无用 `_resolve_block` Python 回调、向量化 dummy slot 填充并复用预分配 `qsa_bt` 缓冲。

### 11.2 严格实机 A/B 淘汰记录（仅保留实测胜出项）

- **淘汰 — Multi-Layer Decode Super-Blocks（`SB=4/10/20/40`）**：实机 `BS=1, K=2` A/B 实测如下（同模型/同 prompt/逐 token 完全一致）：
  - **`SB=1, OMP=4`（区域编译，保留）**：**`193.2 tok/s`（`15.32 ms/step`）**，`fwd_cpu=7.65 ms`，`util=26.8%`，HBM `92.4 GiB`；
  - `SB=1, OMP=8`：`189.3 tok/s`（`15.64 ms/step`），`fwd_cpu=7.70 ms`；
  - `SB=1, OMP=32`：`187.0 tok/s`（`15.83 ms/step`）；
  - `SB=4, OMP=8`：`181.9 tok/s`（`16.27 ms/step`），`fwd_cpu=4.26 ms`；
  - `SB=20, OMP=8`：`154.1 tok/s`（`19.21 ms/step`），`fwd_cpu=3.87 ms`；
  - `SB=40, OMP=8`：`126.1 tok/s`（`23.47 ms/step`），`fwd_cpu=4.44 ms`。
  - **根因结论**：区域编译 `fwd_cpu (7.65 ms)` 已被 `PT_HPU_EAGER_PIPELINE_ENABLE=1` 与异步调度完全藏在 `15.3 ms` HPU 执行背后；合并超大计算图反而降低 Synapse 调度效率与 SRAM 复用并拉长编译。
- **物理天花板与 `hl-smi` 利用率/功耗解读**：单步 `T=3` Decode 实测 `40L` HPU 耗时 `~10.2–11.2 ms`（30L GDN `~7.35 ms` + 10L QSA `~2.85 ms`）+ 2 步 MTP `1.75 ms` + `lm_head`/采样 `~2.0 ms` = **`~15.3 ms/step`**（单步读权与状态 `~6 GB` 属纯 HBM 带宽受限）。`hl-smi` 的 `utilization.aip` 反映 MME 计算阵列占空比，因此在带宽受限的 `BS=1` Decode 阶段稳定在 `20–27% / 155–165 W`，Prefill（8K 计算密集）升至 `38–44% / 250–270 W`，多并发 `BS=4/8` 升至 `37–42% / 226–258 W` — 属 Gaudi2 架构物理特性而非 Host 阻塞。

### 11.3 Phase 6 线上 1M 服务全档位实测对比（对标 `llm-api-benchmark.html`，`max_tokens=512`, `ignore_eos=true`, 低重复自然词表）

#### (A) BS=1 8K–416K 前后对比（Warm 稳态 vs Phase 5 基准）

| 档位 | 实测输入 Tokens | Phase 5 Prefill (TTFT) | **Phase 6 Prefill (TTFT)** | Phase 5 Decode (TPOT) | **Phase 6 Decode (TPOT)** | **Decode 提速** | Phase 5 E2EL | **Phase 6 E2EL** | 接受率 | `hl-smi` Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8K** | `7,841` | `837.7` (`9.80 s`) | **`4,150.3 tok/s` (`1.89 s`)** | `34.9` (`28.7 ms`) | **`140.8 tok/s` (`7.10 ms`)** | **`4.03×`** | `24.45 s` | **`5.52 s`** | `67.7%` | `44%/270W` / `23%/162W` |
| **16K** | `15,800` | `4,003.1` (`4.09 s`) | **`4,131.4 tok/s` (`3.82 s`)** | `43.0` (`23.3 ms`) | **`138.5 tok/s` (`7.22 ms`)** | **`3.22×`** | `15.99 s` | **`7.52 s`** | `65.6%` | `44%/257W` / `24%/159W` |
| **32K** | `31,966` | `3,345.6` (`9.79 s`) | **`4,006.9 tok/s` (`7.98 s`)** | `42.1` (`23.7 ms`) | **`139.3 tok/s` (`7.18 ms`)** | **`3.31×`** | `21.92 s` | **`11.65 s`** | `67.2%` | `38%/234W` / `20%/155W` |
| **65K** | `65,278` | `2,871.5` (`22.83 s`) | **`3,779.7 tok/s` (`17.27 s`)** | `40.9` (`24.4 ms`) | **`130.4 tok/s` (`7.67 ms`)** | **`3.19×`** | `35.31 s` | **`21.19 s`** | `64.1%` | `42%/261W` / `26%/154W` |
| **131K** | `131,414` | `3,341.9` (`39.20 s`) | **`3,193.4 tok/s` (`41.15 s`)** | `68.7` (`14.6 ms`) | **`137.6 tok/s` (`7.27 ms`)** | **`2.00×`** | `46.64 s` | **`44.87 s`** | `68.5%` | `37%/229W` / `23%/162W` |
| **262K** | `263,917` | `2,544.9` (`103.1 s`) | **`2,578.0 tok/s` (`102.4 s`)** | `32.9` (`30.4 ms`) | **`134.7 tok/s` (`7.43 ms`)** | **`4.09×`** | `118.6 s` | **`106.2 s`** | `72.7%` | `35%/213W` / `21%/159W` |
| **416K** | `415,879` | — | **`2,077.3 tok/s` (`200.2 s`)** | — | **`143.7 tok/s` (`6.96 ms`)** | **416K 零衰减** | — | **`203.8 s`** | `80.6%` | `33%/204W` / `27%/164W` |

- **冷启动首轮（清空 Recipe Cache 后）**：首条 12K 请求一次性编译 `('prompt', 1, 8192, 0)` + `('decode', 3, 1, 0, 3)`（TTFT `52.5s`），随后 25K / 50K / 102K / 205K / 416K 全程 **0 次 Decode 重编译、0 次跨上下文 Prefill 重编译**，冷启首轮 Decode 即达 **`130.2–150.4 tok/s`**（`6.65–7.68 ms/tok`），且全部 Recipe 持久化落盘（`93 MiB`）供重启即用。

#### (B) 多路并发 Decode 吞吐扩展（512 output tokens，`K=2` 异步 MTP）

| 并发 `BS` | 聚合 Decode 吞吐 | 单用户速度 | P50 TPOT | 接受率 | `hl-smi` 利用率 (avg/max) | `hl-smi` 功耗 (avg/max) |
|---:|---:|---:|---:|---:|---:|---:|
| **BS=1** | **`152.8 tok/s`** | **`152.8 tok/s`** | **`6.55 ms`** | `74.3%` | `22% / 28%` | `159W / 165W` |
| **BS=2** | **`246.3 tok/s`** | **`123.2 tok/s`** | **`8.19 ms`** | `73.6%` | `21% / 32%` | `176W / 194W` |
| **BS=4** | **`384.6 tok/s`** | **`96.2 tok/s`** | **`10.44 ms`** | `74.8%` | `28% / 37%` | `202W / 226W` |
| **BS=8** | `295.3 tok/s`* | `36.9 tok/s` | `30.13 ms` | `72.8%` | `20% / 42%` | `180W / 258W` |

*\*注：`BS=4` (`T=12`) 命中零拷贝 TPC-C FP8 MoE（`direct_3d_max=12`）达峰值 **`384.6 tok/s`**；`BS=8` (`T=24`) 自动回退去重 MME FP8 MoE。*

#### (C) Phase 6 全量功能与稳定性回归验收（`:8000` 线上实测）

| 验证项 | 实测结果 | 状态 |
|---|---|---|
| **在线 178K HTTP NIAH (`177,797` prompt tok, 50% 深度)** | `60.89 s`（`2,920.1 tok/s`），精确召回 `'GAUDI2-COBALT-84927'` | **PASS (`100%`)** |
| **在线 711K 满 1M 桶 HTTP NIAH (`711,492` prompt tok, 60% 深度)** | `473.31 s`（`1,503.2 tok/s`），精确召回 `'AURORA-QUARTZ-31759'`，HBM 稳定 `93.7 GiB` 零溢出 | **PASS (`100%`)** |
| **多模态 Vision（`224×224` PNG, 3D MRoPE + 端上 PLE）** | `prompt_tokens=101`，精确回答 `'Red'` | **PASS** |
| **Tool Calling (`--tool-call-parser qwen4`)** | `0.48 s`，精确输出 `get_weather({"city": "Tokyo"})` | **PASS** |
| **Reasoning Parser (`--reasoning-parser qwen4`)** | 精准拆分 `reasoning='180 / 2.5 = 72 km/h.'` 与 `content='**72 km/h**...'` | **PASS** |
| **SIGPIPE 断连韧性 & CORS 预检** | 流式强拆 TCP socket 后 `0.31 s` 返回 `'ALIVE'`；`OPTIONS` 返回 `200` + `access-control-allow-origin: *` | **PASS** |
| **日志健康 / 内存 / 持久化缓存（711K 压测后）** | `var_to_val = 0`、`ERROR = 0`、`defrag = False`；HBM `93,030 / 98,304 MiB`（零泄漏）；Host RAM 仅用 `6.5 GiB`（余 **`84 GiB`**）；Recipe Cache **`93 MiB`** | **ALL PASS** |
| **自动化单元测试（CPU + Gaudi2 HPU）** | **`117/117`** Qwen4 + TPC-C 单测全通（`16.93 s`，含全部 16 枚 TPC-C 算子数值精度/FP8 安全/全零并列防溢出/`fullgraph=True` 零断点/回退）+ `28/28` `test_hpu_gdn_decode_count.py` 全通 | **100% PASS** |

---

## 12. Phase 7：8K–256K Prefill 2×+ 重构与真实非贪心 Decode 全栈优化（2026-12-06）

### 12.1 逐毫秒瓶颈拆解（`L=8192` Prefill 预算 & `BS=1, K=2` 真实非贪心 Decode 预算）

#### (A) 单 `8,192`-token Prefill Chunk 实测毫秒拆解（单卡 Gaudi2 HL-225）

| 模块（层数 / 调用次数） | Phase 6 实测耗时 | **Phase 7 实测耗时** | 提速 | 关键技术方案 |
|---|---:|---:|---:|---|
| **30L GDN Prefill** | `388.8 ms` (`12.96 ms/L`) | **`121.8 ms` (`4.06 ms/L`)** | **`3.19×`** | Direct-Slice `tc=128` 递归 `2×2` 块求逆（`8→16→32→64→128` 零拷贝切片）+ FP32 逆/状态 + BF16 MME；共线键验证 `o_cos=0.999769, s_cos=0.999518` |
| **81× `HpuGatedResidual`** | `211.1 ms` | **`117.4 ms`** | **`1.80×`** | `vllm_hc_combine_rmsnorm.c` & `vllm_hc_gate_mix.c` 升级 24 核 1D 网格（消除小核并发欠载） |
| **10L QSA 索引器 Top-512** | `8K: ~75 ms` → `262K: 1,960 ms` | **`8K: 17.0 ms` / `32K: 44.0 ms` / `65K: 90.3 ms` / `131K: 185.4 ms` / `262K: 384.3 ms`** | **`4.4–5.1×`** | **Kernel #17 `vllm_qsa_prefill_score_topk.c`**（24 核 3-bit 基数 Top-512 + 纯 VPU 64-lane `prefix_sum_64` 精确截断，消除 PyTorch `relu+sum+where+topk+gather+merge`），同步修复 `s1/s2` 并列边界并放宽管线排水至 `active_blocks > 2048` 每 8 chunk |
| **10L QSA 稀疏 GQA** | `567 ms` (`q_tile=256`) | **`8K: 88.6 ms` / `16K: 143.3 ms` / `32K: 286 ms` / `>64K: 507 ms`** | **`2.0–6.4×`**（`<=32K`） | ① **Regime-1 单聚合稀疏掩码 `FusedSDPA`**（`<=16K`, `<=128` 块，零排序零同步）；② **自适应 Tile-Union 稀疏 GQA**（`16K–128K` 成本模型选 `u_cap` + 定步长 `rep_fn` 精确修复溢出瓦片）；③ `>128K` 直走共享编译 `q_tile=256` 避免无效排序（已实证受限于 HBM 68.8 GB 聚合带宽上限 `32.4 ms/L`） |
| **MTP `L40` Prefill** | `~95–125 ms` / chunk | **`~2.5 ms`** / chunk | **`~40×`** | `forward_qwen4_prefill_fast`：单图全量写 `L40` KV/压缩/ring 缓存；非终 chunk 跳过全部 Attention+MoE+LM head；终 chunk 仅对 `[B]` 末 token 跑 Attention+MoE |
| **40L FP8 MoE (256E top8) + 线性/Conv/PLE** | `~466 ms` (`320.9` MoE + `145` 线性) | `~466 ms`（已逼近 MME/HBM 屋顶） | — | 全部按静态分桶字典缓存（`GDN / QSA TPC / Regime1 / Sort / Scatter / Tile / MTP KV` 6 处分桶），杜绝 12 档 Prompt 桶触碰 Dynamo `recompile_limit=8` |

> **实机淘汰路径记录（仅保留实测净收益项）**：
> - **Hot-Cold 拆分（`HC64`, `tau=8/12/16`）**：在真实 Qwen4-35B-A3B 权重下，跨 64 token 的 Top-512 支撑分布不够 Zipf 集中（冷组上限仍达 `445–508 / 513`），虽成功验证 `sdpa_recomp_fwd_non_dropout` LSE 合并精度（`cos=0.9990`），但净耗时无优势，已放弃。
> - **TPC-C 直算分页稀疏 GQA（`T_q=1`）**：单层 `275 GFLOPs` 在 Gaudi2 TPC VPU（`4.8–9.6 TFLOPS`）仅算力即需 `29–57 ms/L`（远慢于 MME `432 TFLOPS` = `0.64 ms/L`），按周期屋顶算术放弃。
> - **FP32 `bmm_gqa` Tile-Union**：显存临时分块过大，已移除。

#### (B) 真实非贪心 Decode 拆解与根治（`temp=1.0, top_k=20, top_p=0.95`, `BS=1, K=2`）

- **Phase 6 痛点**：`[DEC_PROF]` 实测单步 `16.7 ms`（非贪心仅 `114–128 tok/s`），其中 `_prepare_decode_inputs` 独占 **`4.13 ms/step`**（`prep_cpu=2.33 ms` + `prep_hpu=1.80 ms`，源于 `~22` 次零散 `async_h2d_copy` 与 `~35` 个 Eager HPU 算子），且非贪心采样回退至 2 次 248K 全词表排序 + Eager Softmax/RNG。
- **Phase 7 根治**：
  1. **单 DMA + 单图编译态 Qwen4 Decode Prep**（`_get_compiled_qwen4_decode_prep_fn`）：将 19 组元数据打包为 **1 个连续 `int32` 张量**（`~184 B` 仅 1 次 H2D DMA），在 **1 张编译 HPU 图** 内完成 `-delta` 偏移修正、`slot_variants` 选择、Mamba/GDN 候选槽选取与草稿拼装；
  2. **跨步缓存 `qsa_block_table_t`**：99% 步数块表不变，零 H2D 零拷贝直接复用 HPU 张量；
  3. **单图融合 `K=2` MTP 草案器（`_fused_k2_draft_fn`）**：2 步草稿（含 `embed + project + L40 QSA+MoE + HC + lm_head + argmax`）融合进 1 张编译 HPU 图；
  4. **单图融合非贪心 Top-K / Top-P 拒绝采样（`_random_rejection_sample_topk_fused`）**：在 `top_k <= 64/256` 子空间一次性完成温度缩放、严格 Top-K/Top-P 掩码、奖励 token 采样与精确残差恢复，免除 248K 全词表排序与 Eager 同步；
  5. **修复 `BS=2/4` 并发与 `256K` 失败根因**：修复 `GDN_COMPACT` 并发完成槽位追踪，同步预热 12 档 Prompt 桶（含长上下文 `qsa_bt=8192` 尾桶）与 `BS=1/2/4` 贪心/非贪心解码图，全量 24/24 压测 `GDN_COMPACT_WARN=0`、`RECOMPILE_LIMIT=0`。

---

### 12.2 Phase 7 线上 1M 服务全套实测对比（对标 `llm-api-benchmark.html`，`max_tokens=1024`, `ignore_eos=true`, 100% 唯一低重复文本）

#### (A) `BS=1` 8K–256K 前后对比（默认 `temp=1.0, top_k=20, top_p=0.95` & 贪心 `temp=0.0`，`1024 out`，Warm 稳态）

| 档位 | 实测输入 Tokens | Phase 6 Prefill (TTFT) | **Phase 7 Prefill (TTFT)** | **Prefill 提速** | Phase 6 非贪心 Decode | **Phase 7 非贪心 Decode (TPOT)** | **Phase 7 贪心 Decode (TPOT)** | Phase 6 E2EL | **Phase 7 E2EL (非贪心 / 贪心)** | `hl-smi` Prefill / Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **8K** | `8,054` / `8,237` | `3,900` (`~2.1 s`；冷首轮 `1,372`) | **`9,487.4 tok/s` (`0.85 s`)**（`8,237`: `8,298` / `0.99 s`） | **`2.43×`** | `~115 tok/s` | **`151.2–162.4 tok/s` (`6.16–6.61 ms`)** | **`172.3 tok/s` (`5.80 ms`)** | `~11.0 s` | **`7.62 s` / `6.93 s`** | `46% / 264W` / `28% / 173W` |
| **16K** | `16,698` / `16,460` | `4,140` (`3.96 s`) | **`8,295.9–8,380.3 tok/s` (`1.96–2.01 s`)** | **`2.02×`** | `~113 tok/s` | **`147.5 tok/s` (`6.78 ms`)** | **`173.4 tok/s` (`5.77 ms`)** | `~13.0 s` | **`8.95 s` / `7.86 s`** | `36–44% / 229–271W` / `28% / 174W` |
| **32K** | `33,409` / `33,033` | `3,960` (`8.27 s`) | **`7,261.8–7,469.4 tok/s` (`4.42–4.60 s`)** | **`1.89×`** | `~128 tok/s` | **`158.0 tok/s` (`6.33 ms`)** | **`179.6 tok/s` (`5.57 ms`)** | `~16.3 s` | **`11.08 s` / `10.12 s`** | `38–46% / 237–277W` / `23% / 173W` |
| **64K** | `65,989` / `65,976` | `3,710` (`17.6 s`) | **`6,514.8–6,567.0 tok/s` (`10.05–10.13 s`)** | **`1.77×`** | `~123 tok/s` | **`152.4 tok/s` (`6.56 ms`)** | **`163.4 tok/s` (`6.12 ms`)** | `~26.0 s` | **`16.84 s` / `16.31 s`** | `42–49% / 257–295W` / `26% / 173W` |
| **128K** | `132,082` / `132,097` | `3,210` (`40.8 s`) | **`5,841.8–5,977.2 tok/s` (`22.10–22.61 s`)** | **`1.86×`** | `~118 tok/s` | **`137.0 tok/s` (`7.30 ms`)** | **`169.6 tok/s` (`5.90 ms`)** | `~49.5 s` | **`30.07 s` / `28.13 s`** | `41–53% / 251–327W` / `21% / 175W` |
| **256K** | `263,888` / `272,631` | `2,550` (`102.6 s`) | **`5,535.6 tok/s` (`47.67 s`)** | **`2.17×`** | `~120 tok/s` | **`144.1 tok/s` (`6.94 ms`)** | **`164.5 tok/s` (`6.08 ms`)** | `~111.1 s` | **`54.77 s` / `55.86 s`** | `42–46% / 255–280W` / `24% / 176W` |

#### (B) 多并发 `BS=2` & `BS=4` 全档位 8K–256K 实测（`temp=1.0, top_k=20, top_p=0.95`, `1024 out` — 24/24 全部成功！）

| 并发 / 档位 | 均输入 | Prefill 吞吐 | Decode 聚合吞吐 | TTFT P50 / P95 | TPOT P50 | E2EL P50 / P95 | 状态（vs Phase 6） |
|---|---:|---:|---:|---:|---:|---:|---|
| **BS=2 — 8K** | `8,252` | **`8,081.0 tok/s`** | **`251.2 tok/s`** | `1.86 / 2.04 s` | `7.47 ms` | `9.68 / 10.01 s` | **PASS**（Phase 6 `~175 tok/s` → **`+43.5%`**） |
| **BS=2 — 16K** | `16,510` | **`7,128.2 tok/s`** | **`221.7 tok/s`** | `3.42 / 4.63 s` | `7.73 ms` | `12.54 / 12.65 s` | **PASS**（Phase 6 `~150 tok/s` → **`+47.8%`**） |
| **BS=2 — 32K** | `32,982` | **`7,479.3 tok/s`** | **`180.6 tok/s`** | `5.23 / 8.82 s` | `7.57 ms` | `16.53 / 16.56 s` | **PASS**（Phase 6 `~115 tok/s` → **`+57.0%`**） |
| **BS=2 — 64K** | `65,996` | **`6,488.5 tok/s`** | **`116.9 tok/s`** | `10.90 / 20.34 s` | `7.37 ms` | `27.88 / 28.41 s` | **PASS**（Phase 6 `~78 tok/s` → **`+49.9%`**） |
| **BS=2 — 128K** | `131,902` | **`5,943.4 tok/s`** | **`67.3 tok/s`** | `22.98 / 44.38 s` | `8.77 ms` | `51.58 / 53.36 s` | **PASS**（Phase 6 `~42 tok/s` → **`+60.2%`**） |
| **BS=2 — 256K** | `263,928` | **`5,510.5 tok/s`** | **`36.4 tok/s`** | `48.41 / 95.79 s` | `8.70 ms` | `103.72 / 104.69 s` | **PASS**（Phase 6 **失败** → 稳定通过！） |
| **BS=4 — 8K** | `8,245` | **`6,548.1 tok/s`** | **`289.5 tok/s`** | `2.84 / 5.04 s` | `10.92 ms` | `15.83 / 15.97 s` | **PASS**（Phase 6 `210.5 tok/s` → **`+37.5%`**） |
| **BS=4 — 16K** | `16,488` | **`8,162.2 tok/s`** | **`250.3 tok/s`** | `4.83 / 8.08 s` | `11.64 ms` | `18.77 / 19.15 s` | **PASS**（Phase 6 `~162 tok/s` → **`+54.5%`**） |
| **BS=4 — 32K** | `32,987` | **`7,299.8 tok/s`** | **`170.6 tok/s`** | `9.67 / 18.07 s` | `14.48 ms` | `28.77 / 29.22 s` | **PASS**（Phase 6 `~107 tok/s` → **`+59.4%`**） |
| **BS=4 — 64K** | `65,938` | **`6,441.5 tok/s`** | **`97.5 tok/s`** | `21.15 / 40.95 s` | `20.86 ms` | `52.15 / 52.81 s` | **PASS**（Phase 6 `~60 tok/s` → **`+62.5%`**） |
| **BS=4 — 128K** | `131,908` | **`5,895.0 tok/s`** | **`52.3 tok/s`** | `45.19 / 89.50 s` | `32.70 ms` | `100.78 / 101.19 s` | **PASS**（Phase 6 `~31 tok/s`, P95 `165s` → **`+68.7%`**, P95 **`-75.5 s`**） |
| **BS=4 — 256K** | `263,725` | **`5,443.8 tok/s`** | **`25.9 tok/s`** | `96.94 / 193.78 s` | `59.63 ms` | `205.72 / 206.81 s` | **PASS**（Phase 6 **失败** → `1.055M` 并发 token 零错误通过！） |

*注：`BS=2/4` 在 `64K–256K` 并发测得的有效 Decode 吞吐随上下文线性下降，源于首条请求完成 Prefill 进入 Decode 时后续请求的 Chunked Prefill 仍在串联抢占计算时间；Phase 7 将 Prefill 提速 `1.8–2.4×` 后，同档位 `BS=2/4` Decode 吞吐同步提升 `+44% ~ +69%`。纯并发 Decode（`256 tok` 短输入、`1024 out`）实测：**BS=1 `151.3 / 180.1 tok/s`**、**BS=2 `236.5 / 275.9 tok/s`**、**BS=4 `351.4 / 375.6 tok/s`**（非贪心 / 贪心）。*

#### (C) Phase 7 全量功能、长上下文 NIAH 与稳定性回归验收（`:8000` 线上实测）

| 验证项 | 实测结果 | 状态 |
|---|---|---|
| **在线 128K HTTP NIAH (`135,489` prompt tok, 50% 深度)** | **`22.98 s` (`5,895.4 tok/s`)**，100% 精确召回 `'NOVA-7492-BERYL'` | **PASS (`100%`)** |
| **在线 512K HTTP NIAH (`532,006` prompt tok, 50% 深度)** | **`109.48 s` (`4,859.3 tok/s`)**，100% 精确召回 `'ORION-8361-TOPAZ'` | **PASS (`100%`)** |
| **多模态 Vision（`320×224` PNG, 3D MRoPE + 端上 PLE）** | **`0.19 s`**（`prompt_tokens=105`），精确回答 `'Red circle, blue square'` | **PASS** |
| **Tool Calling (`--tool-call-parser qwen4`)** | 精确输出 `get_weather({"city": "Tokyo", "unit": "celsius"})` | **PASS** |
| **Reasoning Parser (`--reasoning-parser qwen4`)** | 精准拆分 `reasoning` 与 `content`（`17*23+19=410` 正确） | **PASS** |
| **SIGPIPE 断连韧性 & CORS 预检** | 强拆 SSE socket 后立即正常响应；`OPTIONS` 返回 `200` + `access-control-allow-origin: *` | **PASS** |
| **日志健康 / 内存 / 持久化缓存（30 项全量压测 + 512K NIAH 后）** | 运行期 `ERROR = 0`、`GDN_COMPACT_WARN = 0`、`var_to_val = 0`、`recompile_limit = 0`；HBM `93,015 / 98,304 MiB`（零泄漏）；Host RAM 仅用 `6.2 GiB`（余 **`84 GiB`**）；Recipe Cache **`157 MiB`**（12 档 Prompt 短/长桶 + QSA + BS=1/2/4 全部持久化落盘） | **ALL PASS** |
| **自动化单元测试（CPU + Gaudi2 HPU）** | **`210 passed, 0 failed` (`21.79 s`)**（覆盖全部 **17 枚** Gaudi2 TPC-C 算子、Direct-Slice `tc=128` GDN、Regime-1 稀疏 FusedSDPA、Tile-Union + 溢出修复、MTP Prefill 快路径、融合非贪心 Top-K 拒绝采样、单图异步 Decode Prep 及 GDN 全套单测） | **100% PASS** |
