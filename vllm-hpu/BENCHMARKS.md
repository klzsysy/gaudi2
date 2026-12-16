# `Qwen/Qwen4-35B-A3B` 单卡 Intel Gaudi2 实机适配与优化基准记录

记录日期：2026-12-16（Asia/Shanghai）  
部署状态：`accepted_committed`（**Phase 12 Post-Direct 并发调度 + 1M 影子池 + 全量预热**：已通过人工验收并提交 **`vllm-gaudi@741d064`**，基线 `9feb3f7`，9 文件 diff SHA-256 `c8d950c196ad32044cd4997ead71c078cf10d62315c34835cafeec1aaed6d4e5` + **`local-llm-server@8cadef7`**，详见 §19；上一已验收提交：Phase 12 Stages 1–3 `9feb3f7`、Phase 12 Stage 0 `346c373`、Phase 11 `4fd3afc` / `51cfbe1`、Phase 10 `a0f755e1`、Phase 9 `b3a0e531`、Phase 1–8 `ebabe124`）。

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
| **核心运行参数** | `PT_HPU_LAZY_MODE=0`、`PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0`、`PT_HPU_RECIPE_CACHE_CONFIG=<cache>,false,4096,false`、`GC_KERNEL_PATH=<build>/libvllm_qwen4_tpc_bundle.so`（**23 枚** TPC-C 算子）、`VLLM_QWEN4_PLE_MODE=auto`（端上 HBM FP8 TPC PLE）、`MAX_NUM_BATCHED_TOKENS=8320`、`VLLM_HPU_PREFILL_CHUNK_CAP=8192`、`VLLM_HPU_MIN_PREFILL_CHUNK=2048`、`VLLM_HPU_MAX_PREFILLS_PER_STEP=1`、`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48`、`VLLM_HPU_PREFILL_CHUNK_ALIGN=128`、`VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1`、`OMP_NUM_THREADS=4`、`VLLM_GRAPH_RESERVED_MEM=0.05`、`VLLM_GDN_COMPUTE_FP32=1`、`VLLM_HPU_FSDPA_Q_TILE_ENABLE=1`、`VLLM_HPU_BF16_MOE_GATHER=1`、`--max-model-len 1048576`、`--max-num-seqs 12`、`--no-enable-prefix-caching`、`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`（默认开启 `async_scheduling` + `HPUAsyncScheduler` + `async_spec_decode` + `5 GiB` 虚拟映射 FP8 KV 影子缓存，`1,058,833` 无损 BF16 主 KV） |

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
| **⚡ Phase 7（17 枚 TPC-C + Prefill 2×+ 全栈重构 + 单 DMA/单图 Decode Prep + 融合非贪心 Top-K 拒绝采样 + 并发稳定性修复）** | 针对 `llm-api-benchmark.html`（`8K–262K`, `1024 out`, `BS=1/2/4`, `temp=1.0, top_k=20, top_p=0.95`）逐毫秒拆解并攻克 Prefill 与真实非贪心 Decode 全链路瓶颈：① **Kernel #17 `vllm_qsa_prefill_score_topk.c`**（24 核 3-bit 基数 Top-512 + `prefix_sum_64` 精确截断，262K 索引器 `1,960 → 384.3 ms` **`5.1×`**）+ **24 核 `HpuGatedResidual`**（81 次 `211.1 → 117.4 ms`）；② **Direct-Slice `tc=128` Rec2×2 FP32-inv + BF16-MME + FP32-state GDN Prefill**（30L `388.8 → 121.8 ms` **`3.19×`**，共线键稳定 `cos>0.9995`）；③ **Regime-1 单聚合稀疏掩码 `FusedSDPA`**（`<=16K`: 10L `88.6 / 143.3 ms`）+ **自适应 Tile-Union 稀疏 GQA**（`16K–128K` 精确溢出修复，`32K` 10L `286 ms`）；④ **MTP `L40` Prefill 快路径**（`~115 → ~2.5 ms`，非终 chunk 跳过 Attention+MoE+LM head）；⑤ **单 DMA + 单图编译态异步投机 Decode Prep** + **缓存 `qsa_block_table`** + **单图融合 `K=2` MTP 草案** + **融合非贪心 Top-K/Top-P 拒绝采样** + **全量 `torch.compile` 分桶字典缓存** + 修复 `BS=2/4 256K` 并发 `GDN_COMPACT` 槽位回收 | 非贪心 `137–162 tok/s`；贪心 `163–180 tok/s`；纯 Decode BS=4 `351.4 / 375.6 tok/s`；Prefill `9,487–5,536 tok/s` | 非贪心 `6.16–7.30 ms`/tok；贪心 `5.55–6.12 ms`/tok | Decode `91–101×` vs Ph1；Prefill `1.8–2.4×` vs Ph6 |
| **🔥 Phase 8（P0–P4：19 枚 TPC-C + 零拷贝高并发 Decode MoE `T<=128` + 鸽巢零溢出 3D Prefill MoE + 全 1M 双层 `t_q=32/16` Tile-Union + 双精度标量 FP8 预填充 + 防碎块并发调度，已验收 `ebabe124`）** | 针对用户 `Conc=1,2,4,8 × 8K–262K` Roofline 复盘一次性落地全部 P0–P4：① **P0**：零拷贝 TPC-C MoE 上限由 `T=12` 升至 **`T=128`**（`T=18/24` 较旧 GatherDense 快 `1.87×`、较 HabanaOp 快 `6.3–8.2×`），`MAX_NUM_SEQS=12` 构造精确指数分桶 `[1,2,4,6,8,12]`（消除 `BS=8→10` 25% 空算），预热扩展至 `BS=2,4,6,8` 贪心+非贪心；② **P1**：开启 `VLLM_HPU_MIN_PREFILL_CHUNK=2048` 根除多并发剩余预算极小碎块 Pass（消除 `C=8 8K` `4.5×` 崩塌）；③ **P2**：新增 **Kernel #18 `vllm_moe_bin_pack.c`**（24 核分片 8 路流水 `ld_g` + 1 周期 SLM 双输出打包）与 **Kernel #19 `vllm_moe_unpermute_reduce.c`**（0-LUT 384 线程流式反置换加权归约 + 在线精确溢出修复），对 `128 < T <= 2048` 执行鸽巢零溢出 3D `fp8_gemm_v2` Prefill MoE（`T=512/1024/2048` 提速 **`2.35×/1.77×/1.35×`**）；④ **P3**：QSA Tile-Union 升至全 `1M`（`8192` 块）双层自适应 `t_q=32`（`<=64K`）+ `t_q=16`（`64K–1M` 原生头共享 GQA `FusedSDPA`，免 16× 掩码膨胀，10L `507 → 236–354 ms`）；⑤ **P4**：30L `GDN_qkvz` + 10L `QSA_qkv` 双精度标量尺度 FP8 预填充（`T>=1024` 提速 `1.46–1.57×`，`T<1024` Decode 100% 无损 BF16）+ 转换脚本新增 `--scheme moe_attn_lmhead` | **纯 Decode `BS=8`: `383.3 / 421.8 tok/s`、`BS=12`: `470.0 tok/s`；`C=1` Prefill `9,751–5,844 tok/s`；`C=8` Prefill `8,572–5,473 tok/s`（`C=8 8K` `4.09×`、`C=8 128K` 总吞吐 `2.53×`）** | **纯 Decode `BS=8` `17.67–19.85 ms`（较 Ph6 `30.13 ms` 降 `-34%~-41%`）；128K TTFT 破 20s 至 `19.84 s`** | **纯 Decode 峰值 `470 tok/s`（`264×` vs Ph1）；`C=1→8` 全矩阵 24/24 100% 零失败且总吞吐严格单调递增** |
| **⚡ Phase 9（20 枚 TPC-C + Prefill 算力利用率与长上下文 Roofline 压榨，已验收 `b3a0e531`）** | 新增 Kernel #20 `vllm_qsa_prefill_topk_summed.c`（0-LUT，`35 KiB` VLM）+ 排序鸽巢 3D FP8 MoE（扩至 `T<=16384`, `chunk=768`）+ 纯 PyTorch HC + 行主序 `Conv1d+SiLU` + 16H GDN + `rms_norm_fast` + 单张量静态编译 FP8 KV 桶量化 + 原生 `fp8_sdpa`（`<=768K`） | BS=1 Decode 零回退（Code `182.2` / Prose `151.5` / Non-Greedy `134.4 tok/s`）；Prefill 4K–512K **`13,477 / 14,657 / 10,862 / 10,046 / 9,177 / 8,172 tok/s`** | 512K TTFT **`105.8 → 64.3 s`（`-41.5 s`）**；534K NIAH `7,526 tok/s` | Prefill **`+39%..+168%`**；198/198 单测全绿 |
| **🚀 Phase 10（21 枚 TPC-C + 并发 Decode 吞吐崩塌根因修复 + P0–P2 全栈优化，已验收 `a0f755e1`）** | 修复 MTP `draft_vllm_config` 篡改主引擎 `async_scheduling=False`（`qwen4_moe.py:6288`）；P0 按 Token 比例缩放 Decode 优先调度（绕过上游 `prefill_capacity_bound`）+ 单步单 Prefill + 128 对齐；P1 固定容量 Decode Prep；P2a 2D 3-Query 融合 QSA `s1`（`72 KiB` 0-LUT）；P2b 4 路 VPU 流水 `w13_silu`；P2c **Kernel #21 `vllm_vocab_topk_bf16`**（0-VLM 0-LUT）+ 唯一 `PyCodeObject` 消除采样器 `recompile_limit=8` 悬崖 | **纯 Decode 贪心 `BS=1 197.7` / `BS=8 513.0` / `BS=12 550.7 tok/s`（`+17.2%`）；非贪心 `BS=1 176.5`（`+31.3%`） / `BS=8 459.2`（`+19.8%`） / `BS=12 496.1 tok/s`；`C=2 128K/256K/512K` 跃升至 `110.7 / 111.9 / 104.8 tok/s`** | **`BS=1` 贪心 `5.07 ms` / 非贪心 `5.68 ms`；`C=2 512K` TPOT `62.41 → 12.16 ms`（`5.13×`）；`C=4 64K` TPOT `53.98 → 9.62 ms`（`5.6×`）** | **`C=2 512K` `6.06×` / `C=2 256K` `3.11×`；纯 Decode `BS=12` 峰值 `550.7 tok/s`（`309×` vs Ph1，`0` 卡顿）；`211/211` 单测全绿** |
| **🏆 Phase 11（23 枚 TPC-C + 500K 内单卡 Prefill 全栈重构 W0–W3，已验收 `4fd3afc`）** | W0 分离 Prefill/Decode 预算（`CAP=8192/MNBT=8320`）+ 续块比例缩放 + `INTERVAL=48` + 极小尾块绕过 + `5120/6144` 桶 + 9 处 `PyCodeObject` 隔离；W1 MoE `scatter_` + GDN `blk=64` 混合求逆；W2 精确尾块/逆序扫描 + **Kernel #20 v2 SWAR**；W3 `macro_m=128/64` + **`5 GiB` 虚拟映射 FP8 KV 影子缓存**（`1,058,833` 无损 BF16 主 KV）+ **编译态 2D 位移槽位解析 (`8.5×`)** + **Kernel #22/#23 2 阶段 0-LUT SIMD 去重与位平面展开 (`7.8–9.6×`)** | **纯 Decode 再刷新高：`BS=1 211.8 / 188.1`、`BS=12 593.3 / 562.8 tok/s`；`C=1` 全线反超 Ph9/Ph10（`16K 13,914`、`32K+4 11,780 (+44.5%)`、`64K 11,354`、`128K+99 10,487`、`256K 9,893`、`512K 8,988 tok/s`）；`C=2` 全档 `+11%~+67.5%` + Decode `265–393 tok/s`** | **`BS=1` 贪心 `4.72 ms` / 非贪心 `5.31 ms`；`C=1 512K` TTFT `65.6 → 58.3 s`（`-7.27 s`）；`C=2 512K` TTFT2 `143.8 → 126.4 s`（`-17.4 s`）；`C=2` 全档 TPOT `5.11–8.56 ms`** | **`C=1 32K+4 +44.5%` / `128K+99 +20.2%` / `512K +12.5%`；`C=2 4K–512K +11%~+67.5%`；纯 Decode `BS=12` `593.3 tok/s`（`333×` vs Ph1）；`64K/135K/535K` NIAH 100%；`221/221` 单测全绿** |
| **🚀 Phase 12 Stage 0（27 枚 TPC-C + 2 TB/s 转置 MoE + 0-LUT 76 KiB VLM GDN + Tile-Max QSA Prefill，已验收 `346c373`）** | 新增 Kernel #24–#27 转置 `[E,K,N]` 24-TPC 外积 `SW_L0CS` 去重 FP8 MoE（`1.83–2.06 TB/s`，`T=36 -4.50 ms`、`T=128 1.42×`）；重写 `vllm_gdn_rec_norm` 为 0-LUT 76 KiB VLM 预洗牌 + 1 周期硬件原生 BF16 状态（`B=1..12` 提速 **`1.37–1.56×`**，`B=12 -2.81 ms/30L`）；实测标定默认 `tilemax (q_tile=128, m_sel=768)` QSA Prefill；新增单图 `K=3` MTP 与零同步 Suffix 草案（A/B 门禁默认 `MTP=2, SUFFIX=0`） | **同机实测：`BS=12 Greedy 700.3 tok/s`（`+14.4%`，首次破 700！）、`BS=8 636.6 (+12.7%)`、`BS=12 Non-Greedy 659.5 (+12.5%)`、`BS=1 Copy-Edit 281.5`（`MTP=3 309.4`）；Prefill `64K/128K/262K 16,080 / 16,362 / 16,149 tok/s`（`1.33–1.59×`）** | **`BS=1` Copy `3.55 ms`（`MTP=3 3.23 ms`）；TTFT 短文 `1.26–1.30×`；`262K` TTFT `25.80 → 16.23 s`（省 `-9.57 s`！）** | **纯 Decode `BS=12` 首次突破 `700 tok/s`（`393×` vs Ph1）；`262K` Prefill `+58.9%`；3-NIAH `9/9` + 7/7 功能 + `198/198` (`85/85` fallback) 全绿** |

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

---

## 13. Phase 8：P0–P4 高并发扩展与全 1M 长上下文 Roofline 极限推进（2026-12-06）

### 13.1 问题诊断与 P0–P4 全栈技术落地方案

基于用户提交的 `llm-api-benchmark-report-2026-12-06T10-46-21-009Z.json`（`Concurrency = 1, 2, 4, 8 × 8K–262K`，`1024 out`）与 Gaudi2 HL-225 硬件 Roofline（FP8 MME `865 TFLOPS`、BF16 MME `432 TFLOPS`、HBM2E 持续有效带宽 `~1.85–1.95 TB/s`）逐项对齐，定位并根治全部 5 处并发与长文瓶颈：

1. **P0 — 根除 `BS > 4`（`T > 12`）并发 Decode MoE 带宽悬崖 & 精确批次分桶**：
   - **根因**：Phase 6/7 中 `VLLM_QWEN4_MOE_DIRECT3D_MAX_TOKENS` 默认上限为 `12`（`BS=4, K=2`），当 `BS=6, 8, 12`（`T=18, 24, 36`）进入 Decode 时回退至 `index_select` 稠密拷贝路径（40L 耗时 `25.5 / 33.2 ms`）或 `MAX_NUM_SEQS=8/16` 导致 `BS=8→10` 填充空算与 `BS=6/8` 线上冷编译；
   - **方案**：将零拷贝 Gaudi2 TPC-C 流式 FP8 MoE（`moe_fp8_w13_silu` + `moe_fp8_w2_reduce`）上限提升至 **`T=128`**（实机编译态 40L 微基准：`T=18: 13.66 vs 25.45 ms` **`1.86×`**、`T=24: 17.73 vs 33.24 ms` **`1.87×`**、`T=48: 33.43 vs 112.8 ms` **`3.38×`**、`T=128: 86.6 vs 182.9 ms` **`2.11×`**），将 `MAX_NUM_SEQS` 默认设为 **`12`**（生成精确指数 Decode 桶 **`[1, 2, 4, 6, 8, 12]`**，零 `BS=8→10` 空算浪费），并在 `warmup_qwen4_server.py` 默认预热 `BS=1, 2, 4, 6, 8` 贪心与非贪心双路径。
2. **P1 — 消除高并发混合调度的极小碎块 Prefill Pass（`VLLM_HPU_MIN_PREFILL_CHUNK=2048`）**：
   - **根因**：混合架构（GDN + QSA）下 `HPUModelRunner` 对同一步内的每条 Prefill 独立跑一次 `BS=1` 前向；此前 `8,177` token 请求占满 `8,192` 预算后剩余 `15` token 预算会把下一条等待请求切成 `15` token 极小首块（消耗完整 40 层前向），引发 `C=8` 级联碎块与冷编译，致 `C=8 8K` Prefill 跌至 `2,096.7 tok/s`；
   - **方案**：在 `serve_qwen4_35b_a3b_gaudi2.sh` 默认导出 **`VLLM_HPU_MIN_PREFILL_CHUNK=2048`**，禁止低于 `2,048` token 的剩余预算切碎新等待请求，同时保持已进入 RUNNING 的全部活跃 Decode 优先调度。
3. **P2 — 新增 2 枚 0-LUT 24 核 TPC-C 算子（库升至 19 核）：鸽巢零溢出 3D 批处理 FP8 Prefill MoE**：
   - **实机发现（真实 Qwen4 路由幂律偏斜）**：在真实 `Qwen4-35B-A3B` Layer 20 `mlp.gate.weight` 上实测 `T=8192` 路由分布，最热单专家命中高达 **`1,572–1,588` tokens（均值 `256` 的 `6.2×`！）**，朴素定长 `[256, C=384, H]` 会溢出 `11,052` 次分配；
   - **方案**：按**鸽巢原理精确上界** `m_raw = floor((N + E*(tile_sz - 1)) / tile_sz)` 将每专家分配打包进定宽 `tile_sz=64/128` MME 瓦片（任何极端幂律路由下数学保证 **`0` 溢出**），新增：
     - **Kernel #18 `vllm_moe_bin_pack.c`**（`vllm_qwen4_moe_bin_pack_i32`）：24 核输入切片并行 + 8 路流水化 `s_i32_ld_g` + 1 周期 SLM 私有写指针，单遍无竞争同时直出 `grid_flat_p1` 与反向槽映射 `orig_slot_flat`（消除 `st_tnsr_sqz` 跨迭代硬件 FIFO 偏移隐患与 Python `scatter_`）；
     - **Kernel #19 `vllm_moe_unpermute_reduce.c`**（`vllm_qwen4_moe_unpermute_reduce_bf16`）：0-LUT（`rcp_nolut_f32` + `silu_nolut_f32` 解锁全量 VLM）384 线程跨核条带化流式反置换 + FP32 加权归约 + 在线精确 FP8 溢出兜底（实测 87.5% 极端人工溢出下 `cos = 1.0000017`）；
   - **编译态实机微基准与精确路由**：`T=512: 96.4 vs 226.9 ms/40L`（**`2.35×`**）、`T=1024: 128.4 vs 226.9 ms/40L`（**`1.77×`**）、`T=2048: 165.3 vs 222.6 ms/40L`（**`1.35×`**，4×2K 分块省 **`-229 ms`**）；`HpuGaudi2FP8Experts` 自动在 `T<=128` 走零拷贝 TPC-C、`128<T<=2048` 走鸽巢 3D 批处理 FP8 MoE、`T>2048` 走 `VllmMixtureOfExpertsOpFP8PerChannel`，三段各自取硬件全局最优。
4. **P3 — 全 `1M` 上下文双层自适应 `t_q=32 / t_q=16` 原生头共享 GQA `FusedSDPA` Tile-Union**：
   - 将 `VLLM_QWEN4_QSA_DEDUP_MAX_BLOCKS` 默认从 `1024`（`128K`）放开至 **`8192`（`1M`）**；`active_blks <= 512`（`<=64K`）优先选 `t_q=32`（`u_cap` 扩至 `5120`），`active_blks > 512`（`64K–1M`）直切 **`t_q=16`** 并保持 `fold=False` 头共享 `[M, 1, 16, u_tok]` 掩码直喂 Habana `FusedSDPA`（由 SRAM 内部完成 `8:1` GQA 折叠，免除手动展开 `16×` 掩码 HBM 流量膨胀），实机 10L QSA 耗时从 `507.0 ms` 压至 **`235.8–354.1 ms`**（`u_cap=2048..3584`）。
5. **P4 — 双精度 Gaudi2-Safe 标量尺度 FP8 预填充投影（`GDN_qkvz` + `QSA_qkv`）**：
   - 权重加载尾声（`prepare_qwen4_hc_weights`，位于 KV 容量测算之前，零挤占运行期图预留显存）为 30 层 `GDN in_proj_qkvz` 与 10 层 `QSA qkv_proj` 生成标量尺度 FP8 预填充副本（仅 `0.88 GiB` HBM，幅值字节严格 `<= 0x76`）；
   - **`num_tokens >= 1024`（Prefill）** 走 MME 硬件内联标量缩放 `fp8_gemm_v2`（真实权重实测 30L `GDN_qkvz` `30.25 → 19.32 ms` **`1.57×`** `cos=0.999251`，10L `QSA_qkv` `7.74 → 5.29 ms` **`1.46×`** `cos=0.999249`）；**`num_tokens < 1024`（全部 Decode 步）** 100% 保持原版无损 BF16；同时 `convert_qwen4_gaudi2_fp8.py` 新增 `--scheme moe_attn_lmhead` 离线转换选项。

> **Phase 8 实机微基准淘汰项记录（严格只合入正收益项）**：
> - **手动 GQA 折叠 `fold=True`（`[M, 2, 128, u_tok]`）与双遍 `sdpa_recomp_fwd_non_dropout` LSE 拼接**：`fold=True` 令 `attn_bias` HBM 读写暴涨 `16×`（`49.97 ms/L`），双遍 LSE 拼接重读 KV 达 `63.4–102.6 ms/L`，均弱于单遍头共享 `t_q=16` 原生 `FusedSDPA`（`23.6–35.4 ms/L`），已淘汰。
> - **逐通道 `gaudi2_fp8_linear` 用于 `GDN/QSA` 投影**：因 `B_scale [N]` 向量触发 Synapse 额外插入独立 TPC 后缩放 pass，实测反慢 `+0.8..+7.0 ms`；改用 `[1]` 标量尺度 `fp8_gemm_v2` 让缩放内联进 MME 硬件后净赚 `1.46–1.57×`。
> - **朴素前 `64K` 词表 MTP Shortlist**：实测 Qwen4（`vocab=248,320`）常用中文词元延伸至 ID `~130,560`，前 `64K` 仅覆盖多语种词元的 `74.51%`（需 `131K` 才达 `99.02%`），强裁会拉低中文投机接受率，按质量红线予以否决。

---

### 13.2 纯并发 Decode 扩展性对比（`256 in, 1024 out`，`MAX_NUM_SEQS=12` 精确分桶 `[1,2,4,6,8,12]`）

| 并发 `BS` (`T=3×BS`) | Phase 6/7 非贪心 | **Phase 8 非贪心 (`temp=1.0, top_k=20`)** | **Phase 8 贪心 (`temp=0.0`)** | 单用户速度 (非贪心 / 贪心) | TPOT P50 (非贪心 / 贪心) | `hl-smi` AIP (avg/max) | `hl-smi` 功耗 (avg/max) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **BS=1 (`T=3`)** | `151.3` | **`139.6–142.3 tok/s`** | **`150.3–180.0 tok/s`** | `139.6 / 150.3` | `7.04 / 6.66 ms` | `21.8% / 40%` | `174.7W / 241W` |
| **BS=2 (`T=6`)** | `236.5` | **`231.5 tok/s`** | **`241.9 tok/s`** | `115.7 / 120.9` | `8.40 / 8.14 ms` | `32.1% / 34%` | `194.9W / 205W` |
| **BS=4 (`T=12`)** | `351.4` | **`328.0 tok/s`** | **`351.0 tok/s`** | `82.0 / 87.8` | `11.81 / 10.84 ms` | `29.6% / 40%` | `219.5W / 242W` |
| **BS=6 (`T=18`)** | *(未覆盖/回退)* | **`336.3 tok/s`** | **`396.4 tok/s`** | `56.1 / 66.1` | `16.77 / 14.44 ms` | `30.0% / 41%` | `231.1W / 248W` |
| **BS=8 (`T=24`)** | `295.3 tok/s` *(悬崖回落!)* | **`383.3 tok/s` (`+29.8%`)** | **`421.8 tok/s` (`+42.8%`)** | **`47.9 / 52.7`** | **`19.85 / 17.67 ms`** (`-41%`) | `31.6% / 43%` | `227.2W / 258W` |
| **BS=12 (`T=36`)** | *(超上限拒绝)* | **`352.4 tok/s`** | **`470.0 tok/s` (单卡新纪录!)** | **`29.4 / 39.2`** | **`32.42 / 23.79 ms`** | **`35.2% / 45%`** | **`241.0W / 271W`** |

---

### 13.3 `Concurrency = 1, 2, 4, 8 × 8K–262K` 全 24 项基准矩阵对比（`1024 out`, `temp=1.0, top_k=20, top_p=0.95`）

基线数据取自用户实测报告 `llm-api-benchmark-report-2026-12-06T10-46-21-009Z.json`（Phase 7），Phase 8 在同一台单卡 Gaudi2 HL-225 `:8000` 线上服务采用完全相同的聚合口径（活跃并集 Prefill/Decode `tok/s`、端到端 `OutTok/s` 与 `TotTok/s`）实测：

| 并发 × 档位 | Phase 7 Prefill | **Phase 8 Prefill** | Phase 7 Decode | **Phase 8 Decode** | Phase 7 TotTok/s | **Phase 8 TotTok/s** | Phase 7 TTFT P50 | **Phase 8 TTFT P50** | Phase 7 状态 | **Phase 8 状态 & 硬件遥测** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **C=1 · 8K** | `9,387.0` | **`9,750.7 tok/s`** | `156.8` | **`142.3 tok/s`** | `1,244.1` | `1,145.2` | `0.87 s` | **`0.84 s`** | `2/2` | **`1/1 PASS`** (`45% / 255W`) |
| **C=1 · 16K** | `8,759.9` | **`9,414.8 tok/s` (`+7.5%`)** | `166.2` | **`141.5 tok/s`** | `2,168.5` | `1,934.4` | `1.87 s` | **`1.73 s`** | `2/2` | **`1/1 PASS`** (`44% / 268W`) |
| **C=1 · 32K** | `7,482.3` | **`8,411.6 tok/s` (`+12.4%`)** | `157.5` | **`137.6 tok/s`** | `3,109.9` | `2,977.2` | `4.38 s` | **`3.89 s`** | `2/2` | **`1/1 PASS`** (`51% / 307W`) |
| **C=1 · 64K** | `6,687.0` | **`7,418.6 tok/s` (`+10.9%`)** | `146.9` | **`133.4 tok/s`** | `3,970.3` | **`4,030.2`** | `9.80 s` | **`8.83 s`** | `2/2` | **`1/1 PASS`** (`53% / 309W`) |
| **C=1 · 128K** | `6,027.7` | **`6,595.4 tok/s` (`+9.4%`)** | `147.4` | **`137.1–148.6`** | `4,605.6` | **`4,828.4`** | `21.76 s` | **`19.84 s`** | `2/2` | **`1/1 PASS`** (`52% / 316W`) |
| **C=1 · 262K** | `5,549.8` | **`5,844.3 tok/s` (`+5.3%`)** | `150.0` | **`125.0–140.6`** | `4,868.4` | **`4,958.8`** | `47.23 s` | **`44.74 s`** | `2/2` | **`1/1 PASS`** (`49% / 313W`) |
| **C=2 · 8K** | `8,619.0` | **`9,679.1 tok/s` (`+12.3%`)** | `214.9` | **`214.1 tok/s`** | `1,692.7` | **`1,764.6`** | `1.82 s` | **`0.85 s`** | `4/4` | **`2/2 PASS`** (`44% / 270W`) |
| **C=2 · 16K** | `7,995.2` | **`8,879.5 tok/s` (`+11.1%`)** | `193.0` | **`194.5 tok/s`** | `2,638.0` | **`2,791.5`** | `3.49 s` | **`1.86 s`** | `4/4` | **`2/2 PASS`** (`46% / 294W`) |
| **C=2 · 32K** | `7,375.6` | **`7,995.2 tok/s` (`+8.4%`)** | `159.8` | **`150.8 tok/s`** | `3,737.6` | **`3,821.6`** | `7.10 s` | **`4.04 s`** | `4/4` | **`2/2 PASS`** (`52% / 303W`) |
| **C=2 · 64K** | `6,500.0` | **`7,248.3 tok/s` (`+11.5%`)** | `105.3` | **`109.3 tok/s`** | `4,526.2` | **`4,806.1`** | `15.00 s` | **`8.90 s`** | `4/4` | **`2/2 PASS`** (`52% / 303W`) |
| **C=2 · 128K** | `5,978.4` | **`6,529.7 tok/s` (`+9.2%`)** | `66.3` | **`69.8 tok/s`** | `4,980.2` | **`5,344.2`** | `33.20 s` | **`19.98 s`** | `4/4` | **`2/2 PASS`** (`51% / 320W`) |
| **C=2 · 262K** | `5,535.2` | **`5,793.4 tok/s` (`+4.7%`)** | `35.7` | **`37.4 tok/s`** | `5,041.6` | **`5,270.1`** | `70.88 s` | **`44.94 s`** | `4/4` | **`2/2 PASS`** (`50% / 307W`) |
| **C=4 · 8K** | `7,816.2` | **`9,003.8 tok/s` (`+15.2%`)** | `266.1` | **`275.9 tok/s`** | `2,271.6` | **`2,343.4`** | `3.24 s` | **`2.77 s`** | `8/8` | **`4/4 PASS`** (`46% / 281W`) |
| **C=4 · 16K** | `8,363.0` | `7,374.3 tok/s` | `226.2` | **`228.5 tok/s`** | `3,485.1` | `3,226.6` | `5.36 s` | `7.97 s` | `8/8` | **`4/4 PASS`** (`47% / 288W`) |
| **C=4 · 32K** | `7,329.3` | **`7,836.0 tok/s` (`+6.9%`)** | `158.7` | **`163.9 tok/s`** | `4,491.0` | **`4,651.3`** | `11.09 s` | `12.51 s` | `8/8` | **`4/4 PASS`** (`52% / 312W`) |
| **C=4 · 64K** | `6,498.2` | **`7,125.7 tok/s` (`+9.7%`)** | `96.3` | **`99.7 tok/s`** | `5,034.7` | **`5,313.3`** | `26.03 s` | `27.44 s` | `8/8` | **`4/4 PASS`** (`51% / 310W`) |
| **C=4 · 128K** | `5,937.4` | **`6,411.7 tok/s` (`+8.0%`)** | `51.7` | **`55.0 tok/s`** | `5,213.7` | **`5,569.6`** | `55.33 s` | `61.10 s` (`P95 81.6s`) | `8/8` | **`4/4 PASS`** (`52% / 315W`) |
| **C=4 · 262K** | — | **`5,749.1 tok/s`** | — | **`27.1 tok/s`** | — | **`5,358.1`** | — | **`136.22 s`** | **`0/8` 失败!** | **`4/4 PASS (`1.05M` tok!)`** (`55% / 330W`) |
| **C=8 · 8K** | `2,096.7` | **`8,572.3 tok/s` (`4.09×`!)** | `209.0` | **`307.8 tok/s` (`+47.3%`!)** | `1,810.4` | **`2,666.6` (`+47.3%`)** | `5.58 s` | **`4.71 s`** | `16/16` | **`8/8 PASS`** (`46% / 278W`) |
| **C=8 · 16K** | `3,749.5` | **`8,129.3 tok/s` (`2.17×`!)** | `193.4` | **`243.6 tok/s` (`+26.0%`!)** | `3,146.8` | **`3,893.0` (`+23.7%`)** | `9.21 s` | `9.94 s` | `16/16` | **`8/8 PASS`** (`52% / 304W`) |
| **C=8 · 32K** | `4,778.4` | **`7,440.6 tok/s` (`+55.7%`!)** | `137.1` | **`160.8 tok/s` (`+17.3%`)** | `4,218.6` | **`4,878.4` (`+15.6%`)** | `20.22 s` | `21.74 s` | `16/16` | **`8/8 PASS`** (`51% / 319W`) |
| **C=8 · 64K** | `5,213.0` | **`6,852.1 tok/s` (`+31.4%`!)** | `81.9` | **`93.3 tok/s` (`+13.9%`)** | `4,823.3` | **`5,457.8` (`+13.2%`)** | `46.04 s` | `47.14 s` | `16/16` | **`8/8 PASS`** (`54% / 318W`) |
| **C=8 · 128K** | `5,919.7` | **`6,167.2 tok/s`** | `20.0` | **`48.5 tok/s` (`2.43×`!)** | `2,190.1` | **`5,547.4` (`2.53×`!)** | `44.30 s` | `105.98 s` (`P95 168.7s`) | **`6/16` 失败!** | **`8/8 PASS (`<180s`: 8/8!)`** (`52% / 324W`) |
| **C=8 · 262K** | — | **`5,472.8 tok/s`** | — | **`23.5 tok/s`** | — | **`5,306.0`** | — | `242.33 s` | **`0/16` 失败!** | **`8/8 PASS (`2.08M` 排队零错!)`** (`55% / 334W`) |

- **并发总速率单调递增验证**：此前 `C=8` 因碎块 Pass、冷编译与 `BS>4` MoE 悬崖导致总吞吐倒挂（`8K`: `C=4 2,271.6 → C=8 1,810.4`；`128K`: `C=4 5,213.7 → C=8 2,190.1`）；Phase 8 优化后，`8K–64K` 各档总吞吐与输出吞吐随 `C=1 → 2 → 4 → 8` **全程严格单调递增**（`8K`: `1,145 → 1,765 → 2,343 → 2,667 tok/s`；`16K`: `1,934 → 2,792 → 3,227 → 3,893 tok/s`；`32K`: `2,977 → 3,822 → 4,651 → 4,878 tok/s`；`64K`: `4,030 → 4,806 → 5,313 → 5,458 tok/s`；`128K`: 达峰值 **`5,569.6 / 5,547.4 tok/s`**）。
- **关于浏览器前端 `Conc>6` 与 `180s` 超时提示**：Chrome 浏览器对同一 `host:port` 默认限制最多 `6` 条并发 HTTP/1.1 连接（第 7–8 路会在浏览器本地排队），且 `llm-api-benchmark.html` 默认请求超时为 `180s`（当单卡并发总输入超过 `~1.05M` tokens，如 `C=8 × 262K = 2.08M` tokens = 物理 KV 容量的 `1.62×` 时，后 4 条请求需等待前 4 条释放 KV 块，TTFT 自然超过 `180s`；调大前端超时阈值即可在 UI 跑通完整 `8/8`）。

---

### 13.4 Phase 8 全量功能、长上下文 NIAH 与日志健康回归（`:8000` 线上实测）

| 验证项 | 实测结果 | 状态 |
|---|---|---|
| **在线 135K HTTP NIAH (`135,621` prompt tok, 50% 深度)** | **`20.32 s` (`6,673.3 tok/s`，较 Ph7 `+13.2%`!)**，100% 精确召回 `'ZENITH-9184-SAPPHIRE'` | **PASS (`100%`)** |
| **在线 534K HTTP NIAH (`534,114` prompt tok, 50% 深度)** | **`106.97 s` (`4,993.1 tok/s`)**，100% 精确召回 `'HELIOS-6273-EMERALD'` | **PASS (`100%`)** |
| **多模态 Vision（`320×224` PNG, 3D MRoPE + 端上 PLE）** | **`0.32 s`**（`prompt_tokens=107`），精确回答左红圆右蓝方 | **PASS** |
| **Tool Calling (`--tool-call-parser qwen4`)** | 精确输出 `get_weather({"city": "Tokyo", "unit": "celsius"})` | **PASS** |
| **Reasoning Parser (`--reasoning-parser qwen4`)** | 精准拆分 `reasoning` 与 `content`（`17*23+19=410` 正确） | **PASS** |
| **SIGPIPE 断连韧性 & CORS 预检** | 强拆 SSE socket 后立即返回 `'ALIVE'`；`OPTIONS` 返回 `200` + `access-control-allow-origin: *` | **PASS** |
| **日志健康 / 内存 / 持久化缓存（全量 24 组并发 + 534K NIAH 后）** | 运行期 `ERROR = 0`、`GDN_COMPACT_WARN = 0`、`var_to_val = 0`、`recompile_limit = 0`；HBM `93,540 / 98,304 MiB`（`1,283,365` KV tokens = `1.22× @ 1M`，压测前后 **零显存泄漏**）；Host RAM 仅用 `7.2 GiB`（余 **`83 GiB`**）；Recipe Cache **`109 MiB`** | **ALL PASS** |
| **自动化单元测试（CPU + Gaudi2 HPU + 19 核 TPC-C）** | **`193 passed, 0 failed` (`30.15 s`)**（离线全量覆盖 **19 枚** Gaudi2 TPC-C 算子单图 `fullgraph=True` 零断点、极端幂律鸽巢打包与在线溢出修复、`t_q=16` 长上下文 Tile-Union、双精度标量 FP8 预填充、`moe_attn_lmhead` 转换及 GDN/MTP/采样单测） | **100% PASS** |

---

## 14. Phase 9：Prefill 算力利用率与长上下文 Roofline 深度优化（2026-12-08，已验收提交 `b3a0e531`）

针对 `llm-api-benchmark`（`C=1,2 × 4K–512K`, `1024 out`, `/v1/responses`）暴露的两大问题——① Prefill 吞吐偏低且 `>=128K` 下滑（QSA 稀疏注意力 + 索引器随上下文增长 + 重启后冷编译尖峰），② 并发 `>=64K` 时 Decode 速度骤降（`hpu_model_runner.py` 在每步 Decode 前先执行完整 8192-tok Prefill chunk，留待下一阶段优化）——本轮聚焦**先把 Prefill 硬件算力榨干**。

### 14.1 逐项落地改动（20 枚 TPC-C + 9 项核心优化 + 1 项隐蔽 Bug 修复）

1. **P9-1 — 零同步排序鸽巢 3D FP8 Prefill MoE + 覆盖 `T<=16384`**（`vllm_gaudi/ops/hpu_moe_combine.py`, `vllm_gaudi/models/qwen4_moe.py`）：
   - 新增 `_sort_pigeonhole_gaudi2_fp8_moe`（门控 `VLLM_QWEN4_MOE_SORT_PIGEONHOLE=1`），使用 `torch.sort(ids.int16)` + `searchsorted` + 3D `fp8_gemm_v2` + Synapse SRAM 融合 `F.silu(gate) * up` + 动态 `cast_to_fp8_v2`（`FP8_MAX=224.0`，保留 100% 无损逐通道 `w13/w2_scale_inv`）+ 逆序 `torch.sort` + MME `torch.bmm` 归约。
   - `VLLM_QWEN4_BATCHED_PREFILL_MOE_MAX_TOKENS` 默认从 `2048 → 16384`（一并覆盖 `4096 / 8192` 大 chunk）；`VLLM_QWEN4_MOE_TILE_CHUNK` 默认从 `256 → 768`（`T=8192` 下单遍免 `torch.cat`，40L `185.2 → 161.7 ms`，`-23.5 ms/chunk`）。
   - **顺带修复旧 Bug**：旧 TPC `vllm_moe_bin_pack` 在 worker 边界行（`[21, 42, 63, 64, 85, 106, 128]`）存在静默错位（`old_vs_ref cos = 0.8426` 均匀 / `0.9684` 单专家）；新排序鸽巢全行 `cos = 0.9988–0.9995`。
2. **P9-2 — HyperConnection Prefill 纯 PyTorch SRAM 融合**（`qwen4_moe.py`）：
   - `VLLM_QWEN4_HC_TPC_MAX_TOKENS=256`：Decode 保持 TPC 核不变，`T>256` 切至复用预缩放 `_w_down_inject_scaled` 的纯 PyTorch 路径，81 次调用 **`162.1 → 105.6 ms`（`-56.5 ms/chunk`，`1.54×`）**。
3. **P9-3 — 行主序零转置因果 `Conv1d + SiLU`**（`vllm_gaudi/ops/causal_conv1d_pytorch.py`）：
   - 当输入 `stride(0) == 1`（即 `[B*L, dim].transpose(0,1)`）时直接保持通道末位 `[B, L, dim]`，展开 depthwise tap 并直连 Habana 原生 BF16 LUT `F.silu`，返回 `.transpose(0,1)` 视图与调用方零拷贝抵消（微基准 30L **`47.9 → 14.3 ms`**，反超实验性 TPC-C 核 `18.0 ms`，故已清理该实验核）。
4. **P9-4 — GDN 分块 Prefill 16H 去重与计算外提**（`vllm_gaudi/ops/hpu_gdn_pytorch.py`）：
   - `_hpu_chunk_gdr_euler6_fp32st` 先在 `Hk=16` 唯一头上算 L2Norm / `kk` / `qk` 再 `repeat_interleave(2)`，外提 `exp(g_cs)` 与批处理输出 `core + matmul(C_h, all_st)`（`o_cos = 1.0000010, s_diff = 0.0`，30L **`138.7 → 121.0 ms`（`-17.8 ms/chunk`）**）。
5. **P9-5 — Kernel #20 `vllm_qsa_prefill_topk_summed.c` + 512 块（`G=16384`）分块索引**（`vllm_gaudi/ops/hpu_qwen4_tpc/`，`19 → 20` 核，**严格 0-LUT**，35 KiB VLM + 512 B SLM）：
   - 读取 Synapse SRAM 融合的 `summed = relu(bmm(Q, K^T)).sum(head)` BF16（HBM 流量缩 `4×`），配合只读预计算位掩码 `vec_mask [B, L, 8]` int32 与 `row_bounds [B, L, 2]` int32，0 命中行直接跳过 `summed` 读取、仅扫描命中 128-lane 向量并收窄 8 路展开二分基数搜索区间至 `[msb(lo^hi)..0]`（消除 `st_tnsr_sqz` 异步延迟与 `cache_flush` 冒险）；块大小扩至 `512` 块（`256K` 仅 4 chunk、`512K` 仅 8 chunk），门控 `VLLM_QWEN4_QSA_SUMMED_TOPK=1`。256K 随机 token 索引器 **`373.0 → 225.8 ms`（`1.65×`）**，稀疏文本可低至 `108–143 ms`。
6. **P9-6 — QSA Prefill 原生 Gaudi2 FP8 `FusedSDPA` + 单张量 K/V 顺序静态编译桶量化**（`qwen4_moe.py`）：
   - 持久化 KV 缓存保持 **100% 无损 BF16**（Decode 零影响）；Prefill 临时将活跃分页 KV 按桶 `(256, 512, 1024, 2048, 4096, 5120, 6144, 8192)` 量化为 Gaudi2 Safe FP8（`FP8_MAX=224.0`，2 次幂 `q_scale_s=128.0, d_scale_s=1/128`），接入 Regime-1、Tile-Union（含实测 FP8 `cap_costs` 与 `t_q=8` 候选）、溢出修复与 per-token `q_tile=256` 回退（门控 `VLLM_QWEN4_PREFILL_FP8_QSA=1`）。
   - **二轮剖析关键加速**：尾桶用每行首个活跃块 `qsa_block_table[:, :1]` 复制填充（`abs().amax()` 数学逐位等价，免 `torch.where` 与 `copy_`），并拆分为 **单张量 K/V 顺序共享静态编译核**（瞬时 BF16 显存减半、编译图减半），10L 量化耗时从 eager **`17.1 / 59.1 / 114.7 ms`** 压至 **`3.7 / 11.5 / 21.9 ms`（`4.6–5.2×`，512K 省 `-92.8 ms/chunk`！）**；默认上限 `VLLM_QWEN4_PREFILL_FP8_QSA_MAX_BLOCKS=6144`（`768K`），以上平滑回退无损 BF16（已拦截并解决 `534K` 跨 `4096→8192` 桶的 `512 MiB` 瞬时 OOM，并实测通过 `802,816` tok 回退零 OOM）。
7. **P9-7 — GDN `RMSNormGated` 原生 `rms_norm_fast` + BF16 LUT `SiLU`**（`vllm_gaudi/models/qwen3_5.py`）：
   - 仅在 `rows >= 4096`（`T >= 128` Prefill）、`norm_before_gate=True, group_size=None, bias=None` 时启用（门控 `VLLM_QWEN4_FAST_GDN_NORM=1`），微基准 30L **`55.7 → 13.5 ms`（`4.13×`，`cos = 0.999974`）**，Decode 保持原版 FP32。
8. **P9-8 — 单调等价 `topk → softmax` MoE 路由器**（`qwen4_moe.py`）：
   - `self.renormalize=True` 时先 `topk(router_logits, 8)` 再对 8 个 logit 做 FP32 `softmax`（宽度缩 `32×`，`id_match = 1.00000, w_maxdiff = 0.0`）。

> **Phase 9 实机微基准淘汰项（严控负收益）**：
> - 自定义 TPC-C `vllm_gdn_conv_prefill_silu.c`（`18.0 ms/30L`，弱于调用原生 BF16 LUT `F.silu` 的行主序 PyTorch `14.3 ms/30L`，已删除）。
> - 核内 `st_tnsr_sqz` 压缩回读 / `cache_flush` / `s_i32_mov_sqz_lo` 探针（异步 ST 流水线读旧值且 `+1 ms/chunk`）。
> - `gdn_out_proj`（`-0.1 ms`）、`qsa_out_proj`（`0.0 ms`）、`shared_gate_up`（`-2.5 ms`）、`shared_down`（`-2.3 ms`）、`qsa_idx_q_k`（`-0.8 ms`）、`moe_router_gate`（`-3.9 ms`）标量 FP8 化（动态量化 TPC 抵消 MME 收益，全部保持 BF16）。
> - MoE 权重标量 scale（仅省 `1.3 ms/40L`，不值得牺牲逐通道精度）、`tile_sz=192/256`（`180 ms/40L`，慢于 `tile_sz=128, chunk=768` 的 `161.7 ms/40L`）。

### 14.2 线上 `:8000` 预热 Prefill 吞吐对比（`prefill_probe.py`，精确 token `c:` & `/v1/responses`）

| 档位 | Phase 8 线上基线 (`ebabe124`) | **Phase 9 线上 `engine_prefill`** | **Phase 9 线上 `client_ttft`** | **提速幅度** | **TTFT 变化** | `hl-smi` AIP (avg/max) & 功耗 max |
|---|---:|---:|---:|---:|---:|---|
| **4K (`4,096`)** | `5,023 tok/s` (`0.82 s`) | **`13,476.9 tok/s`** | **`13,186.0 tok/s`** | **`2.68×` (`+168%`)** | `0.82 → 0.311 s` | `17.3% / 52%`, `313 W` |
| **8K (`8,192`)** | `10,205 tok/s` (`0.80 s`) | **`14,656.5 tok/s`** | **`14,516.8 tok/s`** | **`1.44×` (`+43.6%`)** | `0.80 → 0.564 s` | `20.5% / 53%`, `327 W` |
| **16K (`16,384`)** | `9,858 tok/s` (`1.66 s`) | **`13,698.5 tok/s`** | **`13,573.8 tok/s`** | **`1.39×` (`+39.0%`)** | `1.66 → 1.207 s` | `29.1% / 54%`, `326 W` |
| **32K (`32,768`)** | `8,329 tok/s` (`3.93 s`) | **`12,034.1 tok/s`** | **`11,959.6 tok/s`** | **`1.44×` (`+44.5%`)** | `3.93 → 2.740 s` | `39.6% / 55%`, `316 W` |
| **64K (`65,536`)** | `7,348 tok/s` (`8.92 s`) | **`10,862.2 tok/s`** | **`10,833.0 tok/s`** | **`1.48×` (`+47.8%`)** | `8.92 → 6.050 s` | `42.3% / 56%`, `332 W` |
| **128K (`131,072`)** | `6,499 tok/s` (`20.17 s`) | **`10,046.4 tok/s`** | **`10,008.8 tok/s`** | **`1.55×` (`+54.6%`)** | `20.17 → 13.096 s` | `43.6% / 55%`, `332 W` |
| **256K (`262,144`)** | `5,760 tok/s` (`45.51 s`) | **`9,176.7 tok/s`** | **`9,154.8 tok/s`** | **`1.59×` (`+59.3%`)** | `45.51 → 28.635 s` | `45.4% / 57%`, `337 W` |
| **512K (`524,288`)** | `4,957 tok/s` (`105.76 s`) | **`8,172.1 tok/s`** | **`8,159.2 tok/s`** | **`1.65×` (`+64.9%`)** | **`105.76 → 64.257 s` (`-41.5 s`)** | `45.0% / 55%`, `334 W` |

- **`/v1/responses`（含非 8K 对齐尾块 + 聊天模板）**：`8,190 tok` **`14,659.1 tok/s`**（`0.625 s`）、`65,503 tok` **`9,542.2 tok/s`**（`6.92 s`）、`262,280 tok` **`7,750.7 tok/s`**（`33.93 s`，含 136-tok 余块）、`524,395 tok` **`7,782.9 tok/s`**（`67.58 s`，跨入 `bkt=5120` 桶无缝通过）。
- **离线全模型对照（Card 0，`Qwen4-35B-A3B-Gaudi2-FP8`）**：
  - 随机 token 预热：`8K` **`14,735 tok/s` (`0.56 s`)** vs 基线 `9,906`（`+48.7%`）；`64K` **`10,375`** vs `7,187`（`+44.4%`）；`128K` **`9,872`**；`256K` **`9,036`** vs `5,855`（`+54.3%`）；`512K` **`8,044 tok/s` (`65.18 s`)**。
  - 英文技术长文预热：`8K` **`14,753`**、`16K` **`13,792`**、`32K` **`11,962`**、`64K` **`9,846`**、`128K` **`9,983`**、`256K` **`9,121`**、`512K` **`8,031–8,051 tok/s` (`65.12–65.28 s`)**；`802,816` tok（`6,272 > 6,144` 块 BF16 回退验证）**`PASS`**（`118.27 s`, `6,788 tok/s` 冷跑，峰值显存 `97,059 MiB`）。

### 14.3 逐模块剖析变化（`detail` 模式，随机 token，含约 `180 ms` 同步探针开销）

| 模块 | `ctx=0` (base → P9-r1) | `ctx=253,952` (base → P9-r1) | 二轮补充微基准增益（已合入） |
|---|---:|---:|---|
| `moe_experts` (40L) | `463.6 → 195.2 ms` (`2.37×`) | `479.4 → 196.3 ms` (`2.44×`) | `chunk=256→768`: `185.2 → 161.7 ms` (`-23.5 ms`) |
| `hc_total` (81×) | `162.1 → 105.6 ms` (`1.54×`) | `164.3 → 105.4 ms` (`1.56×`) | — |
| `gdn_conv` (30L) | `47.9 → 36.5 ms` (`1.31×`)* | `48.8 → 37.0 ms` (`1.32×`)* | 裸核微基准 `47.9 → 14.3 ms` |
| `gdn_core` (30L) | `138.7 → 121.0 ms` (`1.15×`) | `140.8 → 121.8 ms` (`1.16×`) | — |
| `gdn_out` (30L) | `44.1 → 42.8 ms` | `44.7 → 42.7 ms` | `rms_norm_fast + BF16 silu`: `55.7 → 13.5 ms` |
| `qsa_indexer` (10L) | `22.6 → 30.9 ms` | `373.0 → 225.8 ms` (`1.65×`) | 稀疏 prose 10% 命中可低至 `142.9 ms` |
| `qsa_sparse` (10L) | `99.0 → 81.1 ms` (`1.22×`) | `554.5 → 449.5 ms` (`1.23×`) | 编译 KV 量化：`256K -47.6 ms` / `512K -92.8 ms` |

*\*注：`detail` 模式 `gdn_conv` 区间包含 `rearrange_mixed_qkv` 及前后 `@dynamo.disable` 同步断点。*

### 14.4 Phase 9 线上 `:8000` 全量功能、NIAH、精度与日志健康回归

| 验证项 | 实测结果 | 状态 |
|---|---|---|
| **在线 135K HTTP NIAH (`135,645` tok, 50% 深度)** | **`14.36 s`（`9,444.6` wall / `9,520.8 tok/s` engine，较 Ph8 `+42.7%`）**，精确召回 `'ZENITH-9184-SAPPHIRE'` | **PASS (`100%`)** |
| **在线 534K HTTP NIAH (`533,991` tok, 50% 深度)** | **`71.17 s`（`7,502.8` wall / `7,525.9 tok/s` engine，较 Ph8 `+50.7%` / `-35.8 s`）**，精确召回 `'HELIOS-6273-EMERALD'` | **PASS (`100%`)** |
| **离线 135K / 534K NIAH & 800K 回退验证** | `135K` `'AURORA-7429-COBALT'`、`534K` `'ORION-5831-QUARTZ'` 精确召回；`802,816` tok 跨 `6144` 块 BF16 回退零 OOM | **PASS (`100%`)** |
| **相对全关闭基线 (`=0`) 精度对齐** | `math_short (25)` & `prose_8k (8,167)` **`16/16` 逐 token 精确一致**；`24K` & `72K` `top1_match=True`（4/4） | **PASS** |
| **BS=1 SSE Decode（线上，零回退）** | Code greedy **`182.2 tok/s`**（TTFT `127 ms`）、Prose greedy **`151.5 tok/s`**（`126 ms`）、Prose non-greedy **`134.4 tok/s`**（`123 ms`）；离线 greedy BS=1 **`185.8 tok/s`** / BS=8 **`507.0 tok/s`** | **PASS** |
| **Vision / Tool Calling / Reasoning / CORS / SIGPIPE** | Vision **`0.22 s`**（左红圆右蓝方）；`get_weather({"city":"Tokyo","unit":"celsius"})`；Reasoning `17*23+19=410`；CORS `*`；SIGPIPE 断连后返回 `'SERVER_ALIVE'` | **ALL PASS** |
| **日志健康 / 内存 / 缓存** | `ERROR = 0`、`GDN_COMPACT_WARN = 0`、`recompile_limit = 0`、`var_to_val = 0`、`defrag = 0`；Card 1 空闲 `93,726 / 98,304 MiB`（534K 峰值 `97,560 MiB`），Card 0 空闲 `768 MiB`；Host RAM `7.6 / 94 GiB`（余 **`83 GiB`**）；Recipe Cache **`262 MiB`** | **ALL PASS** |
| **自动化单元测试（CPU + HPU + 20 核 TPC-C）** | **`198 passed, 0 failed` (`33.00 s`)**（含 Kernel #20 `fullgraph=True` 33 ops 零断点、单/多 chunk 精确 Top-512、排序鸽巢 MoE 均匀/偏斜/单专家对齐、Conv/GDN/HC/FP8 SDPA 与 `t_q=16` BF16+FP8 双路径） | **100% PASS** |

### 14.5 验收部署指纹（`status: "accepted_committed"`）

- **代码仓库**：`vllm-gaudi`（分支 `feat/gaudi2-qwen4-35b-a3b`，基线提交 `ebabe12423f80d4ee55013f05fb092f38a978cec`，**验收提交 `b3a0e53102e50e12371dfb3841fab55bf2ca4279`**）
- **暂存 diff SHA-256**：含既有暂存 `examples/qwen4_service.sh` 为 `c8af94d1a76baeb7dedbc74f3d500ea14725781964ccd49aabd97b1ab5ec259b`；仅本次 12 文件为 `d598c17a5c58b7c07c55942de2e8b4c174ebd14835886c80242fd5807f1437d9`
- **已部署构建产物 SHA-256**：`libvllm_qwen4_tpc_bundle.so` `1621f19d83adef0fedef36158f5b28f70234247e6b5e80e5e1ceab050c2ef686`；`vllm_qwen4_tpc_bridge.so` `f94325cdb8d8ba70af790e2fa5d0fe654bb7b2b02e57091a3206f39440b2b291`
- **已部署 12 文件 SHA-256**（与本地暂存区 `sha256sum -c` 12/12 `OK`）：
  - `vllm_gaudi/models/qwen4_moe.py`: `78ef001d8e835992c4d965a737484e58577b2af3b7f4f30f5efc26cedd75a623`
  - `vllm_gaudi/models/qwen3_5.py`: `fc2fa1269e2185315e1ab574b5354df476cdcde7149c7acf1c90da27e6f16665`
  - `vllm_gaudi/ops/hpu_moe_combine.py`: `ed412237064db4e903be97a81750ab58e2a8d0593e132fd7e83bde32283ce2be`
  - `vllm_gaudi/ops/causal_conv1d_pytorch.py`: `57f327cdff3b3e9a131bd4b1fcb1a3ceaf7739321629f4602ae9e9199ecce746`
  - `vllm_gaudi/ops/hpu_gdn_pytorch.py`: `4457f8af3ec6506068eb2871693977c8235de4208d43f12a5d58ae12fa07acee`
  - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_prefill_topk_summed.c`: `b77563825a39557b729deb8ec027ad02e9787b3acebbead4d43e0c2d40f390a4`
  - `vllm_gaudi/ops/hpu_qwen4_tpc/__init__.py`: `31d30e0ba55940d660e332bda4ec875502f5aa288fbfa917451fac742f3f7943`
  - `vllm_gaudi/ops/hpu_qwen4_tpc/bridge.cpp`: `e55fc060902f39ed568f4a1ee9b381d478af58df9c508b5a385a1c5900305c17`
  - `vllm_gaudi/ops/hpu_qwen4_tpc/glue.cpp`: `bfa2a3559310180155205c6139031c92808d27bda498742718bf111cc8dbc150`
  - `tools/build_qwen4_tpc.py`: `8d99d15e10fb3f5a76e8bbf05bc921b133fdd52c072485d61f8b9c952ae93288`
  - `tests/unit_tests/test_hpu_qwen4_tpc.py`: `d77b4c2508a25382955da7b49cc8f33fd1e136c55d527d2cfd57d71c4a39f86a`
  - `tests/unit_tests/test_hpu_qwen4_moe.py`: `f237d75ac6ffc3be641979bb02f15a4bf621780462056f12f966e17a5a6dc048`
- **服务运行位置**：单卡 Gaudi2 HL-225 Card 1（`module_id=6`，`:8000`），元数据已写入 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`，Card 0（`module_id=7`）保持空闲。

---

## 16. Phase 11：单卡 Prefill `≤500K` 全栈重构与 23 核 TPC-C 实机验收（2026-12-13，`status: "accepted_committed"`，提交 `4fd3afc`）

完整 Roofline 剖析、Pre 阶段 6 项假设证伪与 W0→W3 分批演进日记见 [PHASE11_PREFILL_PLAN.md](PHASE11_PREFILL_PLAN.md)。本节汇总最终线上 `:8000` 验收基准、核心微基准与待验收部署指纹。

### 16.1 核心算子微基准（Card 1 / Card 0 编译态实测）

| 模块 | 测试配置 | 基线 (`ms`) | **Phase 11 (`ms`)** | 提速 / 节省 |
|---|---|---:|---:|---:|
| **W1.2 MoE 逆序映射 (`scatter_`)** | 40L `T=8192` | `5.3` (`sort(order)`) | **`1.5`** | **`-3.8 ms/chunk`**（`max_diff=0.0`） |
| **W1.3 GDN `blk=64` 混合求逆** | 30L `T=8192, tc=128` | `107.0` | **`94.9`** | **`-12.1 ms/chunk`**（`o_cos=0.999962`） |
| **W2.3 Kernel #20 v2 SWAR** | `L=8192, G=16384` (`first / m128 / m16`) | `4.09 / 4.76 / 1.13` | **`3.39 / 3.19 / 1.01`** | **`-17.2% / -33.1% / -10.7%`**（0 LUT，40/40 零失误） |
| **W3.2 编译态 2D 位移槽位解析** | 10L `[512, 3072]` vs Eager 2D gather | `18.56` | **`2.18`** | **`8.5×` (`-16.4~21 ms/chunk`)** |
| **W3.3 Kernel #22+#23 (0-LUT SIMD)** | 10L `t_q=16, u_cap=2048/3072/4096` | `38.2 / 38.9 / 38.3` | **`4.0 / 4.5 / 4.9`** | **`7.8–9.6×` (`-34.2~35.2 ms/chunk`)**，4/4 比特精确 |
| **W3.3 Kernel #22+#23 (0-LUT SIMD)** | 10L `t_q=8, u=2560` / `t_q=32, u=3072` | `38.8 / 40.3` | **`4.2 / 4.4`** | **`9.2×` (`-35.3~36.5 ms/chunk`)** |
| *回退实测：W1.1 `HC_FAST_NORM`* | 81× `combine_and_mix` (`T=8192`) | `80.58` *(纯 PT 融合)* | `113.89` *(`rms_norm_fast`)* | **`+33.3 ms`（全模型 `+48 ms`），已默认关闭** |

### 16.2 线上 `:8000` 全量验收矩阵（`probes/phase11_eval.py --mode full` vs Phase 10 基线）

#### A. 纯 Decode 护栏（`142 in / 256 out`，暖态，全档优于 Phase 10）

| 模式 | `BS` | 门禁 | Phase 10 | **Phase 11 (`:8000`)** | 变化 | TPOT | `maxStall` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Greedy (`t=0.0`)** | `1` | `≥ 192` | `197.7` | **`211.8 tok/s`** | **`+7.1%`** | `4.72 ms` | `11.4 ms` |
| **Non-Greedy (`t=1, k=20, p=0.95`)** | `1` | `≥ 170` | `176.5` | **`188.1 tok/s`** | **`+6.6%`** | `5.31 ms` | `11.8 ms` |
| **Greedy (`t=0.0`)** | `12` | `≥ 535` | `550.7` | **`593.3 tok/s`** | **`+7.7%`** | `19.59 ms` | `127.1 ms` |
| **Non-Greedy (`t=1, k=20, p=0.95`)** | `12` | `≥ 480` | `496.1` | **`562.8 tok/s`** | **`+13.4%`** | `21.30 ms` | `128.9 ms` |

#### B. `C=1` 与 `C=2` 长上下文 Prefill + Decode（`4K–512K`, `out=2048`）及 `C=4 × 64K`

| 并发 × 档位（实测输入） | Phase 10 Prefill | **Phase 11 Prefill** | 变化 | TTFT (`Ph10 → Ph11`) | **Ph11 Decode / TPOT / `maxStall`** |
|---|---:|---:|---:|---|---|
| **`C=1 · 4K`** (`4,094`) | `12,295` | **`13,104 tok/s`** | **`+6.6%`** | `332 → 312.4 ms` | `223.1` / `4.48 ms` / `23.3 ms` |
| **`C=1 · 8K+5`** (`8,214`) | `11,625` | **`12,015 tok/s`** | **`+3.4%`** | `705 → 683.6 ms` | `203.5` / `4.91 ms` / `14.7 ms` |
| **`C=1 · 16K`** (`16,354`) | `13,404` | **`13,914 tok/s`** | **`+3.8%`** | `1,220 → 1,175.4 ms` | `197.2` / `5.07 ms` / `12.0 ms` |
| **`C=1 · 32K+4`** (`32,794`) | `8,153` | **`11,780 tok/s`** | **`+44.5%`** | **`4,020 → 2,783.9 ms` (`-1.24 s`)** | `207.1` / `4.83 ms` / `12.3 ms` |
| **`C=1 · 64K`** (`65,494`) | `10,488` | **`11,354 tok/s`** | **`+8.3%`** | **`6,246 → 5,768.6 ms` (`-477 ms`)** | `199.6` / `5.01 ms` / `12.4 ms` |
| **`C=1 · 128K+99`** (`131,184`) | `8,722` | **`10,487 tok/s`** | **`+20.2%`** | **`15,038 → 12,508.8 ms` (`-2.53 s`)** | `198.1` / `5.05 ms` / `14.3 ms` |
| **`C=1 · 256K`** (`262,064`) | `8,936` | **`9,893 tok/s`** | **`+10.7%`** | **`29,336 → 26,490.5 ms` (`-2.85 s`)** | `179.3` / `5.58 ms` / `15.3 ms` |
| **`C=1 · 512K`** (`524,014`) | `7,991` | **`8,988 tok/s`** | **`+12.5%`** | **`65,573 → 58,304.4 ms` (`-7.27 s`)** | `185.6` / `5.39 ms` / `14.4 ms` |
| **`C=2 · 4K+30`** (`4,139×2`) | `5,458` | **`7,962 tok/s`** | **`+45.9%`** | `589/1,509 → 395/1,040 ms` | **`290.7`** / **`6.89 ms`** / `385 ms` |
| **`C=2 · 8K+9`** (`8,219×2`) | `5,136` | **`8,605 tok/s`** | **`+67.5%`** | `589/3,191 → 686/1,910 ms` | **`317.1`** / **`6.38 ms`** / `499 ms` |
| **`C=2 · 16K`** (`16,374×2`) | `6,635` | **`9,494 tok/s`** | **`+43.1%`** | `1,215/4,932 → 1,183/3,449 ms` | **`300.1`** / **`6.66 ms`** / `629 ms` |
| **`C=2 · 32K`** (`32,814×2`) | `6,127` | **`8,562 tok/s`** | **`+39.7%`** | `3,633/10,721 → 2,721/7,665 ms` | **`281.8`** / **`7.21 ms`** / `724 ms` |
| **`C=2 · 64K`** (`65,494×2`) | `6,720` | **`8,214 tok/s`** | **`+22.2%`** | `6,258/19,483 → 5,755/15,947 ms` | **`275.5`** / **`7.53 ms`** / `834 ms` |
| **`C=2 · 128K`** (`131,034×2`) | `7,021` | **`7,790 tok/s`** | **`+11.0%`** | `13,447/37,322 → 12,261/33,642 ms` | **`274.7`** / **`8.28 ms`** / `864 ms` |
| **`C=2 · 256K`** (`261,994×2`) | `7,679` | **`8,894 tok/s`** | **`+15.8%`** | `29,323/68,238 → 26,502/58,917 ms` | **`264.7`** / **`8.56 ms`** / `806 ms` |
| **`C=2 · 512K`** (`524,115×2`) | `7,292` | **`8,295 tok/s`** | **`+13.8%`** | **`65,610/143,768 → 58,420/126,369 ms` (`-17.4 s`)** | **`392.8`** / **`5.11 ms`** / `39 ms` |
| **`C=4 · 64K`** (`out=1024, t=0`) | — | **`7,082 tok/s`** | — | `5.77 / 16.01 / 26.46 / 36.99 s` | `425.8` / `11.44 ms` / `846 ms` |
| **`C=4 · 64K`** (`out=512, t=1.0`) | — | **`8,107 tok/s`** | Wall **`-5.4 s`** | `5.79 / 14.68 / 23.56 / 32.31 s` | `390.0` / `12.48 ms` / `768 ms` / **Wall `35.53 s`** |

### 16.3 7/7 功能回归、在线 NIAH、单测与验收部署指纹（`status: "accepted_committed"`）

- **7/7 功能与 NIAH 全绿**：Greedy 确定性 + CORS（`*`）、SSE 流式（`201.0 tok/s`）、Reasoning（`410`）、Tool Calling（`get_weather`, `0.25 s`）、Vision（`320×224`, **`0.22 s`**）、SIGPIPE 断连恢复（`ALIVE`, `0.15 s`）、在线 **`64K` (`67,928 tok`, `7.13 s / 9,522 tok/s`, `COBALT-4821-HORIZON`)** / **`135K` (`141,115 tok`, `15.50 s / 9,102 tok/s`, `TITAN-7395-MERIDIAN`)** / **`535K` (`535,266 tok`, `61.06 s / 8,766 tok/s`, `FALCON-4193-SAPPHIRE`, 实机覆盖 512K 影子池溢出无缝回落无损 BF16)** 100% PASS。
- **全量自动化单测**：`tools/build_qwen4_tpc.py --check` PASS（23 核）；**`221 passed, 0 failed` (`50.62 s`)**；`VLLM_QWEN4_DISABLE_TPC=1` 无损回退 **`82 passed, 0 failed` (`25.27 s`)**。
- **日志 / 显存 / Host RAM / 缓存**：`ERROR=0`、`recompile_limit=0`、`var_to_val=0`、`GDN_COMPACT=0`、`OutOfMemory=0`、`synStatus=0`、`0` defrag 告警；运行卡（AIP 0 `module_id=7`）`94,255 / 98,304 MiB`（`43 °C`，零泄漏），AIP 1（`module_id=6`）`768 MiB` 空闲；Host RAM `6.9 / 94 GiB`（余 `84 GiB`）；Recipe Cache `690 MiB`；主无损 BF16 KV `1,058,833 tokens`（`1.01× 1M`）。
- **验收部署指纹**：
  - 代码仓库：`vllm-gaudi`（分支 `main`，基线提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`，**验收提交 `4fd3afc7059e9a280d863df5c12d293280dda74d`**，26 文件）
  - 最终提交 diff SHA-256（26 文件）：`d6250d806d77b2055237a1f7e42a02c13d6f5173af1790aae1d8e49136136542`
  - Docker 镜像：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步 `:latest`，`linux/amd64`，ID `46a332eab077`，`6.75 GB`）
  - 已部署构建产物 SHA-256：`libvllm_qwen4_tpc_bundle.so` `9b74a131d49aa40f69cc593feb5f17651950ab6fb85ca3a44c560b6fef5c6fe3`；`vllm_qwen4_tpc_bridge.so` `45360a9c0385be019ef37bcfde185a063d33a97d9e1da7d2a54118d89083a36c`
  - 26 文件 SHA-256（与远端 26/26 逐位一致）详见 [PROGRESS.md §1.1 C](PROGRESS.md) 及 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`。

---

## 17. Phase 12 Stage 0：27 核 TPC-C、2 TB/s 转置 MoE、0-LUT 原生 BF16 GDN 与 Tile-Max QSA Prefill（2026-12-15，`status: "accepted_committed"`，提交 `346c373`）

完整架构对比、QSA `tilemax` vs `exact` 实机标定与 A/B 门禁记录见 [PHASE12_DIRECT_SURPASS_PLAN.md](PHASE12_DIRECT_SURPASS_PLAN.md) §7–§8。

### 17.1 算子微基准（Gaudi2 编译态 A/B）

| 算子模块 | 测试规格 | Phase 11 基线 | **Stage 0** | 提速 / 节省 |
|---|---|---:|---:|---:|
| **S0.1 转置 `[E,K,N]` 外积 TPC MoE** (`#24–#27`) | 40L `T=1 / 3 / 12 / 24 / 36 / 64 / 128` | `52.4 / 60.3 / 192.2 / 371.9 / 549.0 / 979.3 / 1905.3 µs/L` | **`49.8 / 57.1 / 166.2 / 307.4 / 436.5 / 722.7 / 1339.4 µs/L`** | **`1.05× / 1.06× / 1.16× / 1.21× / 1.26× / 1.36× / 1.42×`**（`T=36 -4.50 ms/40L`, `1.83–2.06 TB/s`） |
| **S0.2 0-LUT 76 KiB VLM 原生 BF16 GDN**（16-rep + `index_copy_`） | 30L `B=1 S=1 / B=1 S=3 / B=2 / B=4 / B=8 / B=12 (S=3)` | `20.0 / 37.1 / 53.9 / 100.8 / 180.3 / 259.6 µs/L` | **`14.6 / 25.8 / 36.4 / 65.4 / 115.7 / 166.0 µs/L`** | **`1.37× / 1.44× / 1.48× / 1.54× / 1.56× / 1.56×`**（`B=12 -2.81 ms/30L`，0 LUT 警告） |
| **S0.2 FP32 状态 GDN**（16-rep + `index_copy_`） | 30L `B=1 S=3 / B=8 S=3 / B=12 S=3` | `28.9 / 142.8 / 208.6 µs/L` | **`28.8 / 140.3 / 205.4 µs/L`** | 零回退（`1.01–1.02×`） |

### 17.2 同机同 Prompt 端到端 HTTP SSE 对比（`probe_stage0_e2e.py`，Phase 11 `51cfbe1` vs Stage 0）

| 场景 | Phase 11 (`51cfbe1`) | **Stage 0 (`MTP=2, SUFFIX=0`)** | 变化 | Stage 0 Opt-in (`MTP=3` 单图) |
|---|---:|---:|---:|---:|
| **Greedy `BS=1`** | `220.7 tok/s` (`TTFT 128.5 ms`) | `202.0 tok/s` (**`TTFT 102.2 ms`**) | TTFT **`-20.5%`** *(单条贪心分支方差)* | `183.5 tok/s` |
| **Greedy `BS=2`** | `171.9` / `339.0 tok/s` (`TTFT 248.8 ms`) | **`173.4` / `346.2 tok/s`** (**`191.2 ms`**) | **`+2.1%`** / TTFT **`-23.2%`** | `174.6` / `344.3` |
| **Greedy `BS=4`** | `117.4` / `451.0 tok/s` (`TTFT 396.0 ms`) | **`126.1` / `490.5 tok/s`** (**`309.3 ms`**) | **`+8.8%`** / TTFT **`-21.9%`** | `125.0` / `440.0` |
| **Greedy `BS=8`** | `76.5` / `564.7 tok/s` (`TTFT 690.6 ms`) | **`85.6` / `636.6 tok/s`** (**`545.5 ms`**) | **`+12.7%`** / TTFT **`-21.0%`** | `77.9` / `569.6` |
| **Greedy `BS=12`** | `54.2` / `611.9 tok/s` (`TTFT 991.8 ms`) | **`62.5` / `700.3 tok/s`** (**`790.3 ms`**) | **`+14.4%`** / TTFT **`-20.3%`** | `58.0` / `636.3` |
| **Non-Greedy `BS=1`** (`t=1,k=20,p=0.95`) | `183.9 tok/s` | **`190.2 tok/s`** | **`+3.4%`** | **`197.8 tok/s`** |
| **Non-Greedy `BS=2`** | `154.4` / `304.6 tok/s` | **`162.9` / `313.1 tok/s`** | **`+2.8%`**（单用户 `+5.5%`） | `149.7` / `285.1` |
| **Non-Greedy `BS=4`** | `116.6` / `431.4 tok/s` | **`123.5` / `436.2 tok/s`** | **`+1.1%`**（单用户 `+5.9%`） | `110.0` / `394.4` |
| **Non-Greedy `BS=8`** | `72.1` / `545.3 tok/s` | **`83.9` / `607.1 tok/s`** | **`+11.3%`**（单用户 **`+16.4%`**） | `75.7` / `546.1` |
| **Non-Greedy `BS=12`** | `52.9` / `586.3 tok/s` | **`57.8` / `659.5 tok/s`** | **`+12.5%`** | `54.2` / `594.6` |
| **Code Copy-Edit `BS=1` / `BS=4`** | `279.0` / `592.1 tok/s` | **`281.5` / `616.7 tok/s`** | **`+0.9%` / `+4.2%`** | **`309.4` / `659.9 tok/s`** |
| **Prefill `C=1 32K`** | `2.541 s` (`12,896 tok/s`) | **`2.143 s` (`15,287 tok/s`)** | **`1.19×` (`+18.5%`)** | — |
| **Prefill `C=1 64K`** | `5.400 s` (`12,135 tok/s`) | **`4.075 s` (`16,080 tok/s`)** | **`1.33×` (`+32.5%`)** | — |
| **Prefill `C=1 128K`** | `12.594 s` (`10,407 tok/s`) | **`8.010 s` (`16,362 tok/s`)** | **`1.57×` (`+57.2%`)** | — |
| **Prefill `C=1 262K`** | `25.797 s` (`10,161 tok/s`) | **`16.232 s` (`16,149 tok/s`)** | **`1.59×` (`+58.9%`, `-9.57 s`)** | — |

### 17.3 回归验证与验收部署指纹

- **精度与功能**：3-Needle NIAH `64K/128K/256K` **`9/9` 精确命中**；7/7 功能（tool call / reasoning / vision / streaming / multi-turn / JSON / stop）全绿；自动化回归 **`198/198 PASS`**（TPC ON）+ **`85/85 PASS`**（`VLLM_QWEN4_DISABLE_TPC=1`）。
- **部署指纹**：基线 `vllm-gaudi@51cfbe1b21605c9a4c12638804808cc06f59bd4d` → **验收提交 `346c37344ac0075489409f4f30776a45842f0a96`**；20 文件 diff SHA-256 `ff9db946780b54e21c7aad746e8699ea7d9b02598d761d69be74cc36ecd6c816`；构建产物 `libvllm_qwen4_tpc_bundle.so` `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`、`vllm_qwen4_tpc_bridge.so` `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`；20 文件 SHA-256 详见 [PROGRESS.md §1.0](PROGRESS.md)。

---

## 18. Phase 12 Stages 1–3：Embedded Direct 3-Engine + 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Greedy/Non-Greedy（2026-12-16）

> 测试环境：单卡 Intel Gaudi2 HL-225（`98,304 MiB` HBM2E，AIP 1 `module_id=6`），Habana `1.24.2-52a555d`，`Qwen4-35B-A3B-Gaudi2-FP8`（内置官方 1L MTP，无外部草稿模型），`VLLM_QWEN4_DIRECT_ENGINE=1`、`VLLM_QWEN4_DIRECT_PREFILL=1`、`VLLM_QWEN4_PLE_MODE=auto (thp)`、`VLLM_QWEN4_DIRECT_ASYNC_PIPE=1`、`VLLM_QWEN4_DIRECT_FUSED_NONGREEDY=1`、`VLLM_QWEN4_DIRECT_FAST_PLAN256=1`。

### 18.1 关键微基准与硬件验证

| 模块 / 验证项 | 实测结果 | 备注 |
|---|---|---|
| **GDN Direct Prefill 全量数值校验（`direct_gdn_prefill.cpp` 修复后）** | **`54/54 PASS`**（45 种 `T∈[1..8192]` 覆盖全部 `nc=1..25` + 尾块 `1310/1332/1562/1730/2150/2360/2944/4482/8192` + 9 组 `has_init=True`） | `mean_abs_err = 0.00001`, `max_abs_err ≤ 0.00031`; `T=3072` `1077 µs`, `T=8192` `2446 µs` (`3.35M tok/s/L`) |
| **Wave 2A `direct_moe_plan256_fast.o`（真实 SRAM 微基准）** | `M=12: 23.5→21.7 µs (1.08×)`、`M=24: 35.2→31.9 µs (1.10×)`、`M=36: 45.2→41.0 µs (1.10×)`、`M=48: 55.9→49.9 µs (1.12×)` | 100% bit-exact（8 路并行预取 `topk_ids` + 12 KiB VLM 向量刷写 `w13_q/w2_q`；纯 `s_i32_st_g` 实测慢 `3.7×` 已证伪淘汰） |
| **Wave 2B `direct_topkp_reject.o` + `vocab_topk_bf16.o`** | **`100% EXACT`**（含贪心、Non-Greedy `t=0.7/k=20/p=0.95`、`k=1`、`top_p=0.5`、`nd=0`、混合批）：`BS=1 475 µs` / `BS=4 627 µs` / `BS=12 1185 µs` | 取代 `~5.0 ms` PyTorch 同步采样，0 Host 同步融入 Async Pipelined Direct 链 |
| **Async Pipelined Direct Host 调度开销** | `submit = 0.13–0.31 ms/step`，`sync = 0 (0.00 ms)` | `2×256 KiB` Host PMMU 双缓冲环 + `512 B` Post-PDMA 直传 Host RAM |

### 18.2 端到端 Decode 对比：`MTP_TOKENS=2` vs `MTP_TOKENS=3` A/B（多样 4-Prompt，512 tok）

| Batch Size | 采样模式 | `MTP=2` Agg / Pure-Dec (`per_user`) | `MTP=3` Agg / Pure-Dec (`per_user`) | `MTP=2` 相对 `MTP=3` |
|---|---|---:|---:|---:|
| **BS=1** | Greedy (`t=0`) | **`207.9 / 216.6` (`216.6/u`)** | `185.5 / 191.8` (`191.8/u`) | **`+12.9%`** |
| **BS=2** | Greedy (`t=0`) | **`361.1 / 384.8` (`207.8/u`)** | `335.2 / 357.2` (`200.3/u`) | **`+7.7%`** |
| **BS=4** | Greedy (`t=0`) | **`536.8 / 569.6` (`150.5/u`)** | `462.4 / 485.0` (`136.1/u`) | **`+17.4%`** |
| **BS=8** | Greedy (`t=0`) | **`692.7 / 731.0` (`97.8/u`)** | `639.0 / 659.0` (`91.6/u`) | **`+10.9%`** |
| **BS=12** | Greedy (`t=0`) | **`749.9 / 818.3` (`73.5/u`)** | `697.4 / 728.3` (`70.1/u`) | **`+12.4%`** |
| **BS=1** | Non-Greedy (`t=0.7,k=20,p=0.95`) | `203.3 / 211.6` (`211.6/u`) | **`225.9 / 234.9` (`234.9/u`)** | `-9.9%` *(单次随机波动)* |
| **BS=2** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`348.9 / 370.8` (`193.1/u`)** | `327.6 / 348.1` (`188.5/u`) | **`+6.5%`** |
| **BS=4** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`490.4 / 512.1` (`140.1/u`)** | `430.0 / 458.8` (`128.3/u`) | **`+11.6%`** |
| **BS=8** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`627.9 / 675.1` (`93.8/u`)** | `562.2 / 601.8` (`86.6/u`) | **`+12.2%`** |
| **BS=12** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`730.2 / 757.8` (`69.9/u`)** | `635.5 / 674.9` (`66.7/u`) | **`+12.3%`** |

> **同基准单 Prompt 稳态（`probe_direct_e2e.py`，`MTP=2` Greedy，512 tok / 256 tok）**：
> `512 tok`: **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**）；`256 tok`（含 TTFT）: **`BS=1 241.0 / BS=2 373.6 / BS=4 518.8 / BS=8 664.7 / BS=12 741.9 tok/s`** —— 全面反超 `GaudiInfer`（`BS=1 228–240`, `BS=2..8 212–249`）与 Stage 0（`202 / 490 / 637 / 700`）！

### 18.3 长上下文 Prefill（8K–512K）、长文 Decode 与 3-Needle NIAH 验收

| 长度 / 场景 | 实测 Prompt Tokens | TTFT | Prefill 吞吐 | Stage 0 对比 | `GaudiInfer` 参考 |
|---|---:|---:|---:|---:|---:|
| **Prefill `8K`** | `9,595` | `0.52 s` | **`18,404 tok/s`** *(峰值 `19.8K`)* | — | `19.5K tok/s` |
| **Prefill `32K`** | `38,261` | `1.67 s` | **`22,895 tok/s`** *(峰值 `23.0K`)* | **`+49.8%`** (`15.3K`) | `20.1–21.4K tok/s` |
| **Prefill `64K`** | `76,481` | `3.26 s` | **`23,446 tok/s`** *(峰值 `23.6K`)* | **`+45.8%`** (`16.1K`) | `24.2K tok/s` |
| **Prefill `128K`** | `152,943` | `6.47 s` | **`23,640 tok/s`** *(峰值 `23.7K`)* | **`+44.5%`** (`16.4K`) | `25.7K tok/s` |
| **Prefill `256K`** | `305,865` | `13.14 s` | **`23,269 tok/s`** *(峰值 `23.5K`)* | **`+44.1%`** (`16.1K`) | `25.0–25.8K tok/s` |
| **Prefill `512K`** | `510,342` | `22.58 s` | **`22,597 tok/s`** | — | `24.6K tok/s` |
| **并发 Prefill `C=2 64K`** | `152,962` | `6.58 s` (wall) | **`23,254 tok/s`** | **`+45%`** | — |
| **长文 Decode `64K` / `256K`** | `76,490` / `305,874` | `3.25 s` / `13.16 s` | Decode **`204.8` / `182.4 tok/s`** (256 tok) | — | — |
| **3-Needle NIAH（变化底稿）** | `88,674` / `175,591` / `356,402` | — | **`9/9` 精确命中**（含 `8/8` 历史失败尾块与 `131K_tail` `132,514` 全部 `3/3`） | 零回退 | — |
| **自动化回归单测** | `test_hpu_qwen4_{direct,decode_prep,moe,tpc}.py` | `79.03 s` | **`203 passed, 0 failed`** | `+5` 项 Direct 新单测 | — |

---

## 15. Phase 10：并发 Decode 吞吐崩塌根因调查与 P0–P2 全栈优化（2026-12-13，已验收提交 `a0f755e1`）

针对实测报告（`llm-api-benchmark-report-2026-12-08T04-23-42-344Z.json`，`out=1024, temp=1.0, top_k=20, top_p=0.95`）暴露的严重并发 Decode 退化（`C=1` 稳态 `145–187 tok/s`，`C=2` 随输入长度从 `4K: 202.2 → 32K: 157.5 → 64K: 110.5 → 128K: 69.1 → 256K: 36.0 → 512K: 17.3 tok/s` 崩塌、TPOT `9.35 → 62.41 ms` 且 `512K` 两请求不对称 `114.86 vs 9.96 ms`），我们在双卡服务器空闲 Card 1 上完成了全链路诊断并落地全部 **P0–P2 + MTP 异步调度修复**。

### 15.1 根因诊断实证（证伪项、暖态拆解与 A/B 1/2 对照）

- **已证伪假设**：
  1. *MTP `BS>1` 接受率损坏*：严格同 prompt A/B 下，`BS=1` 贪心接受率 `0.6606 (mean_len=2.321)`，`BS=2` 双请求 `0.6601 (mean_len=2.320)`，4K 异构双请求 `0.5536` 与单请求均值 `0.5474` 一致。
  2. *Python Tokenizer 阻塞*：`Qwen4Tokenizer` 编码 `215K` tokens 仅耗时 `32.9 ms`（`6.5M tok/s`）。

- **4 层实测根因**：
  1. **MTP `draft_vllm_config` 静默篡改主引擎 `async_scheduling = False`**（`qwen4_moe.py:6288`，上线验证阶段发现）：`dataclasses.replace(vllm_config, model_config=spec_cfg.draft_model_config)` 与主引擎共享可变 `scheduler_config`，`VllmConfig.__post_init__` 对 `Qwen4ExpMTP` 触发 `HpuPlatform.check_and_update_config` 静默把 `async_scheduling` 改为 `False`，连带绕过 `HPUAsyncScheduler`（使 `VLLM_HPU_MIN_PREFILL_CHUNK=2048` 及 P0 策略全部失效）并白损 `~20–30 tok/s`。
  2. **Prefill-Decode 队头饥饿 + 混合模型串行双 Prefill + 上游 `prefill_capacity_bound` 缺陷**（占长上下文并发跌落 `65–85%`）：`HPUModelRunner` 将 prefill/decode 串行执行，混合步 `toks=[3, 8189]` 中 `pre_fwd = 714–950 ms`（`96%`）仅配 `1` 步 `dec_fwd = 11.6 ms`（`1.4%`）；残余预算塞进第二个 prefill 时导致 `8K C=2` TTFT 翻倍（`0.67 → 1.35 s`）及 `C=4 64K` `1,647.5 ms` 双倍尖峰；且 `8189` 非 128 对齐块引发未预热 QSA Tile-Union `3.45–7.03 s` 冷编译尖峰。
  3. **并发中段重编译（`218–274 ms`）& TorchDynamo 闭包共享 `PyCodeObject` 触碰 `recompile_limit=8` 悬崖**：`decode_prep` 未分桶 `(prev_B, drafts_bsz)` 导致每次并发数变化重编译 `218–274 ms`；`hpu_rejection_sampler.py` 字典缓存闭包共享同一 `__code__`，超 8 档形状后 `BS=8/12` 静默回退 Eager（`6.20 / 6.62 ms/步`）。
  4. **纯并发 Decode 算子天花板（`BS=4..12`, `128K–256K`）**：见下表拆解，40L TPC MoE 占 `target_fwd` 增量的 `71%`（`3.40 → 25.15 ms`），10L QSA Decode Indexer 在 `256K` 因 `L=3` 重复扫 3 遍 HBM 涨至 `11.81 ms`。

- **基线暖态并发诊断（Card 1，`out=512, temp=0.0`，`obs_decode` vs `PURE_DECODE`）**：

| 用例 | `obs_prefill` | `obs_decode(union)` | `PURE_DECODE`（无 prefill 干扰） | `req[0]` prefill 期间 step 中位数（次数） | `req[0]` vs 末请求 `tpot` |
|---|---:|---:|---:|---:|---|
| `C=1 8K..260K` | `8,955–12,963` | `167.2–189.3 tok/s` | `167.2–189.3 tok/s` | — | `5.29–5.99 ms` |
| `C=2 32K` | `10,659` | `168.4 tok/s` | `322.5 tok/s` | `743.2 ms` (`4`) | `11.90` vs `6.14 ms` |
| `C=2 65K` | `10,289` | `97.8 tok/s` | `292.6 tok/s` | `805.0 ms` (`9`) | `20.26` vs `6.68 ms` |
| `C=2 130K` | `9,581` | `54.1 tok/s` | `268.9 tok/s` | `878.7 ms` (`18`) | `36.08` vs `7.08 ms` |
| `C=2 260K` | `8,870` | **`27.7 tok/s`** | **`245.7 tok/s`** | `950.9 ms` (`37`) | **`70.98` vs `7.37 ms`** |

- **基线暖态纯并发 Decode 步耗时拆解（`~110 tok`, `MTP K=2`, `T = 3 × BS`）**：

| `BS` (`T`) | 异步稳态 `med` | 单用户 / 总纯 decode | `target_fwd` | `40L_FullMoE` (TPC-C) | `10L_QSA_sp` | `rej` (贪心 / `temp=1.0`) | `mtp` | `other` (sync) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1 (3)` | `13.16 ms` | `225 / 225 tok/s` | `10.44 ms` | `6.01 ms` (`TPC 3.40`) | `1.40 ms` | `0.29 / 0.91 ms` | `1.91 ms` | `2.88 ms` |
| `2 (6)` | `16.05 ms` | `163 / 327 tok/s` | `12.98 ms` | `6.54 ms` (`TPC 5.66`) | `1.54 ms` | `0.32 / 1.11 ms` | `2.04 ms` | `2.94 ms` |
| `4 (12)` | `22.14 ms` | `102 / 409 tok/s` | `18.89 ms` | `10.95 ms` (`TPC 9.32`) | `1.92 ms` | `0.38 / 1.50 ms` | `2.45 ms` | `4.32 ms` |
| `6 (18)` | `29.02 ms` | `76 / 454 tok/s` | `24.57 ms` | `14.49 ms` (`TPC 13.47`) | `~2.35 ms` | `0.48 ms` | `2.71 ms` | `5.87 ms` |
| `8 (24)` | `36.16 ms` | `62 / 500 tok/s` | `30.07 ms` | `18.32 ms` (`TPC 17.16`) | `2.77 ms` | `0.52 / 2.25 ms` | `2.92 ms` | `6.30 ms` |
| `12 (36)` | `48.11 ms` | `46 / 553 tok/s` | `41.09 ms` | **`26.43 ms`** (`TPC 25.15`) | `3.53 ms` | `0.74 ms` | `3.35 ms` | `7.04 ms` |

- **Chunk 大小效率与诊断 A/B 1 / A/B 2 实测**：
  - Chunk 大小（`C=1`）：`64K` `8192/4096/2048` = `10,744 / 9,724 (-9.5%) / 7,683 (-28.5%) tok/s`；`130K` = `9,982 / 8,992 (-9.9%) / 7,305 (-26.8%) tok/s` → 证实应保 `8192` 块宽、在调度层解决饥饿。
  - **A/B 1**（上游 `--prefill-schedule-interval 32`）：`C=2 260K` `obs_decode` `27.7 → 85.9 tok/s`（`3.1×`）、`req[0] tpot` `70.98 → 17.00 ms`、E2E `69.97 → 37.78 s`（`-46%`），但暴露了 `C=4 64K` 因上游 `prefill_capacity_bound = True` 失效退回 `req[0] tpot = 44.79 ms`（22 次卡顿）。
  - **A/B 2**（Card 1 同进程同 prompt，`out=512`，绕过 `prefill_capacity_bound` + 1-prefill/step）：

| 策略 | 场景 | 总墙钟 | `obs_prefill` | `obs_decode(union)` | 各请求 `tpot` (`ms`) | `>100 ms` 卡顿次数（最大） | 平均 E2E |
|---|---|---:|---:|---:|---|---|---:|
| Baseline (`interval=1, 8192`) | `C=2 130K` | `31.06 s` | `9,324` | `61.5 tok/s` | `32.57 / 6.25` | `16` (`908 ms`) | `31.03 s` |
| AB2a (`cadence=32, 1-pre, 8192`) | `C=2 130K` | `33.90 s` | `8,537` | `103.5 tok/s` (`+68%`) | `12.44 / 6.92` | `5` (`816 ms`) | `26.95 s` |
| AB2b (`cadence=16, 1-pre, 4096`) | `C=2 130K` | `36.80 s` | `7,815` | `90.0 tok/s` (`+46%`) | `15.16 / 7.09` | `11` (`476 ms`) | `30.04 s` |
| AB2c (`decode-first, 1-pre, 8192`) | `C=2 130K` | `32.19 s` | `8,778` | `191.4 tok/s` (`3.1×`) | `5.26 / 5.21` | `0` | `24.28 s` |
| Baseline (`interval=1, 8192`) | `C=4 64K` | `34.87 s` | `8,515` | `72.6 tok/s` | `53.98 / 42.01 / 29.27 / 8.65` | `24/17/9/1` (`4,948 ms`) | `34.62 s` |
| AB2a (`cadence=32, 1-pre, 8192`) | `C=4 64K` | `41.22 s` | `6,716` | `68.6 tok/s` | `18.87 / 16.02 / 18.45 / 5.11` | `7/6/7/0` (`893 ms`) | `30.56 s` |
| AB2b (`cadence=16, 1-pre, 4096`) | `C=4 64K` | `38.75 s` | `7,156` | `79.3 tok/s` | `13.87 / 13.71 / 18.06 / 4.91` | `11/11/14/0` (`470 ms`) | `28.13 s` |
| AB2c (`decode-first, 1-pre, 8192`) | `C=4 64K` | `36.87 s` | `7,545` | `184.4 tok/s` (`2.5×`) | `4.95 / 4.90 / 6.97 / 4.90` | `0` | `23.08 s` (`-33%`) |

### 15.2 逐项落地改动与淘汰路径

1. **MTP `draft_vllm_config` 异步调度篡改修复**（`qwen4_moe.py`、`platform.py`）：传 `scheduler_config=copy.copy(vllm_config.scheduler_config)` 保护主引擎 `async_scheduling=True`；同步路径设任意 `VLLM_HPU_*` 调度变量时也自动切 `HPUScheduler`。
2. **P0 — 共享 `HPUScheduler` / `HPUAsyncScheduler` 比例缩放 Decode 优先调度**（`envs.py`、`hpu_scheduler.py`、`hpu_async_scheduler.py`、`serve_qwen4_35b_a3b_gaudi2.sh`）：新增 `VLLM_HPU_MAX_PREFILLS_PER_STEP=1`、`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64`、`VLLM_HPU_PREFILL_CHUNK_ALIGN=128`。新到达短 prompt 等待步数按 `((N-1) * min(rem, max_batched)) // max_batched` 比例缩放（兼顾短 prompt 并发爬坡至 `BS=12` 与长上下文抗卡顿），延迟期间临时清零 `prefill_capacity_bound = False`，附信用累加器 `_hpu_decode_only_steps` 与防死锁 `_hpu_force_release_prefill`。
3. **P1 — 固定容量 Decode Prep + 唯一 `PyCodeObject` 编译**（`hpu_model_runner.py`）：`_pad_qwen4_decode_prep_tensor` 固定填充 `[prev_cap=12, prev_cols=3]` `int32` + `types.FunctionType(code.replace(co_name=...), ...)` 隔离 Dynamo 缓存。
4. **P2a — 融合 3-Query QSA Decode Indexer Stage-1**（`vllm_qsa_idx_s1.c`、`glue.cpp`）：2D 网格 `[num_chunks, bsz]` 单次 HBM 遍历同时算最多 `L=3` 个 query，5-pass 128-lane VLM 常驻 BF16 基数（`72 KiB <= 80 KiB` VLM，**0-LUT**），交精确 FP32 `s2` 合并。
5. **P2b — 4 路 VPU 流水 `vllm_moe_fp8_w13_silu.c`**：4 行同时 `dot_4rows_pack` + 4 路交错 `fold16` 掩盖 4 周期 VPU MAC 延迟并将 `x_vlm` 读减半。
6. **P2c — Kernel #21 `vllm_vocab_topk_bf16.c`（`20 → 21` 核）+ 采样器 `recompile_limit=8` 根治**（`vllm_vocab_topk_bf16.c`、`params.h`、`glue.cpp`、`bridge.cpp`、`__init__.py`、`build_qwen4_tpc.py`、`hpu_rejection_sampler.py`）：24 核 0-VLM 0-LUT 索引行精确 BF16 Top-K（`k=64/256`，7 组边界 `max_val_diff=0.0`，开关 `VLLM_QWEN4_DISABLE_TPC_SAMPLER=1`）+ `_clone_fn_with_unique_code` 彻底消除 24 形状下 `recompile_limit=8` 告警与 Eager 悬崖。

> **Phase 10 实机淘汰项（未合入）**：小瓦片鸽巢 MME（`tile_sz=4/8/16`, `17.6–32.5 ms` 败于 TPC）；零拷贝专家分组 TPC MoE（`w13_grouped/w2_grouped`, `cos=0.999998`, 反慢 `0.40–0.76×`，`T=36` 偏斜 `32.31` vs `24.61 ms` / 均匀 `41.48` vs `24.34 ms`）；`w2_reduce` 4 行同步 MAC（VRF 压力 `10.91` vs `10.68 ms`）；QSA `s1` v2 (`18.92 ms`) / v3 (`10.75 ms`) 及 `s2` BF16 基数（1 ULP 边界翻转 + 0 ms 收益）；平坦非比例 `INTERVAL=64`（串行化短聊天 `BS=4`）。

### 15.3 P2a / P2b / P2c 编译态单算子微基准（Card 1 实测）

| 模块 | 测试配置 | 基线 (`ms`) | **Phase 10 (`ms`)** | 提速 / 节省 |
|---|---|---:|---:|---:|
| **P2a: 10L QSA Decode Indexer** | `64K, BS=12` | `4.10` | **`3.39`** | **`1.21×` (`-0.71 ms`)** |
| **P2a: 10L QSA Decode Indexer** | `128K, BS=12` | `6.83` | **`5.31`** | **`1.29×` (`-1.52 ms`)** |
| **P2a: 10L QSA Decode Indexer** | `256K, BS=1 / 2 / 4 / 8 / 12` | `1.49 / 2.41 / 4.18 / 7.62 / 11.81` | **`1.38 / 2.09 / 3.49 / 6.23 / 9.15`** | **`1.08–1.29×` (`BS=12 -2.66 ms`)** |
| **P2b: 40L TPC FP8 MoE (`w13+w2`)** | `T=3 (BS=1) / T=6 (BS=2)` | `2.97 / 4.82` | **`2.68 / 4.49`** | **`1.11× / 1.07×`** |
| **P2b: 40L TPC FP8 MoE (`w13+w2`)** | `T=12 (BS=4) / T=18 (BS=6)` | `9.00 / 12.96` | **`7.95 / 11.74`** | **`1.13× / 1.10×`** |
| **P2b: 40L TPC FP8 MoE (`w13+w2`)** | `T=24 (BS=8) / T=36 (BS=12)` | `16.79 / 24.61` (`w13: 14.62`) | **`15.31 / 22.54`** (`w13: 12.43`) | **`1.10× / 1.09×` (`w13 1.18×`, `-2.07 ms`)** |
| **P2c: 非贪心拒绝采样 (`V=248320, k=64`)** | `BS=1 / 2 / 4 / 6` (vs 编译 PT) | `0.615 / 0.765 / 1.147 / 1.831` | **`0.466 / 0.530 / 0.537 / 0.532`** | **`1.32–3.44×`** |
| **P2c: 非贪心拒绝采样 (`V=248320, k=64`)** | `BS=8 / BS=12` (vs 编译 PT / 原 Eager 悬崖) | `1.678 / 2.725` *(悬崖 `6.20 / 6.62`)* | **`0.564 / 0.876`** | **`2.98–3.11×` vs PT / `7.6–11.0×` vs 悬崖** |
| **P2c: 非贪心拒绝采样 (`V=248320, k=256`)** | `BS=1 / 2 / 4 / 6 / 8 / 12` (vs 编译 PT) | `0.633 / 0.764 / 1.171 / 1.814 / 1.618 / 2.715` | **`0.507 / 0.541 / 0.538 / 0.559 / 0.541 / 0.825`** | **`1.25–3.29×`（24 形状 0 告警）** |

### 15.4 线上 `:8000` Suite A — 纯并发 Decode 扩展性（`~70 in / 512 out`，暖态，12/12 档 0 次 >200 ms 卡顿）

| 模式 | `BS` | **聚合吞吐 (`tok/s`)** | 单用户 (`tok/s`) | TPOT (`ms`) | TTFT (avg / max) | `maxStall` | Wall (`s`) | 历史对比 |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **Greedy (`temp=0.0`)** | `1` | **`197.7`** | `197.7` | **`5.07`** | `141 / 141 ms` | `12.2 ms` | `2.73` | 历史新高 |
| **Greedy** | `2` | **`351.9`** | `183.1` | `5.67` | `273 / 273 ms` | `14.8 ms` | `3.17` | — |
| **Greedy** | `4` | **`424.6`** | `122.3` | `8.37` | `540 / 552 ms` | `139.1 ms` | `5.09` | — |
| **Greedy** | `6` | **`507.7`** | `96.8` | `10.57` | `679 / 833 ms` | `142.5 ms` | `6.32` | — |
| **Greedy** | `8` | **`513.0`** | `75.7` | `13.29` | `831 / 1134 ms` | `148.3 ms` | `8.26` | vs Ph8 `421.8` (**`+21.6%`**) |
| **Greedy** | `12` | **`550.7`** | `53.6` | `18.93` | `1124 / 1770 ms` | **`161.6 ms`** | `11.44` | vs Ph8 `470.0` (**`+17.2%`**, stall **`7.9×`**) |
| **Non-Greedy (`t=1, k=20, p=0.95`)** | `1` | **`176.5`** | `176.5` | **`5.68`** | `140 / 140 ms` | `12.9 ms` | `3.04` | vs Ph9 `134.4` (**`+31.3%`**) |
| **Non-Greedy** | `2` | **`256.4`** | `132.6` | `7.82` | `275 / 275 ms` | `14.6 ms` | `4.26` | — |
| **Non-Greedy** | `4` | **`384.2`** | `104.3` | `9.63` | `544 / 558 ms` | `139.6 ms` | `5.60` | vs Ph7 `351.4` (`+9.3%`) |
| **Non-Greedy** | `6` | **`400.9`** | `73.9` | `14.13` | `680 / 836 ms` | `143.5 ms` | `7.93` | — |
| **Non-Greedy** | `8` | **`459.2`** | `63.2` | `16.37` | `836 / 1142 ms` | `149.6 ms` | `9.20` | vs Ph8 `383.3` (**`+19.8%`**) |
| **Non-Greedy** | `12` | **`496.1`** | `47.6` | `21.26` | `1139 / 1790 ms` | **`162.9 ms`** | `12.67` | 非贪心历史新高（`0` 告警） |

### 15.5 线上 `:8000` Suite B1 — 长上下文 `C=1 & C=2 × 4K–512K`（`out=1024, temp=1.0, top_k=20, top_p=0.95`）vs 原始问题报告

> 注：本轮英文技术文档分词后的实际输入长度较标称档位偏长约 `~13%`（如 512K 档实际为 `590,810` tokens），对 Phase 10 更为严苛。

| 档位（实测输入 tok） | 原始报告 `C=1` `obsDec` | **Ph10 `C=1` `obsDec` / TPOT / Wall** | 原始报告 `C=2` `obsDec` / TPOT / Wall | **Ph10 `C=2` `obsDec` / TPOT / Wall** | **Ph10 `C=2` `maxStall`（卡顿次数）** | **`C=2` Decode 提速 / TPOT 改善** |
|---|---:|---|---:|---|---|---|
| **4K (`4,680`)** | `176.5` | `170.3` / `5.88 ms` / `6.60 s` | `202.2` / `9.35 ms` / `11.40 s` | **`247.7`** / **`7.35 ms`** / `8.86 s` | `577 ms` (`1`) | **`+22.5%`** / `-21.4%` |
| **8K (`9,288`)** | `146.6` | **`198.0`** / `5.06 ms` / `5.97 s` | `233.2` / `8.49 ms` / `10.70 s` | `224.3` / **`7.42 ms`** / `9.92 s` | `493 ms` (`2`) | TPOT **`-12.6%`** / Wall `-7.3%` |
| **16K (`18,528`)** | `145.8` | `168.4` / `5.94 ms` / `9.79 s`* | `183.9` / `9.55 ms` / `13.19 s` | **`198.4`** / **`8.18 ms`** / `11.96 s` | `556 ms` (`3`) | **`+7.9%`** / `-14.3%` |
| **32K (`36,984`)** | `185.5` | `179.9` / `5.57 ms` / `9.29 s` | `157.5` / `10.56 ms` / `17.25 s` | `149.3` / **`9.62 ms`** / `17.31 s` | `844 ms` (`5`) | TPOT **`-8.9%`** |
| **64K (`73,896`)** | `187.4` | `176.1` / `5.69 ms` / `19.08 s`* | `110.5` / `13.29 ms` / `28.04 s` | **`120.1`** / **`10.89 ms`** / `29.79 s` | `822 ms` (`7`) | **`+8.7%`** / `-18.1%` |
| **128K (`147,746`)** | `181.5` | `161.9` / `6.18 ms` / `22.65 s` | `69.1` / `18.93 ms` / `55.17 s` | **`110.7`** / **`12.09 ms`** / **`43.77 s`** | `822 ms` (`8`) | **`1.60×`** / `1.57×` (`-11.4 s`) |
| **256K (`295,442`)** | `145.2` | **`161.6`** / `6.20 ms` / `39.41 s` | `36.0` / `31.94 ms` / `104.86 s` | **`111.9`** / **`11.86 ms`** / **`79.96 s`** | `820 ms` (`8` vs `37`) | **`3.11×`** / **`2.69×`** (`-24.9 s`) |
| **512K (`590,810`)** | `149.2` | **`156.9`** / `6.38 ms` / **`81.86 s`** *(原 `122.14 s`)* | **`17.3`** / **`62.41 ms`** / `230.77 s` | **`104.8`** / **`12.16 ms`** / **`163.97 s`** | `823 ms` (`8` vs `64`) | **`6.06×`** / **`5.13×`** (**`-66.8 s`**) |

*\*注：`C=1` `18,529` 与 `73,897` 首次命中冷态非对齐尾块桶（`obsPF 4,993 / 5,573 tok/s`），Decode 过程均 `0` 卡顿；`C=2 128K/256K/512K` 两路单请求 Decode 分别为 `[167.1, 82.8]`、`[166.2, 84.4]`、`[143.9, 82.3] tok/s`，彻底消除原报告 `512K` `114.86 vs 9.96 ms` 的极端饥饿。*

### 15.6 线上 `:8000` Suite B2（`C=4/8`）与 Suite C（活跃 Decode 下 1K 交互式 TTFT）

| 测试项 | `obsDecode` | TPOT (avg / max) | `maxStall`（总卡顿） | Wall (`s`) | 各请求 Decode (`tok/s`) / 关键观察 |
|---|---:|---:|---:|---:|---|
| **`C=4 × 8K (9,288, out=512, t=1.0)`** | `197.1 tok/s` | `8.74 / 9.07 ms` | `493 ms` (`8`) | `11.20` | `[126.4, 174.4, 110.4, 114.6]` |
| **`C=4 × 64K (73,896, out=512, t=1.0)`** | `116.7 tok/s` | **`9.62 / 9.66 ms`** | **`767 ms` (`9`)** | `40.93` | `[104.1, 103.7, 106.3, 177.4]` — 较基线 TPOT `53.98 ms` **`5.6×`**、maxStall `4,948 ms` **`6.45×`** |
| **`C=8 × 8K (9,288, out=512, t=1.0)`** | `193.2 tok/s` | `9.11 / 10.79 ms` | `498 ms` (`21`) | `22.02` | `[110.0, 106.8, 117.2, 110.1, 107.1, 92.8, 154.8, 113.7]` |
| **Suite C: 后台 2K/1024 活跃 Decode** | `171.7 tok/s` | — | `201 ms` | — | 后台 TTFT `206 ms`，不受短交互打断 |
| **Suite C: 插入 1K 交互 #1（信用就绪，`884 in`）** | `123.4 tok/s` | — | — | — | **TTFT = `231 ms`**（按 Token 比例缩放生效） |
| **Suite C: 插入 1K 交互 #2（周期中段，`888 in`）** | `158.9 tok/s` | — | — | — | **TTFT = `231 ms`**（零长尾排队） |

### 15.7 线上 `:8000` Suite D 全量功能、NIAH、日志健康与 `211/211` 回归

| 验证项 | 实测结果 | 状态 |
|---|---|---|
| **Greedy 确定性（`enable_thinking=False`）** | 两次完全逐字一致（`len=559`, **`235.5 tok/s`**） | **PASS** |
| **Reasoning / Tool Calling / Vision / CORS** | `17*23+19=410` (`reasoning_len=104`)；`get_weather({"city":"Tokyo","unit":"celsius"})`；Vision `320×224` 左红圆右蓝方 **`0.41 s`**；CORS `*` | **ALL PASS** |
| **在线 64K / 135K NIAH** | `65,075` tok **`6.01 s` (`10,827.6 tok/s`)** 精准命中 `COBALT-4821-HORIZON`；`135,076` tok **`15.87 s` (`8,509.9 tok/s`)** 精准命中 `TITAN-7395-MERIDIAN` | **PASS (`100%`)** |
| **日志健康 / 显存 / Host RAM / 缓存（全量压测后）** | `ERROR=0`、`recompile_limit=0`、`var_to_val=0`、`GDN_COMPACT=0`、`defrag=0`、`OutOfMemory=0`、`synStatus=0`；Card 1 `93,393 / 98,304 MiB`（`38–42 °C`，零泄漏），Card 0 `768 MiB` 空闲；Host RAM `7.1 / 94 GiB`（余 `84 GiB`）；Recipe Cache `347 MiB` | **ALL PASS** |
| **全量自动化单元测试（Card 0 实跑 + 回退验证）** | `tools/build_qwen4_tpc.py --check` PASS；**`211 passed, 0 failed` (`49.68 s`)**（含新增 8 项调度器并发单测、Decode Prep 固定容量单测、Kernel #21 `vocab_topk_bf16[64/256]` 精度+单图单测与 24 形状 0 `recompile_limit` 回归）；`VLLM_QWEN4_DISABLE_TPC=1` 无损回退 **`75 passed, 0 failed`** | **100% PASS** |

### 15.8 验收部署指纹（`status: "accepted_committed"`）

- **代码仓库**：`vllm-gaudi`（分支 `main`，基线提交 `6c0cb09fa7d722048d0f9aa7427518976f14c108`，**验收提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`**）
- **暂存 diff SHA-256（19 个文件）**：`9be202397b39172c207f653f68ed9e505d4c936cb64cc33be11503a36bbbee13`
- **已部署构建产物 SHA-256**：`libvllm_qwen4_tpc_bundle.so` `e63b7026a2d971dc2fc858f5eb7114b33cb9cd08a238c80045bcc9660aa518db`；`vllm_qwen4_tpc_bridge.so` `07703e5b6beb8c1cce2b2f37d3d25bbe1714a754353de8bfd67f8eb93376dfad`
- **已部署 19 文件 SHA-256**（与本地暂存区 19/19 逐位一致，详见 [PROGRESS.md §1.1 E](PROGRESS.md)）
- **服务运行位置**：单卡 Gaudi2 HL-225 Card 1（`module_id=6`，`:8000`），元数据已写入 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`，Card 0（`module_id=7`）保持空闲。

---

## 16. Phase 11：单卡 Prefill `≤500K` 全栈重构与 23 核 TPC-C 实机验收（2026-12-13，`status: "accepted_committed"`，提交 `4fd3afc`）

完整 Roofline 剖析、Pre 阶段 6 项假设证伪与 W0→W3 分批演进日记见 [PHASE11_PREFILL_PLAN.md](PHASE11_PREFILL_PLAN.md)。本节汇总最终线上 `:8000` 验收基准、核心微基准与待验收部署指纹。

### 16.1 核心算子微基准（Card 1 / Card 0 编译态实测）

| 模块 | 测试配置 | 基线 (`ms`) | **Phase 11 (`ms`)** | 提速 / 节省 |
|---|---|---:|---:|---:|
| **W1.2 MoE 逆序映射 (`scatter_`)** | 40L `T=8192` | `5.3` (`sort(order)`) | **`1.5`** | **`-3.8 ms/chunk`**（`max_diff=0.0`） |
| **W1.3 GDN `blk=64` 混合求逆** | 30L `T=8192, tc=128` | `107.0` | **`94.9`** | **`-12.1 ms/chunk`**（`o_cos=0.999962`） |
| **W2.3 Kernel #20 v2 SWAR** | `L=8192, G=16384` (`first / m128 / m16`) | `4.09 / 4.76 / 1.13` | **`3.39 / 3.19 / 1.01`** | **`-17.2% / -33.1% / -10.7%`**（0 LUT，40/40 零失误） |
| **W3.2 编译态 2D 位移槽位解析** | 10L `[512, 3072]` vs Eager 2D gather | `18.56` | **`2.18`** | **`8.5×` (`-16.4~21 ms/chunk`)** |
| **W3.3 Kernel #22+#23 (0-LUT SIMD)** | 10L `t_q=16, u_cap=2048/3072/4096` | `38.2 / 38.9 / 38.3` | **`4.0 / 4.5 / 4.9`** | **`7.8–9.6×` (`-34.2~35.2 ms/chunk`)**，4/4 比特精确 |
| **W3.3 Kernel #22+#23 (0-LUT SIMD)** | 10L `t_q=8, u=2560` / `t_q=32, u=3072` | `38.8 / 40.3` | **`4.2 / 4.4`** | **`9.2×` (`-35.3~36.5 ms/chunk`)** |
| *回退实测：W1.1 `HC_FAST_NORM`* | 81× `combine_and_mix` (`T=8192`) | `80.58` *(纯 PT 融合)* | `113.89` *(`rms_norm_fast`)* | **`+33.3 ms`（全模型 `+48 ms`），已默认关闭** |

### 16.2 线上 `:8000` 全量验收矩阵（`probes/phase11_eval.py --mode full` vs Phase 10 基线）

#### A. 纯 Decode 护栏（`142 in / 256 out`，暖态，全档优于 Phase 10）

| 模式 | `BS` | 门禁 | Phase 10 | **Phase 11 (`:8000`)** | 变化 | TPOT | `maxStall` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Greedy (`t=0.0`)** | `1` | `≥ 192` | `197.7` | **`211.8 tok/s`** | **`+7.1%`** | `4.72 ms` | `11.4 ms` |
| **Non-Greedy (`t=1, k=20, p=0.95`)** | `1` | `≥ 170` | `176.5` | **`188.1 tok/s`** | **`+6.6%`** | `5.31 ms` | `11.8 ms` |
| **Greedy (`t=0.0`)** | `12` | `≥ 535` | `550.7` | **`593.3 tok/s`** | **`+7.7%`** | `19.59 ms` | `127.1 ms` |
| **Non-Greedy (`t=1, k=20, p=0.95`)** | `12` | `≥ 480` | `496.1` | **`562.8 tok/s`** | **`+13.4%`** | `21.30 ms` | `128.9 ms` |

#### B. `C=1` 与 `C=2` 长上下文 Prefill + Decode（`4K–512K`, `out=2048`）及 `C=4 × 64K`

| 并发 × 档位（实测输入） | Phase 10 Prefill | **Phase 11 Prefill** | 变化 | TTFT (`Ph10 → Ph11`) | **Ph11 Decode / TPOT / `maxStall`** |
|---|---:|---:|---:|---|---|
| **`C=1 · 4K`** (`4,094`) | `12,295` | **`13,104 tok/s`** | **`+6.6%`** | `332 → 312.4 ms` | `223.1` / `4.48 ms` / `23.3 ms` |
| **`C=1 · 8K+5`** (`8,214`) | `11,625` | **`12,015 tok/s`** | **`+3.4%`** | `705 → 683.6 ms` | `203.5` / `4.91 ms` / `14.7 ms` |
| **`C=1 · 16K`** (`16,354`) | `13,404` | **`13,914 tok/s`** | **`+3.8%`** | `1,220 → 1,175.4 ms` | `197.2` / `5.07 ms` / `12.0 ms` |
| **`C=1 · 32K+4`** (`32,794`) | `8,153` | **`11,780 tok/s`** | **`+44.5%`** | **`4,020 → 2,783.9 ms` (`-1.24 s`)** | `207.1` / `4.83 ms` / `12.3 ms` |
| **`C=1 · 64K`** (`65,494`) | `10,488` | **`11,354 tok/s`** | **`+8.3%`** | **`6,246 → 5,768.6 ms` (`-477 ms`)** | `199.6` / `5.01 ms` / `12.4 ms` |
| **`C=1 · 128K+99`** (`131,184`) | `8,722` | **`10,487 tok/s`** | **`+20.2%`** | **`15,038 → 12,508.8 ms` (`-2.53 s`)** | `198.1` / `5.05 ms` / `14.3 ms` |
| **`C=1 · 256K`** (`262,064`) | `8,936` | **`9,893 tok/s`** | **`+10.7%`** | **`29,336 → 26,490.5 ms` (`-2.85 s`)** | `179.3` / `5.58 ms` / `15.3 ms` |
| **`C=1 · 512K`** (`524,014`) | `7,991` | **`8,988 tok/s`** | **`+12.5%`** | **`65,573 → 58,304.4 ms` (`-7.27 s`)** | `185.6` / `5.39 ms` / `14.4 ms` |
| **`C=2 · 4K+30`** (`4,139×2`) | `5,458` | **`7,962 tok/s`** | **`+45.9%`** | `589/1,509 → 395/1,040 ms` | **`290.7`** / **`6.89 ms`** / `385 ms` |
| **`C=2 · 8K+9`** (`8,219×2`) | `5,136` | **`8,605 tok/s`** | **`+67.5%`** | `589/3,191 → 686/1,910 ms` | **`317.1`** / **`6.38 ms`** / `499 ms` |
| **`C=2 · 16K`** (`16,374×2`) | `6,635` | **`9,494 tok/s`** | **`+43.1%`** | `1,215/4,932 → 1,183/3,449 ms` | **`300.1`** / **`6.66 ms`** / `629 ms` |
| **`C=2 · 32K`** (`32,814×2`) | `6,127` | **`8,562 tok/s`** | **`+39.7%`** | `3,633/10,721 → 2,721/7,665 ms` | **`281.8`** / **`7.21 ms`** / `724 ms` |
| **`C=2 · 64K`** (`65,494×2`) | `6,720` | **`8,214 tok/s`** | **`+22.2%`** | `6,258/19,483 → 5,755/15,947 ms` | **`275.5`** / **`7.53 ms`** / `834 ms` |
| **`C=2 · 128K`** (`131,034×2`) | `7,021` | **`7,790 tok/s`** | **`+11.0%`** | `13,447/37,322 → 12,261/33,642 ms` | **`274.7`** / **`8.28 ms`** / `864 ms` |
| **`C=2 · 256K`** (`261,994×2`) | `7,679` | **`8,894 tok/s`** | **`+15.8%`** | `29,323/68,238 → 26,502/58,917 ms` | **`264.7`** / **`8.56 ms`** / `806 ms` |
| **`C=2 · 512K`** (`524,115×2`) | `7,292` | **`8,295 tok/s`** | **`+13.8%`** | **`65,610/143,768 → 58,420/126,369 ms` (`-17.4 s`)** | **`392.8`** / **`5.11 ms`** / `39 ms` |
| **`C=4 · 64K`** (`out=1024, t=0`) | — | **`7,082 tok/s`** | — | `5.77 / 16.01 / 26.46 / 36.99 s` | `425.8` / `11.44 ms` / `846 ms` |
| **`C=4 · 64K`** (`out=512, t=1.0`) | — | **`8,107 tok/s`** | Wall **`-5.4 s`** | `5.79 / 14.68 / 23.56 / 32.31 s` | `390.0` / `12.48 ms` / `768 ms` / **Wall `35.53 s`** |

### 16.3 7/7 功能回归、在线 NIAH、单测与验收部署指纹（`status: "accepted_committed"`）

- **7/7 功能与 NIAH 全绿**：Greedy 确定性 + CORS（`*`）、SSE 流式（`201.0 tok/s`）、Reasoning（`410`）、Tool Calling（`get_weather`, `0.25 s`）、Vision（`320×224`, **`0.22 s`**）、SIGPIPE 断连恢复（`ALIVE`, `0.15 s`）、在线 **`64K` (`67,928 tok`, `7.13 s / 9,522 tok/s`, `COBALT-4821-HORIZON`)** / **`135K` (`141,115 tok`, `15.50 s / 9,102 tok/s`, `TITAN-7395-MERIDIAN`)** / **`535K` (`535,266 tok`, `61.06 s / 8,766 tok/s`, `FALCON-4193-SAPPHIRE`, 实机覆盖 512K 影子池溢出无缝回落无损 BF16)** 100% PASS。
- **全量自动化单测**：`tools/build_qwen4_tpc.py --check` PASS（23 核）；**`221 passed, 0 failed` (`50.62 s`)**；`VLLM_QWEN4_DISABLE_TPC=1` 无损回退 **`82 passed, 0 failed` (`25.27 s`)**。
- **日志 / 显存 / Host RAM / 缓存**：`ERROR=0`、`recompile_limit=0`、`var_to_val=0`、`GDN_COMPACT=0`、`OutOfMemory=0`、`synStatus=0`、`0` defrag 告警；运行卡（AIP 0 `module_id=7`）`94,255 / 98,304 MiB`（`43 °C`，零泄漏），AIP 1（`module_id=6`）`768 MiB` 空闲；Host RAM `6.9 / 94 GiB`（余 `84 GiB`）；Recipe Cache `690 MiB`；主无损 BF16 KV `1,058,833 tokens`（`1.01× 1M`）。
- **验收部署指纹**：
  - 代码仓库：`vllm-gaudi`（分支 `main`，基线提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`，**验收提交 `4fd3afc7059e9a280d863df5c12d293280dda74d`**，26 文件）
  - 最终提交 diff SHA-256（26 文件）：`d6250d806d77b2055237a1f7e42a02c13d6f5173af1790aae1d8e49136136542`
  - Docker 镜像：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步 `:latest`，`linux/amd64`，ID `46a332eab077`，`6.75 GB`）
  - 已部署构建产物 SHA-256：`libvllm_qwen4_tpc_bundle.so` `9b74a131d49aa40f69cc593feb5f17651950ab6fb85ca3a44c560b6fef5c6fe3`；`vllm_qwen4_tpc_bridge.so` `45360a9c0385be019ef37bcfde185a063d33a97d9e1da7d2a54118d89083a36c`
  - 26 文件 SHA-256（与远端 26/26 逐位一致）详见 [PROGRESS.md §1.1 C](PROGRESS.md) 及 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`。

---

## 17. Phase 12 Stage 0：27 核 TPC-C、2 TB/s 转置 MoE、0-LUT 原生 BF16 GDN 与 Tile-Max QSA Prefill（2026-12-15，`status: "accepted_committed"`，提交 `346c373`）

完整架构对比、QSA `tilemax` vs `exact` 实机标定与 A/B 门禁记录见 [PHASE12_DIRECT_SURPASS_PLAN.md](PHASE12_DIRECT_SURPASS_PLAN.md) §7–§8。

### 17.1 算子微基准（Gaudi2 编译态 A/B）

| 算子模块 | 测试规格 | Phase 11 基线 | **Stage 0** | 提速 / 节省 |
|---|---|---:|---:|---:|
| **S0.1 转置 `[E,K,N]` 外积 TPC MoE** (`#24–#27`) | 40L `T=1 / 3 / 12 / 24 / 36 / 64 / 128` | `52.4 / 60.3 / 192.2 / 371.9 / 549.0 / 979.3 / 1905.3 µs/L` | **`49.8 / 57.1 / 166.2 / 307.4 / 436.5 / 722.7 / 1339.4 µs/L`** | **`1.05× / 1.06× / 1.16× / 1.21× / 1.26× / 1.36× / 1.42×`**（`T=36 -4.50 ms/40L`, `1.83–2.06 TB/s`） |
| **S0.2 0-LUT 76 KiB VLM 原生 BF16 GDN**（16-rep + `index_copy_`） | 30L `B=1 S=1 / B=1 S=3 / B=2 / B=4 / B=8 / B=12 (S=3)` | `20.0 / 37.1 / 53.9 / 100.8 / 180.3 / 259.6 µs/L` | **`14.6 / 25.8 / 36.4 / 65.4 / 115.7 / 166.0 µs/L`** | **`1.37× / 1.44× / 1.48× / 1.54× / 1.56× / 1.56×`**（`B=12 -2.81 ms/30L`，0 LUT 警告） |
| **S0.2 FP32 状态 GDN**（16-rep + `index_copy_`） | 30L `B=1 S=3 / B=8 S=3 / B=12 S=3` | `28.9 / 142.8 / 208.6 µs/L` | **`28.8 / 140.3 / 205.4 µs/L`** | 零回退（`1.01–1.02×`） |

### 17.2 同机同 Prompt 端到端 HTTP SSE 对比（`probe_stage0_e2e.py`，Phase 11 `51cfbe1` vs Stage 0）

| 场景 | Phase 11 (`51cfbe1`) | **Stage 0 (`MTP=2, SUFFIX=0`)** | 变化 | Stage 0 Opt-in (`MTP=3` 单图) |
|---|---:|---:|---:|---:|
| **Greedy `BS=1`** | `220.7 tok/s` (`TTFT 128.5 ms`) | `202.0 tok/s` (**`TTFT 102.2 ms`**) | TTFT **`-20.5%`** *(单条贪心分支方差)* | `183.5 tok/s` |
| **Greedy `BS=2`** | `171.9` / `339.0 tok/s` (`TTFT 248.8 ms`) | **`173.4` / `346.2 tok/s`** (**`191.2 ms`**) | **`+2.1%`** / TTFT **`-23.2%`** | `174.6` / `344.3` |
| **Greedy `BS=4`** | `117.4` / `451.0 tok/s` (`TTFT 396.0 ms`) | **`126.1` / `490.5 tok/s`** (**`309.3 ms`**) | **`+8.8%`** / TTFT **`-21.9%`** | `125.0` / `440.0` |
| **Greedy `BS=8`** | `76.5` / `564.7 tok/s` (`TTFT 690.6 ms`) | **`85.6` / `636.6 tok/s`** (**`545.5 ms`**) | **`+12.7%`** / TTFT **`-21.0%`** | `77.9` / `569.6` |
| **Greedy `BS=12`** | `54.2` / `611.9 tok/s` (`TTFT 991.8 ms`) | **`62.5` / `700.3 tok/s`** (**`790.3 ms`**) | **`+14.4%`** / TTFT **`-20.3%`** | `58.0` / `636.3` |
| **Non-Greedy `BS=1`** (`t=1,k=20,p=0.95`) | `183.9 tok/s` | **`190.2 tok/s`** | **`+3.4%`** | **`197.8 tok/s`** |
| **Non-Greedy `BS=2`** | `154.4` / `304.6 tok/s` | **`162.9` / `313.1 tok/s`** | **`+2.8%`**（单用户 `+5.5%`） | `149.7` / `285.1` |
| **Non-Greedy `BS=4`** | `116.6` / `431.4 tok/s` | **`123.5` / `436.2 tok/s`** | **`+1.1%`**（单用户 `+5.9%`） | `110.0` / `394.4` |
| **Non-Greedy `BS=8`** | `72.1` / `545.3 tok/s` | **`83.9` / `607.1 tok/s`** | **`+11.3%`**（单用户 **`+16.4%`**） | `75.7` / `546.1` |
| **Non-Greedy `BS=12`** | `52.9` / `586.3 tok/s` | **`57.8` / `659.5 tok/s`** | **`+12.5%`** | `54.2` / `594.6` |
| **Code Copy-Edit `BS=1` / `BS=4`** | `279.0` / `592.1 tok/s` | **`281.5` / `616.7 tok/s`** | **`+0.9%` / `+4.2%`** | **`309.4` / `659.9 tok/s`** |
| **Prefill `C=1 32K`** | `2.541 s` (`12,896 tok/s`) | **`2.143 s` (`15,287 tok/s`)** | **`1.19×` (`+18.5%`)** | — |
| **Prefill `C=1 64K`** | `5.400 s` (`12,135 tok/s`) | **`4.075 s` (`16,080 tok/s`)** | **`1.33×` (`+32.5%`)** | — |
| **Prefill `C=1 128K`** | `12.594 s` (`10,407 tok/s`) | **`8.010 s` (`16,362 tok/s`)** | **`1.57×` (`+57.2%`)** | — |
| **Prefill `C=1 262K`** | `25.797 s` (`10,161 tok/s`) | **`16.232 s` (`16,149 tok/s`)** | **`1.59×` (`+58.9%`, `-9.57 s`)** | — |

### 17.3 回归验证与验收部署指纹

- **精度与功能**：3-Needle NIAH `64K/128K/256K` **`9/9` 精确命中**；7/7 功能（tool call / reasoning / vision / streaming / multi-turn / JSON / stop）全绿；自动化回归 **`198/198 PASS`**（TPC ON）+ **`85/85 PASS`**（`VLLM_QWEN4_DISABLE_TPC=1`）。
- **部署指纹**：基线 `vllm-gaudi@51cfbe1b21605c9a4c12638804808cc06f59bd4d` → **验收提交 `346c37344ac0075489409f4f30776a45842f0a96`**；20 文件 diff SHA-256 `ff9db946780b54e21c7aad746e8699ea7d9b02598d761d69be74cc36ecd6c816`；构建产物 `libvllm_qwen4_tpc_bundle.so` `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`、`vllm_qwen4_tpc_bridge.so` `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`；20 文件 SHA-256 详见 [PROGRESS.md §1.0](PROGRESS.md)。

---

## 18. Phase 12 Stages 1–3：Embedded Direct 3-Engine + 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Greedy/Non-Greedy（2026-12-16）

> 测试环境：单卡 Intel Gaudi2 HL-225（`98,304 MiB` HBM2E，AIP 1 `module_id=6`），Habana `1.24.2-52a555d`，`Qwen4-35B-A3B-Gaudi2-FP8`（内置官方 1L MTP，无外部草稿模型），`VLLM_QWEN4_DIRECT_ENGINE=1`、`VLLM_QWEN4_DIRECT_PREFILL=1`、`VLLM_QWEN4_PLE_MODE=auto (thp)`、`VLLM_QWEN4_DIRECT_ASYNC_PIPE=1`、`VLLM_QWEN4_DIRECT_FUSED_NONGREEDY=1`、`VLLM_QWEN4_DIRECT_FAST_PLAN256=1`。

### 18.1 关键微基准与硬件验证

| 模块 / 验证项 | 实测结果 | 备注 |
|---|---|---|
| **GDN Direct Prefill 全量数值校验（`direct_gdn_prefill.cpp` 修复后）** | **`54/54 PASS`**（45 种 `T∈[1..8192]` 覆盖全部 `nc=1..25` + 尾块 `1310/1332/1562/1730/2150/2360/2944/4482/8192` + 9 组 `has_init=True`） | `mean_abs_err = 0.00001`, `max_abs_err ≤ 0.00031`; `T=3072` `1077 µs`, `T=8192` `2446 µs` (`3.35M tok/s/L`) |
| **Wave 2A `direct_moe_plan256_fast.o`（真实 SRAM 微基准）** | `M=12: 23.5→21.7 µs (1.08×)`、`M=24: 35.2→31.9 µs (1.10×)`、`M=36: 45.2→41.0 µs (1.10×)`、`M=48: 55.9→49.9 µs (1.12×)` | 100% bit-exact（8 路并行预取 `topk_ids` + 12 KiB VLM 向量刷写 `w13_q/w2_q`；纯 `s_i32_st_g` 实测慢 `3.7×` 已证伪淘汰） |
| **Wave 2B `direct_topkp_reject.o` + `vocab_topk_bf16.o`** | **`100% EXACT`**（含贪心、Non-Greedy `t=0.7/k=20/p=0.95`、`k=1`、`top_p=0.5`、`nd=0`、混合批）：`BS=1 475 µs` / `BS=4 627 µs` / `BS=12 1185 µs` | 取代 `~5.0 ms` PyTorch 同步采样，0 Host 同步融入 Async Pipelined Direct 链 |
| **Async Pipelined Direct Host 调度开销** | `submit = 0.13–0.31 ms/step`，`sync = 0 (0.00 ms)` | `2×256 KiB` Host PMMU 双缓冲环 + `512 B` Post-PDMA 直传 Host RAM |

### 18.2 端到端 Decode 对比：`MTP_TOKENS=2` vs `MTP_TOKENS=3` A/B（多样 4-Prompt，512 tok）

| Batch Size | 采样模式 | `MTP=2` Agg / Pure-Dec (`per_user`) | `MTP=3` Agg / Pure-Dec (`per_user`) | `MTP=2` 相对 `MTP=3` |
|---|---|---:|---:|---:|
| **BS=1** | Greedy (`t=0`) | **`207.9 / 216.6` (`216.6/u`)** | `185.5 / 191.8` (`191.8/u`) | **`+12.9%`** |
| **BS=2** | Greedy (`t=0`) | **`361.1 / 384.8` (`207.8/u`)** | `335.2 / 357.2` (`200.3/u`) | **`+7.7%`** |
| **BS=4** | Greedy (`t=0`) | **`536.8 / 569.6` (`150.5/u`)** | `462.4 / 485.0` (`136.1/u`) | **`+17.4%`** |
| **BS=8** | Greedy (`t=0`) | **`692.7 / 731.0` (`97.8/u`)** | `639.0 / 659.0` (`91.6/u`) | **`+10.9%`** |
| **BS=12** | Greedy (`t=0`) | **`749.9 / 818.3` (`73.5/u`)** | `697.4 / 728.3` (`70.1/u`) | **`+12.4%`** |
| **BS=1** | Non-Greedy (`t=0.7,k=20,p=0.95`) | `203.3 / 211.6` (`211.6/u`) | **`225.9 / 234.9` (`234.9/u`)** | `-9.9%` *(单次随机波动)* |
| **BS=2** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`348.9 / 370.8` (`193.1/u`)** | `327.6 / 348.1` (`188.5/u`) | **`+6.5%`** |
| **BS=4** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`490.4 / 512.1` (`140.1/u`)** | `430.0 / 458.8` (`128.3/u`) | **`+11.6%`** |
| **BS=8** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`627.9 / 675.1` (`93.8/u`)** | `562.2 / 601.8` (`86.6/u`) | **`+12.2%`** |
| **BS=12** | Non-Greedy (`t=0.7,k=20,p=0.95`) | **`730.2 / 757.8` (`69.9/u`)** | `635.5 / 674.9` (`66.7/u`) | **`+12.3%`** |

> **同基准单 Prompt 稳态（`probe_direct_e2e.py`，`MTP=2` Greedy，512 tok / 256 tok）**：
> `512 tok`: **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**）；`256 tok`（含 TTFT）: **`BS=1 241.0 / BS=2 373.6 / BS=4 518.8 / BS=8 664.7 / BS=12 741.9 tok/s`** —— 全面反超 `GaudiInfer`（`BS=1 228–240`, `BS=2..8 212–249`）与 Stage 0（`202 / 490 / 637 / 700`）！

### 18.3 长上下文 Prefill（8K–512K）、长文 Decode 与 3-Needle NIAH 验收

| 长度 / 场景 | 实测 Prompt Tokens | TTFT | Prefill 吞吐 | Stage 0 对比 | `GaudiInfer` 参考 |
|---|---:|---:|---:|---:|---:|
| **Prefill `8K`** | `9,595` | `0.52 s` | **`18,404 tok/s`** *(峰值 `19.8K`)* | — | `19.5K tok/s` |
| **Prefill `32K`** | `38,261` | `1.67 s` | **`22,895 tok/s`** *(峰值 `23.0K`)* | **`+49.8%`** (`15.3K`) | `20.1–21.4K tok/s` |
| **Prefill `64K`** | `76,481` | `3.26 s` | **`23,446 tok/s`** *(峰值 `23.6K`)* | **`+45.8%`** (`16.1K`) | `24.2K tok/s` |
| **Prefill `128K`** | `152,943` | `6.47 s` | **`23,640 tok/s`** *(峰值 `23.7K`)* | **`+44.5%`** (`16.4K`) | `25.7K tok/s` |
| **Prefill `256K`** | `305,865` | `13.14 s` | **`23,269 tok/s`** *(峰值 `23.5K`)* | **`+44.1%`** (`16.1K`) | `25.0–25.8K tok/s` |
| **Prefill `512K`** | `510,342` | `22.58 s` | **`22,597 tok/s`** | — | `24.6K tok/s` |
| **并发 Prefill `C=2 64K`** | `152,962` | `6.58 s` (wall) | **`23,254 tok/s`** | **`+45%`** | — |
| **长文 Decode `64K` / `256K`** | `76,490` / `305,874` | `3.25 s` / `13.16 s` | Decode **`204.8` / `182.4 tok/s`** (256 tok) | — | — |
| **3-Needle NIAH（变化底稿）** | `88,674` / `175,591` / `356,402` | — | **`9/9` 精确命中**（含 `8/8` 历史失败尾块与 `131K_tail` `132,514` 全部 `3/3`） | 零回退 | — |
| **自动化回归单测** | `test_hpu_qwen4_{direct,decode_prep,moe,tpc}.py` | `79.03 s` | **`203 passed, 0 failed`** | `+5` 项 Direct 新单测 | — |

---

## 19. Phase 12 Post-Direct：并发调度 Pareto 标定（`INTERVAL=4`）、`1M` FP8 影子池/回收、全量 MME 预热与 `llm-api-benchmark` 对齐验证（2026-12-16，`status: "accepted_committed"`，提交 `741d064`）

> **调查背景**：对比 `llm-api-benchmark`（`/v1/responses`，低重复英文词表，`out=2048`，`C=1/2 × 4K–524K`）与 §18 稳态短文实测，定位到 5 项根因：① `llm-api-benchmark` `prompt.mjs` 仅对 `qwen.?3` 注入 `enable_thinking: false`，对 `Qwen4-35B-A3B` 失效导致全部样本开启 `<think>`；② `llm-api-benchmark` 观测 Decode 按 `[ttft, e2e]` 活跃并集计时，在 `C=2` 长上下文交错阶段包含第 2 路 Prefill 时间；③ 旧 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48` 面向 Synapse 时代标定，在 Direct 3-Engine 下导致第 2 路并发每 8K chunk 干等 48 步 Decode；④ `4096` 块（`512K`）FP8 KV 影子池在 `C=2 524K` 时溢出并触发第 2 路退回 Synapse Prefill；⑤ `direct_qsa_prefill.cpp` 缺失 `nt=3,5..7,9..15`（触发 `C=2 64K` `mme_M7680` `+6.5 s` 冷 fork）且线上未做全 7 档 Prompt 桶冷启预热。

### 19.1 Card 0 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 四档 Pareto 扫描（`8192` 块 `1M` 影子池 + Decode-only 回收 + `enable_thinking=False`）

| 场景（`/v1/responses`, `out=2048` 除 `C=4` `out=512`） | `IV=48`（旧默认 / 用户报告） | `IV=12` | `IV=8` | **`IV=4`（新默认胜出）** | `maxGap` (`IV=4`) |
|---|---:|---:|---:|---:|---:|
| **`C=2 · 4K`** | `11.1K / 304.8` | `14.4K / 320.0` | `15.0K / 325.8` | **`15.5K / 320.1`** (`TTFT2 0.48 s`) | `234 ms` |
| **`C=2 · 32K`** | `13.7K / 262.2` (`4.62 s`) | `13.2K / 277.5` | `14.6K / 285.8` | **`15.1K / 283.7`** (`3.84 s`) | `375 ms` |
| **`C=2 · 64K`** | `8.1K / 221.0` (`15.78 s`, 冷 fork) | `19.7K / 254.1` (`5.88 s`) | `20.7K / 256.5` (`5.61 s`) | **`21.9K / 260.3`** (**`5.29 s`**) | `378 ms` |
| **`C=2 · 131K`** | `13.4K / 159.9` (`18.87 s`) | `20.0K / 209.8` (`11.62 s`) | `21.1K / 216.5` (`11.02 s`) | **`22.3K / 220.2`** (**`10.41 s`**) | `384 ms` |
| **`C=2 · 262K`** | `15.2K / 133.4` (`33.41 s`) | `19.7K / 154.9` (`23.55 s`) | `20.8K / 163.2` (`22.33 s`) | **`22.0K / 170.5`** (**`21.06 s`**) | `410 ms` |
| **`C=2 · 524K`** | `13.8K / 86.7` (`73.11 s`, Synapse) | `18.4K / 100.4` (`50.37 s`) | `19.6K / 104.2` (`47.38 s`) | **`20.7K / 116.6`** (**`44.82 s`**) | `421 ms` |
| **`C=4 · 64K` (`out=512`)** | — | `16.0K / 128.2` (`14.57 s`) | `17.6K / 135.0` (`13.22 s`) | **`19.4K / 145.9`** (**`11.94 s`**) | `385 ms` |

> 注：单卡物理下限下，`C=2 524K out=2048` 即使以 `22.5K tok/s` 全速处理第 2 路 `524K` Prefill 仍需 `23.3 s` 纯 HPU 时间，叠加双路 Decode `11.7 s`，理论观测 Decode 上限为 `4094 / (23.3 + 11.7) ≈ 117 tok/s`，`IV=4` 实测 `108.3–116.6 tok/s` 已达 `93–99.7%` 单卡物理极限。

### 19.2 线上 `:8000` 部署前后实测对比（AIP 1 `module_id=6`，`qwen4.sh restart --warmup` 暖态）

| 场景（`out=2048`，除标注项） | 修复前（`9feb3f7` + 用户报告） | **修复后线上 `:8000`** | Prefill 变化 | Decode 变化 | TTFT / 尾延迟变化 |
|---|---|---|---|---|---|
| **`C=1 · 4K`** | `3,266` / `198.5 tok/s` (`1.25 s`, 冷桶) | **`15,321`** / **`209.4 tok/s`** (`0.24 s`) | **`+369.2%`** | **`+5.5%`** | `1.25 → 0.24 s` (`-81%`) |
| **`C=1 · 64K`** | `23,422` / `187.7 tok/s` (`2.80 s`) | **`23,112`** / **`196.2 tok/s`** (`2.51 s`) | `-1.3%` | **`+4.5%`** | `2.80 → 2.51 s` (`-10%`) |
| **`C=1 · 524K`** (`out=512`) | `22,418` / `239.4*` (`23.37 s`) | **`22,540`** / **`208.6 tok/s`** (`23.07 s`) | `+0.5%` | 无思考真值 | `23.37 → 23.07 s` |
| **`C=2 · 4K`** | `11,148` / `304.8 tok/s` (`0.50/0.72 s`) | **`15,377`** / **`312.3 tok/s`** (`0.25/0.49 s`) | **`+37.9%`** | **`+2.5%`** | TTFT2 `0.72 → 0.49 s` |
| **`C=2 · 32K`** | `13,677` / `262.2 tok/s` (`3.09/4.62 s`) | **`21,096`** / **`278.3 tok/s`** (`1.31/2.76 s`) | **`+54.2%`** | **`+6.1%`** | TTFT2 `4.62 → 2.76 s` (**`-40%`**) |
| **`C=2 · 64K`** | `8,119` / `221.0 tok/s` (`12.70/15.78 s`) | **`21,836`** / **`253.6 tok/s`** (`2.53/5.32 s`) | **`+168.9%`** | **`+14.8%`** | TTFT2 `15.78 → 5.32 s` (**`-66%`, `-10.5 s`**) |
| **`C=2 · 131K`** | `13,409` / `159.9 tok/s` (`12.59/18.87 s`) | **`22,242`** / **`215.7 tok/s`** (`4.93/10.44 s`) | **`+65.9%`** | **`+34.9%`** | TTFT2 `18.87 → 10.44 s` (**`-45%`**) |
| **`C=2 · 262K`** | `15,168` / `133.4 tok/s` (`22.97/33.41 s`) | **`21,828`** / **`163.2 tok/s`** (`9.93/21.26 s`) | **`+43.9%`** | **`+22.3%`** | TTFT2 `33.41 → 21.26 s` (**`-36%`**) |
| **`C=2 · 524K`** | `13,838` / `86.7 tok/s` (`49.64/73.11 s`) | **`21,211`** / **`108.3 tok/s`** (`20.46/43.75 s`) | **`+53.3%`** | **`+24.9%`** | TTFT2 `73.11 → 43.75 s` (**`-40%`, `-29.4 s`**) |
| **`C=4 · 64K`** (`out=512`) | — | **`20,364`** / **`153.2 tok/s`** (`2.51..11.41 s`) | — | — | `maxGap = 385 ms` |

*\* 修复前 `C=1 524K` 因 `llm-api-benchmark` 误开思考生成大量重复 `<think>` 模板文本拉高 MTP 命中率，不代表无思考自然文本 Decode。*

### 19.3 稳态短文 Decode、功能健康与验收部署指纹

- **稳态短文纯 Decode（512 tok 多样 4-Prompt，无回退）**：
  - Greedy (`t=0`)：**`BS=1 242.1 / BS=4 523.2 / BS=12 756.8 tok/s`**（agg `230.3 / 501.2 / 739.6 tok/s`）
  - Non-Greedy (`t=0.7, k=20, p=0.95`)：**`BS=1 240.6 / BS=4 486.9 / BS=12 699.1 tok/s`**（agg `231.6 / 465.8 / 684.5 tok/s`）
- **服务启动、预热、功能与零告警验证**：
  - 冷启就绪 **`74 s`**（Direct 3-Engine `260.9 ms`）；全套 `qwen4.sh restart --warmup` 耗时 **`48.0 s`**；无损 BF16 主 KV **`1,417,857 tokens` (`1.35× 1M`)** + `10 GiB`（`8192` 块 `1M`）FP8 影子池。
  - 全套功能 5/5 PASS：Thinking OFF（`391`, `reasoning=None`）、Thinking ON（`reasoning_len=76`）、Tool Calling（`get_weather`）、Vision（`224×224` 精确识别 `red`）、`/v1/responses` Thinking OFF（`output_types=['message']`）。
  - 预热后整轮压测日志审计：**`not warmed-up = 0`**、**`ERROR / Traceback / WARNING / fallback / Synapse = 0`**；AIP 0 空闲（`768 MiB, 32 °C`），AIP 1 稳定（`43 °C`）。
- **自动化单测与验收部署指纹**（详见 [PROGRESS.md §1.0](PROGRESS.md) 及 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`）：
  - `vllm-gaudi`（基线 `9feb3f773f9170cdfda8d34eff6d21afe33aad72` → **验收提交 `741d064fe9f180e6504d219d661c8047a772f2e9`**，9 文件 diff SHA-256 `c8d950c196ad32044cd4997ead71c078cf10d62315c34835cafeec1aaed6d4e5`）：**`214 passed, 0 failed` (`85.75 s`)**，产物 `_vllm_qwen4_direct.so` SHA-256 `d6cf0972d669139701627a5be6f160aba2fe31b3f28eb6826ac489bd75a4c831`。
  - `local-llm-server`（基线 `e55ad05f652d8d5aa68f1155825cd58402b00896` → **验收提交 `8cadef7aceab016841fed1bd06c5097d47a2a72a`**，3 文件 diff SHA-256 `5b33f5d120e4b0ec0766d9cfa4d7d5cbd0c670abf5db9f7e8abd5dd346215aae`）：**`27 passed, 0 failed`**，`llm-api-benchmark.html` 已重新构建。
  - **Docker 镜像**（`vllm-gaudi@2142258` + `Makefile` 分阶段发布）：`docker.io/klzsysy/vllm-gaudi`（`:gaudi2-1.24.2` / `:gaudi2-1.24.2-qwen4` / `:latest` 均已推送至内部暂存仓与 Docker Hub，`linux/amd64`，ID `9f579b03d639`，`6.77 GB`，digest `sha256:f2235314ef3308fd0cf32c2e8bb19a679a1a77fded5e335dedcccb26324d646a`，内置 Direct 3-Engine 64 核 + 27 核 Stage 0 TPC-C，已于实机 `:8000` 容器化上线并通过预热 `47.2 s` 与功能验证 PASS）。


