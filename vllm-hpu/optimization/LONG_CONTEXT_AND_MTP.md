# 原生 1M 长上下文（PLE / GDN / QSA）与内置 MTP 投机解码手册

本文总结在单张 96 GiB Gaudi2 HL-225 上实现 **原生 1M 上下文（`1,417,857` 无损 BF16 KV = `1.35× 1M`）**、**`32K–512K` 恒定 `22.5K–23.7K tok/s` Prefill**、**356K/535K NIAH 100%** 以及 **内置 1L MTP `K=2` 零同步 Greedy/Non-Greedy 解码** 的可复用架构经验。

---

## 1. 单卡 1M 上下文显存算术与三大隐形显存税

混合架构（30L GDN 线性注意力 + 10L QSA 稀疏注意力 `2 KV × hd=256`）在 1M 上下文下具有天然显存优势——单请求 1M 仅需 **`~20.7 GiB`**（10L BF16 KV `20.0 GiB` + 10L 压缩索引 `0.64 GiB` + 30L GDN 固定态 `0.06 GiB`）。但默认接入 vLLM 会立刻撞上**三大隐形显存税**，必须逐一拆除：

| 隐形显存税 | 触发机制与消耗 | 根治方案 |
|---|---|---|
| **1. 前缀缓存 Mamba 块缩放税（`~22 GiB`）** | 开启前缀缓存时 vLLM 按 KV 块数复制 GDN 状态，1M 上下文直接吃掉 `~22 GiB` | 长上下文默认 `--no-enable-prefix-caching` + 启用 `VLLM_COMPACT_GDN=1`（配 `_compact_gdn_spec_width = 1 + K` 兼容 MTP），30L GDN 固定压缩至 **`1.58 GiB`** |
| **2. 死稠密 `attn_bias` OOM（`8–16 GiB`）** | `HPUAttentionMetadataProcessor` 会为通用模型构造从未被 QSA 读取的 512K（`8.26 GiB`）/ 1M（`16 GiB`）稠密掩码 | 对 QSA 显式置 `target_blocks=0` / `block_list=None` 并跳过 `set_attn_bias` 与 `_set_block_mapping`；消灭 OOM 同时消除跨上下文重编译，短文 Decode 顺带提速 `+5.5%` |
| **3. 异步 Eager 索引器中间态堆积（`+9.37 GiB`）** | 1M 分块索引器异步排队过多未回收中间张量 | `active_blocks > 2048` 每 8 chunk 同步排水（或走 Direct 固定 SRAM 复用），峰值增量从 `+9.37 GiB` 压至 **`+0.98 GiB`** |

---

## 2. 20.5B PLE N-gram 表的三代演进（通用大词表/外挂表选型参考）

对参数体量巨大（`38.15 GiB` BF16 / `19.07 GiB` FP8）但每 token 访存极小（仅查 16 行 = `2–4 KB`）的查表层，三代实测对比给出清晰选型梯度：

| 代际模式 (`VLLM_QWEN4_PLE_MODE`) | HBM 占用 | Host RAM | 延迟与异步调度兼容性 | 适用定位 |
|---|---:|---:|---|---|
| **`cpu`（Host Pinned RAM + 后台线程）** | `0 GiB` | `38.15` (BF16) / `19.07` (FP8) | CPU 16 行仅 `2.4 µs`，但**阻断 `async_scheduling`**（无法在 HPU 端上直接获取未回读的投机 token ID） | 无损 BF16 首跑通或无 Direct 时的极限并发显存档 |
| **`hbm`（Safe FP8 HBM + TPC `#15`）** | `19.07 GiB` | `~7 GiB`（进程总计） | 128 分片标量量化（`cos=0.999649`），端上 64 位回绕哈希 + Barrett 精确取模直接寻址 **`20.48 GB > 2^32 B` 单块张量零回绕**（`0.095–0.136 ms`），**解锁全异步投机** | Stage 0（无 Direct 引擎）时的主力生产形态 |
| **`thp`（2 MiB THP Host PMMU 直查，默认）** | **`0 GiB`** | `19.07 GiB` (THP) | Direct TPC 核经 PCIe PMMU 零拷贝直查 2 MiB 大页 Host RAM，**兼得 `0 GiB` HBM + 0 CPU 同步 + 全异步投机**，释放 `+19.07 GiB` HBM 给无损 KV 与 `10 GiB` 影子池 | **现行生产最优解**（Direct 启用时 `auto` 自动选择） |

---

## 3. GDN 线性注意力优化经验（30L, `16QK / 32V, hd=128`）

1. **FP32 状态与求逆铁律**：严禁关闭 `VLLM_GDN_COMPUTE_FP32=1`（BF16 递推会静默损坏输出）；Decode 存储态可用 BF16（流量减半），但 **VLM 内递推计算必须全 FP32**（`out cos=0.999996`）。
2. **Prefill 三级加速（`388.8 → 94.9 ms` PyTorch → Direct C128-PP SRAM）**：
   - **Direct-Slice `tc=128` + 半块 `64×64` BF16 递归求逆**：先用 16H 去重算 L2Norm/`kk`/`qk` 再 `repeat_interleave(2)`（`-17.8 ms`），`8→16→32→64→128` 零拷贝递归求逆 + 2 块直接前代求解（消除 `[2048,128,128]` 物化，`-12.1 ms`，75% 共线键 `o_cos=0.999962`），`g_cs/alpha/st` 保持 FP32。
   - **行主序零转置 `Conv1d + SiLU` & 原生 `rms_norm_fast`**：输入 `stride(0)==1` 时直接保持 `[B, L, dim]` 走原生 BF16 LUT `F.silu`（30L `47.9 → 14.3 ms`，击败手写 TPC）；`RMSNormGated`（`rows≥4096`）改 `rms_norm_fast + F.silu`（30L `55.7 → 13.5 ms`, `4.13×`, `cos=0.999974`）；去除 `rearrange_mixed_qkv` 3 份 `.contiguous()` 拷贝。
   - **Direct C128-PP 44 MiB SRAM 双缓冲**：彻底避免 Synapse `16 MiB` RMW 墙导致的 `[64,32,128,128]`（`134 MiB`）中间态溢写 HBM，单层 `T=8192` 仅 `2.45 ms`（注意尾块 MME `FENCE2/3` 铁律，见 [KERNEL_AND_DIRECT.md](KERNEL_AND_DIRECT.md#42-direct-三引擎-6-条硅级硬规则实机踩坑提炼)）。
3. **Decode 优化**：Stage 0 重写为 0-LUT 76 KiB VLM 预洗牌 + 1 周期 `[even64, odd64]` 原生 BF16 状态转换（`1.37–1.56×`）；Direct 进一步将 24-TPC 负载按 `head 0..23` + 后 8 头三分均衡化。

---

## 4. QSA 稀疏注意力与 1M 虚拟影子池经验（10L, `16Q/2KV, hd=256, Top-512`）

### 4.1 索引器（Indexer）与注意力路径演进
- **绝对禁止 `einsum` 与 2D 高级索引**：`#1829`/`#1991` 证实它们触发 Synapse 设备致命错误（需重启卡）或 `Reshape` 编译崩溃；必须改用 **Layout-B 分页连续压缩索引缓存**（仅占主 KV `3.1%`）+ BF16 MME `bmm` + 1D `gather` 或 0-LUT 基数 TPC 核。
- **Decode 索引器**：2D 网格 `[num_chunks, bsz]` 融合最多 `L=3` 个投机 query 单遍扫 HBM（`#13`，`72 KiB` 0-LUT，`1.29×`）+ 精确 FP32 归并（`#14`）；4-token 组对齐 `index_select`（513 次 4 KiB 突发替 2176 次 1 KiB 散读，`max_err=0.0`）。
- **精确 Prefill 索引器与稀疏 GQA（`exact` 路径）**：
  - 精确尾块桶 `{64,128,256,512}` + **逆序扫描（最近大块→尾块→第 0 块 Attention Sink→由新到旧）**，真实 `128K` 下 `76.5–97%` Top-512 落在最近 `64K`，大幅触发 `0.16 ms` 零命中快路径（真实 `256K` 单靠此项省 `-795 ms`）；配合 SWAR Kernel `#20` v2（`-17%..-33%`）。
  - `≤16K` 走 **Regime-1** 单聚合稀疏掩码；`16K–1M` 走 **Tile-Union**——**必须保持 `fold=False` 头共享 `[M, 1, t_q, u_tok]` 掩码**让 `FusedSDPA` 在 SRAM 内折叠 `8:1` GQA（手动 `fold=True` 会令掩码流量暴涨 `16×`），极小尾块（`seq_len < 1024`）绕过 Tile-Union 与全量 KV 量化消除 `1.1–1.9 s` 冷编。
- **Tile-Max 瓦片池化帕累托标定（现行默认 `VLLM_QWEN4_QSA_PREFILL_MODE=tilemax`）**：
  - 逐 token Top-512 在 Tile-Union 下会把 `|U|` 膨胀至 `2,048–4,096` 组；沿 `q_tile` 池化选共享 `m_sel` 组可消除并集膨胀与排序开销，吞吐立升 `1.44–1.64×`（Direct 下直达 `23.7K tok/s`）。
  - **实测帕累托最优点为 `q_tile=128, m_sel=768`**（非 `GaudiInfer` 默认 `256/640`）：`64K/128K/256K` 3-Needle NIAH 全部 `9/9` 满分，平均 KL 降 **`40.4%`**（`0.540` vs `0.906`）、最差 KL 降 **`2.0×`**（`0.633` vs `1.215`），同时对 `≤16K` 与 `<1024` 尾块（含长文末尾提问）自动保持 100% 无损 `exact`，并保留 `=exact` 一键回退。

### 4.2 虚拟映射 `10 GiB (1M)` FP8 KV 影子池与 Decode-only 实时回收（高复用模式）
- **核心问题**：为兼顾无损 BF16 Decode 精度与 FP8 Prefill SDPA 速度，持久主 KV 保持 **100% 无损 BF16**，同时维护一块**仅在 `is_prompt=True` 增量写入**的 FP8 KV 影子池（Decode 零开销，替代每次 chunk 重定量全历史 KV 的 $O(L^2)$ 浪费）。
- **两大隐蔽坑与根治方案**：
  1. **vLLM `FreeKVCacheBlockQueue` FIFO 轮转陷阱**：单次 512K 释放后，后续 64K 会拿到 `phys_blk ≥ 4096` 导致静态索引影子池脱靶。**解法**：在 `HPUModelRunner` 维护零拷贝 CPU LUT 虚拟映射池（`phys_blk → shadow_blk`，`<0.05 ms/step`），并在编译图内用 2D 位移槽位解析（`>>5 / &31 / <<5`，`18.56 → 2.18 ms/chunk`, **`8.5×`**）替代 `@dynamo.disable` 内的 Eager 2D `gather`；注意混合模型计算影子显存务必读 `model_runner.attn_block_size`（`128`）而非被 LCM 放大的 `cache_config.block_size`（`1152`）。
  2. **多并发超池回退与及时回收**：旧默认 `4096` 块（`512K / 5 GiB`）在 `C=2 524K` 时溢出并迫使第 2 路退回慢 Synapse Prefill（`TTFT2` 暴涨 `+29.4 s`）。升级为默认 **`8192` 块（`1M / 10 GiB`）** + HBM 预算自动夹紧（硬保无损 BF16 主 KV `≥ 1.02× max_model_len`，实测 `1.42M`），且在 `not use_prefix_caching` 时**一旦请求转入 Decode-only 即刻释放其影子块**（Decode 不读 FP8 影子），彻底根除 `C=2 524K` 回退！

---

## 5. 内置 1L MTP 投机解码与零同步采样经验

1. **为什么内置 1L MTP 默认锁定 `K=2`（而非 `K=3` 或外部 Suffix）**：
   - 单层 MTP 仅增 `+0.85 GiB` HBM（复用主词表），`K=2` 可把 `4.63 GB` Dense 流量摊薄 `~2.2–2.7×`；而 `K=3` 第 3 位条件接受率自然跌至 `9.8–27.5%`，Direct 下 `BS=1..12` Greedy + Non-Greedy 20 项实机 A/B 中 **`K=2` 在 19/20 项领先 `+6.5%~+17.4%`**（仅在精确代码复制单场景 `K=3` 占优）。
   - 在已达 ~99.5% 接受率的内置 1L MTP 之上默认叠加 Eager HPU 16-gram Suffix 会引入图断点反慢 `-0.8%..-19.3%`，仅作可选开关（`VLLM_QWEN4_SUFFIX_DRAFT=0`）。
2. **多语种词表 Shortlist 陷阱**：切勿朴素截断前 `64K` token ID！`Qwen4`（`248,320` 词表）常用中文延伸至 ID `~130,560`，前 `64K` 仅覆盖 **`74.51%`**（`131K` 才达 `99.02%`），强裁会拉低中文接受率；未来若做 Shortlist 必须离线按多语料频次重排映射表。
3. **非主干胶水全链融合**：
   - **Prefill 非终块跳算**：MTP `L40` 在非终 Prefill chunk 仅写 KV/压缩缓存、跳过 Attention+MoE+LM head（**`~115 → ~2.5 ms/chunk`，`~40×`**）；
   - **单图融合 `K=2` 草案 + 零同步随机拒绝采样**：Direct 将 `Target + lm_head + Reject（含 direct_topkp_reject.o 支持 temp>0, top_k≤64, top_p∈(0,1] 及混合批）+ K-step MTP` 压入同一条硬件链（`475–1185 µs` 取代 `~5.0 ms` PyTorch 同步采样），使 Non-Greedy 吞吐直追 Greedy（`BS=12 757.8 tok/s`）。

---

## 6. 已证伪的长上下文与 MTP 淘汰路径

| 淘汰路径 | 实测结论 | 否决原因 |
|---|---|---|
| **QSA 手动 GQA 折叠 `fold=True` / 双遍 LSE / TPC 直算分页 GQA** | `fold=True` 达 `50 ms/L`（`16×` 掩码流量）；双遍 LSE `63–103 ms/L`；TPC 算 `275 GFLOPs` 需 `29–57 ms/L` | 远弱于头共享 `fold=False` 原生 MME `FusedSDPA` 或 Direct FP8 FlashAttention |
| **QSA Indexer FP8 打分 / Query 聚类 / Hot-Cold `HC64` / FP8 R1 扩 32K** | FP8 打分比 BF16 慢 `2.15×` 且召回跌至 `96.15%`；Query 聚类反增 `|U|` `+11%..+57%`；`HC64` 冷组仍 `445–508/513`；FP8 R1@32K `238 > 193 ms` | 全部经真实权重实采证伪，不建议重测 |
| **QSA `s1` v2 (`k_vlm[32]`) / v3 (3D) & `s2` BF16 基数** | v2 `18.92 ms` / v3 `10.75 ms` 均慢于 2D 3-query `9.15 ms`；`s2` BF16 1-ULP 破坏精确单测且 0 收益 | 保留 2D 3-query `s1` + 精确 FP32 `s2` |
| **GDN 宏分块（`mc=8/16`）/ `tc=64` / `torch.diagonal` / `vllm_gdn_conv_prefill_silu.c`** | 均慢于 `tc=128 blk=64`（`94.9 ms`）与行主序 PyTorch `Conv1d+F.silu`（`14.3 ms`） | 已清理不留死代码 |
| **朴素前 64K Shortlist / 1L MTP `K=3` / 默认开启 Eager Suffix** | 中文覆盖仅 `74.51%`；`K=3` 19/20 项败于 `K=2`；Suffix 反慢 `-0.8%..-19.3%` | 分别需频次重排表、2+ 层 MTP 权重或完全融合单图后重测 |
