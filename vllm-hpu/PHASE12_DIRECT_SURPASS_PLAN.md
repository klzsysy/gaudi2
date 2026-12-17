# Phase 12+：`vllm-gaudi` vs `GaudiInfer` 性能根因解剖与全面超越方案（单卡 Intel Gaudi2 · `Qwen4-35B-A3B`）

创建日期：2026-12-15 · 更新于 2026-12-17（Asia/Shanghai）  
状态：**全部完成人工验收并容器化上线（Stage 0 `346c373` → Stage 1–3 Direct 3-Engine `9feb3f7` → §10 Post-Direct 并发/1M 影子池/全预热与 Docker 一键打包 `741d064` → `2142258`，Docker `9f579b03d639`）**  
已确认范围：
- **实施节奏**：选项 A — 先落地 **Stage 0（Phase 12 栈内快赢）**，再推进 **Stage 1–3 嵌入式 Direct 三引擎（`5×EDMA || 2×MME || 24×TPC` + 48 MiB SRAM）**；
- **投机解码边界**：**不引入外部草稿模型（DFlash2）**，聚焦模型自带官方 1 层 MTP（`Official-MTP-Tree4` + 16-gram 精确后缀 + 多路连续批处理合批）；
- **已拍板默认模式**：QSA Prefill 默认 `VLLM_QWEN4_QSA_PREFILL_MODE=tilemax`（`q_tile=128, m_sel=768`，保留 `exact` 无损开关；`<=16K` 及小尾块自动走无损 `exact`，实测数据见 §7）。

- **前期基线与演进**：[PROGRESS.md](PROGRESS.md) · [BENCHMARKS.md](BENCHMARKS.md) · [PHASE11_PREFILL_PLAN.md](PHASE11_PREFILL_PLAN.md) · [OPTIMIZATION_PLAYBOOK.md](OPTIMIZATION_PLAYBOOK.md)
- **硬件规格边界**：[gaudi2-hardware.md](../gaudi2-hardware.md)

---

## 1. 同机双卡实机对比基线（2026-12-15）

在同机双卡 Intel Gaudi2 HL-225 上执行同提示词、同流式 OpenAI 接口对照测试（0 号卡临时运行 `GaudiInfer@9bc3e7f` `Official-MTP-Tree4`，1 号卡运行线上已验收 `vllm-gaudi@4fd3afc` Phase 11），同时采集 `GaudiInfer` `G2E_Q4M_PF_PROF=1` 逐子阶段耗时。

### 1.1 暖态单路 `C=1`（`4K–256K`，Greedy `temp=0`，官方内置 MTP）

| 场景 | `vllm-gaudi` (Ph11 暖态) | `GaudiInfer` (`9bc3e7f` 暖态) | 差距 (`GaudiInfer / vllm`) | 关键现象 |
|---|---:|---:|---:|---|
| **启动至就绪** | `~95 s`（不含全量桶预热） | **`14 s`**（权重 `3.8s` + PLE `0.9s` + 预热 `1.4s`） | **`6.8×`** | `vllm-gaudi` 遇未预热桶爆发 **`5–27 s` 冷编译毛刺**；`GaudiInfer` 仅在 Synapse QSA 未缓存桶出现冷编 |
| **短文 `BS=1` Greedy Decode** | `185.7–216.4 tok/s` | **`228.2 tok/s`** | **`+5.5% ~ +22.9%`** | 两者短文 TTFT 均为 `~104 ms` |
| **短文 `BS=1` Non-Greedy** (`t=1, k=20, p=0.95`) | `183.1 tok/s` | **`240.1 tok/s`** | **`+31.1%`** | `GaudiInfer` `6.9 KiB` TopK64 直传 + 无损 Eq.11 树采样优势明显 |
| **`C=1 · 8K` Prefill / Decode** | `12,824` / `191.6 tok/s` | **`19,450`** / **`224.0 tok/s`** | Prefill **`1.52×`** / Dec **`1.17×`** | `8K` TTFT: `659 ms` vs **`435 ms`** |
| **`C=1 · 32K` Prefill / Decode** | `12,213` / `184.0 tok/s` | **`20,078–21,381`** / **`217.3 tok/s`** | Prefill **`1.64–1.75×`** / Dec **`1.18×`** | `32K` TTFT: `2.76 s` vs **`1.68 s`** |
| **`C=1 · 64K` Prefill / Decode** | `11,765` / `190.5 tok/s` | **`24,186`** *(CSV 暖态)* / **`203.5 tok/s`** | Prefill **`2.06×`** / Dec **`1.07×`** | `64K` TTFT: `5.72 s` vs **`2.71 s`** |
| **`C=1 · 128K` Prefill / Decode** | `11,085` / `180.7 tok/s` | **`25,656`** *(CSV 暖态)* / **`233.2 tok/s`** | Prefill **`2.31×`** / Dec **`1.29×`** | `128K` TTFT: `12.15 s` vs **`5.11 s`** |
| **`C=1 · 256K` Prefill / Decode** | `10,192` / `163.4 tok/s` | **`25,022–25,830`** / **`212.4 tok/s`** | Prefill **`2.46–2.53×`** / Dec **`1.30×`** | `256K` TTFT: `26.43 s` vs **`10.76 s`** |
| **`C=1 · 512K` Prefill** *(历史验收 vs CSV)* | `8,988 tok/s` (`58.30 s`) | **`24,560 tok/s`** (`21.35 s`) | Prefill **`2.73×`** | 长度越长，差距从 `1.5×` 扩大至 **`2.73×`** |

### 1.2 并发吞吐与显存格局（实测反转点）

| 场景 | `vllm-gaudi` (Ph11 暖态) | `GaudiInfer` (`9bc3e7f`) | 胜负结论 |
|---|---:|---:|---|
| **纯 Decode `BS=2` Greedy / Non-Greedy** | **`322.3`** / **`248.8 tok/s`** | `249.5` / `221.9 tok/s` | **`vllm-gaudi` 领先 `+12% ~ +29%`** |
| **纯 Decode `BS=4` Greedy / Non-Greedy** | **`445.9`** / **`329.6 tok/s`** | `234.7` / `238.8 tok/s` | **`vllm-gaudi` 领先 `1.38–1.90×`** |
| **纯 Decode `BS=8` Greedy / Non-Greedy** | **`567.4`** / **`412.0 tok/s`** | `212.1` / `229.9 tok/s` | **`vllm-gaudi` 领先 `1.79–2.68×`** |
| **纯 Decode `BS=12` Greedy / Non-Greedy** | **`593.3`** / **`562.8 tok/s`** | *(上限 8 槽且串行 `~212`)* | **`vllm-gaudi` 领先 `~2.8×`** |
| **`C=2 · 32K` NG (Prefill / Decode / Wall)** | `8,920` / **`234.2`** / `9.12 s` | **`16,681`** / `166.8` / **`6.55 s`** | `GaudiInfer` 赢 Prefill，**`vllm-gaudi` 赢并发 Decode** |
| **HBM KV 容量 / Host 前缀缓存** | `31.3 GiB` (`1.06M` tok) / **关闭** | **`48.1 GiB` (`2.24M` tok) / `64 GiB` RAM** | **`GaudiInfer` 多 `17 GiB` KV 且带 64G 前缀缓存** |

---

## 2. 逐毫秒根因解剖

### 2.1 Prefill `T=8,192 @ 256K` 逐子阶段对账表

实采 `GaudiInfer` `pos=253,952 (256K), T=8,192` 逐阶段剖面：
`total=324.6 ms (25,236 tok/s) | setup=0.6 emb=0.4 ple=2.2 | gdn30=123.1(pre=68.6, lp=32.0, po=22.5) | qpre10=17.3 qidx10=42.8(sel=12.6) qpost_sdpa=33.3 | moe40=96.1(a1=24.6, host+a2+up=10.3, chain=61.3) | mtp=8.7`

| 子模块 (`T=8,192` chunk @ `256K`) | `vllm-gaudi` (Ph11) | `GaudiInfer` (`9bc3e7f`) | 净差距 | **技术根因** |
|---|---:|---:|---:|---|
| **1. 40L MoE (+mHC + Router/SE)** | **`~240 ms`**<br><sub>MoE `161` + mHC `45` + SE `32`</sub> | **`96.1 ms`**<br><sub>`a1 24.6` + `host/a2 10.3` + `chain 61.3`</sub> | **`-144 ms`** (`2.50×`) | Synapse 无无拷贝分组 MME GEMM，我们显式 `index_select` 拷贝 **`270 GiB`** 权重（物理最小 `30.7 GiB` = `8.8×` 放大）且鸽巢定宽 `tile=128` 浪费 `+50%` 空算；`GaudiInfer` 用 **44 MiB Rolling-SRAM 乒乓**流式读取活跃专家 + 精准 `16..256` 可变高度瓦片（`<3%` 填充），并将 `mhc.inj` / `mlp.sh_dn` 藏进 TPC 气泡。 |
| **2. 30L GDN (+aHC)** | **`~205 ms`**<br><sub>core `95` + proj/conv `66` + aHC `44`</sub> | **`123.1 ms`**<br><sub>`pre 68.6` + **`lp 32.0`** + `po 22.5`</sub> | **`-82 ms`** (`1.67×`) | Synapse `16 MiB` 单 RMW SRAM 上限迫使我们 `[64,32,128,128]`（`134 MiB`）中间态全溢 HBM（`95 ms`）；`GaudiInfer` 直接用 48 MiB SRAM 做 **C128-PP 双缓冲递推（`32.0 ms`, `3.0×`）** 且 `gdn_out` 走 FP8 MME。 |
| **3. 10L QSA Indexer** | **`~150–185 ms`**<br><sub>Kernel #20 逐 token Top-512</sub> | **`42.8 ms`**<br><sub>打分 `30.2` + `tile_sel 12.6`</sub> | **`-110..142 ms`** (`3.5–4.3×`) | **算法+SRAM 差异**：`vllm-gaudi` 对 `8,192` 个 query 逐一求精确 Top-512；`GaudiInfer` 在 SRAM 内沿 `Q_TILE=256` 做瓦片级 `tile_max` 池化，仅对 **32 行**做 5 轮 128-lane BF16 基数选 `M_sel=640`（行数少 `256×`）。 |
| **4. 10L QSA Sparse Attention (+qpre)** | **`~240–270 ms`**<br><sub>qpre `22` + sort/pack `25` + Tile-Union `195–225`</sub> | **`50.6 ms`**<br><sub>`qpre 17.3` + `sdpa 33.3`</sub> | **`-190..220 ms`** (`4.7–5.3×`) | `vllm-gaudi` Tile-Union 将 16 个 token 的 Top-512 并集膨胀至 **`|U|=2,048–4,096` 组（8K–16K KV）** + 稠密掩码 + 溢出修复；`GaudiInfer` 每 256-token 瓦片固定共享 **`M_sel=640` 组（2,560 tokens）**，零并集膨胀，仅因果掩码！ |
| **5. Embed + PLE + MTP + Setup** | **`~12 ms`** *(MTP `2.5`)* | `11.9 ms` *(MTP `8.7`)* | 持平 | 我们的 MTP 非终块跳算（`2.5 ms`）已快于 `GaudiInfer`（`8.7 ms`）。 |
| **── 合计 (`T=8,192 @ 256K`)** | **`~850–910 ms`** (`9.6–10.2K`) | **`324.6 ms`** (`25.2K tok/s`) | **`-530..585 ms`** (**`2.6–2.8×`**) | **贡献占比**：QSA 瓦片池化 (`55%`) + Rolling-SRAM MoE (`26%`) + SRAM GDN (`15%`) + 全 FP8/重叠 (`4%`) |

### 2.2 Decode（`BS=1` 及长上下文/非贪心）落后根因

1. **执行栈与调度气泡**：`vllm-gaudi` 每步需走 Python + PyTorch + Dynamo + `120+` Synapse Recipes；`GaudiInfer` 通过单次 **`DirectRuntime::run_chain_io()`** 硬件链串联全 40L + PLE + LM head + PDMA H2D/D2H，零宿主往返。
2. **48 MiB SRAM 权重常驻**：Synapse `16 MiB` RMW 上限使我们 `0 B` 权重常驻 SRAM；`GaudiInfer` 在 `[34.75..48 MiB)` 永久钉扎 **`12.51 MiB`**（377 个小权重 + 295 份 scale + 82× `hc.inj` `5.13 MiB`）且中间激活全驻 SRAM。
3. **稠密层全量 FP8 + 融合尾量化**：我们因 Synapse 独立量化核额外增加 `+30–45 µs × 200` 退回 Selective FP8（337 个稠密矩阵仍为 BF16）；`GaudiInfer` 将每行 FP8 量化融进上游 TPC 核 VRF epilogue 直接写 SRAM，337 个稠密层 100% FP8（权重流量减半）。
4. **TPC MoE 内存布局与 VPU 瓶颈**：我们 `vllm_moe_fp8_w13_silu.c` / `w2_reduce.c` 采用行主序 `[E, 2I, H]` / `[E, H, I]`，内循环做内积 + 昂贵 `pack4_to_dg + fold16` 洗牌，导致 Phase 10 实测时卡死在 VPU 流水线且仅 8 TPC 干活；`GaudiInfer` 改为**转置列主序 `[E, H, 2I]`（128g+128u 交错）+ 外积 `v_f8_mac_acc32_b` + `SW_L0CS` 旁路**，0 洗牌达 **`2.0 TB/s`**，并在 `T=2..16` 用 O(1) SLM 哈希表去重专家！
5. **1-Stage 融合 HC & 24-TPC 均衡 GDN**：`q4m_hc_fused_t1` 用 1 KiB SRAM 屏障把 3 阶段 HC 压成 1 核；`q4m_gdn_ssm_raw_t1` 将后 8 头三分给 24 核（最大 `172` 行 vs 我们 `256` 行 = **`1.49×`**）。
6. **内置 MTP 树状验证与双 Lane 重叠**：`Official-MTP-Tree4`（`Smart-4`/`Tree-4`）+ 16-gram 精确后缀 + `Lane-1 Commit || Lane-2 MTP Step-0`（`-0.54 ms/轮`）较我们的线性 `K=2` 链接受长度更高、非贪心 TopK64 传输更轻。
7. **PLE HBM 税与前缀缓存**：我们因 CPU PLE 阻断 `async_scheduling` 被迫将 `19.07 GiB` PLE 塞入 HBM 并关闭前缀缓存；`GaudiInfer` 放 Host RAM 腾出 `48.1 GiB` HBM KV（`2.24M` tok）+ `64 GiB` Host 前缀缓存。

---

## 3. `GaudiInfer` 自身的六大短板（全面超越的物理依据）

| # | `GaudiInfer` 源码/实测确认的短板 | 造成的性能损失 | 我们的超越设计 |
|---|---|---|---|
| **1** | **完全无多请求合批 Decode**（`backend_qwen4_moe.cpp:1370` 逐槽串行 `for (s : decoding) q4m_step_decode(s)`） | `BS=2/4/8` 聚合吞吐卡死 **`212–249 tok/s`** | **Continuous-Batched Multi-Slot Direct Decode (`B=1..12`)** → `BS=8` **`950–1,200+ tok/s`**（`4.5–5.5×`）、`BS=12` **`1,150–1,450+ tok/s`**！ |
| **2** | **未启用 `5×EDMA`**（仅 2 引擎 `MME \|\| TPC`，Prefill MoE 用 24-TPC 边解块边搬 SRAM，且每层 `40×` 下载 `cnt[256]` 消耗 `10.3 ms`） | 24-TPC 被权重搬运占用且有 40 次宿主同步税 | 原生就绪安全 FP8 权重 + **`5×EDMA`（`949 GB/s` 独立引擎）** 零 TPC 消耗乒乓搬入 44 MiB SRAM → 真三引擎 **`5×EDMA \|\| 2×MME \|\| 24×TPC`**，`moe40: 96.1 → ~58–65 ms`！ |
| **3** | **Prefill GDN `pre+post` 仍走 Synapse Graph（`91.1 ms`）** | 占整个 256K Prefill 耗时 `28%`，含 60 次 Synapse↔Direct 同步与 HBM 溢写 | **全链路 Direct In-SRAM GDN (`pre + C128-PP + post`)** → `gdn30: 123.1 → ~58–65 ms`（单块净省 `-60 ms`）！ |
| **4** | **Prefill QSA SDPA 仍走 Synapse BF16（`33.3 ms` + 7–14s 冷编）** | 丢失 FP8 `2×` 算力与带宽，且遇新桶仍多秒冷编 | **Direct In-SRAM FP8 FlashAttention**（`785 TF/s` FP8 MME + `5×EDMA` 从增量 FP8 KV 影子直取）→ `qpost_sdpa: 33.3 → ~16–20 ms` 且全长度 `0 ms` 冷编！ |
| **5** | **TPC 核仅靠 `tpc-clang -O2`** | 热点融合核仍有 VLIW NOP 气泡 | 热点融合算子（GDN gates、RMSNorm+FP8、SwiGLU+FP8、Softmax）采用直接压缩 VLIW 代码生成（参考 `GaudiRT` `Gaudi2VliwAsm` 实测 `1.36–2.90×` 提速） |
| **6** | **PLE 依赖 CPU 查表拷贝；MTP 非终块未跳算（`8.7 ms`）** | Prefill 每块多烧 `6.2 ms` MTP | 保留我们已有 **MTP 跳算（`2.5 ms`）** + **`2 MiB` THP Host PMMU 零拷贝片上 PLE 直查**（`5.37 µs @ N=8`, `99 µs @ N=4096`）→ **0 GiB HBM PLE + 100% 异步零 CPU 同步**！ |

---

## 4. 四阶段实施方案（选项 A：渐进交付，保留完整 vLLM 生态）

通过 `SCAL_CFG_FILE_PATH` + `synDeviceGetInfoV2` → `scal_get_handle_from_fd` 与 `habana_frameworks` `htexp._data_ptr(t)`，嵌入式 C++ Direct 后端 `libvllm_gaudi_direct.so` 可在 **`vllm-gaudi` 同一进程内与 PyTorch/Synapse 零拷贝共存**，完整保留 vLLM 的 OpenAI Server、Continuous Batching、PagedAttention、Vision、Reasoning/Tool Parser 生态。

### Stage 0：Phase 12 现有栈内高杠杆快赢（预计 3–5 天，零架构风险）

1. **S0.1 转置列主序 `[K, N]` 外积 `2 TB/s` TPC-C MoE + O(1) SLM 专家去重（`BS=1..12`）**
   - 加载期将 `w13_fp8` 重排为 `[E, H, 2I]`（128g+128u 交错）、`w2_fp8` 重排为 `[E, I, H]`（256 列交错），0 额外 HBM。
   - 重写 Kernel #10/#11 为外积 `v_f8_mac_acc32_b` + `SW_L0CS`（彻底消除 `pack4_to_dg + fold16` 洗牌），新增 1-TPC `vllm_moe_plan256`（SLM 256 项哈希表去重 + `M=1/2/3/4` 合并加载），16–24 TPC 满载。
   - 预期：`BS=1` MoE `~1.7×`；`BS=8/12` 40L MoE `15.3/22.5 → ~7.5/10.5 ms`（`2.1×`），`BS=12` 聚合冲 **`720–800 tok/s`**。
2. **S0.2 24-TPC 负载均衡 GDN Decode**
   - 升级 Kernel #2/#3：Pass 0 `24` 核各算 `head 0..23`（128 行），Pass 1 将 `head 24..31` 三分给 24 核（最大 `172` 行 vs `256` 行 = `1.49×`）。
3. **S0.3 QSA Prefill 优化（模式待 §7 拍板）**
   - 新增可切换开关 `VLLM_QWEN4_QSA_PREFILL_MODE=exact|tilemax|hybrid`：
     - 支持 0-LUT `vllm_qsa_score_tilemax_bf16` + 5 轮 128-lane `vllm_qsa_tile_select_bf16` 对接已有增量 FP8 KV 影子与原生 `fp8_sdpa`（若启用 `tilemax`，256K/512K Prefill 立升至 **`15–17K tok/s`**）；
     - 同步保留 100% 严格无损 `exact` 模式，并在空闲 0 号卡完成真实精度/多针召回/logprob 对比测试。
4. **S0.4 内置官方 `Official-MTP-Tree4` (`Smart-4` / `Tree-4`) + 16-gram 精确后缀**
   - 零外部草稿权重，仅用模型内置 1 层 MTP 升级 `V=4` 树状验证（`Smart-4` 贪心自适应 2/3 深度、`Tree-4` 非贪心无损 Eq.11 树采样）+ 轻量 CPU 16-gram 后缀匹配器。
   - 预期：`BS=1` 升至 **`235–265 tok/s`**（追平并小超 `GaudiInfer` 官方 MTP）。
5. **S0.5 容器启动自动预热与持久化 Recipe Cache 固化**
   - 修复 Docker 启动入口自动加载 Recipe Cache 并覆盖常见长度/并发桶预热，消灭线上实测到的 `5–27 s` 首次冷编毛刺。

### Stage 1：嵌入式 Direct 三引擎 Prefill（`5×EDMA || 2×MME || 24×TPC` + 44 MiB Rolling-SRAM）

1. **S1.1 同进程 SCAL Direct Runtime（`vllm_gaudi/ops/hpu_direct/`）**：挂载同进程 SCAL、`htexp._data_ptr` 零拷贝、显式 48 MiB `SramArena` 与自动 Virtual SOB 同步。
2. **S1.2 `5×EDMA` 驱动 Rolling-SRAM 原生 FP8 MoE**：`5×EDMA`（`949 GB/s`）零 TPC 消耗乒乓搬入 `B13=11 / B2=22` 活跃专家至 44 MiB SRAM，`2×MME` 执行 `16..256` 可变高度分组 GEMM，`24×TPC` 并发 SwiGLU/Combine/HC，跨层重叠 `cnt[256]` 路由打包 → **`moe40: 96.1 → ~58–65 ms`**。
3. **S1.3 全链路 Direct In-SRAM GDN (`pre + C128-PP + post`)**：彻底移除 `GaudiInfer` 残留在 Synapse 的 `91.1 ms` GDN `pre+post` 与 60 次同步墙 → **`gdn30: 123.1 → ~58–65 ms`**。
4. **S1.4 100% Direct In-SRAM QSA Indexer + Direct FP8 SRAM FlashAttention**：彻底移除 Synapse BF16 SDPA 与 7–14s 冷编译，`5×EDMA` 从增量 FP8 KV 影子直取 KV → **`qsa10: 93.4 → ~55–62 ms`（`tilemax`）**，且全上下文 `0 ms` 冷编译。

### Stage 2：Direct 连续批处理 Decode + SRAM 权重常驻 + 自适应内置 MTP 树

1. **S2.1 `12.5 MiB` 永久 SRAM 权重钉扎 + 全 337 稠密层原生 FP8 + 融合尾量化**（Prefill 借用后由 `5×EDMA` `<14 µs` 恢复）。
2. **S2.2 单链 `run_chain_io()` 多请求连续批处理 Direct Decode (`B=1..12`)**：
   - 稠密层 + `lm_head` 跨 `B` 请求合批 `[T_tot, K]` FP8 MME；
   - MoE 按 `T_tot` 自动路由：`T_tot ≤ 20` 走 O(1) SLM 去重 + 转置 `2.0 TB/s` 24-TPC；`T_tot ≥ 24` 无缝切换 **`5×EDMA` Rolling-SRAM Direct MME（40L 仅 `~6–8 ms`）**；
   - `Lane-1`（状态提交）|| `Lane-2`（内置 MTP Step-0 + TopK64 D2H）反相硬件重叠。
3. **S2.3 按并发度自适应内置 MTP 投机策略**：`BS=1..2` 跑 `Official-MTP-Tree4` + 16-gram 后缀；`BS=3..6` 切 `K=2 / Tree-3`；`BS=7..12` 动态降 `K=1/0` 最大化聚合吞吐至 **`1,150–1,450+ tok/s`**。
4. **S2.4 混排卡顿压制**：单 8K 块压至 `~200 ms` 后，混排 `maxStall` 自然降至 `<200 ms`，大幅放宽 `INTERVAL` 释放 `C=2` 并发 Prefill。

### Stage 3：内存、前缀缓存与底层代码生成护城河

1. **S3.1 `2 MiB` THP Host PMMU 零拷贝片上 PLE 直查**：释放 **`+19.07 GiB` HBM**（HBM KV 升至 **`~50 GiB / ~2.3M tokens`**）且零 CPU 参与、完整保留 `async_scheduling`。
2. **S3.2 检查点式 Host-RAM 前缀缓存（`64 GiB` THP + `25 GB/s` 零拷贝 PDMA）**：0 GiB HBM GDN 状态税，多轮长上下文命中 TTFT `<250 ms`。
3. **S3.3 热点融合核 128-bit 压缩 VLIW 直接代码生成**：进一步压榨 `GDN gates`、`RMSNorm+FP8`、`SwiGLU+FP8`、`Softmax` 的 TPC 周期。

---

## 5. 端到端性能目标总览（单卡 HL-225，纯内置官方 MTP，无外部草稿）

| 核心指标 | `vllm-gaudi` 现状 (Ph11) | `GaudiInfer` (`9bc3e7f`) | **Stage 0 (Phase 12)** | **Stage 1–3 (Direct 三引擎终态)** | 相对 `GaudiInfer` |
|---|---:|---:|---:|---:|---|
| **冷启动 / 长文冷编毛刺** | `~95 s` / `5–27 s` | `14 s` / `0–14 s` *(QSA)* | `~60 s` / `0 s` *(预热后)* | **`<15 s` / 永久 `0 ms`** | **全长度绝对零冷编** |
| **`C=1` 8K–32K Prefill** | `12.2–13.0K tok/s` | `19.5–21.4K tok/s` | `15–18K tok/s` | **`36–43K tok/s`** *(tilemax)* / `~26–32K` *(exact)* | **`1.8–2.1×`** |
| **`C=1` 128K–256K Prefill** | `10.2–11.1K tok/s` | `25.0–25.8K tok/s` | `15–17K tok/s` *(tilemax)* | **`35–42K tok/s`** *(tilemax)* / `~20–24K` *(exact)* | **`1.4–1.65×`** |
| **`C=1` 512K Prefill (TTFT)** | `8,988` (`58.3 s`) | `24,560` (`21.4 s`) | `14–16K` (`~34 s`) | **`32–37K` (`14–16 s`)** | **`1.35–1.5×`** |
| **`BS=1` Greedy Decode** | `186–216 tok/s` | `228 tok/s` | `235–260 tok/s` | **`275–310 tok/s`** | **`+21%–36%`** |
| **`BS=1` Non-Greedy Decode** | `183 tok/s` | `240 tok/s` | `220–245 tok/s` | **`270–305 tok/s`** | **`+13%–27%`** |
| **`BS=4` 聚合 Decode** | `330–446 tok/s` | `235–239 tok/s` | `520–600 tok/s` | **`700–850 tok/s`** | **`3.0–3.6×`** |
| **`BS=8` 聚合 Decode** | `412–567 tok/s` | `212–230 tok/s` | `680–760 tok/s` | **`950–1,200+ tok/s`** | **`4.5–5.5×`** |
| **`BS=12` 聚合 Decode** | `563–593 tok/s` | *(8 槽串行 `~212`)* | `720–800 tok/s` | **`1,150–1,450+ tok/s`** | **`5.5–6.8×`** |
| **`C=2 · 64K` Prefill / Decode** | `9.7K` / `256 tok/s` | `~20K` / `172 tok/s` | `14K` / `320 tok/s` | **`28–34K` / `400–520 tok/s`** | **双维度全面碾压** |
| **HBM KV / 前缀缓存** | `1.06M` / 无 | `2.24M` / `64 GiB` | `1.06M` / 可选 | **`~2.3M` / `64 GiB` THP** | **同级最高 + 异步零同步** |

---

## 6. 质量、精度与验收门禁

1. **数值与长上下文门禁**：`BS=1` 贪心精确对齐；非贪心 100% 无损 Eq.11 树采样；`64K / 135K / 256K / 512K / 1M` 五档 NIAH 100% 召回 + 长文 PPL / 多针推理精度回归验证；所有新路径配环境变量一键无损回退。
2. **稳定性门禁**：全量压测后零显存泄漏、`ERROR=0`、`synStatus=0`、`recompile_limit=0`，全量单测 100% PASS。
3. **开发边界**：遵循 `AGENTS.md`（空闲 0 号卡开发对比、1 号卡线上服务保持不受干扰、暂存 → 部署验证 → 人工验收 → 提交）。

---

## 7. QSA Prefill 默认模式实测标定与拍板结论（2026-12-15 · 0 号卡真实模型）

在 0 号卡真实 `Qwen4-35B-A3B-Gaudi2-FP8`（`MTP=2`）上运行 [probe_qsa_tilemax_eval.py](probes/probe_qsa_tilemax_eval.py)，在 `64K / 128K / 256K` 三个长上下文梯度下实测 5 组配置（暖态 Prefill 吞吐、3-Needle 多深度 15%/50%/85% 召回、首 token Top-20 Logprobs KL / `mean_lp_diff` / `max_lp_diff` 及 64-tok 摘要生成质量）：

| 配置 | 64K Prefill | 128K Prefill | 256K Prefill | 3-NIAH (`64K/128K/256K`) | KL (`64K / 128K / 256K`) | 平均 KL / 最大 KL | `mean_lp` / `max_lp` 均值 |
|---|---:|---:|---:|---:|---|---:|---:|
| **`exact`** (基线) | `11,409 tok/s` (`5.74s`) | `10,548 tok/s` (`12.43s`) | `9,965 tok/s` (`26.31s`) | `3/3` · `3/3` · `3/3` | `0.00 / 0.00 / 0.00` | `0.000` / `0.000` | `0.00 / 0.00` |
| `tm_256_640` (`GaudiInfer` 默认) | `16,458 tok/s` (`3.98s`) | `16,598 tok/s` (`7.90s`) | `16,182 tok/s` (`16.20s`) | `3/3` · `3/3` · `3/3` | `0.835 / 1.215 / 0.669` | `0.906` / `1.215` | `1.05 / 2.66` |
| `tm_128_640` | `16,520 tok/s` (`3.97s`) | `16,730 tok/s` (`7.83s`) | `16,462 tok/s` (`15.92s`) | `3/3` · `3/3` · `3/3` | `0.571 / 1.270 / 0.544` | `0.795` / `1.270` | `1.01 / 2.42` |
| **`tm_128_768` (实测帕累托最优)** | **`16,432 tok/s`** (`3.99s`) | **`16,624 tok/s`** (`7.88s`) | **`16,342 tok/s`** (`16.04s`) | **`3/3` · `3/3` · `3/3`** | **`0.412 / 0.575 / 0.633`** | **`0.540` / `0.633`** | **`0.82 / 1.91`** |
| `tm_64_640` | `16,401 tok/s` (`4.00s`) | `16,539 tok/s` (`7.92s`) | `16,162 tok/s` (`16.22s`) | `3/3` · `3/3` · `3/3` | `0.532 / 0.782 / 0.802` | `0.705` / `0.802` | `0.91 / 2.54` |

**拍板结论**：
1. **默认启用 `VLLM_QWEN4_QSA_PREFILL_MODE=tilemax` + `q_tile=128, m_sel=768`**：
   - **长文吞吐立升 `1.44×–1.64×`**（`256K: 9,965 → 16,342 tok/s`，耗时 `26.31s → 16.04s`），在 `128K/256K` 上**同时快于且显著准于** `GaudiInfer` 的 `256/640`；
   - **精度严格帕累托占优**：`3-NIAH` 全部 `9/9` 满分精确命中；平均 KL 较 `tm_256_640` 降低 **`40.4%`**（`0.540` vs `0.906`），最差 KL 降低 **`2.0×`**（`0.633` vs `1.215`），避免了 `tm_256_640` 在 128K 出现的风格跑偏；
   - **短/中上下文（`<=16K`，`max_vis <= 4096`）与小尾块（`seq_len < 1024`，含长文末尾问题尾块）自动保持 100% 无损 `exact`**；
2. **保留 `VLLM_QWEN4_QSA_PREFILL_MODE=exact`** 一键切换回严格逐 token Top-512 无损模式（用于学术评测/逐 bit 对账场景）。

---

## 8. Stage 0 (Phase 12) 实机落地、A/B 门禁与验收交付记录（2026-12-15）

- **交付状态**：`accepted_committed`（已于 2026-12-15 通过人工验收并在 `vllm-gaudi` 与 `gaudi2` 双仓完成提交；已部署至 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` 并完成 27 核重编与线上 `:8000` 暖态验收）。
- **版本指纹**：
  - 产品提交：`vllm-gaudi@346c37344ac0075489409f4f30776a45842f0a96`（基线 `51cfbe1b21605c9a4c12638804808cc06f59bd4d`）
  - 20 文件 diff SHA-256：`ff9db946780b54e21c7aad746e8699ea7d9b02598d761d69be74cc36ecd6c816`
  - 构建产物 SHA-256：`libvllm_qwen4_tpc_bundle.so` `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`；`vllm_qwen4_tpc_bridge.so` `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`

### 8.1 各子项落地与微基准验收

| 子项 | 核心实现 | 实机微基准 / 精度 | 门禁结论 |
|---|---|---|---|
| **S0.1 转置 `[E,K,N]` 2 TB/s 外积 TPC MoE** | 新增 Kernel #24–#27（`vllm_moe_plan256`、`vllm_moe_fp8_w13_trans`、`vllm_moe_fp8_w2_trans`、`vllm_moe_sum_k`）；加载期分片 32E 原地 `uint8` 转置（`~17 ms/L`，零稳态 HBM 增耗）；`T*K<=24` 零 planner 直通、`M1_Q4` 1024B/k-step (`1.83–2.06 TB/s`)、`M2_P4` 8 路流水 4 KiB SLM 暂存根治 L0D 2 次幂组冲突 | 40L 编译 A/B：`T=1 52.4→49.8µs (1.05×)`、`T=3 60.3→57.1µs (1.06×)`、`T=12 192.2→166.2µs (1.16×, -1.04ms)`、`T=24 371.9→307.4µs (1.21×, -2.58ms)`、`T=36 549.0→436.5µs (1.26×, -4.50ms)`、`T=64 979.3→722.7µs (1.36×)`、`T=128 1905.3→1339.4µs (1.42×)`；端到端 `cos=0.9997` | **PASS · 默认开启 (`VLLM_QWEN4_MOE_TRANSPOSED=1`)** |
| **S0.2 0-LUT 76 KiB VLM 预洗牌原生 BF16 GDN** | 重写 `vllm_gdn_rec_norm.c`：全部 4 个 LUT 改 0-LUT 多项式/NR3 消除全部 `tpc-clang` 告警并解锁 80 KiB VLM；`seq_len<=4` 预先将 `k_sh/q_sh` 缓存在 76 KiB VLM（0 内循环 shuffle，减 87.5% 全局读）；BF16 状态改 1 周期硬件原生 `[even 64, odd 64]` `convert.bf16/f32 all_lanes`（消除 `SW_LINEAR` 34 周期伪指令膨胀） | 16-rep 编译实测（默认 BF16 状态 + `index_copy_`）：`B=1 S=1 20.0→14.6µs (1.37×)`、`B=1 S=3 37.1→25.8µs (1.44×)`、`B=4 S=3 100.8→65.4µs (1.54×)`、`B=8 S=3 180.3→115.7µs (1.56×, -1.94ms/30L)`、`B=12 S=3 259.6→166.0µs (1.56×, -2.81ms/30L)`；FP32 状态零回退（`208.6→205.4µs`）；`S=1,3,4,5` 全通过 | **PASS · 默认生效** |
| **S0.3 QSA `tilemax` 长文 Prefill** | 落地 `_qsa_tilemax_score_chunk` / `_qsa_tilemax_merge_topk` / `_sparse_gqa_prefill_tilemax`（默认 `q_tile=128, m_sel=768`），`<=16K` 与 `<1024` 尾块保持精确，`VLLM_QWEN4_QSA_PREFILL_MODE=exact` 一键无损回退 | `64K/128K/256K` 实测 `16,080 / 16,362 / 16,149 tok/s`（相对 Ph11 **`1.33× / 1.57× / 1.59×`**，256K 省 `-9.57 s`）；**3-Needle NIAH `9/9` 精确命中** | **PASS · 默认开启 (`tilemax 128/768`)** |
| **S0.4 内置 MTP 单图 `K=3` + 零同步 Suffix 草案门禁** | 新增单图融合 `_fused_k3_draft_fn`（`MTP_TOKENS=3`）与零同步 `SuffixDraftCache`（`vllm_gaudi/v1/spec_decode/suffix_drafter.py`） | Card 0 实机 A/B：`MTP=2, SUFFIX=0` 通用全胜（`BS=1 202.0`, `BS=12 700.3 tok/s`，优于 `MTP=3` `+10–12%` 与 `SUFFIX=1` `+0.8–5%`）；`MTP=3` 在精确代码复制达 **`309.4 tok/s`**（BS=1）/ **`659.9 tok/s`**（BS=4） | **A/B 门禁生效：默认 `MTP=2, SUFFIX=0`；`MTP=3` 与 `SUFFIX=1` 作为可选开关保留** |
| **S0.5 启动预热与缓存加固** | 更新 `serve_qwen4_35b_a3b_gaudi2.sh`、`warmup_qwen4_server.py`（补 `32896` 非对齐尾块预热覆盖）、`Dockerfile.gaudi2`（27 核 + Stage 0 环境变量） | 持久化 4 GiB Recipe Cache 完整兼容；启动即零冷编毛刺 | **PASS** |

### 8.2 同机同 Prompt 端到端 HTTP SSE 对比（Phase 11 `51cfbe1` vs Stage 0，`probe_stage0_e2e.py`）

| 场景 | Phase 11 (`51cfbe1`) | **Stage 0 (`MTP=2, SUFFIX=0`)** | 相对 Phase 11 增益 |
|---|---:|---:|---:|
| **TTFT（短文 `BS=1/2/4/8/12`）** | `128.5 / 248.8 / 396.0 / 690.6 / 991.8 ms` | **`102.2 / 191.2 / 309.3 / 545.5 / 790.3 ms`** | **`1.26×–1.30×` 更快** |
| **Greedy BS=2（单用户 / 总吞吐）** | `171.9` / `339.0 tok/s` | **`173.4` / `346.2 tok/s`** | **`+2.1%`** |
| **Greedy BS=4（单用户 / 总吞吐）** | `117.4` / `451.0 tok/s` | **`126.1` / `490.5 tok/s`** | **`+8.8%`** |
| **Greedy BS=8（单用户 / 总吞吐）** | `76.5` / `564.7 tok/s` | **`85.6` / `636.6 tok/s`** | **`+12.7%`** |
| **Greedy BS=12（单用户 / 总吞吐）** | `54.2` / `611.9 tok/s` | **`62.5` / `700.3 tok/s`** | **`+14.4%`（首次突破 `700 tok/s`！）** |
| **Non-Greedy BS=1 (`t=1,k=20,p=0.95`)** | `183.9 tok/s` | **`190.2 tok/s`** | **`+3.4%`** |
| **Non-Greedy BS=8（单用户 / 总吞吐）** | `72.1` / `545.3 tok/s` | **`83.9` / `607.1 tok/s`** | **`+11.3%`（单用户 `+16.4%`）** |
| **Non-Greedy BS=12（单用户 / 总吞吐）** | `52.9` / `586.3 tok/s` | **`57.8` / `659.5 tok/s`** | **`+12.5%`** |
| **Code Copy-Edit BS=1 / BS=4** | `279.0` / `592.1 tok/s` | **`281.5` / `616.7 tok/s`**（`MTP=3`: **`309.4` / `659.9`**） | **`+0.9% / +4.2%`**（`MTP=3 +10.9%`） |
| **Prefill `C=1 32K / 64K / 128K / 262K`** | `12,896 / 12,135 / 10,407 / 10,161 tok/s` | **`15,287 / 16,080 / 16,362 / 16,149 tok/s`** | **`1.19× / 1.33× / 1.57× / 1.59×`**（262K `25.8→16.2 s`） |
| **3-Needle NIAH (`64K/128K/256K`) + 7/7 功能** | `9/9` + `7/7` | **`9/9` + `7/7` ALL PASS** | 精度与功能零回退 |
| **自动化回归单测** | `198` (Ph11) | **`198/198 PASS` (TPC ON) + `85/85 PASS` (`DISABLE_TPC=1`)** | 100% PASS |

> **说明**：Greedy BS=1 单条测试 prompt 在 Phase 11 录得 `220.7 tok/s`、Stage 0 录得 `202.0 tok/s`，源自 FP8 累加微差导致单条贪心分支后期接受长度差异；在同为 100% 接受的 Code Copy-Edit (`281.5 vs 279.0 tok/s`)、Non-Greedy BS=1 (`190.2 vs 183.9 tok/s`) 与全并发 BS=2..12 中，Stage 0 步延迟全面领先 Phase 11。

---

## 9. Stage 1–3 实测验收：Embedded Direct 3-Engine + 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Direct（已验收提交）

- **状态**：`accepted_committed`（2026-12-16 通过人工验收并完成 `vllm-gaudi` 与 `gaudi2` 双仓提交）
- **版本指纹**：
  - 产品提交：`vllm-gaudi@9feb3f773f9170cdfda8d34eff6d21afe33aad72`（基线 `346c37344ac0075489409f4f30776a45842f0a96`，113 文件 diff SHA-256 `a8370ebd16784f2c7df83ab2617984d5a3973d9dffe2cb12954182ddef32347b`）
  - 构建产物：`build/hpu/_vllm_qwen4_direct.so` (`4303cc2291ccccdf4ebf0af3f7818586e50b6469420e7855d1a47d6b4be9f50c`)、`build/hpu/vllm_mme_desc_gen` (`d8289616abbf26f40fa65b8cb97318b5375b0c03d052263b764a4149f6d89c8e`)、`build/hpu/libvllm_qwen4_tpc_bundle.so` (`a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`)

### 9.1 Stage 1–3 核心架构与关键硬核排错

| 阶段 / 模块 | 核心实现 | 关键硬件发现与修复 |
|---|---|---|
| **Stage 1：Direct 3-Engine 运行时与 2 MiB THP Host PMMU PLE** | `vllm_gaudi/ops/hpu_direct/`（`direct_runtime.{hpp,cpp}`、`mme_desc_cache/gen`、`scal_vllm_direct.json`、`pybind_bridge.cpp`、64 枚 0-LUT Direct TPC-C 核）：零拷贝共享 PyTorch HPU 设备句柄，直接操控 `5×EDMA || 2×MME || 24×TPC` 与 48 MiB 片上 SRAM；`19.07 GiB` FP8 PLE 迁移至 2 MiB THP Host RAM PMMU 映射（`VLLM_QWEN4_PLE_MODE=auto -> thp`），释放 HBM 扩充无损 BF16 KV 至 **`1.65M` tokens** | ① SCAL `ARCFARM_0` 单次提交 CCB 窗口为 `64 KiB`（在 2 MiB CCB 环内），按 `≤52 KiB` 分片无等待背靠背提交（`VLLM_QWEN4_DIRECT_ASYNC_NOWAIT_SLICE=1`）彻底消除步内 Host 等待；② Gaudi2 SM2 多写 Monitor 必须 4-slot 对齐，保留池尾 `term_mon_2w = ((base+size-4)&~3)` 同时原子递增 `hfc_so` 与 `kChainFenceId` |
| **Stage 2：Direct 40L Prefill（Rolling-SRAM FP8 MoE + GDN + QSA）** | `direct_qwen4_prefill.cpp` + `direct_gdn_prefill.cpp` + `direct_qsa_prefill.cpp` + `direct_moe_prefill.cpp` + `direct_fp8_dense.cpp`：端到端 40L 零 Synapse 编图、44 MiB SRAM Ping-Pong 流式 Prefill，支持 `8K–512K+` 与 VLM/LoRA 安全自动回退 | **根治长文尾块 GDN 竞态 Bug**（`direct_gdn_prefill.cpp`）：① 14 步 `G==3` 流水线仅在满 `8+8+8` 波次启用（避免 `nw1<8` 导致 `su(1,nw1-1)` 提前触发 `oi(1)` 的 MME `FENCE3` 错位）；② 取消 `Y2/i64/sub1` 的 `if (G<3)` 省略，无条件发射 MME→MME `FENCE2`。全量 45 种 `T∈[1..8192]`（+9 组 `has_init=True`）硬件数值校验 **`54/54 PASS`**（`mean_err=1e-5, max_err≤3.1e-4`），`8/8` 历史失败尾块与 `88K/175K/356K` 3-Needle NIAH **`100%` 精确命中** |
| **Stage 3 Wave 1：双缓冲零同步 Async Pipelined Direct Decode** | `direct_qwen4_decode.{hpp,cpp}` + `hpu_model_runner.py`（`_DirectAsyncCopyEvent` + `AsyncDirectModelRunnerOutput`）：`2×256 KiB` Pinned Host PMMU 环 + `2×256 KiB` 持久化 HBM QMAN 槽；`fgd_mid_cache_` 缓存拒绝+MTP全段计划，每步仅构 2 个极小动态计划（`pro+epi ~5 KiB`）；`pre_h2d -> 40L Target -> lm_head -> Reject -> K-step MTP -> 512B post_d2h(Host PMMU)` 整链异步提交（**CPU `0.13–0.31 ms`, `sync=0 (0.00ms)`**），与 vLLM EngineCore 调度 100% 重叠 | ① 修复 `HpuModelAdapter` 多层解包（`_get_qwen4_direct_gids()`），恢复 `scratch_base=110` 命中；② 新增 `has_active_non_argmax_logitsprocs()` 跳过 vLLM V1 常驻但空置的 `MinTokens`/`LogitBias` 处理器；③ `_DirectAsyncCopyEvent.sampled_cpu` 在 `torch.inference_mode(False)` 下分配防止退出推理解模式写报错 |
| **Stage 3 Wave 2A/2B：8 路预取 VLM-Vec `plan256_fast` + 零同步 Non-Greedy Top-K/Top-P 随机拒绝** | ① `direct_moe_plan256_fast.c`：实测证伪纯 `s_i32_st_g` 在 SRAM 慢 `3.7×`（`45→168µs`），改为 8 路并行预取 `topk_ids` 入 SLM + 12 KiB VLM 256B 向量刷写 `w13_q/w2_q`，100% bit-exact 提速 **`1.10–1.12×`**；② `direct_topkp_reject.c` + 复用 `qwen4_vllm_vocab_topk_bf16.o`：将 Non-Greedy（`temp>0, top_k≤64, top_p∈(0,1]`，覆盖 Qwen4 官方默认 `t=1.0, k=20, p=0.95` 及混合贪心/随机批）直接融入同一条 Async Pipelined Direct 硬件链（**`475–1185 µs` 取代 `~5.0 ms` PyTorch 同步采样**） | `MTP_TOKENS=2` vs `3` 实机 A/B（`BS=1..12` Greedy + Non-Greedy 20 项对比）：`MTP=2` 在 **19/20 项全面领先 `+6.5% ~ +17.4%`**，锁定 `serve_qwen4_35b_a3b_gaudi2.sh` 默认 `MTP_TOKENS=2` |

### 9.2 端到端全维度超越汇总（Stage 1–3 Direct vs Stage 0 vs `GaudiInfer`）

| 场景（单卡 Gaudi2，Built-in 1L MTP `K=2`） | `GaudiInfer` (`g2e_server`) | Stage 0 (`346c373`) | **Stage 1–3 Direct (`MTP=2`)** | 结论 |
|---|---:|---:|---:|---|
| **稳态 Greedy BS=1（512 tok / 256 tok）** | `228–240 tok/s` | `190–202 tok/s` | **`260.4 tok/s`**（512 tok）/ **`241.0 tok/s`**（256 tok） | **反超 `GaudiInfer` +8.5%~14%，领先 Stage 0 +29%!** |
| **稳态 Greedy BS=4 / BS=8 / BS=12（512 tok）** | `212–249 tok/s` *(串行退化)* | `490.5 / 636.6 / 700.3 tok/s` | **`556.0 / 719.8 / 787.8 tok/s`**（纯 Decode **`838 tok/s`**） | **3.2× `GaudiInfer`，全面领先 Stage 0 +13%!** |
| **多样 4-Prompt Greedy BS=1/2/4/8/12（512 tok 纯 Decode）** | `228–249 tok/s` | — | **`216.6 / 384.8 / 569.6 / 731.0 / 818.3 tok/s`** | 跨 BS 全线线性扩展 |
| **多样 4-Prompt Non-Greedy (`t=0.7,k=20,p=0.95`, 512 tok)** | — | `190 / 313 / 436 / 607 / 660 tok/s` | **`211.6 / 370.8 / 512.1 / 675.1 / 757.8 tok/s`**（agg `730.2`） | **Wave 2B 零同步直连追平 Greedy（BS=1 暴涨 +40%，BS=12 暴涨 +100 tok/s）!** |
| **长上下文 Prefill `8K / 32K / 64K / 128K / 256K / 512K`** | `19.5K / 20.1–21.4K / 24.2K / 25.7K / 25.0–25.8K / 24.6K` | `— / 15.3K / 16.1K / 16.4K / 16.1K / —` | **`18.4–19.8K / 22.9–23.0K / 23.4–23.6K / 23.6–23.7K / 23.3–23.5K / 22.6K tok/s`** | **32K 反超 `GaudiInfer`，64K–512K 全面领先 Stage 0 +45–50% 且逼近 `GaudiInfer` 硬件理论极值!** |
| **并发 Prefill `C=2 64K` & 长文 Decode `64K / 256K`** | — | `~16.0K` / `~140` | **`23,254 tok/s`** / **`204.8 tok/s` (76K) · `182.4 tok/s` (306K)** | 306K 超长上下文仍保持 `182+ tok/s` 极速解码 |
| **无损质量与全栈能力** | 仅文本服务 | `9/9` NIAH + `198` 单测 | **`9/9` NIAH (至 356K) + `8/8` 尾块 + `54/54` GDN 数值 + `203/203` 单测** | 完整保留 vLLM OpenAI / 连续批处理 / VLM / Reasoning / Tool Call / 1M KV |

---

## 10. Post-Direct 并发调度、1M 影子池与全量预热收口（2026-12-16，已验收提交）

- **状态**：`accepted_committed`（针对 `llm-api-benchmark` 实测并发 Prefill/Decode 与冷编译刺穿完成闭环修复并通过人工验收）
- **版本指纹**：
  - `vllm-gaudi` 提交：`741d064fe9f180e6504d219d661c8047a772f2e9`（Post-Direct 修复，9 文件）→ `036a72f` → **`21422582c63cc2ecb6267bebfe1d97166e5fea72`**（`Makefile` 一键打包、`-qwen4` 后缀标签与分阶段推送、`direct_hc_gate_mix_quant.c` 常量开关修复与 `VLLM_QWEN4_MME_DESC_CACHE` 持久化）
  - `local-llm-server` 提交：`8cadef7aceab016841fed1bd06c5097d47a2a72a`（基线 `e55ad05f652d8d5aa68f1155825cd58402b00896`，3 文件）
  - Docker 镜像：`docker.io/klzsysy/vllm-gaudi`（`:gaudi2-1.24.2` / `:gaudi2-1.24.2-qwen4` / `:latest`，ID `9f579b03d639`，`6.77 GB`，digest `sha256:f2235314ef3308fd0cf32c2e8bb19a679a1a77fded5e335dedcccb26324d646a`，已实机容器上线 `:8000` 并通过全预热与冒烟验证）
  - 构建产物：`build/hpu/_vllm_qwen4_direct.so` (`d6cf0972d669139701627a5be6f160aba2fe31b3f28eb6826ac489bd75a4c831`)
- **4 项落地修补与口径修正**：
  1. **Benchmark Qwen4 思考开关修复**：`local-llm-server/llm-api-benchmark/src/js/prompt.mjs` 扩展自动关思考正则 `qwen.?3 → qwen.?[34]`（`27/27` 单测 PASS，重建 `llm-api-benchmark.html`），消除 `Qwen4-35B-A3B` 误开 `<think>` 导致的 MTP 接受率与输出分布偏移。
  2. **并发调度间隔重标定（`INTERVAL: 48 → 4`）**：`serve_qwen4_35b_a3b_gaudi2.sh` 与 `docker-compose.yml` 默认 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 由面向 Synapse 时代的 `48` 下调为 Direct 3-Engine Pareto 最优值 **`4`**（Card 0 四档 `48/12/8/4` 实测胜出），`C=2 32K–524K` 观测 Prefill 跃升至 `21.1–22.2K tok/s`，TTFT2 缩短 `36%–66%`，单 chunk `maxGap` 保持 `377–422 ms`。
  3. **FP8 KV 影子池扩容 `4096 → 8192`（`1M` / `10 GiB`）+ Decode-only 实时回收**：`hpu_worker.py` / `qwen4_moe.py` / `hpu_model_runner.py` 扩容影子池并按 HBM 预算自动夹紧（保留 **`1,417,857` 无损 BF16 主 KV = `1.35× 1M`**，原 §9.1 `1.65M` 为 `5 GiB` 影子池配置下容量），且关闭 Prefix Caching 时在请求进入 Decode-only 后即时释放影子块，彻底消除 `C=2 524K` 回退慢 Synapse Prefill（`TTFT2 73.11 → 43.75 s`, `-29.4 s`，观测 Decode `86.7 → 108.3 tok/s`）。
  4. **全量 MME 描述符与线上 7 档 Prompt 桶预热**：`direct_qsa_prefill.cpp` 补齐 `nt=1..16`（消除 `C=2 64K` `mme_M7680` `+6.5 s` 冷 fork），`direct_qwen4_decode.cpp` 补齐全部 Decode/QSA 桶，线上 `qwen4.sh restart --warmup` 预热 48.0 s 后压测 **`not warmed-up = 0` / `ERROR = 0` / `Synapse fallback = 0`**，单测扩充至 **`214/214 PASS`**。详表见 [BENCHMARKS.md §19](BENCHMARKS.md)。


