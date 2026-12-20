# 稀疏 MoE 路由与 Gaudi2 Safe FP8 实践指南

本文提炼单卡 Gaudi2 HL-225 上适配超大专家数 MoE（`E=256, K=8`）与 Gaudi2 E4M3 FP8 量化的实测规律、按 `T`（token 数）自适应路由策略、双精度按形状分流方法以及已证伪的量化/MoE 陷阱。ComfyUI 文本量化与原生 INT8 MME 阴性验证见 [TEXT_PRECISION.md](../../comfyui-hpu/optimization/TEXT_PRECISION.md)。

---

## 1. Gaudi2 Safe FP8 铁律与双精度按 `M` 分流

### 1.1 位编码与离线转换铁律
- **原生安全上限 `FP8_MAX = 224.0`**：Gaudi2 硬件 E4M3 最大有限值为 **`240`**（`0x78..0x7F` / `0xF8..0xFF` 为 NaN）。使用 **`torch.float8_e4m3fn`** 并按 **`224.0`** 截断缩放，使全部幅值字节严格 **`≤ 0x76`**，与 Habana `cast_to_fp8_v2` 逐字节一致（`cos=0.999331`）。
- **两大必炸禁区**：① **严禁使用 `e4m3fnuz` 位型**（出 NaN）；② **严禁将社区 OCP E4M3FN（`max=448`）权重按 raw `uint8` 直接拷入 HBM**（如绕过 `gaudi_weight_wrapper` 的自定义表，必炸 NaN）。
- **离线 FP32 直转**：优先从原版 BF16 经 **FP32 一次性直转** Gaudi2 Per-Channel E4M3（`examples/convert_qwen4_gaudi2_fp8.py`），避免 `BF16 → block-FP8 → dequant → channel-FP8` 双重舍入，并逐字节断言 `<= 0x76`；若在线加载开源 block-FP8 MoE，**必须开启 `VLLM_HPU_FORCE_CHANNEL_FP8=1`**，否则默认每步在线反量化 256 专家回 60 GiB BF16（直接 OOM 且慢 10×）。
- **分配时机铁律**：任何运行期生成的权重 FP8 副本（如 `prepare_qwen4_hc_weights` 的预填充副本）**必须在 `determine_available_memory()` 测算 KV 容量之前分配**，否则运行期悄悄挤占预留图缓冲触发 OOM。

### 1.2 Selective FP8 vs All-Main FP8（小 `M` 绝不盲目全量化）
在 PyTorch/Synapse 栈中，动态激活量化（`abs → amax → div → cast_to_fp8_v2`）每次增加 `~30–45 µs` 固定 TPC 开销：
- **小 `M` Decode 反噬**：`HC_down [1, 8192→256]` 量化后反慢 `2.07×`（80 次多 `3.6 ms`），全主干量化（All-Main FP8）在 `BS=1` 下反比 Selective FP8（`--scheme moe_lmhead`）**慢 `10–13 ms/步`**（`47.5` vs `57.2 tok/s`）。
- **仅在 Direct 三引擎下才适合全稠密 FP8**：因为 Direct 引擎将每行 FP8 量化直接融进上游 TPC 核的 VRF epilogue 写进 SRAM，消除了独立量化核启动开销，337 个稠密层才能 100% FP8 化。
- **Synapse 栈的最优解——按 `M` 双精度分流 + `[1]` 标量尺度**：
  - **常驻 FP8**：占权重 90% 的 **256E 路由 MoE**（省 `30 GiB` HBM、`T=8..20` 快 `1.55–1.78×`）与大词表 **`lm_head [M, 2048→248320]`**（快 `1.88×`）。
  - **按 `M` 分流（`T=1024` 拐点）**：`GDN in_proj_qkvz`（30L）与 `QSA qkv_proj`（10L）在 Decode（`T<1024`）保持 100% 无损 BF16，在 Prefill（`T≥1024`）切换仅占 `0.88 GiB` 的 FP8 副本。
  - **反直觉关键发现（标量 scale 完胜逐通道 scale）**：在 `GDN_qkvz` / `QSA_qkv` 上若用逐通道 `B_scale [N]`，Synapse 会额外插入独立 TPC 后缩放 pass 导致反慢 **`+0.8..+7.0 ms`**；改用 **`[1]` 标量尺度**后缩放直接内联进 MME 硬件，30L `GDN_qkvz` **`30.25 → 19.32 ms`（`1.57×`, `cos=0.999251`）**，10L `QSA_qkv` **`7.74 → 5.29 ms`（`1.46×`, `cos=0.999249`）**。
  - **外围小投影保持 BF16**：实测 `gdn_out / qsa_out / shared / router` 标量 FP8 净收益为 `-3.9..0.0 ms`，全部保持 BF16。

---

## 2. 大专家数 MoE（`E=256, K=8`）的幂律现实与多段自适应路由

### 2.1 真实路由的极端幂律偏斜（打破均匀假设）
在真实 `Qwen4-35B-A3B` 权重上实采 `T=8,192`（1,160 次前向）路由分布，发现真实文本并非均匀路由而是**极端幂律**：
- Layer 20 最热专家命中 `1,572–1,588` tokens（均值 `256` 的 **`6.2×`**）；深层 L12–L39 单专家最高命中 **`7,993–8,192` tokens（100% 块长！）**。
- 固定主池容量 `C=256` 的溢出中位数高达 **`57,214 / 65,536 = 87.3%`**（朴素定长 `C=384` 会静默丢弃 `11,052` 次分配）。
- **结论**：任何依赖均匀分布的定长静态池（2-Pass `C=256/320/384`）在真实大模型上都会失效；必须采用**数学无溢出结构**或**按真实专家计数动态切瓦片**。

### 2.2 全 `T` 区间自适应路由策略（无单一银弹）

| Token 区间 / 执行栈 | 典型场景 | 最优实现 | 实测优势与关键细节 |
|---|---|---|---|
| **Direct Decode (`T ≤ 36`)** | 线上主力 `BS=1..12` (`MTP K=2`) | **转置 `[E,K,N]` 24-TPC 外积 + `direct_moe_plan256_fast`** | 加载期原地 `uint8` 转置（0 稳态增耗）；`T*K≤24` 零 planner 直通，其余 8 路预取 SLM + 12 KiB VLM 256B 向量刷写去重，`SW_L0CS` 外积达 **`1.83–2.06 TB/s`** |
| **Direct Prefill (`T = 128..8192`)** | 线上主力长文 Prefill | **`5×EDMA` Rolling-SRAM（44 MiB）可变高分组 MME** | `5×EDMA` 零 TPC 消耗将活跃专家乒乓搬入 SRAM，`2×MME` 按 `16..256` 可变高精确计算（`<3%` 填充），彻底消灭 Synapse `index_select` `270 GiB`（`8.8×`）权重拷贝放大 |
| **Stage 0 回退：`T ≤ 128`** | 无 Direct 时的 Decode 与极短 Prompt | **转置外积 TPC-C `#24–#27`**（或旧流式 `#10/#11`） | 零拷贝免 `index_select`；相比旧行主序 TPC 再提速 `1.05–1.42×`（`T=36 -4.50 ms`），较 `HabanaOp` 快 `6.3–8.2×` |
| **Stage 0 回退：`128 < T ≤ 16384`** | 无 Direct 时的中/大块 Prefill | **零同步排序鸽巢 3D `fp8_gemm_v2`** | `sort(ids.int16)` + `searchsorted` + 鸽巢精确上界 $m_{\text{tiles}} = \lfloor(NK + E(S-1))/S\rfloor$（数学保证 0 溢出）+ `scatter_` 单遍逆序（`-3.8 ms`）+ `tile_sz=128, chunk=768`（免 `torch.cat` 省 `-23.5 ms`）；`T=512..2048` 比 `HabanaOp` 快 **`1.35–2.35×`** |
| **超大 `T` / 通用回退** | 通用 `vllm-gaudi` MoE | **`VllmMixtureOfExpertsOpFP8PerChannel`** | **必传 `total_experts=256`**（PR `#2063`）令固件跳过空专家；BF16 低 `BS` 用零拷贝 `F.linear` 替代 `bmm` 避免转置 `1.28 GiB/tok`（`1.458 → 0.054 ms/L`, **`27×`**） |

### 2.3 路由与投影微优化铁律
- **单调等价 `topk → softmax`**：当 `renormalize=True` 时，先对 256 专家做 `topk(8)` 再对 8 个 logit 做 FP32 `softmax`，宽度缩 `32×` 且逐位等价（`id_match=1.0, w_maxdiff=0.0`）。
- **零显存纵向融合须守 128 对齐**：`gate + shared_expert_gate + shared_expert.gate_up` 通过 `.weight.data` 视图重别名消除 82 次小 GEMM（0 字节额外 HBM）；但非 128 对齐拼接（如 `GDN qkvz+ba = 12352`）反慢 `0.98×`，应回退。

---

## 3. 已证伪的 MoE & FP8 淘汰路径

| 淘汰方案 | 实测现象 | 否决原因与重启条件 |
|---|---|---|
| **Synapse 下 All-Main FP8 / 外围投影标量 FP8** | BS=1 慢 `10–13 ms/步`；`gdn_out/qsa_out/shared/router` 净收益 `-3.9..0 ms` | 动态量化 TPC 抵消 MME 收益；仅在 Direct VRF 融合量化或静态 scale 下采用 |
| **`GDN/QSA` Prefill 逐通道 `B_scale [N]`** | 反慢 `+0.8..+7.0 ms` | 触发独立 TPC 后缩放 pass；改用 `[1]` 标量 scale 内联进 MME 净赚 `1.46–1.57×` |
| **原生 `hpu.mixture_of_experts.fp8_fused_weights_dynamic`** | 40L `T=8192` 耗时 `13.5 s`（慢 `123×`）且 `cos=0.9608` | 不适用于 256E Gaudi2；坚持 `VLLM_HPU_FORCE_CHANNEL_FP8=1` 或 Direct Rolling-SRAM |
| **2-Pass 静态主池（`C=256/320/384`）& 小瓦片鸽巢 MME（`T=3..36`）** | 真实溢出高达 `87.3%`；小瓦片 `index_select` 权重搬运 `17.6–32.5 ms` | 分别败于极端幂律与权重拷贝开销；仅当硬件支持无拷贝 grouped GEMM 时重测 |
| **零拷贝专家分组行主序 TPC MoE（`G_MAX=4`）& `w2` 4 行 MAC** | 偏斜反慢 `0.40–0.76×`；`w2` VRF 压力 `10.91 vs 10.68 ms` | 行主序内积受限于 VPU 洗牌，已由转置列主序 `[E,K,N]` 外积核彻底取代 |
| **MoE 权重标量 scale & `tile_sz=192/256` & `vllm_moe_bin_pack` 边界错位** | 标量 scale 仅省 `1.3 ms/40L`；`tile=192/256` 慢 `+18 ms`；旧 `bin_pack` 存在 worker 边界行错位 | 保持逐通道 `scale_inv` + `tile_sz=128, chunk=768` + 排序鸽巢或 Direct Rolling-SRAM |
