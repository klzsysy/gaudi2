# Gaudi2 TPC-C、Synapse RMW SRAM 与编译工程手册

本文沉淀在单卡 **Gaudi2 HL-225 / Habana 1.24.2** 上手写 **33 枚生产级 TPC-C 内核**、构建 **公开 Synapse C API RMW 片上 SRAM 流水** 以及调优 **PyTorch `torch.compile(backend="hpu_backend")`** 过程中经实机验证的硬规律、反直觉陷阱与外部源码参考。适合作为后续任何新模型优化的直接查表手册。

---

## 1. 生产 33 核 Gaudi2 TPC-C 算子库总览

构建入口：`ComfyUI-Gaudi` 的 `scripts/gaudi/build_qwen35_tpc.py`（由 `./init-hpu.sh` 编译为 `build/hpu/libcomfy_qwen35_tpc.so` 与 `comfy_qwen35_tpc_bridge.so`，`COMFY_HPU_DISABLE_QWEN35_TPC=1` 可整体无损回退）。源码位于 `comfy/text_encoders/hpu_qwen35_tpc/`。

### 1.1 Qwen3.5 9B PE + MTP 套件（13 核，提交 `ca0d82e0`）
| # | 内核源码 | 核心功能与工程技巧 | 实测耗时（真实 4096 时间线） |
|---:|---|---|---|
| 1 | `gdn_recurrence.c` | **4×16 打包 FP32 乒乓状态** + 合并 BF16 `in_proj_ab` 门控；1 周期 `v_f32_shuffle_b(128+0..7)` + 4 指令 `sum_4_groups` 消内循环归约；10 KiB VLM（对 FP64 `out_rrmse=1.77e-7`） | `~170 → 33.5–42.5 µs/L` |
| 2 | `gdn_conv_silu.c` | 延迟 conv 状态提交 + 4-tap 因果树卷积 + SiLU | `~25 → 4.3–6.6 µs/L` |
| 3 | `rmsnorm_quant.c` | 可选残差加（含 GDN3 层间 MLP 残差）+ RMSNorm + 可选 BF16 输出 + 每行动态 FP8 量化 | `~15–20 → 1.8–5.1 µs` |
| 4 | `gated_rmsnorm_quant.c` | 分头 FP32 RMSNorm × `SiLU(z)` → FP8（拆 `rsqrt`/`tanh` 循环，复用 `rsqrt(scale^2)`） | `21.3 → 6.3–8.2 µs` |
| 5 | `sig_mul_quant.c` | Attention `out * sigmoid(gate)` → FP8 | `12.3 → 3.0–4.7 µs` |
| 6–7 | `silu_mul_quant_s1.c` / `s2.c` | 24 核 1D 负载均衡两段 `SiLU(gate)*up` → FP8（256B 对齐 `cmax` 零伪共享） | `14.0 → 6.5–8.0 µs` (`M=8`) |
| 8 | `qk_norm_rope.c` | Q/Gate 拆分 + Q/K-RMSNorm + partial-RoPE64 预计算表 + `[1,H,rows,256]` 转置 | `32 → 1.8–2.2 µs` (`15–21×`) |
| 9 | `dual_rmsnorm_cat_quant.c` | MTP draft `cat(RMSNorm(emb), RMSNorm(hid))` → FP8（0 VLM 数组） | `~32 → 3.9–6.6 µs` |
| 10–12 | `topk_s1_bmax` / `s2_blocks` / `s3_extract.c` | 精确 3 段分块最大 Top-K + 融合 `presence/repetition_penalty` 与树祖先掩码 | `~280 → 100.7 µs` (verify) / `22.4 µs` (draft) |
| 13 | `sample_tree_accept.c` | 单核无分支向量化采样（`temp/min_p/top_p/softmax/CDF`）+ 树匹配 + 更新片上 `state_i32[19]` | `210 → 14.9 µs` (`14×`) |

### 1.2 MOSS FP8 DiT 套件（6 核，提交 `f0a3235c` / `05ec0344` / `0050e880`）
| # | 内核源码 | VLM / 关键设计 | 实测效果（42 层 1088×1936） |
|---:|---|---|---|
| 14 | `moss_situ_quant.c` | `≤16 KiB` VLM；`stride=1` 逐行网格消除 SRAM bundle 8/24 核空闲；3 阶切比雪夫零除法逼近 + `SW_CLIP_FP` | 42L `82.9 → 42.9 ms`（MME 外露 `62.9 → 21.2 ms`） |
| 15 | `moss_qkv_prep.c` | 24 核 1:1 映射 24 head；`mode=2` 恒定 `qk_dim=128`、省去 Q/K `SW_LINEAR`、256B 成对合并写置换 `V_fp8` | 42L `52.9 → 27.6 → 20.6 ms` |
| 16 | `moss_res_adaln_quant.c` | `12 KiB` VLM；融合 `x + res*gate` + FP32 RMSNorm + AdaLN + FP8 量化，BF16 `rstd` 乘 | 与 #17 联手将 `post_attn_ffn` 压降 `28.8%` |
| 17 | `moss_hnd_scale_quant.c` | `12 KiB` VLM；2 行批处理 `attn_out*scale + HND→NHD + FP8 quant`（用于无 `expmax` 路径） | 消除 `tpc_layout_cast`（`3.46 → 0.05 ms`） |
| 18 | `moss_expmax_fp8.c` | `16 KiB` VLM 0 spill；`u16` 饱和偏置减法 + 双行交错单次读 SRAM + 无分支尾掩码 + 通用 2-pass 回退 | 42L `176.7 → 107.5 ms`（MME 外露 `24.3 → 3.9 ms`） |
| 19 | `moss_hnd_scale_sum_quant.c` | `15 KiB` VLM；`4 head × 8 row` 打包 `mov_dg`/`mov_g` 降 `v_f32_div` 16×；`sum_in` 设 `allRequired=1` 保 `o_proj` SRAM 捆绑 | 42L `6.51 ms`（MME 外露仅 `1.94 ms`） |

### 1.3 Qwen-Image 2.1 BF16 DiT、Wan 2.2 VAE 与 Qwen FP8 DiT 套件（8 核，提交 `f4746b31` / `72ff96aa` / `6c980e93` / `72eef976`）
| # | 内核源码 | VLM / 关键设计 | 实测效果 |
|---:|---|---|---|
| 20 | `qwen_expmax_bf16.c` | **0 B VLM / 0 spill**；`inputsReusability=1` 原地 RMW（`ws=256B`）；2-pass 4-vec 展开 + 移位对称二次尾数修正 `sym4`（减法后乘 `185.0f` 避开 BF16 差值 ULP 灾难） | 2/3/4MP BF16 DiT `1.61–1.92×`，HBM 写 `-85.2%` |
| 21 | `vae_rmsnorm_silu_bf16.c` | **0 B VLM / 0 spill**；融合通道优先 `RMS_norm (+ SiLU)` + 无拷贝条带偏移切片；0-LUT `rsqrt_quake_f32 + 2×NR` + 全 FP32 `v_tanh_fast_f32` | 消除 `strided_view`，FP32 PSNR `55.15 → 57.63 dB` |
| 22 | `vae_dupup2d_add_bf16.c` | **0 B VLM / 0 spill**；`SW_UNPACK` + `lo \| (lo<<16)` 3 指令 2× 最近邻上采样 + 通道选择 + 非原地残差加 | `DupUp3D+add` `587 → 4.10 ms`（`143×`），省 `1.2–2.4 GB` 临时缓冲 |
| 23 | `qwen_expmax_fp8.c` | **0-LUT 自动解锁 27 KiB VLM**（`row_vlm[108]`，0 spill，无 `-vlm`），单次读覆至 `k_pad ≤ 14336`；12 指令直接 `u8` FP8 位编码（安全偏置保 `≤119=240.0` 零 NaN）+ 对精确量化 `P` 求和 + `256` 对齐 `tail_256` | `tpc_softmax` MME 外露 `-89.2%..-97.0%`，3MP 并入 1 块、5MP 缩为 2 块，PSNR 反升 `+1.26 dB` |
| 24 | `qwen_qk_rope_fp8.c` | 0 spill；24 核均衡 `32×3=96` 连续头块（4 整波）、2 行交错 4 链 ILP 掩盖 `rsqrt`；融合 Q/K RMSNorm + 交错 RoPE + prefix K 拼接 + pad + HND | 32 层 `qk` 准备降至 `1.102 ms/L` |
| 25 | `qwen_v_quant_fp8.c` | **0 B VLM**，`96` 头块；融合 prefix V + target V 拼接 + pad + 逐 head 动态 FP8 量化（256 行 `all_lanes` 成对写入） | 32 层总计仅 `2.82–3.25 ms` |
| 26 | `qwen_hnd_scale_sum_quant.c` | `12 KiB` VLM，32 heads；8× 批量 FP32 `v_scale/sum_in` + `HND→NHD` + 逐行动态 FP8 量化 | 32 层 `8.77 ms`（MME 外露仅 `2.27 ms`） |
| 27 | `qwen_res_adaln_quant.c` | `8 KiB` VLM，1-pass `sum+sumsq`；融合可选门控残差 + FP32 LN + AdaLN + 逐行动态 FP8 量化 | 32 层 `23.7 ms`（MME 外露仅 `9.36 ms`） |

### 1.4 Qwen3-VL 8B 解码套件（2 新增核 + `rmsnorm_quant` 扩展，提交 `11dcfcc6`）
| # | 内核源码 | VLM / 关键设计 | 实测效果（36 层 Qwen3-VL-8B 解码） |
|---:|---|---|---|
| 28 | `qwen3vl_qk_norm_rope.c` | **0 B VLM / 0 spill**；40 heads（32Q+8K）并行，融合 FP32 Q/K RMSNorm + full-128 split-half RoPE（`pos_i32` 查表）+ `[1,H,rows,128]` 转置 | FP8 & BF16 均省 **`-0.37 ms/tok`** |
| 29 | `qwen3vl_sample_step.c` | **0 B VLM / 0 spill**；单核无分支 `temp/min_p/top_p/softmax/CDF` 采样 + `pos_i32 + 1`（复用 `topk` 三段核） | FP8 & BF16 均省 **`-0.13 ms/tok`** |
| *(3 扩展)* | `rmsnorm_quant.c` (`store_norm=2`) | 纯 BF16 融合残差+RMSNorm（跳过 FP8 量化）且 `!add_one` 路径全 FP32 乘权重对齐 `F.rms_norm` | FP8 省 **`-0.99 ms/tok`**，BF16 省 **`-0.43 ms/tok`** |

> **反例归档**：`qwen3vl_gqa_decode_s1/s2`（纯 TPC 向量 Online Flash-Decode）在 `pos=2778` 时陷入 TPC 向量算力瓶颈（反比 MME `FusedSDPA` 慢 **`+3.6 ms/tok`**），改用“按需连续增长分桶 KV + 步级共享 `attn_mask` + MME `FusedSDPA("fp32")`”后全面胜出并删除该两核；`silu_mul_quant` 在 Qwen3-VL `M=1` 解码同样破坏 Synapse MME↔TPC SRAM 捆绑（慢 `+0.11..+0.19 ms/tok`），默认关闭。

### 1.5 Krea2 FP8 DiT 套件（4 新增核，待验收）
| # | 内核源码 | VLM / 关键设计 | 实测效果（28 层 `redcraftKrea2RedMix3.0`） |
|---:|---|---|---|
| 30 | `krea2_res_adaln_quant.c` | **48 KiB 0-LUT 自动 80 KiB VLM**（`st_l_v=9, ld_l_v=10`）；融合可选跨块延迟残差 `x + res*gate` + FP32 RMSNorm + AdaLN + 逐行动态 FP8 量化 | 丢弃慢 `+20.89 / +28.51 ms`（1MP/2MP），`94.3%` 与 MME 重叠 |
| 31 | `krea2_gqa_qk_rope_fp8.c` | **0 B VLM / 0 spill**（`lookup=12`）；行优先每行加载 `pe_cs[r]` 1 次 + 硬件 LUT `rsqrt_f32` + 行映射 `TensorAccessPattern` | `1.065/1.841 → 0.741/1.217 ms`，边缘 `rrmse <= 1.3e-5`，联合 `hg` 省 `5.83/7.87 ms` |
| 32 | `krea2_gqa_v_quant_fp8.c` | **0 B VLM / 0 spill**（`lookup=0`）；`_V_QUANT_CHUNKS=8`，256-pad + 逐 KV 头 FP8 量化直写成对 256 行 `all_lanes` | `L=8658` `0.264→0.220 ms`，100% 逐位一致（`max_u8_diff=0`） |
| 33 | `krea2_hnd_gate_quant_fp8.c` | **15 KiB VLM + 3 槽 `0x3c00..0x3e00`（`≤ 16 KiB`）**（`lookup=18`）；硬件 `tanh_bf16` + SLM `vs_slm[48]` + 8 行向量化 `eff_vlm` 除法，`sum_in` 设 `allRequired=1` 保 `attn.wo` SRAM 捆绑 | `0.934/1.319 → 0.515/0.729 ms`（快于 `PT_compile` `18.5%/25.2%`），`70.5%` 与 `attn.wo` 重叠，极端门控 `rrmse=0.017–0.019` |

> **反例归档**：`krea2_expmax_f32_fp8.c`（0-VLM 双遍读 FP32 scores 用于 Krea2 `b=0/26` 极端 QK-norm 块）迫使 `tile` 减半（`768→408` @ 1MP、`480→240` @ 2MP），实模反慢 **`+32.1 ms/step`（1MP）/ `+93.7 ms/step`（2MP）**，已彻底删除。

---

## 2. Gaudi2 TPC-C 开发硬规律（实机验证）

1. **0-LUT 自动解锁 80 KiB VLM（绝不要传 `-vlm 80`）**：
   - Gaudi2 每核 80 KiB VLM 中，高 64 KiB 仅在核内调用 VPU 特殊函数查表指令（LUT，如 `1.0f/v`、`v_f32_rcp`、`v_f32_rsqrt`、`v_tanh_fast_f32`）时被占用。
   - **铁律**：含 LUT 指令的核必须将 VLM 控制在 `≤ 16 KiB`（超限报 `Detect Small VLM size usage`，强加 `-vlm 80` 会在 Synapse 运行期触发硬件 DFA **`synStatus 31`**）；若核内实现 **0 VPU LUT**，直接用 `tpc-clang -march=gaudi2 -O2`（**不传 `-vlm`**）即可自动开放最高 80 KiB 栈本地 VLM，实测 27 KiB `qwen_expmax_fp8.c` 零溢出、零 `synStatus 31`。
2. **必须用汇编 `tpc-clang -S` 核查 VRF Spill**：
   - 核查 `st_l_v` / `ld_l_v` 计数；无意图缓存的 0-VLM 核应严格做到 `st_l_v=0, ld_l_v=0`。若向量寄存器溢写到 VLM（如 `qwen_expmax_bf16` 单次读版 38 次 spill），4MP 实测反比 0-VLM 2-pass 慢 **+46%**。
3. **精度与特殊函数选型**：
   - `tanh` 必须用全 FP32 `v_tanh_fast_f32`（`tanh_bf16` 虽快 5 ms 但使 VAE PSNR 暴跌 **`-15.0 dB`**）；同核内若既需 `rsqrt` 又需 `tanh`，用 0-LUT `rsqrt_quake_f32 + 2×NR` 消除与 `tanh` 的 LUT 硬件缓存竞争。
   - 除法极慢：用 `mov_dg`/`mov_g` 跨 head/row 批量打包（`moss_hnd_scale_sum_quant` 降除 16×）或用 3 阶切比雪夫多项式零除法逼近（`moss_situ_quant` 提速 `1.93×` 且精度更优）。
   - 直接 FP8 E4M3 位编码（`v_convert_bf16_to_u8_all_b`）必须加严格安全偏置确保 `u8 ≤ 119 (0x77 = 240.0)`，永不触及 `120 (0x78 = NaN)`。
4. **负载切分与 Synapse SRAM Bundler 协同**：
   - 索引空间不要用过粗的分块（如 64 行块）——Synapse `bundle_4` 切片后若只剩 16 块会导致 **8/24 个 TPC 核彻底空闲**；改逐行 `stride=1` 立即满载 24 核。
   - 保持辅助标量输入 `allRequired=1`（如 `moss_hnd_scale_sum_quant` 的 `sum_in`）才能保留 Synapse 与下游 MME（`o_proj`）的片上 SRAM 捆绑。
   - 多头核优先按 `H × k = 24 的倍数`（如 24 或 96 块）连续切分，避免行并行造成的 32-way 跨步 HBM 写抖动；单行分块易被 40-cycle `rsqrt` 拖慢，用 2 行交错 4 链 ILP 掩盖。
5. **什么时候绝对不要写自定义 TPC-C**：
   - **任何已被 Synapse GC 与相邻 MME 捆绑在 SRAM 内的 PyTorch 算子都不要轻易替换**！反例：`qwen_swiglu_quant` / `silu_deq_24k`（独立快 `-16.6 ms`，但编译态 `post1` 破坏 `gate_up` SRAM 捆绑迫使 400–800 MiB `gu` 写回 HBM，反而慢 **`+11..+45 ms`**）、`moss_adaln_quant`（慢 `+7.8 ms`）、`hnd_merge2`（慢 `+15.2 ms`）。
6. **ABI 与构建规范**：
   - C++ 扩展必须链接 eager 的 `libhabana_pytorch2_plugin.so`（误链 lazy 插件会重复注册），遵循 `hpu_custom_op_pt2.h`、`custom_op` 命名空间与 fake/meta shape inference。
   - 接在 HPU `Conv2d` 后的自定义 TPC 核，Python 包装器需通过零拷贝 3D 视图 `reshape(b, c, h*w).view(b, c, h, w)` 剥离 4D `WHCN` 内部布局元数据，否则编译报错。
   - **跨项目新增 TPC-C 与 Direct 经验（vLLM 27 核 Stage 0 + 64 核 Direct 套件）**：`PT_HPU_RECIPE_CACHE_CONFIG` 持久化缓存需用单文件 `dlopen` 代理 `.so` + FNV-1a `GetLibVersion()`；慎用 `v_i32_st_tnsr_sqz`（存在跨迭代 FIFO 偏移与 RAW 冒险，改用 24 核分片 + SLM 或 1D 连续流 + 2 阶段同步拆核）；`torch.cumsum(int32)` 默认升 `int64` 须显式 `dtype=torch.int32`；避开 `SW_LINEAR` 34 周期转换宏与标量写穿 SRAM；详见 [vllm-hpu/optimization/KERNEL_AND_DIRECT.md](../../vllm-hpu/optimization/KERNEL_AND_DIRECT.md)。

---

## 3. Synapse 公开 C API 与 RMW 片上 SRAM 铁律

通过公开 `/usr/lib/habanalabs/libSynapse.so` 直接在 PyTorch 默认 `_compute_stream()` 异步提交 `synLaunch`（调用前 `join_pending_pipeline_threads()`），无需私有 SCAL 流即可实现 100% `scores` 驻留片上 SRAM：

| 铁律 | 实机验证结论与代价 |
|---|---|
| **单图 RMW 总量硬上限 `16 MiB`** | `DEVICE_ATTRIBUTE_MAX_RMW_SIZE = 16 MiB`；超限触发 `synStatus 26`。 |
| **禁止拆分为 2 个独立 RMW Section** | Synapse 会在不同 RMW Section 间插入全卡硬件屏障，MME∩TPC 重叠坍塌（`4.3 → 7.5 ms/L`）；双槽位 `S` 必须放入**单个 `rmw_s ≤ 16 MiB`**。 |
| **FP8 `P` 放 4 槽非 RMW `p_secs`，勿硬塞 `rmw_s`** | 16 MiB 内同放 `S+P` 迫使 `tile` 缩至 `192–288`、K/V 重读增 `1.5–1.6×`（慢 `+23..+50 ms`）；`S` 驻单 `rmw_s` + `P` 走 4 槽非 RMW `p_secs`（`ws ≈ 15.94 MiB`）使 Attention 内 MME 活跃度高达 **`97.7%`**。纯 BF16 可用 `inputsReusability=1` 原地复用 `rmw_s`（`ws = 256 B`，但对 FP8 会触发 `1.95 ms` EDMA 保护拷贝）。 |
| **4-Persistent 基地址 + Logical `split/concat`** | 绝不把 32 heads × tiles 平铺为上千 persistent binding（引发 `synStatus 30` 或 `262 s` 编译爆炸）；每 Head-Group 仅声明 4 个 persistent 基地址，图内逻辑 `split/concat` 零拷贝折叠。 |
| **防编译悬崖：`group_heads ∈ {1, 2, 4}`** | 大分辨率下 `gh=4/8` 导致 Synapse 编译呈二次方爆炸（4MP `g8` `282 s`、5MP `g4` `128 s`）；按分辨率降档至 `gh=4/2/1` 且用多块 K 零拷贝分块（`B_k=1/2/3`）可将任意分辨率冷编译锁在 `< 2.5 s`。 |
| **必须配 `_InflightTracker(max_inflight=2)`** | Raw `synLaunch` 绕过 `HPUCachingAllocator` 生命周期跟踪，CPU 领先派发会导致 `qh/kh/vh` 提前回收触发间歇性全黑 NaN；用原生 `synEvent` 限制 `max_inflight=2` 并在 `synchronize`/`soft_empty_cache` 调 `release_inflight()` 彻底根治（47/47 零 NaN，比 `inflight=4` 更快且省 490 MB）。 |
| **直接 SCAL/QMAN 路线教训** | 虽然 32-head 原型核心跑到 `6.63 ms`，但因每层依赖 `gates.cpu().tolist()` + 双重 `torch.hpu.synchronize()` 击碎异步流水且静态物理地址需 staging 拷贝，端到端反慢至 `11.6–14.0 s`。 |

---

## 4. PyTorch HPU `torch.compile` / Dynamo 实战经验

- **模块化小图胜过 32 层单片大图**：Habana 1.24.2 在 32 层单片 MTP 图上出现严重调度退化（单 verify `34.4 ms`、编译 `74 s`、换容量重编译 `8.3 s`）；拆为 6 个原始张量元组复用图（`8×gdn3 + 8×attn + ...`）后提速 `3.09×`、编译快 `20×`。
- **消除动态容量 55 s 冷编译与 `batch_as_strided`**：仅对 KV 容量维做 `torch._dynamo.mark_dynamic(t, 2)` 不够，普通 `.clone()` 仍保留 singleton 维步长（如 `883072 → 883328`）触发 guard 失配；必须对 RoPE 切片使用 **`clone(memory_format=torch.contiguous_format)`**。此外在 `@torch._dynamo.disable` 边界前不要残留视图 `reshape/transpose`（避免生成仅含视图的碎片 FX 子图触发 `hpu::batch_as_strided`）。
- **编译图 FP8 行量化逐位对齐技巧**：HPU 后端会把编译图内标量 `amax / 240.0` 优化为常量倒数乘法，导致行尺度与 eager 差 `1.49e-8`；改为传入**设备端 FP32 张量除数**后，32,640 个 BF16 位型全部与 eager 逐位一致。
- **零 Graph Break 与算术边界**：
  - 上游 `comfy.ops.linear_input_act` 在 layout 返回 `NotImplemented` 时会打碎编译图（MOSS 曾因此产生 5 处 graph break、触发正条件 `ffn_up_gate` 异常溢写 `+22.3 GB`）。
  - 动态 padding 严禁使用 `%`（触发 SymEngine `Mod` 求值失败），改用整除 `floor division` 可让 13 种长序列共享 2 份动态图。
  - 短步 RoPE 保留 `torch.addcmul` 舍入需配 `decomposition_mode=none`；但整步大图开 `decomposition_mode=none` 会触发 `aten::split_with_sizes` 未注册错误。
  - 多层连续提交即使拆开 FFN 也会因主机超前堆积在途临时张量（曾致 `MaxInUse` 涨 `11 GiB`），以 2-block `Event` 窗口限流可立降 `16 GiB` 且零耗时损失。
  - FX 分区器在大图展开时可达集合引发 63 GB RSS，改用 bitset 表示可验证等价且极大压缩内存。

---

## 5. 官方算子边界与外部参考源码快照

外部源码审计固定 commit 与完整文件哈希见 [kernel-audit-2026-11-10/sources.json](../kernel-audit-2026-11-10/sources.json)、[jchen-sources.json](../kernel-audit-2026-11-10/jchen-sources.json) 与 [qwen-d1-external-2026-11-17.json](../evidence/qwen-d1-external-2026-11-17.json)。

### 5.1 官方 Bridge `27eccbcf`（v1.24.2）算子实测边界
| 算子入口 | 实测能力与边界 |
|---|---|
| `fp8_gemm_v2` / `cast_to_fp8_v2` | 生产主力；支持 A/B scales、transpose、bias；4096³ E4M3 达 `525.9 TF/s`（BF16 `275.8 TF/s`），大模型大矩阵实测达 `806–856 TF/s`；**不支持 FP16 cast**；动态行 scale + per-channel 权 scale 组合触发 `synStatus 26`。 |
| `torch._scaled_mm` | bridge 有注册，本机旧配置报 `synStatus 26`，统一使用 `fp8_gemm_v2`。 |
| `FusedSDPA` (`sdpa_recomp_fwd`) | 支持 BF16 QKV + FP32/default/fast softmax；`requires_backward=True` 会关闭 inference 标记阻断 Flash Slicing；`valid_seq_len` 与单 token 历史访问组合存在 ~100% 数值错误（禁用）。 |
| `softmax_fp8` / `softmax_fwd_hf8` | `SOFTMAX_HF8_1B` 非 128 对齐存在性能悬崖；`FUSED_ADD` 模式忽略 `-inf` 掩码导致零键产生 `exp(0)=1` 误差；`1C` 模式可返回 `max/inv`（原始 `inv` 含 1/128 因子）。 |
| 原生 causal conv | 正确 ABI 为 BLC 输入、BKC 状态、KC 权重；融合 SiLU 省去中间 BF16 舍入带来 `0.29%` 差异。 |
| INT8 `mm` / `_int_mm` | 本机 HAL `0x7906` 不支持 INT8 MME，`_int_mm` 触发 CPU fallback。 |

### 5.2 外部工程参考快照
| 项目与固定 Commit | 可复用线索 | 移植边界 |
|---|---|---|
| **vllm-gaudi** `57cec1ec` | `apply_fp8_linear_hpu` 权重准备/scale/bias 契约；确认 W8A8 INT8 转 BF16、GPTQ 先解 uint4 | 需适配 ComfyUI layer contract |
| **INC** `8667aadc` | HPU cast/matmul/softmax wrappers 与校准流程 | 按具体 wrapper 核对硬件支持 |
| **1Cat-vLLM-Gaudi** `e2266e0` | 连续 BHND diffusion attention、TPC-C 动态 FP8 量化（限连续 2D、行≤32、列≤16384） | 需对齐本机 bridge ABI 与 shape 门控 |
| **JChen** `6da6fb16` / `72fafcf2` | 非 128 对齐 KV 拆分 + 统计量合并（已吸收至 D1）、TPC-C 量化/GDN 参考、H3 直接 MME/TPC SCAL 流水 | 原版绑 SDK 1.24.1 / seq 37750 且单进程独占；本机 1.24.2 实证公开 Synapse RMW 更稳健 |
| **Habana_Custom_Kernel** `06e73bba` | Gaudi2 TPC-C 基础算子、LUT 与 host glue 模板 | 无通用 INT8/FP8 GEMM |
| **bitsandbytes** `a616886c` / **comfy-kitchen** `7d6a22ae` | HPU NF4 dequant；Kitchen eager 注册但 INT8/W4A8 先解码或 fallback | 无原生 HPU INT8 Linear |
