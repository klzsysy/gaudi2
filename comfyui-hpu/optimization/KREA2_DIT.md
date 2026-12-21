# Krea2（`redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI`）DiT 优化计划与基准记录

面向单卡 **Intel Gaudi2 HL-225**（Habana 1.24.2、PyTorch `2.13.0a0+git2469d18`、eager `PT_HPU_LAZY_MODE=0`）的 Krea2 Single-Stream MMDiT（`redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI.safetensors`）性能剖析与六阶段优化计划。通用硬件规范见 [gaudi2-hardware.md](../../gaudi2-hardware.md)，测量与交付口径见 [MEASUREMENT.md](MEASUREMENT.md)，TPC-C 与 Synapse RMW 铁律见 [GAUDI2_KERNEL_PLAYBOOK.md](GAUDI2_KERNEL_PLAYBOOK.md)。

---

## 1. 服务器最后一次工作流画像（基线 `11dcfcc6`，2026-12-20）

| 项目 | 配置与实测数据 |
|---|---|
| **工作流 ID / 采样参数** | `prompt_id = 45b8c4c6` · `KSampler`: `steps=8, cfg=1.0, sampler=euler, scheduler=simple, denoise=1.0, seed=885409751504024` |
| **UNet (DiT)** | `krea2/redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI.safetensors`（`13.142 GB`，942 张量） |
| **DiT 架构规格** | `SingleStreamDiT`：**28 层** `SingleStreamBlock`（`dim=6144`, `mlp=16384`, **48Q / 12KV × 128 的 4:1 GQA**, Sigmoid 输出门控 `out * sigmoid(gate)`, 零中心 `(1+scale)` RMSNorm `eps=1e-5`, 3 轴 Pairwise RoPE）+ **4 层** `TextFusionTransformer`（`dim=2560`, `mlp=6912`, 20H） |
| **FP8 量化布局** | 256 个 E4M3FN 权重：**160 个** `full_precision_matrix_mult=false`（`wq/wk/wv/mlp.gate/mlp.up`），**96 个** `full_precision_matrix_mult=true`（28+4 块的 `attn.gate/attn.wo/mlp.down`，共 `4.93B` 参数） |
| **CLIP / Prompt 扩写** | `qwen3vl_4b_fp8_scaled.safetensors`（`5.242 GB`，252 层全 `full_precision_matrix_mult=false`）：`TextGenerate` 已命中 `hpu_qwen3vl.py` 达 `~231 tok/s`；`CLIPTextEncode`（838 tok，有效 `txtlen=804`）实测 `0.374 s` |
| **VAE** | `qwen_image_vae.safetensors`（`0.254 GB`，Wan 2.1 BF16 VAE，已接入 `vae_rmsnorm_silu_bf16`）；`VAEDecode + SaveImage` 合计 `~0.63 s` |
| **分辨率与序列长度** | 末次 `1.0 MP 9:16`（`768×1368` → `img_tokens=4,128` + `txtlen=804` → **`L=4,932`**）；历史同工作流 `2.0 MP 3:4`（`1224×1632` → **`L=8,658`**） |
| **线上 8189 基线耗时** | **1MP 热态 `45.43 s`**（DiT 8 步 `44.8 s = 98.6%`，`5.60 s/it`），切模型冷加载 `+13.80 s`（`59.23 s`）；**2MP 热态 `57.31 s`**（DiT `56.24 s`，`7.03 s/it`），含未缓存扩写 `61.40 s` |

> 同工作流下，INT8 模型 `redcraft23INT8INT4FP8_30Krea2` 实测 `1.50 s/it`（整图 `15.5–17.3 s`），而理论算力高一倍的 FP8 模型 `redcraftKrea2RedMix3.0-fp8-scaled-ComfyUI` 与 `krea2_turbo_fp8_scaled` 反慢 **`3.7×`**（`5.60 s/it`）。

---

## 2. 逐算子瓶颈剖析与硬件屋顶线（空闲卡 `accel0` 实测）

### 2.1 单步基线耗时分解（1MP `L=4,932`，`warm = 5,569 ms`）

| 模块 / 算子 | 单层耗时 | ×28 层 / 单步 | 占比 | 根因 |
|---|---:|---:|---:|---|
| `mlp.down` (`full_precision_mm=true`) | `90.00 ms` | `2,520.0 ms` | **45.2%** | `comfy/ops.py` 排除出 `HPUFP8E4M3Layout`，每步触发 `TensorCoreFP8E4M3Layout.dequantize` CPU 新建 256 项 LUT + H2D + `uint8→int64`（单层 `805 MB`）随机查表反量化 |
| `attn.wo` (`full_precision_mm=true`) | `34.42 ms` | `963.9 ms` | **17.3%** | 同上（比原生 FP8 GEMM 慢 `42×`） |
| `attn.gate` (`full_precision_mm=true`) | `34.12 ms` | `955.4 ms` | **17.2%** | 同上（比原生 FP8 GEMM 慢 `42×`） |
| `txtfusion`（4 层，12 个 LUT 层） | — | `134.5 ms` | **2.4%** | 同上，且 8 步内重复计算 8 次常量 `context` |
| Eager `SDPA`（48H 复制 KV） | `17.84 ms` | `499.4 ms` | **9.0%** | `repeat_interleave(4)` 膨胀 4× + 未编译 SDPA 导致 scores（`2.33 GB/L`）全量落盘 DRAM |
| Eager `qknorm + apply_rope` | `12.51 ms` | `350.3 ms` | **6.3%** | 未编译 `F.rms_norm(x.float())` + `ck.apply_rope`；`pe_embedder` 每步 CPU FP64 重算 |
| Eager `wq/wk/wv/mlp.gate/mlp.up` | `11.31 ms` | `316.6 ms` | **5.7%** | 未编译且重复动态量化激活 2–4 次，eager 下 MME 尾波折损 |
| Eager `mod/norm/silu_mul/sig_gate/rep_kv` | `6.91 ms` | `193.2 ms` | **3.5%** | 碎片 TPC 算子与多余 HBM 往返 |

### 2.2 96 个 `full_precision_matrix_mult=true` 层原生逐行 FP8 可行性

CUDA 端 `TensorCoreFP8E4M3Layout` 采用 per-tensor 激活缩放且易受单一异常 token（本模型实测峰均比最高 `107.8×`）影响。Gaudi2 `hpu_fp8_linear` 采用 **逐行（per-token）动态缩放 + FP32 累加**：

- 逐层真实激活 RRMSE（Blocks 0/7/14/21/27）：`attn.gate` `0.57%–1.51%`，`attn.wo` `0.95%–2.20%`，`mlp.down` `0.75%–2.24%`；
- **全 28 层单步输出 vs BF16 `full_precision_mm` 参考**：**`RRMSE = 2.527%`，`cos = 0.999683`**（优于已验收 MOSS V5.5 FP8 `6.463% / 0.99783` 与 Qwen-Image 2.1 FP8 `5.70%`）；
- 仅此一项在未编译、未改 Attention 下即由 `5,569 ms → 1,247 ms`（**`4.46×`**）。

### 2.3 编译态 FP8 MME 吞吐与 GQA Attention 屋顶线

| 子图（`torch.compile(hpu_backend)`） | 1MP (`M=4932`) | 2MP (`M=8658`) | 结论 |
|---|---:|---:|---|
| `QKVG` 四投影共享量化 (`wq/wk/wv/gate`) | `1.25 ms` (`742 TF/s`, `85.8%`) | `2.14 ms` (`763 TF/s`, `88.2%`) | 较基线 `38.4 ms` 快 `30.7×` |
| `MLP_sep` (`gate+up + F.silu*u + quant + down`) | `3.84 ms` (`776 TF/s`, `89.7%`) | `6.43 ms` (`813 TF/s`, `94.0%`; `M=8704` `817.4 TF/s = 94.5%`) | 快于拼接 `MLP_fgu`，证实 Synapse 已将 PyTorch SwiGLU+quant 与 MME SRAM 捆绑（**严禁手写 TPC 破坏捆绑**） |
| `FusedSDPA` 原生 4:1 GQA (`48Q/12KV`) | `8.30 / 6.07 ms` (`None/fast`) | `24.82 / 24.12 ms` | 相对 `repeat_interleave(4)` 最大差 `0.0`，但 2MP scores 仍落 DRAM |
| 现有 `rmw_qwen_fp8_expmax` (48H 复制 KV) | `3.46 ms` (`×28 = 97 ms`) | `8.67 ms` (`×28 = 243 ms`) | 未做 GQA 去重已快 `5.15×–6.3×` |

### 2.4 四维 Roofline 硬件利用率目标（遵循 [MEASUREMENT.md](MEASUREMENT.md)）

Gaudi2 Ridge Point 为 `865 TF/s ÷ 2.45 TB/s = 353 FLOP/Byte`。禁止制造无效流量刷高带宽占比，按算子类型分别逼近物理边界：

1. **FP8 计算密集段（主干 Linear，占总 FLOPs `87.7%@1MP / 80.3%@2MP`）**：活跃期 FP8 MME 算力 **`≥92%–95%`**（`800–825+ TF/s`），整步 MME 时间线活跃占空比目标 **`≥88%–92%`**（Phase 4）。
2. **访存密集段（TPC 融合核、Attention KV 流、`qwen3vl_4b` 解码）**：削减 **`>85%`** 无效 HBM 流量（消除 `~162 GB/步` LUT 反量化 + `~62–220 GB/步` DRAM scores + `4×` 冗余 GQA KV），在剩余有效访存算子与文本解码上逼近本机可持续带宽上限（`2.15–2.23 TB/s`）的 **`≥90%`**。

---

## 3. 六阶段实施路线图（目标 `10×+` 加速）

| 阶段 | 核心工程措施 | 1MP DiT 8步 (目标) | 1MP 8189 热态 (加速比) | 2MP DiT 8步 (加速比) | 关键门槛 |
|---|---|---:|---:|---:|---|
| **基线 (`11dcfcc6`)** | Eager + 96 层 `int64` LUT + Eager SDPA | `44.80 s` | `45.43 s` (`1.0×`) | `56.24 s` (`1.0×`) | 复现 `<2%` 偏差 |
| **Phase 0** | 固化 API 工作流、缓存 `cond_real.pt`、`krea2_fp8_audit.py`（BMON + 时间线 + 参考 PNG） | `44.80 s` | `45.43 s` | `56.24 s` | 建立 8 步配对画质基准 |
| **Phase 1** | ① 256B `uint8` 查表安全缩放（NumPy CPU 零 `int64` 扩张）覆盖全部 `float8_e4m3fn` 层（包括 `full_precision_mm=true`）；② `_TensorCoreFP8LayoutBase.dequantize` 缓存 LUT + `int32` 索引；③ Krea2 逐行动态 FP8 策略（含 `COMFY_HPU_KREA2_STRICT_FP_MM=1` / `COMFY_HPU_DISABLE_KREA2_OPT=1` 回退开关） | `~9.8 s` | `~10.4 s` (`4.4×`) | `~17.5 s` (`3.2×`) | 8 步 VAE RGB **`PSNR ≥ 30 dB`**，冷加载 `14s → <4s` |
| **Phase 2** | ① `preprocess_text` + `extra_conds` 缓存 `txtfusion+txtmlp` 及 RoPE `cos/sin` 表；② Krea2 块级两段静态编译（`pre`/`post`，0 Graph Breaks，共享量化 + 保留 PyTorch SwiGLU SRAM 捆绑 + 2-block `Event` 限流）；③ 原生 4:1 GQA `FusedSDPA` + 原生 Pairwise RoPE；④ `txtfusion` FP8 加速 | `~3.7–4.2 s` | `~4.4–4.9 s` (`9.3–10.3×`) | `~10.5–11.5 s` (`4.9–5.4×`) | Linear `≥775/810 TF/s`、`graph_breaks == 0`、`PSNR ≥ 30 dB` |
| **Phase 3** | 原生 4:1 GQA 多块 K RMW FP8 SRAM Attention（复用 27 KiB 0-LUT `qwen_expmax_fp8`、单 `rmw_s ≤ 16 MiB` + 4 槽 `p_secs`、12 KV 零复制、`tile` 筛选 `512/640/768`、`_InflightTracker(2)`） | `~2.8–3.1 s` | `~3.5–3.8 s` (`12–13×`) | `~5.0–5.5 s` (`10.2–11.2×`) | Attention HBM 写降 `>80%`，2MP 破 `10×` |
| **Phase 4** | 4 枚 0-spill Gaudi2 TPC-C 核（`krea2_res_adaln_quant`、`krea2_gqa_qk_rope_fp8`、`krea2_gqa_v_quant_fp8`、`krea2_hnd_gate_quant_fp8`）+ 跨块残差链 | `~2.25–2.55 s` | `~2.9–3.2 s` (`14–15.5×`) | `~4.1–4.5 s` (`12.5–13.7×`) | MME 占空比 `≥88%–92%`，Linear `92%–95%`，TPC 外露 `<10%` |
| **Phase 5** | Wan 2.1 `vae.py` 融合 `RMS_norm+SiLU`、`qwen3vl_4b` `top_k≤64` 采样加速、全分辨率（512²–4MP）/ CFG>1 / LoRA / I2I 回归与验收 | `~2.25–2.55 s` | `~2.7–3.1 s` (`14.5–16.8×`) | 整图 `~4.8–5.2 s` (`11×+`) | A/A 与 `/free` `MAE=0`，双开关无损回退 |

> 本轮执行范围：先将 `ComfyUI-Gaudi` rebase 至上游最新版，再完成 **Phase 0 → Phase 1 → Phase 2**，部署至线上 `8189` 并暂存双仓库等待人工验收。

### 淘汰候选与防踩坑边界
- **严禁替换 `F.silu(g) * u` + `cast_to_fp8_v2` 或强行拼接 `mlp.gate_up`**：编译态 `MLP_sep` 已达 `776–817 TF/s`，拼接反而变慢（`760–796 TF/s`）。
- **严禁跨 Attention 整 Block 大图编译 / `CastBiasWeightContext` 置于编译函数内**：会引发图断、显存膨胀或重编译。
- **严禁在 `d=128` 使用全 FP8 `QK^T`**：历史 MOSS 实测零速度收益且 RRMSE 恶化至 `9.99%`。
- **严禁在 CPU/HPU 对 100M 元素 `uint8` 直接 `.long()` 查表**：CPU 端改用 NumPy `uint8` 索引零扩张，HPU 端改用 `.int()`。

---

## 4. 实测记录（随 Phase 推进更新）

### 4.1 上游 Rebase 基线
- **提交基线**：`ComfyUI-Gaudi` 全部 58 个 HPU 提交已 rebase 至上游 `v0.49.0`（`3c786618`），并修复 5 类兼容性问题（8 文件），干净基线提交为 **`8146e949ca0320c44659694fa0bbc376e7f25ba0`**（保留回滚分支 `pre-rebase-11dcfcc6` 及服务端备份 `deploy-backups/pre-rebase-11dcfcc6-20261220`）。
- **依赖升级**：`comfyui-frontend-package 1.62.3`、`comfyui-embedded-docs 0.5.20`、`comfy-kitchen 0.2.44`、`comfy-aimdo 0.6.2`、`comfyui-workflow-templates 0.11.142`、`comfyui_manager 4.7`。
- **兼容性修复摘要**：`hpu_gated_delta_test.py` 改读 `comfy_kitchen.gated_delta_slot_max`（`16`）；`llama.py`/`qwen35.py`/`hpu_qwen35.py` 适配 `KVCacheModel` 与 `FixedKV.cast`（缓存 `_plain_weight` 防 `nn.Parameter` 破坏 `mark_dynamic`）；`wan/vae2_2.py` `strip_apply` 在 HPU 改为非原地 `+` 规避 Synapse 1.24.2 原地 Conv3d `.add_()` 损坏（MAE `0.57 → 0.0029`）。

### 4.2 Phase 0 基线结果（空闲卡 0，提交 `8146e949`，证据：[krea2-fp8-baseline-2026-12-20.json](../evidence/krea2-fp8-baseline-2026-12-20.json)）

| 分辨率 | 加载 (`cpu + hpu`) | Cold-0 | Warm 中位 (`s/it`) | 独立单步 | 有效算力 (MME 下界占比) | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| **1MP (`768×1368`, `L=4,932`)** | `9.455 + 3.656 = 13.111 s` | `45.242 s` | **`45.171 s`** (`5.646 s/it`) | `5,650.79 ms` | `24.18 TF/s` (`3.14%`) | `35.190 GiB` |
| **2MP (`1224×1632`, `L=8,658`)** | `9.489 + 3.675 = 13.165 s` | `55.302 s` | **`55.188 s`** (`6.899 s/it`) | `6,900.43 ms` | `37.98 TF/s` (`5.26%`) | `59.694 GiB` |

- **1MP `profile_api_light`**：`device_span = 5,650.575 ms`、`profiler_slowdown = 0.07%`、`mme_active_pct = 2.85%`（`161.089 ms`）、`tpc_exclusive_pct = 89.4%`（`5,051.748 ms`，其中 `TPC:n_ad = 4,386.015 ms`）、`recipe_count = 4,277`。
- **精确 5D Latent 参考图**：`baseline_1mp.png`（`1368×768`）、`baseline_2mp.png`（`1632×1224`），`nan=0, inf=0`。

### 4.3 Phase 1 实测结果与画质对照（证据：[krea2-fp8-phase1-phase2-2026-12-20.json](../evidence/krea2-fp8-phase1-phase2-2026-12-20.json)）

- **CPU 加载优化**：初版单线程 NumPy LUT 查表在双进程竞争下将 CPU 加载拉长至 `297.9 s`（单进程 `20.20 s`）。改用带内容哈希缓存的 C/OpenMP AVX2 辅助核（`e4m3_needs_rescale_u8` 4 KiB 短路扫描 + `e4m3_halve_u8` 精确位运算半缩，无编译器时回退 64 KiB 分块 NumPy `ThreadPoolExecutor`）后，256 层（`12.5 GB`）缩放仅耗时 **`1.067 s`**（256 字节 0 误差），整模加载降至 **`cpu=1.345 s + hpu=3.641 s = 4.986 s`**（较基线 `13.111 s` 快 **`2.63×`**）。

| 模式 / 分辨率 | Warm 中位 (`s/it`) | 加速比 | 独立单步 | 峰值显存 | vs 基线 `step0` RRMSE | vs 基线 8 步 VAE RGB (`PSNR / MAE / cos`) |
|---|---:|---:|---:|---:|---:|---:|
| `phase1` 1MP | **`10.029 s`** (`1.254 s/it`) | **`4.50×`** | `1,269.87 ms` (`107.6 TF/s`) | `30.585 GiB` | `2.372%` (`cos=0.99970`) | `23.334 dB / 9.966 / 0.9912` |
| `strict_fp_mm` 1MP（零 FP8 提权） | `10.655 s` (`1.332 s/it`) | `4.24×` | `1,342.25 ms` (`101.8 TF/s`) | `33.455 GiB` | `1.650%` (`cos=0.99985`) | `25.238 dB / 7.589 / 0.9943` |
| `phase1` 2MP | **`19.939 s`** (`2.492 s/it`) | **`2.77×`** | `2,511.45 ms` (`104.4 TF/s`) | `55.026 GiB` | — | `25.210 dB / 6.737 / 0.9912` |

- **PSNR `< 30 dB` 根因定性与 `A1`–`A6` 消融**：
  - 全量扫描 96 个 `full_precision_matrix_mult=true` 层确认：Gaudi2 `HPUFP8E4M3Layout` 硬件 cast（`≤240`）误差 **`0.000`**，相对 `TensorCoreFP8E4M3Layout` 最差反量化误差仅 `rel ≤ 4.17×10⁻⁵`（`max ≤ 2.53×10⁻⁵`，源于约 `0.1%` 次正规数 1 bit 舍入），A/A 确定性 **`RRMSE = 0.000000%`**。
  - `redcraftKrea2RedMix3.0` 为 8 步 turbo flow-matching 模型（第 27 块内部残差峰值高达 `1,472`），存在 8 步 Euler 轨迹 Lyapunov 放大：即使零 FP8 提权的纯 BF16 GEMM（`strict_fp_mm`）也仅 `PSNR = 25.238 dB`。
  - 6 组消融对照（vs `baseline_1mp.png`）：`A1`（仅 blocks 走 `hpu_bf16`）`21.601 dB / 11.59 s`、`A2`（仅 txtfusion 走 `hpu_bf16`）`22.392 dB / 44.04 s`、`A3`（仅 blocks 提权 FP8）`22.004 dB / 10.88 s`、`A4`（仅 `mlp.down` 提权）`20.016 dB / 25.42 s`、`A5`（`mlp.down+attn.gate` 提权）`24.765 dB / 18.15 s`、`A6`（blocks 0–25 提权）`23.180 dB / 10.94 s`。
  - 全部 5 张 PNG 目视检查构图、人物面部、姿态、衣褶与前景虚化近乎一致，无伪影与 NaN。因此维持默认全 96 层逐行动态 FP8 提权，并保留 `COMFY_HPU_KREA2_STRICT_FP_MM=1`（BF16 编译路径）与 `COMFY_HPU_DISABLE_KREA2_OPT=1`（完整旁路）。

### 4.4 Phase 2 实测结果、硬件计数与线上 `8189` 验证

- **`FusedSDPA` 模式筛选（`None` vs `fast`）**：

| 模式 | 1MP Warm (`standalone`) | 1MP `step0` RRMSE / PSNR | 2MP Warm (`standalone`) | 2MP PSNR | 结论 |
|---|---:|---:|---:|---:|---|
| **`None`（默认保留）** | **`3.592 s`** (`435.14 ms`) | **`2.549%`** / `22.998 dB` | **`8.351 s`** (`1,031.39 ms`) | `21.886 dB` | **默认**（1MP 已破 `12×`，精度更稳） |
| `fast`（env 可选） | `3.080 s` (`372.09 ms`, `-14.3%`) | `2.955%` / `21.809 dB` | `8.196 s` (`1,009.15 ms`, `-1.9%`) | `20.614 dB` | 2MP 收益仅 `1.9%` 且 RRMSE 恶化 `+0.41%`，不设默认 |

- **正式单卡评测（空闲卡 0，默认 `SDPA=None`，1 cold + 5 warm）**：

| 指标 | 1MP (`768×1368`, `L=4,932`) | 2MP (`1224×1632`, `L=8,658`) | `strict_fp_mm` 1MP |
|---|---:|---:|---:|
| **加载 (`cpu + hpu`)** | `1.340 + 3.624 = 4.964 s` | `1.338 + 3.656 = 4.994 s` | `4.994 s` |
| **Cold-0 / Warm 中位** | `5.247 s` / **`3.581 s`** (`0.448 s/it`) | `10.261 s` / **`8.361 s`** (`1.045 s/it`) | `5.586 s` / **`3.948 s`** (`0.494 s/it`) |
| **较基线 DiT 加速比** | **`12.61×`** | **`6.60×`** | **`11.44×`** |
| **独立单步 / 算力** | `434.28 ms` (`314.63 TF/s`) | `1,031.10 ms` (`254.16 TF/s`) | `481.62 ms` (`283.70 TF/s`) |
| **峰值显存 (`MaxInUse`)** | `21.084 GiB`（筛选 `18.82 GiB`，较基线 `-14.1~-16.4 GiB`） | `43.453 GiB`（较基线 `-16.2 GiB`） | `21.075 GiB` |
| **vs 基线 `PSNR / MAE`** | `22.998 dB / 9.027` (`cos=0.9906`) | `21.886 dB / 10.778` (`cos=0.9810`) | `24.744 dB / 8.070` (`cos=0.9936`) |

- **动态 `txtlen` 稳定性**（`128 / 384 / 512 / 804`）：`892.61 ms`（冷）/`938.37 ms`（冷）/`978.54 ms`（冷）/`450.46 ms`（热），全部 `finite=True`，**`0` 条 `recompile_limit` / `batch_as_strided` 告警**；`observed_forwards` 确认 `has_prepared_context=True, has_prepared_rope=True`。
- **硬件时间线与 32 端口 AXI BMON**：
  - **1MP `profile_api_light`**：`span = 434.197 ms`、`cov = 98.42%`、**`mme_active = 67.36%`**（`292.475 ms`，较基线 `2.85%` 提升 `23.6×`）、`tpc_excl = 28.98%`（`125.836 ms`）、`ov = 121.844 ms`、`edma = 78.711 ms`、`gap = 6.842 ms`、`recipes = 268`（较基线 `4,277` 降 `93.7%`）、`slowdown = 0.34%`。其中 `MME:fp8_gemm_bf16 = 148.788 ms`（接近 FP8 MME 下界 `138.6 ms` 的 **`93.2%`**）、`MME:sdpa_fwd_bf16 = 143.393 ms`、`TPC:sdpa_fwd_bf16 = 167.234 ms`（外露 `77.038 ms`）。
  - **1MP BMON（`ports_seen = 32, full_capture = True`）**：`read = 347.715 GB`、`write = 249.975 GB`、`total = 597.69 GB`、**`effective_TBps = 1.3735 TB/s`**（占 `2.45 TB/s` 理论峰值的 `56.06%`、`2.15 TB/s` 实测上限的 `63.88%`）。
  - **2MP `profile_api_light`**：`span = 1,030.715 ms`、`cov = 99.38%`、**`mme_active = 66.24%`**（`MME:fp8_gemm_bf16 = 251.779 ms`、`MME:sdpa_fwd_bf16 = 430.629 ms`、`TPC:sdpa_fwd_bf16 = 518.794 ms` 外露 `242.058 ms`），明确指向 **Phase 3 原生 4:1 GQA RMW FP8 SRAM Attention** 为 2MP 破 `10×` 的首要杠杆。
- **线上 `8189` 端到端与回归验证**（状态：`deployed_awaiting_human_acceptance`，备份 `deploy-backups/pre-krea2-phase2-20261220`）：
  - `krea2-redmix30-last-api.json` **1MP 冷启**：`wall = 23.293 s` / `exec = 22.827 s`（基线 `59.23 s`）；**3× 热态**：`wall = 4.293 / 4.291 / 4.559 s`（中位 `4.293 s`）、`exec = 4.090 / 4.132 / 4.124 s`（中位 **`4.124 s`**，较线上基线 `45.43 s` 提速 **`11.02×`**）。
  - **`/free` 重载 A/A**：`exec = 14.613 s`（`wall = 25.622 s`），与冷启 `live_1mp_a.png` 逐像素 **`MAE = 0.0, max_abs = 0.0, PSNR = inf, prompt_text_match = True`**。
  - **2MP (`1224×1632`)**：冷启 `exec = 10.376 s`（`wall = 10.808 s`），热态 **`exec = 9.398 s`**（`wall = 9.896 s`，较基线 `57.31 s` 提速 **`6.10×`**）。
  - **四项线上回归烟雾（均 HTTP 200 合法 PNG）**：`krea2_turbo_fp8_scaled` `exec = 12.205 s`、`redcraft23INT8INT4FP8_30Krea2` `exec = 17.732 s`（干净旁路 INT8）、`qwen21_fp8_pe_mtp` `exec = 99.155 s`、`moss_sft_bf16`（4 步）`exec = 68.57 s`。新鲜服务日志 **0 条推理异常 / `recompile_limit` / `batch_as_strided` 告警**。

> Phase 0–2 已于 2026-12-20 通过人工验收并提交（`ComfyUI-Gaudi` **`779e9cb7b3d34c6706ade64299462d569b5a2a8b`**，`gaudi2` **`449a310bd56bd206ac0f6112907de985132494ae`**，未推送）。

### 4.5 Phase 3：原生 4:1 GQA 多块 K RMW FP8 SRAM Attention（证据：[krea2-fp8-phase3-2026-12-20.json](../evidence/krea2-fp8-phase3-2026-12-20.json)）

- **原生 4:1 GQA RMW 架构与双卡几何筛选**（`build_rmw_gqa_fp8_expmax_plan`，零 KV 复制，复用 27 KiB 0-LUT `qwen_expmax_fp8` TPC 核，单 `rmw_s ≤ 16 MiB` + 4 槽 `p_secs` + `_InflightTracker(2)`）：
  - **1MP (`L=4,932`, `k_pad=5,120`)**：`FusedSDPA("None") = 8.402 ms` → **`tile=768, gh=12` `2.936 ms`（`2.86×`, `cold=0.18 s`）**；
  - **2MP 3:4 (`L=8,658`, `k_pad=8,704`)**：`24.966 ms` → **1 块 `tile=480, gh=4` `8.727 ms`（`2.86×`, `cold=0.14 s`）**（优于 2 块 `9.731 ms`）；
  - **2MP 9:16 (`L=9,032`, `k_pad=9,216`)**：`26.404 ms` → **1 块 `tile=432, gh=4` `9.249 ms`（`2.85×`, `cold=0.19 s`）**（优于 2 块 `10.057 ms`）；
  - **3MP 9:16 (`L=13,088`, `k_pad=13,312`)**：`56.569 ms` → **1 块 `tile=312, gh=2` `18.829 ms`（`3.00×`, `cold=0.20 s`）**（优于 2 块 `19.524 ms`）；
  - **4MP 9:16 (`L=17,220`, 2 块 `8,704+8,704`)**：`113.503 ms` → **2 块 `tile=480, gh=2` `33.399 ms`（`3.40×`, `cold=0.29 s`）**；
  - **最优统一规则**：`max_k_blk=14336, max_tile=768, gh*tph<=84, min_seqlen=1280`；`_permute_v_all_lanes` 采用 `direct_fp8`（`graph_breaks=0, warnings=0, 48.2–52.3 µs`）。
- **关键异常发现（全量扫描 10 个 Krea2 权重）**：
  - 全部 10 个 Krea2 模型在第 `0` 层（`qnorm_max×knorm_max = 2,782–2,809`, `raw_rmax = 362,374.8`）和第 `26` 层（`30.25–31.45`, `raw_rmax = 3,937.1`）均存在极端 QK-norm 权重，其余 **26/28 层** 均 `≤ 5.58`（`raw_rmax ≤ 357.2`）。
  - `qwen_expmax_fp8.c` 为防 BF16 舍入上溢到 `NaN` 预留 `0.4%` 偏置余量，在 `m_cur = 362k` 时余量达 `1,449` 导致整行 `P_fp8` 归零（`sum_out = 0 → NaN`），且 K-centering 后 `b=0/26` 仍有 `158,735 / 3,126`，BF16 `QK^T` 本身也失去对数精度（`1 ULP = 2,048 / 16`）。
  - **解决方案（零 TPC 改动）**：在 `comfy/ldm/krea2/hpu.py` 加入 `_block_qknorm_rmw_safe`（`_RMW_MAX_QKNORM_PROD = 12.0` + `_tensor_version_key` 兼容 inference tensor 与普通 tensor），仅将 `b=0/26` 回退至 FP32-softmax `FusedSDPA("None")`，其余 **26/28 层（92.9%）** 走原生 4:1 GQA RMW FP8 SRAM Attention；后续 Phase 4 可再评估是否引入 FP32 偏置 TPC 核。
- **正式单卡评测（空闲卡 0，1 cold + 5 warm，全部 `nan=0, inf=0`）**：

| 分辨率 | Phase 2 热态 | Phase 3 Cold / Warm (`s/it`) | 较基线 / P2 加速 | 独立单步 (`TF/s`) | 峰值显存 | `step0` vs P2 RRMSE | 8 步 VAE `PSNR / MAE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **1MP (`768×1368`, `L=4,932`)** | `3.581 s` | `5.896` / **`2.602 s`** (`0.325`) | **`17.36×`** / `1.38×` | `311.02 ms` (`439.32`) | `16.55 GiB` (`-4.5`) | `3.1877%` (`cos=0.99948`) | vs P0: **`25.925 dB / 6.699`** |
| **2MP 3:4 (`1224×1632`, `L=8,658`)** | `8.361 s` | `8.780` / **`5.230 s`** (`0.654`) | **`10.55×`** / `1.60×` | `641.95 ms` (`408.23`) | `29.88 GiB` (`-13.6`) | `2.0483%` (`cos=0.99975`) | vs P0: `21.319 dB / 11.831` |
| **2MP 9:16 (`1088×1928`, `L=9,032`)** | `8.808 s` | `9.163` / **`5.508 s`** (`0.689`) | — / `1.60×` | `676.10 ms` (`407.79`) | `31.23 GiB` (`-14.8`) | `2.1790%` (`cos=0.99972`) | vs P2: `23.462 dB / 8.606` |
| **3MP 9:16 (`1328×2368`, `L=13,088`)** | `16.761 s` | `12.986` / **`9.234 s`** (`1.154`) | — / **`1.82×`** | `1,140.99 ms` (`382.16`) | `49.23 GiB` (**`-30.6`**) | `2.0072%` (`cos=0.99974`) | vs P2: **`25.022 dB / 6.753`** |

- **硬件时间线与 32 端口 AXI BMON**：
  - **1MP**：`mme_active = 74.03%`（`230.28 / 311.05 ms`，`MME:fp8_gemm_bf16 = 153.40 ms`、`TPC:sdpa_fwd_bf16` 外露仅 `5.49 ms`、`EDMA:memcpy` 外露 `2.62 ms`、`recipes = 372`）；BMON（`32` 端口, `full_capture=True`）：`read = 274.87 GB`、**`write = 114.28 GB`（较 P2 `249.98 GB` 降 `-54.3%`）**、**`total = 389.15 GB`（`-34.9%`）**、`1.2507 TB/s`（`58.17%` of `2.15 TB/s`）。
  - **2MP 3:4**：`mme_active = 79.15%`（`505.44 / 638.58 ms`，`tpc_excl = 117.70 ms = 18.43%`、`EDMA` 外露 `5.93 ms`）；BMON（`32` 端口, `full_capture=True`）：`read = 639.79 GB`、`write = 260.39 GB`、`total = 900.18 GB`、**`1.4089 TB/s`**（`65.53%` of `2.15 TB/s`）。
  - **3MP 9:16**：`mme_active = 81.66%`（`927.63 / 1,135.96 ms`，`tpc_excl = 16.49%`）。
- **目视画质与动态稳定性**：`phase3_1mp/2mp/3mp` 发丝、衣褶、散焦、肤理锐利无伪影与 `NaN`，`3MP` 与 `phase2_3mp.png` 高度一致；`prompt_len_test`（`128/384/512/804`）全部 `finite=True`，**`0` 条 `recompile_limit` / `batch_as_strided` 告警**。
- **线上 `8189` 端到端与回归验证**（状态：`accepted_committed`，备份 `deploy-backups/pre-krea2-phase3-20261220`）：
  - **1MP 9:16**：冷启 `exec = 23.605 s`（`wall = 24.080 s`）；3×热态中位 **`exec = 3.163 s`（`wall = 3.287 s`，较线上基线 `45.43 s` 提速 `14.36×`，较 Phase 2 `4.124 s` / 用户实测 `4.14 s` 快 `1.31×`）**；`/free` 重载 A/A **`MAE = 0.0, max_abs = 0.0, PSNR = inf, prompt_text_match = True`**。
  - **2MP 3:4 (`1224×1632`)**：冷启 `exec = 7.734 s`，热态 **`exec = 6.266 s`**（`wall = 6.694 s`，较线上基线 `57.31 s` **`9.15×`**，DiT 单独 `10.55×`）。
  - **2MP 9:16 (`1088×1928`)**：冷启 `exec = 7.707 s`，热态 **`exec = 6.387 s`**（较用户截图 `10.71 s` 快 **`1.68×`**）。
  - **3MP 9:16 (`1328×2368`)**：冷启 `exec = 12.476 s`，热态 **`exec = 10.606 s`**（较用户截图 `18.94 s` 快 **`1.79×`**）。
  - **四项回归烟雾（均 HTTP 200 合法 PNG）**：`krea2_turbo_fp8_scaled` `exec = 8.789 s`、`redcraft23_int8` `exec = 31.072 s`、`qwen21_fp8_pe_mtp` `exec = 76.897 s`、`moss_sft_bf16`（4 步）`exec = 61.041 s`。新鲜 `logs/hpu.log` **0 条错误 / `recompile_limit` / `batch_as_strided` / `NaN`**。

> Phase 3 已于 2026-12-20 通过人工验收并提交（`ComfyUI-Gaudi` **`fdcb24fb5ed4970fb41d4b9871a2dc3ea90c824c`**，未推送）。

### 4.6 Phase 4：4 枚定制 Gaudi2 TPC-C 内核 + 跨块残差链（已验收提交）

- **状态**：`accepted_committed`（基线 `fdcb24fb` → **`b0f042ad8ee2d563bb6bd9333f2b5686d7a551d6`**，已于 2026-12-20 通过 5 组 P0 vs P4 多分辨率人工目视检查与原生 25 步 MOSS SFT 复验并提交，未推送；完整证据见 [krea2-fp8-phase4-2026-12-20.json](../evidence/krea2-fp8-phase4-2026-12-20.json)）。
- **核心架构与迭代**：
  - **`krea2_res_adaln_quant.c`**（48 KiB 0-LUT 自动 80 KiB VLM，`st_l_v=9, ld_l_v=10`）：融合可选跨块延迟残差 `x + res*gate`、FP32 累积 RMSNorm、零中心 AdaLN `(1+mod)*(1+norm)+shift` 与逐行动态 FP8 量化；`model.py` 跨块传递 `deferred_res`，遇非 TPC 块及循环尾部自动 `flush_deferred_residual`。
  - **`krea2_gqa_qk_rope_fp8.c`**（**0 B VLM / 0 VRF spill**，`lookup=12`）：从初版头优先 0-LUT（`1.065/1.841 ms`）重构为行优先（每行加载 `pe_cs[r]` 1 次供全部 48Q+12K 共享）+ 硬件 LUT `rsqrt_f32` + 行映射 `TensorAccessPattern`（`kh_out` 在 `k_pad > L` 时设 `allRequired=1`），降至 **`0.741/1.217 ms`**（`-30.4%/-33.9%`，边缘 `rrmse <= 1.3e-5, pad_max=0`）。
  - **`krea2_gqa_v_quant_fp8.c`**（**0 B VLM / 0 VRF spill**，`lookup=0`）：`_V_QUANT_CHUNKS=8`（`L=8658` `0.264→0.220 ms`），256-pad + 逐 KV 头 FP8 量化并直接按成对 256 行 `all_lanes` 布局写入，与 `cast_to_fp8_v2 + _permute_v_all_lanes` **100% 逐位一致**（`max_u8_diff=0`）。
  - **`krea2_hnd_gate_quant_fp8.c`**（15 KiB 小 VLM `row0_vlm[48]+eff_vlm[12]` + 3 槽 `0x3c00..0x3e00`，`lookup=18`）：从初版 18 KiB 0-LUT FP32 sigmoid（`0.934/1.319 ms`）升级为硬件 `tanh_bf16`（`sigmoid(x)=0.5*(1+tanh(0.5*x))`）+ SLM `vs_slm[48]` + 8 行向量化 `eff_vlm` 除法（`head_scales`/`sum_in` 保 `allRequired=1` 维持 `attn.wo` SRAM 捆绑），`has_sum=1` 降至 **`0.515/0.729 ms`**（快于 `PT_compile` `18.5%/25.2%`），极端门控 `rrmse=0.0170–0.0194, cos=0.99991, scale_max_rel=0.56%`。
  - **淘汰移除 `krea2_expmax_f32_fp8.c`**：实模消融 `A5`（将 `b=0/26` 切至 FP32-score RMW SRAM）因 0-VLM 双遍读且 `tile` 减半（`768→408` / `480→240`），反慢 `+32.1 ms/step`（1MP）/ `+93.7 ms/step`（2MP），已从仓库与构建彻底删除，并回退 `hpu_attention.py`。
  - **实模编译块内逐核丢弃消融**（Card 0 1MP / Card 1 2MP）：`keep_all = 278.92 / 587.20 ms`、`drop_ra = +20.89 / +28.51 ms`、`drop_hg = +2.67 / +3.75 ms`、`drop_qk = +4.36 / +0.01 ms`（`drop_qk_hg = +5.83 / +7.87 ms`）、`drop_vq = +2.01 / -2.31 ms`、`drop_all = +28.20 / +39.76 ms`。
  - **保留 PyTorch 融合**：SwiGLU + `cast_to_fp8_v2` 继续由 Synapse 与 MLP GEMM 捆绑在片上 SRAM（`0.000 ms excl`）；去掉非 `malloc_graph_recording()` 下的冗余 `combined.copy_()`。7 个 Phase 4 编译区域 `torch._dynamo.explain` 均 `graph_break_count == 0`；TPC 算子库总计 **33 核**。
- **Card 0 正式基准结果**（`HABANA_VISIBLE_MODULES=7`，1 冷 + 5 热，全 `nan=0, inf=0`）：
  | 分辨率 | `L` | P3 热态 | **P4 热态（s/it）** | 加速（vs P3 / P0） | 单步 `ms`（TF/s） | `mme_active` | `tpc_excl` | `recipes` | BMON 32 端口总流量（写） | `PSNR` vs 基线 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | **1MP 9:16** (`768×1368`) | `4,932` | `2.602 s` | **`2.356 s` (`0.294 s/it`)** | **`1.10×` / `19.17×`** | **`280.56` (`487.01`)** | **`82.92%`** | `43.17 ms` (`-41%`) | **`207`** | `297.65 GB` (`77.50 GB`, `-69%` vs P2) | **`26.961 dB`** (`+1.04 dB`) |
  | **2MP 3:4** (`1224×1632`) | `8,658` | `5.230 s` | **`4.811 s` (`0.601 s/it`)** | **`1.09×` / `11.47×`** | **`588.91` (`444.99`)** | **`87.92%`** | `59.42 ms` (`-49.5%`) | **`415`** | `750.84 GB` (`189.86 GB`, `-27%` vs P3) | **`21.618 dB`** (`+0.30 dB`) |
  | **2MP 9:16** (`1088×1928`) | `9,032` | `5.508 s` | **`5.090 s` (`0.636 s/it`)** | **`1.08×` / `1.73× vs P2`** | **`622.85` (`442.65`)** | — | — | — | — | — |
  | **3MP 9:16** (`1328×2368`) | `13,088` | `9.234 s` | **`8.637 s` (`1.080 s/it`)** | **`1.07×` / `1.94× vs P2`** | **`1067.63` (`408.43`)** | **`87.95%`** | `110.44 ms` (`-41%`) | **`726`** | — | — |
  - 1MP `step0 vs P2`: `rrmse=2.5766%, cos=0.999652`（优于 P3 `3.1877%`）；2MP `step0 vs P2`: `rrmse=2.8884%, cos=0.999541`；`prompt_len_test`（`128/384/512/804`）全 finite；`phase4_1mp/2mp/3mp.png` 目视锐利无伪影。
  - **自动化回归**：`build_qwen35_tpc.py --check` PASS、`scripts.gaudi.smoke` PASS、双卡 25 个 HPU 测试文件 **`641 passed, 0 failed`**（含 `hpu_krea2_fp8_test.py` **55 项**全过）。
- **线上 `8189` 端到端与回归验证**（备份 `deploy-backups/pre-krea2-phase4-20261220`）：
  - **1MP 9:16**：冷启 `exec = 22.536 s`（`wall = 22.994 s`）；3×热态中位 **`exec = 2.925 s`（`wall = 3.036 s`，较线上基线 `45.43 s` 提速 `15.53×`，较 P3 `3.163 s` 再省 `-238 ms`）**；`/free` 重载 A/A **`MAE = 0.0, max_abs = 0.0, PSNR = inf, prompt_text_match = True`**。
  - **2MP 3:4 / 2MP 9:16 / 3MP 9:16**：热态 **`exec = 5.849 s`（`9.80×` vs `57.31 s`）** / **`5.985 s`（`1.79×` vs 用户 `10.71 s`）** / **`9.996 s`（破 10 秒！`1.89×` vs 用户 `18.94 s`）**。
  - **四项回归（全 HTTP 200 合法 PNG）**：`krea2_turbo_fp8_scaled` `9.004 s`、`redcraft23_int8` `30.649 s`、`qwen21_fp8_pe_mtp` `78.704 s`、`moss_sft_bf16`（4 步）`32.148 s`。新鲜 `logs/hpu.log` **`LOG_CLEAN`**。

### 4.7 多格式衍生 Krea2 模型自动晋升 / 转码至 HPU FP8（已验收提交）

- **状态**：`accepted_committed`（已于 2026-12-21 通过人工验收并提交推送；基线 `c800dc8ab5eb96dbaef08acf74a9ad1c84c5f522` → 产品提交 **`5ae22785b5e0fb6b94e3a33ad8d5d885baf35fc9`**；Docker Hub `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}` digest `sha256:97ab783fb4a1b52854d257bc3f063e7b31b44902f64c424c779349cd6bf0c608`；完整证据见 [krea2-multiformat-fp8-2026-12-20.json](../evidence/krea2-multiformat-fp8-2026-12-20.json)）。
- **为什么同为 Krea2 衍生模型却无法共享 Phase 1–4 收益**：
  - Phase 1–4 优化面向 `SingleStreamDiT` 架构本身，要求 block Linear 进入 `HPUFP8E4M3Layout`（与具体模型名无关）。
  - **`darkBeastINT8Convrot2_darkBeastKREA2FP8.safetensors`**（`11.94 GiB`）：全部 430 张量为**无缩放裸 `F8_E4M3`**（`max_abs=52.0`，40.7%–61.9% 次正规数），无 `comfy_quant` / `_quantization_metadata` / `weight_scale`。ComfyUI 判定 `quant_config=None` 且 HPU `supports_fp8_compute()=False`，整模被升为 **`~24.45 GiB` BF16**（运行 `disable_weight_init.Linear`，`hl-smi` 达 `36,380 MiB`），完全绕过 Phase 1–4。
  - **INT8 / ConvRot INT8 系列**：Gaudi2 HL-225 MME 无原生 INT8 矩阵乘指令（`getSupportedMmeTypes() = 0x7906`），ComfyUI 将 `int8_tensorwise` 标为 `emulated ops`，每步把 224 个权重反量化为 BF16（ConvRot 还需每步执行 256 点 Hadamard 逆旋转）并走未编译 eager 路径（`1.43–1.49 s/it`）：
    - `moodyKrea2Mix_v50.safetensors`（`13.16 GiB`）：224 层普通 `int8_tensorwise`（标量 F32 `weight_scale`），32 层 `txtfusion` BF16。
    - `redcraft23INT8INT4FP8_2Krea2Edition.safetensors`（`13.16 GiB`）：224 层内联 `comfy_quant` `int8_tensorwise` + `convrot=true, gs=256`（逐行 `[out, 1]` scale），32 层 `txtfusion` BF16。
    - `redcraft23INT8INT4FP8_30Krea2.safetensors`（`11.95 GiB`）：262 层 `_quantization_metadata`（224 blocks + 32 `txtfusion` + 6 非块层 `last.linear`/`tmlp.0/2`/`tproj.1`/`txtmlp.1/3`）为 `convrot=true, gs=256`（逐行 `[out, 1]` scale）。
  - 5 个模型均具有完全相同的极端 QK-norm 层（`blocks.0` 与 `blocks.26`，`qknorm_prod > 12.0`），既有 `_block_qknorm_rmw_safe` 动态门控可直接复用。
- **方案与改动**：
  - `comfy/quant_ops.py`：在 C/OpenMP 库新增 `e4m3_max_finite_mag_u8` 与 `u8_apply_lut256`（`100M` 元素 `pow2_scale=0.065 s`, `int8_direct=0.006 s`），提供无损 2 的幂缩放晋升 `hpu_e4m3_pow2_scale_for_gaudi2`（`amax<=224` 位精确零误差且消除全部次正规数）与 `hpu_int8_to_e4m3_direct`（保原标量 `weight_scale`，RRMSE `0.54–1.39%`）。
  - `comfy/ops.py`：`_load_quantized_module` 加固 `float8_e4m3fn` 的 `weight_scale` 规范化（`None -> 1.0`、单元素张量 `reshape(())`）。
  - `comfy/ldm/krea2/hpu.py` & `comfy/sd.py`：在 `load_diffusion_model_state_dict` / `load_checkpoint_guess_config` 接入 `prepare_krea2_hpu_fp8_state_dict`（保留 `COMFY_HPU_KREA2_DISABLE_INT8_TO_FP8=1` 与显式 dtype 覆盖回退），自动处理无缩放裸 FP8（Branch A）与普通/ConvRot INT8（Branch B，HPU 上 FP32 逆 Hadamard 旋转→FP8，非块量化层转 BF16 并清理 `.comfy_quant`/`.weight_scale`）。
  - `scripts/gaudi/convert_krea2_fp8.py`：新增便携离线转换脚本（原子发布、拒绝覆盖），统一支持 BF16/FP16/FP32、裸 FP8、普通 INT8、ConvRot INT8（内联与 metadata）与已缩放 FP8。
  - `README.md`：Krea 2 行去掉具体文件名，统一表述为 `Krea2 FP8`，并补充 `convert_krea2_fp8` 示例。
- **线上 `:8189` 实测对比**（`1MP 9:16` `768×1368` 与 `2MP 9:16` `1088×1928`，8 步，`Refine Prompt?=False`，固定种子 `885409751504024/25`）：

  | 模型 | 格式与加载动作（耗时） | 1MP 基线热态 | **1MP 优化热态**（加速） | **2MP 优化热态** | 1MP 显存（基线→优化） | 1MP `PSNR` vs 基线 |
  |---|---|---:|---:|---:|---:|---:|
  | `redcraftKrea2RedMix3.0`（参考） | 已缩放 FP8（直载） | `3.01 s` | **`3.04 s`**（`3.33 it/s`） | **`6.16 s`**（`1.55 it/s`） | `20,320 → 20,273 MiB` | `MAE=0.0`（完全一致） |
  | `darkBeast...KREA2FP8` | 裸 FP8→无损 pow2 LUT（256 层，`17.08 s`*） | `12.79 s` (`1.34 s/it`) | **`3.04 s`**（`3.35 it/s`, **`4.21×`**） | **`6.18 s`**（`1.56 it/s`） | **`36,380 → 21,445 MiB`** | `20.792 dB`（目视无伪影） |
  | `moodyKrea2Mix_v50` | 普通 INT8→直接 LUT（224 层 CPU，`11.23 s`*） | `13.63 s` (`1.43 s/it`) | **`2.97 s`**（`3.38 it/s`, **`4.59×`**） | **`6.06 s`**（`1.57 it/s`） | `23,219 → 20,594 MiB` | `19.073 dB`（目视无伪影） |
  | `redcraft23...2Krea2Edition` | 内联 ConvRot→HPU FP8（224 层，`6.92 s`） | `14.11 s` (`1.49 s/it`) | **`3.01 s`**（`3.35 it/s`, **`4.69×`**） | **`6.16 s`**（`1.55 it/s`） | `20,507 → 24,080 MiB`（2MP `20,709`） | `20.065 dB`（目视无伪影） |
  | `redcraft23...30Krea2` | 元数据 ConvRot→HPU FP8（256+6 层，`7.61 s`） | `14.20 s` (`1.49 s/it`) | **`3.06 s`**（`3.32 it/s`, **`4.64×`**） | **`6.17 s`**（`1.55 it/s`） | `19,876 → 21,050 MiB`（重载 A/A `MAE=0.0`） | **`30.497 dB`**（目视无伪影） |

  > \* 注：C/OpenMP 字节 LUT 计算本身仅 `0.065 s` / `0.006 s`（100M 元素），`darkBeast` `17.08 s` 与 `moody_v50` `11.23 s` 主要为 Linux NVMe mmap 缺页读取耗时。
  > 回归验证：`krea2_turbo_fp8_scaled` 热态 `3.05 s`、`qwen21` 烟雾 `63.319 s` OK、`moss_sft_bf16`（512² 25 步）`57.433 s` OK；最终 `hl-smi` 回落至 `accel0=768 MiB / accel1=20,120 MiB`。

### 4.8 转码流水线加速与 6 个衍生模型离线 FP8 转换（已验收提交）

- **状态**：`accepted_committed`（已于 2026-12-21 通过人工验收并提交推送；基线 `5ae22785b5e0fb6b94e3a33ad8d5d885baf35fc9` → 产品提交 **`2ea6ee4f7838c7b6ef586d38280d7c103e0a46d5`**；Docker Hub `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}` digest `sha256:59de3f3052dd9a4eaf86f9d300bfde89f39f54e0ee99376450b6a08debbb65f5`；证据见 [krea2-transcode-pipeline-2026-12-21.json](../evidence/krea2-transcode-pipeline-2026-12-21.json)）。
- **根因定位（`50.11 s` 实测拆解）**：
  - 服务器 `MEMBLAZE P6536DT0320M00`（`FW 0A1022M0`，`media_errors=0, percentage_used=0%, available_spare=100%`）上 2026-07 写入的老文件 `O_DIRECT` 纯盘读跌至 `0.26–1.79 GiB/s`（`2Krea2Edition` `0.52 GiB/s`、`moody_v50` `0.36 GiB/s`），而 2026-12 新写块稳定在 `3.09–3.76 GiB/s`，叠加 `mmap` 128 KiB 缺页放大、首次 HPU 算子编译（`+4.7 s`）及未钉住内存 D2H 分配拷贝（`6.49 s`）。
- **代码优化（任务 3）**：
  - `comfy/quant_ops.py`：`e4m3_max_finite_mag_u8` / `e4m3_needs_rescale_u8` 改为 OpenMP 并行规约（16 线程，1 亿元素 `15.31 ms` / `4.76 ms`）。
  - `comfy/ldm/krea2/hpu.py`：张量按 `data_ptr()` 顺序化 + 滑动窗口 `MADV_WILLNEED`（`lookahead=4`）+ 双缓冲 pinned H2D/D2H（单槽上限 `128 MiB`，超大层自动回退；实测 `12.8 GB` D2H `6.49 → 1.05 s`），4 抽样层与原直接路径逐位一致。
  - `scripts/gaudi/convert_krea2_fp8.py`：修复 `--device hpu` 自动导入 `habana_frameworks.torch`，加入偏移排序、`MADV_WILLNEED` 与双缓冲 pinned 拷贝。
- **离线转换与线上 `:8189` 验证（任务 2，全部旧文件保留未动）**：
  - `redcraft23...2Krea2Edition`：原 `0.52` → 新 **`3.71 GiB/s`**（`3.46 s`）；原文件在线冷转码 **`50.11 → 13.73 s`（`3.65×`）**；转换后冷/热 `33.93* / 3.05 s`。
  - `redcraft23...30Krea2`：原 `1.79` → 新 **`3.76 GiB/s`**（`3.25 s`）；转换后冷/热 `28.63* / 3.03 s`。
  - `darkBeast...KREA2FP8`：原 `0.71` → 新 **`3.68 GiB/s`**（`3.33 s`）；转换后冷/热 **`12.02 / 3.04 s`**。
  - `moodyKrea2Mix_v50`：原 `0.36` → 新 **`3.69 GiB/s`**（`3.48 s`）；转换后冷/热 **`11.28 / 3.00 s`**。
  - `moodyCutieMixKrea2_v30`：新 **`3.70 GiB/s`**（`3.47 s`）；转换后冷/热 **`11.59 / 3.08 s`**。
  - `Krea2PhotorealEroticMergev1`：原 `3.09` → 新 **`3.16 GiB/s`**（`3.88 s`）；转换后冷/热 **`11.11 / 3.03 s`**。
  - > \* 注：前两次冷跑包含新容器首次 Krea2 Phase 4 + Qwen3-VL + WanVAE 图编译开销；第 3–6 个转换模型已消除该一次性编译，冷加载含 CLIPLoader/VAELoader/8 步推理仅 `11.1–12.0 s`（纯 DiT `fast_disk` 加载 `~2.8–2.9 s`）。
