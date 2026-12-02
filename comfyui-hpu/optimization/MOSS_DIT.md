# MOSS DiT 优化与基准数据（BF16 & FP8）

本文汇总 MOSS Image DiT（42 层、`dim=3072`、`FFN=8192`、`24×128` heads、SiTU 激活 `4*tanh(g/4)*sigmoid(g)*25*tanh(h/25)`）在 SFT BF16、Moody FP8 V4.1（1024²/25 步）及 Moody FP8 V5.5（1088×1936/15 步）上的全部优化路线、校准 BMON 数据、质量精度与失败路径。Attention 通用架构见 [ATTENTION](ATTENTION.md)。

---

## 1. MOSS FP8 V5.5（`1088×1936`, 15 步, CFG=3.0）深度优化总表

目标模型：`Moody-Moss-Mix-V5.5_00001__clean-fp8.safetensors`（185 个原生 E4M3 Linear，42 层权重 `4.756 GB`），`er_sde/simple`，`N_pos=8506 / N_neg=8629`（单次逻辑矩阵计算量 `101.1 / 102.6 TFLOP`，15 步合计 `3.582 PFLOP`，混合理论 MME 下界 `4.80 s`）。

### 1.1 四版本演进对比（基线 → Round 1 → Phase-2 P0 → Phase-2 P1）

| 指标 | 基线 `33cf2d55` | Round 1 `f0a3235c` | Phase-2 P0 `05ec0344` | **Phase-2 P1 `0050e880`** | 较基线总变化 |
|---|---:|---:|---:|---:|---:|
| **8189 HTTP 端到端热态中位** | `18.832 s` | `14.797 s` | `12.927 s` | **`12.328 s`** | **−6.504 s (−34.5% / `1.53×`)** |
| **8189 HTTP 冷启** | `59.375 s` | `40.007 s` | `38.617 s` | **`37.614 s`** | **−21.76 s (−36.6%)** |
| **独立 DiT 15 步热态** | `17.177 s` (`1.145/it`) | `13.451 s` (`0.897/it`) | `11.546 s` (`0.765/it`) | **`10.948 s`** (**`0.727 s/it`**) | **−6.229 s (−36.3% / `1.57×`)** |
| **单次 forward (`pos` / `neg`)** | `572.9 / 567.7 ms` | `450.3 / 442.0 ms` | `378.6 / 380.1 ms` | **`364.0 / 360.2 ms`** | **−208.9 / −207.5 ms** |
| **MME 加权算力利用率（15 步）** | `27.94%` | `35.68%` | `41.57%` | **`43.84%`** | **+15.90 pp** |
| **MME 时间线活跃占比 (`pos`/`neg`)** | `60.1% / 61.5%` | `58.6% / 60.0%` | `70.5% / 71.0%` | **`76.35% / 76.67%`** | **+16.3 / +15.2 pp** |
| **TPC 独占暴露 (`pos`/`neg`)** | `216 / 206 ms` | `173.2 / 164.4 ms` | `101.3 / 100.6 ms` | **`73.7 / 73.1 ms`** | **−65.9% / −64.5%** |
| **15 步 BMON HBM 总流量** | `18.377 TB` | `10.813 TB` | `9.587 TB` | `12.821 TB` (`psec4` 权衡) | **−5.56 TB (−30.2%)** |
| **单次 `pos` HBM 写入** | `326.3 GB` | `70.5 GB` (`-78.4%`) | `51.0 GB` (`-84.4%`) | — | 彻底消除 scores DRAM 写放大 |
| **持续 HBM 带宽（占 2.45 TB/s）** | `1.070 TB/s` (`43.7%`) | `0.804 TB/s` (`32.8%`) | `0.830 TB/s` (`33.9%`) | **`1.171 TB/s` (`47.8%`)** | — |
| **Dynamo Graph Breaks** | `5` breaks / `6` graphs | **`0`** (`pre`+`post` 各 1 图) | **`0`** | **`0`** | 断图清零 |
| **DiT 运行峰值 `hl-smi` 显存** | `32,977 MiB` | `16,926 MiB` | `6,918 MiB` | **`6,783 MiB`** | **−79.4%** |
| **`hl-smi` 功耗 / AIP** | `353 W` / `58.1%` | `366 W` / `61.1%` | `405 W` / `66.7%` | **`424 W` / `69.0%` (peak `74%`)** | `51.5°C`, `1650 MHz` 零降频 |
| **42 层 vs BF16 SDPA RRMSE** | `6.464%` | `6.566%` | `6.701%` | **`6.463%`** (`cos=0.99783`) | **P1 精度优于 P0 且追平基线** |

### 1.2 四大核心发现与落地举措
1. **诊断基线极端分化**：4 个 FP8 Linear 活跃算力已达 **`763–856 TF/s`（88–99% 峰值）**，仅占耗时 `17.2%`；真正瓶颈是 24-head Attention（`62.7%` 耗时、`414 GB/fwd` 流量，含 `N=8506/8629` 非对齐导致 MME `1.455×` 写放大、`1536` padding `+8.35%` 浪费与 head 间完全串行）以及 v0.46.0 `linear_input_act` 返回 `NotImplemented` 引发的 **5 处 Dynamo Graph Break**（使正条件 `ffn_up_gate` 溢写 `+22.3 GB`、比更长的负条件反慢 `5.2 ms`）。
2. **Round 1（`f0a3235c`）**：接入 128 对齐哨兵列 RMW 1B SRAM Attention（`9.26 → 4.68 ms/L`）、在 `comfy/ops.py` 融合 `HPUFP8E4M3Layout` `linear_input_act` 清零 5 处图断、新增 2 枚 TPC 核（`moss_situ_quant`、`moss_qkv_prep`），EDMA 暴降 `83–91%`。
3. **Phase-2 P0（`05ec0344`）**：修复 `moss_situ_quant` 64 行块在 Synapse `bundle_4` 切片下的 **8/24 核空闲饥饿**（改 `stride=1` + 3 阶切比雪夫零除法，`82.9 → 42.9 ms`）；新增 12 KiB VLM `moss_res_adaln_quant` 与 `moss_hnd_scale_quant`（`post_attn_ffn` `5.25 → 3.74 ms/L`）；加入 `_InflightTracker(max_inflight=2)` 根治 raw `synLaunch` UAF 间歇性 NaN（47/47 独立 + 7/7 线上零 NaN）。
4. **Phase-2 P1（`0050e880`）**：新增 `moss_expmax_fp8`（16 KiB VLM 0 spill）+ **单 `rmw_s`/4 槽 `psec`** + `gh=6, tile=480, qk_dim=128`（Attention 内 MME 活跃 `97.7%`，softmax 外露 `24.3 → 3.9 ms`）；`moss_qkv_prep mode=2` 省去 Q/K `SW_LINEAR` 并 256B 成对写置换 `V_fp8`（`27.6 → 20.6 ms`）；新增 15 KiB VLM `moss_hnd_scale_sum_quant` 以 `4h×8r` 打包减少 16× `v_f32_div` 且设 `sum_in` `allRequired=1` 保 `o_proj` SRAM 捆绑（外露仅 `1.94 ms`）。

---

## 2. MOSS SFT BF16 与 Moody FP8 V4.1 历史基准（`1024²`, 25 步, CFG=2.5）

以下记录早期 MOSS 1024² 优化演进（逻辑矩阵总量 `2.496 PFLOP`，BF16 峰值下界 `5.78 s`，混合 FP8 下界 `3.16 s`），供同构 DiT 参考：

### 2.1 SFT BF16 DiT 演进（`37.92 s → 14.13 s`，提速 `2.68×`）
| 里程碑（提交） | 固定 caption DiT | 含编码 / 缓存整图 | 关键经验与数值边界 |
|---|---:|---:|---|
| 初始无编译基线 (`0690d18f`) | `37.916 s` | `40.183 s` | fallback 为空，math SDPA `11.81 ms/L` |
| 模型所属 attention 编译 (`f739cb93`) | `28.217 s` | `30.258 s` | SDPA `11.81 → 3.39 ms`；峰值 `44.4 → 40.1 GiB` |
| 两段编译 + 局部静态 recipe (`05d2a0a5`) | `19.456 s` | `21.519 s` | 保留 modulation/residual 边界（整 block 原型 MAE `7.97`）；13 种变长下动态 recipe 退化 `9.16→13.17 ms`，`force_static_compile` 稳在 `9.21 ms` |
| 条件预计算 (`b1163be0`) | `18.384 s` | `20.524 s` | 消除每请求 50 次 `text_embedder`(0.80s) 与 RoPE(0.54s)；weakref 随 conditioning 释放，RGB MAE `0.115`（A/A 内） |
| Native norm + BLOCKWISE RoPE (`1412e1f7`) | `14.364 s` | `14.617 s` (缓存) | 先验四系数 PAIRWISE (`16.89 s`)，系数检验通过后启 BLOCKWISE（FP64 误差比中位 `0.997`）；Linear 实测 `374–404 TF/s` |
| 单 head 编译 attention (`700bdb6d`) | **`14.134 s`** | **`14.386 s`** (缓存) | 完整 A/B/A 确认省 `0.24 s`，配对 MAE `0.098`（A/A 内） |

### 2.2 Moody FP8 V4.1 接入与长图演进（`1024²/25 步` & `1088×1936/25 步`）
- **原生 FP8 Linear 接入（`2227f7d3`）**：修复重复 metadata 注入、超 240 范围按 224 安全范围除 2 重缩放（RRMSE `≤2.54e-5`）、保留存储 dtype 避开默认解量化；DiT 由 emulated `~205.8 s` 降至 **`12.565 s`**（同源常驻 BF16 对照 `13.749 s`，峰值 `39.5 → 34.8 GiB`）。
- **混合 FP8 AV + FP32 Q/K norm + Block 扩区（`f67e7f3f` → `0995638a`）**：1024²/25 步固定 298-token 完整流程 `18.94 → 17.19 → 15.93 s`，DiT `13.07 → 11.36 → 10.21 s`（缓存单次 `10.70 s`）；90 组真实输入对 FP32 参考 RRMSE 中位 `1.267%`（最高 `4.20%`）。
- **长图 8192 断点与 1536 分批（`69fe4a54` → `ef16c195`）**：移除 `N≤8192` 上限使 1088×1936 25 步整图 `35.75 → 29.57 s`；1536 行整除分批再降至 **`28.89 s`**（−2.54%，18 组长图 block 逐元素一致）。

### 2.3 外部 RTX 5090 历史快照参考（2026-10/11，仅作尺度参照）
- KOBO（`1024²/25 步/CFG2.5` 缓存整图）：SFT BF16 `14.7 s`（本机 Gaudi2 BF16 缓存 `14.39 s`）；INT8 DiT + W4A8 文本 `5.8 s`。
- DSLab：`1024²/25 步` INT8 DiT 采样 `~7 s`（9:16 全图 `8.7 s`）；Niklas Lenz：`1024²/50 步` INT8 中位 `12.81–12.99 s`（扩写另测 `1.4 s`）。（跨机权重/VAE/软件栈不同，仅作体验目标参考。）

---

## 3. MOSS 淘汰候选清单（防重踩）

| 淘汰候选 | 实测结果 | 否决原因 |
|---|---|---|
| **FP8 `QK^T` (`d=128`)** | MME 下界 `3.203 vs 3.204 ms/L`，42L RRMSE 恶化至 `9.99%` | 零速度收益且精度显著下降 |
| **`moss_adaln_quant` (`pre_attn` TPC)** | 整层比 PyTorch `fusedTPCNode_0_1` 慢 **`+7.8 ms/fwd`** (`370.6 vs 362.8 ms`) | 破坏 PyTorch `pre_attn` 与 `qkv` GEMM 的 Synapse SRAM 捆绑 |
| **旧版 TPC SiTU / 24-head 批量 V 量化** | 早期 TPC SiTU 慢 (`0.77 vs 0.52 ms`)；24-head 批量 V 量化虽省 0.35 s 但 4D BF16 广播引入 `1.5%` AV 误差（改 FP32 修正后收益归零） | 分别由 P0 切比雪夫 `stride=1` 与 `moss_qkv_prep` 取代 |
| **自写 LUT `fast_tanh_bf16` / Padé 近似 / 重用 tanh 表达 sigmoid** | 均更慢（`4.84 → 8.01 ms`、`0.525 → 1.35 ms`）或精度更差 | 保留官方全 FP32 `v_tanh_fast_f32` / 切比雪夫 |
| **直接 BF16 native norm / BF16 RoPE** | 敏感层变化分别达 `3.66%` / `3.34%` | 必须保持 FP32 Q/K RMSNorm |
| **BF16 CFG 合批 / 双 block / 整 block 保值扩区** | CFG 合批慢于预计算 (`19.75 vs 18.38 s`)；双 block 无收益；保值恢复边界后 `6.68 vs 6.66 ms` | 无净收益或破坏调制/残差舍入边界 |
| **静态 activation scale / QK scale 移入 softmax** | 输出差异 `1.4–3.9%` 且几乎无收益 (`5.589 → 5.581 ms`) | 缺乏跨 timestep 校准且无净收益 |

## 证据与复现入口
- MOSS FP8 V5.5 审计与三轮优化：[moss-fp8-dit-audit-2026-11-22.json](../evidence/moss-fp8-dit-audit-2026-11-22.json) · [moss-fp8-dit-opt-2026-11-22.json](../evidence/moss-fp8-dit-opt-2026-11-22.json) · [moss-fp8-dit-p0-2026-11-22.json](../evidence/moss-fp8-dit-p0-2026-11-22.json) · [moss-fp8-dit-p1-2026-11-23.json](../evidence/moss-fp8-dit-p1-2026-11-23.json) · 审计脚本 `probes/moss_fp8_dit_audit.py`
- MOSS BF16 & V4.1 历史证据：[moss-bf16-2026-11-11.json](../evidence/moss-bf16-2026-11-11.json) · [moss-fp8-adaptation-2026-11-11.json](../evidence/moss-fp8-adaptation-2026-11-11.json) · [moss-fp8-fusion-2026-11-12.json](../evidence/moss-fp8-fusion-2026-11-12.json) · [moss-evidence-boundaries-2026-11-12.json](../evidence/moss-evidence-boundaries-2026-11-12.json) · [moss-three-stage-2026-11-13.json](../evidence/moss-three-stage-2026-11-13.json)
