# Qwen-Image 2.1 Turbo DiT 优化与全分辨率基准（BF16 & FP8）

本文合并 Qwen-Image 2.1 Turbo DiT（32 层、`dim=4096`、`32×128` heads、`FFN=12288`，8 步 `euler` + `ManualSigmas`，`CFG=1.2`，`QwenImage21Cache device=auto`）从首版适配至 Phase-3（`72eef976`）的全部关键实测数据、硬件 BMON 审计、画质精度与淘汰路径。文本 PE 详据见 [TEXT_DECODE_MTP](TEXT_DECODE_MTP.md)，VAE 详据见 [VAE_WAN22](VAE_WAN22.md)。

---

## 1. 模型规格与全分辨率基准总表（1MP – 5MP）

- **权重规模**：BF16 `qwen_image_2.1_turbo_bf16.safetensors`（`14.23 GB`，265 张量）；FP8 `qwen_image_2.1_turbo_fp8.safetensors`（`7.25 GB`，192 个 block Linear 转 E4M3 安全范围 224，权重最大 RRMSE `2.657%`，其余 norm/条件/输入输出保留源精度）。
- **单次 2MP 逻辑矩阵工作量**：192 个 Linear 合计 `113.90 TFLOP`，BF16 `QK/AV` 约 `36.82 TFLOP`；理论 MME 算术下界：纯 BF16 `~356 ms`、混合 FP8（Linear + `P×V` FP8，`QK^T` BF16）`~200.8 ms`（极限比 **`1.77×`**，而非 2.0×）。

### 1.1 独立单卡 8 步 DiT 全分辨率热态对照（同 `workload.json`, `pos_text=1150, neg_text=447`）

| 分辨率 (`W×H`, `Q`, `KV_pos`) | BF16 基线 | **BF16 终版 (`f4746b31`)** | FP8 基线 (`26a170f9`) | FP8 P2 (`6c980e93`) | **FP8 P3 (`72eef976`)** | FP8 P3 vs 原 FP8 / vs BF16 | 冷启耗时（FP8 基线→P3） | 独立 `MaxInUse`（BF16→FP8 P3） |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **1MP** (`1024²`, `4096`, `5246`) | — | — | — | `3.244 s` | **`3.243 s`** (`warm_2 3.180`) | — | `5.90 s` | `— → 9.39 GiB` |
| **2MP** (`1088×1920`, `8160`, `9310`) | `16.825 s` | **`10.463 s`** (`1.61×`) | `8.977 s` | `6.818 s` | **`6.592 s`** (`pos/neg 401/389 ms`) | **`1.362×`** / **`1.59×`** | `13.82 → 8.77 s` | `38.7→17.1` / `28.3→10.00 GiB` |
| **3MP** (`1328×2368`, `12284`, `13434`) | `33.882 s` | **`18.860 s`** (`1.80×`) | `17.377 s` | `11.853 s` | **`11.361 s`** (`1-blk!`) | **`1.530×`** / **`1.66×`** | `28.57 → 12.63 s` | `57.0→17.6` / `50.7→10.64 GiB` |
| **4MP** (`1536×2720`, `16320`, `17470`) | `54.020 s` | **`28.158 s`** (`1.92×`) | `29.802 s` | `17.943 s` | **`17.466 s`** (`2-blk`) | **`1.706×`** / **`1.61×`** | **`83.44 → 19.43 s`** (`4.30×`) | `78.9→18.4` / `80.3→11.10 GiB` |
| **5MP** (`1712×3056`, `20437`, `21587`) | OOM 风险 | **`41.123 s`** (`B_k=3`) | — | `26.916 s` | **`26.009 s`** (`2-blk!`) | 快于基线 4MP / **`1.58×`** | `29.28 → 27.84 s` | `18.94` / **`12.11 GiB`** |

### 1.2 线上 `8189` 端到端热态实测（提交 `72eef976`，含 `VAE 417 ms` + `Save`）

| 线上场景（固定 caption 或缓存 PE） | BF16 整图 (`DiT`) | **FP8 P3 整图 (`DiT`)** | 显存 (`hl-smi`) | 一致性与回归 |
|---|---:|---:|---:|---|
| `512×512`（`<4096` 回退） | `2.080 s` | `3.014 s` (`2.835 s`) | `33.4 GiB` | 回退路径正常 |
| `1MP (1024²)`（`Q=4096` 边界） | `5.074 s` | **`3.804 s`** (`3.195 s`) | `31.0 GiB` | 入口边界正常 |
| **`2MP (1088×1920)` 缓存 PE（3 轮）** | `11.61–12.19 s` (`10.42 s`) | **`7.65–8.14 s`** (**`6.44–6.56 s`**) | `31.3 GiB` | A/A 与 `/free` 重载 **`MAE=0.0`** |
| `2MP` 完整重算（含 PE+MTP） | `14.77 s` (PE `2.77 s`, `thinking=False`) | **`15.10–16.50 s`** (PE `6.0–7.3 s`, `thinking=True`) | `31.3 GiB` | 全链路无缓存端到端 |
| `3MP (1328×2368)` | `20.408 s` | **`13.780 s`** (`11.370 s`) | `32.4 GiB` | 冷启 `15.07 s`（1-blk） |
| **`4MP (1536×2720)`** | `29.866 s` (`VAE 0.825 s`) | **`20.425 s`** (`17.428 s`, `VAE 0.891 s`) | **`33.1 GiB`** (BF16 `46.4`) | 比 BF16 快 `9.44 s` 且省 `13.3 GiB` |

---

## 2. FP8 与 BF16 DiT 的分阶段演进账本

### 2.1 FP8 2MP 8 步 DiT 全历程（`17.21 s → 6.44 s`，总提速 `2.67×`）
| 阶段 / 提交 | 关键改动 | 2MP DiT 热态 | 单次 `neg` 前向 / HBM 流量 | 精度 / 画质要点 |
|---|---|---:|---:|---|
| 首轮 FP8 (`11-15`) | 192 Linear 原生 FP8，未编译 FFN，KV off | `17.205 s` | `1,081 ms` / `1.892 TB` | 权重最大 RRMSE `2.66%` |
| FFN 区域编译 (`07fedda3`) | 放开 FP8 SwiGLU FFN 区域编译 | `15.185 s` | `950 ms` / `1.431 TB` (`-24.3%`) | 3 组实测 FP64 误差比优于 eager |
| **D1 Attention** (`22e3972a`) | K 中心化 + 128 对齐 KV 拆分 + fast softmax（首层原路径） | `10.995 s` | `662.5 ms` / `0.873 TB` (`-37.0%`) | 16 步 RRMSE `≤7.73%`，原图 PSNR `34.04 dB` |
| **D2 首轮（已撤回）** | 8160 prefix 整 block + 2048-query 切分 | `8.945 s` | `537.0 ms` / `0.643 TB` | **撤回**：`MaxInUse +11.31 GiB`，蓝衣 MAE `7.334`，scores 仍 DRAM |
| **D2 方案 A** (`0818699b`) | 公开 Synapse 16 MiB RMW SRAM (`SOFTMAX_HF8_1C`) + 尾段合并 | `10.386 s` | `625.6 ms` / `0.731 TB`（写 `-41.3%`） | **76/76 与 D1 逐位一致 (`MAE=0`)**，消除显存膨胀 |
| **D2 方案 B** (`26a170f9`) | 拆分子图 + 共享 QKV 量化 + 设备除数 + `max_inflight=2` 限流 | `8.909 s` | `534.7 ms` / `0.492 TB`，峰值 `35.3 GiB` | **20 组图 & 16 步与 A 逐位一致 (`MAE=0`)**，TPC-other `191→112 ms` |
| **Phase-2** (`6c980e93`) | 新增 5 枚 0-spill TPC 核 + 多块 K **FP8 `P×V`** RMW SRAM + 3 段块融合 | `6.818 s` | `389.9 ms` / `0.439 TB`（EDMA `-98.3%`） | 2MP 8 步 VAE RGB vs 原 FP8 `PSNR=29.27 dB` (`MAE=2.37`) |
| **Phase-3** (`72eef976`) | 0-LUT 27 KiB VLM (`k_pad≤14336`) + 直接 `u8` FP8 编码/精确求和 + `256` 对齐 | **`6.592 s`** (8189 `6.44–6.56`) | **`385.6 ms`** (`pos 400.7 ms`，softmax 外露 `-89..97%`) | **画质反升至 `PSNR=30.53 dB` (`+1.26 dB`, `MAE=2.02`)** |

### 2.2 BF16 DiT 演进摘要
- **早期编译优化**（`9f2ff96e` → `17b4b231`）：1024² 直接图接入 FFN 编译 `8.26 → 7.73 s`；1.2MP (`832×1504`) 接入原生 PAIRWISE RoPE + 无 mask attention 编译（保留投影/RMSNorm 舍入边界与有 mask 前缀原路径，消除整图 1.70 MAE 偏移），DiT **`8.089 → 4.006 s`**（−50.5%，12 组 block 与 6 组完整 PNG 逐像素一致，峰值 `76.6 → 60.3 GiB`）。
- **多分辨率 RMW SRAM 优化**（`f4746b31`）：新增第 20 枚 0-VLM 原地 RMW 核 `qwen_expmax_bf16`（`sym4` 修正）+ 零拷贝多块 K Flash-RMW（`K_blk≤10240`）+ 块级 3 段编译融合，2/3/4MP 8 步 DiT 提速 **`1.61× / 1.80× / 1.92×`**，峰值显存暴降 **`55.8%–76.7%`**（4MP 省 `60.5 GiB`），2MP/3MP/4MP 8 步 VAE RGB 对基线 `PSNR = 30.20 / 38.32 / 29.75 dB`。

### 2.3 图片编辑（I2I）Step-0 Prefix Fill 优化（`32d3c526`，2026-11-28..29 已验收）
- **瓶颈定位**：当参考图输入 `TextEncodeQwenImage21` 且 `resolution=0`（`1760×1760`，`12,100` patch）时，DiT Step-0 prefix fill（`prefix_len=12,335`）存在三处冗余：（1）`_modulated_norm` 在 `prefix_len == x.shape[1]` 时对全序列算两遍 `adaln`；（2）`block_causal_attention` 中 `seg1` 未掩码图像段未接入 BF16/FP8 RMW SRAM；（3）`seg0`/`seg2` `bool` 掩码触发未融合 eager SDPA（仅 `seg2` 就占 `10.44 ms/L × 32 = 334 ms`）。
- **核心改动**：修正 `_modulated_norm`/`_gated_residual` 边界；`hpu.prefix_segment_attention` 对 bool 文本段单次缓存 BF16 additive mask 走 `FusedSDPA`（`10.44 → 1.23 ms/L`），对 `Q >= 4096` 图像段路由至现有生产 BF16/FP8 RMW SRAM 核；FP8 prefix fill 通过 `hpu.prefix_fill_attn_fp8` 共享一次 `qwen_res_adaln_quant` 输入量化喂给 Q/K/V（`4.74 → 3.71 ms/L`）。
- **实测收益（配合 P0 Vision/CLIP 优化）**：
  - BF16 DiT `res=0`：`step0` `2.764 → 1.903 s`（`1.45×`），8 步总耗时 `6.12 → 5.260 s`，`res=1024` `3.045 s`；对无 RMW 基线配对画质 `PSNR = 31.62 dB`（logo `res=0`）/ `33.01 dB`（logo `res=1024`）/ `34.69 dB`（2MP T2I），A/A `MAE = 0.0`。
  - FP8 DiT `res=0`：`step0` `1.881 → 1.287 s`（`1.46×`），8 步总耗时 `4.084 → 3.496 s`，`res=1024` `2.025 s`（自然照片 `PSNR = 35.12 dB`，A/A `MAE = 0.0`）。
  - 10 组不同 prompt 长度连续运行均 `0` 条 `recompile_limit` / `batch_as_strided` 告警。

---

## 3. 硬件利用率与校准 BMON 审计（单次 32 层前向）

| 指标（单次前向） | BF16 2MP (`f4746b31`) | BF16 4MP (`f4746b31`) | FP8 2MP `pos` P2→**P3** | FP8 3MP `pos` P2→**P3** | FP8 4MP `pos` P2→**P3** |
|---|---:|---:|---:|---:|---:|
| 设备耗时 | `1058 → 653.5 ms` | `3423 → 1777 ms` | `428.0 → 400.7 ms` | `735.6 → 717.8 ms` | `1138.7 → 1084.5 ms` |
| **MME 活跃占比** | `56.5% → 81.9%` | `63.1%* → 82.4%` | `76.7% → 79.4%` | `82.8% → 87.1%` | `84.3% → 87.0%` |
| **MME 加权算力利用率** | `33.6% → 54.5%` (`neg 56.8%`) | `25.5% → 49.2%` | **`46.9% → 50.1%`** (`neg 50.7%`) | `47.4% → 48.5%` | `45.9% → 48.2%` |
| BMON HBM 总量 / 写入 | `1680→670 GB` / 写 `-85.2%` | 带宽 `1.78→0.92 TB/s` | `493.4 GB` (`1.15 TB/s`, P2) | `898.2 GB` (`1.22 TB/s`, P2) | `1483 GB` (`1.30 TB/s`, P2) |
| `tpc_only` 暴露 | `291.1 → 96.5 ms` | `269.5 ms` | `83.1 → 63.5 ms` | `98.9 → 68.6 ms` | `147.1 → 101.3 ms` |
| `tpc_softmax` 外露 | `41.5 ms` | — | **`21.3 → 1.49 ms` (-93%)** | **`31.6 → 0.94 ms` (-97%)** | **`51.2 → 5.55 ms` (-89%)** |
| EDMA 外露 / 功耗 | `3.3 ms` / `443 W` | `438 W` | `0.70 ms` / `399–426 W` | `0.16 ms` / `445 W` | `0.18 ms` / `448 W` |

### 关键瓶颈诊断与整图 7 阶段审计（2026-11-25 完整 BMON）
1. **Linear 已触顶，Attention 受限于 `d=128` 窄维**：纯 BF16 Linear 实测 `416.9 TF/s`（**`96.5%`** 峰值），FP8 Linear 达 `800–806 TF/s`（**`92.4–93.2%`** 峰值）；Attention MME 活跃期效率仅 `37.1–40.0%`，这决定了综合 MME 加权利用率停留在 `~50%` 左右（即便引擎占空比已达 `80–87%`）。
2. **全 BF16 整图 7 阶段热态审计（`17.43 s` 优化 VAE/PE 前，100% 全捕获）**：DiT `9.95 s (57.1%)`、BF16 无 MTP PE `5.58 s (32.0%)`、VAE `1.10 s (6.3%)`、PNG 保存 `0.41 s (2.3%，纯 CPU)`、CLIP `0.36 s (2.1%，FP32 manual_cast 跑 2,337 eager recipes、HBM 198 GB、MME 仅 7.8%)`。
   - **已收割项**：2026-11-25 将 T2I BF16 工作流 PE 切至已验收 FP8+MTP（`5.58 → 2.77 s`、省 `7.3 GiB` 常驻显存）并将 VAE 优化至 `0.417 s`（整图 `17.56 → 14.77 s`）。
   - **跨工作流切换重载陷阱**：当从 i2i FP8-MTP 工作流切回 51 GB 全 BF16 工作流时，触发 `18.82 GB` BF16 PE 卸载与磁盘重载耗去 **`~20.3 s`**（把 17.4 s 热图拉长至 37.7 s）；统一 PE 为 FP8+MTP 同时缓解了跨流重载。

---

## 4. Qwen-Image 2.1 DiT 淘汰候选清单（防重踩）

| 淘汰候选 | 实测数据 | 否决原因 |
|---|---|---|
| **自定义 TPC SwiGLU (`qwen_swiglu_quant` / `silu_deq_24k` / `silu_dq`)** | 独立微基准快 `-9.5..-16.6 ms`，但编译态 `post1` 反慢 **`+11.1..+45.1 ms`**（`6.41–7.81` vs PyTorch `4.97 ms/L`） | 破坏 Synapse GC 将 `gate_up` MME 切片流水馈入 PyTorch `F.silu*u` 的片上 SRAM 捆绑，迫使 400–800 MiB 中间张量落盘 HBM |
| **Raw `fp8_gemm_v2(..., None, None)` + 手写反量化** | 独立 eager 看似快 `-9..-34 ms`，但编译态 `pre` 慢 `+2.9..+29.0 ms`、`post1` 在 2MP/4MP 倒挂（`+5.3 / +18.4 ms`） | Synapse 在 `torch.compile` 内已良好重叠 scaled GEMM 尾标缩放 |
| **`hnd_merge2`（多块 `o_merged` 并入 `HND→NHD`）** | 4MP `POST2` `275.6 → 290.9 ms` (`+15.2 ms`) | PyTorch 原生 `o_merged` 已被 `to_out` 掩盖（暴露仅 `4.6 ms`），融合反而打乱调度 |
| **`em_185` / `em_185_sym4` / FP8 首层混用 BF16** | 慢 `+10..12 ms` 且 32L `pos` RRMSE `6.22–7.22%` 劣于全 32L `em_direct` `5.70%` | 统一全 32 层 `em_direct` 更快更准更简洁 |
| **`em_hyb`（`8704 < k_pad ≤ 10240` 单行 VLM）** | `6.792` vs 0-VLM 2-pass `6.651 ms/L`（随后被 P3 27 KiB 0-LUT VLM 彻底超越） | 吞吐不如 0-VLM / 0-LUT 方案 |
| **`qk_rope` 行并行 / 单行分块 / strip64 / QUAD** | 行并行 `3.68 ms`、单行 `3.49 ms`、strip64 慢 `+3..4.8 ms`、QUAD 仅快 `<0.2%` | 96-tile 2 行交错 4 链 `qwen_qk_rope_fp8.c` (`1.102 ms`) 已贴近 VPU 周期下界 |
| **无尾数修正 `plain4`（BF16）** | Layer 0 FP64 RRMSE `1.07% → 1.85%`，5MP 恶化至 `2.02%` | 必须保留 `sym4` 二次尾数修正 |
| **`dep_fix` / `free_mme` 控制边调整** | `2mp_pos` 反而慢 `+1.8 ms` | 无稳定跨分辨率净收益 |

## 证据与复现入口
- 核心结构化证据：[qwen21-bf16-dit-opt-2026-11-23.json](../evidence/qwen21-bf16-dit-opt-2026-11-23.json) · [qwen21-bf16-last-audit-2026-11-25.json](../evidence/qwen21-bf16-last-audit-2026-11-25.json) · [qwen21-fp8-dit-p2-2026-11-26.json](../evidence/qwen21-fp8-dit-p2-2026-11-26.json) · [qwen21-fp8-dit-p3-2026-11-26.json](../evidence/qwen21-fp8-dit-p3-2026-11-26.json) · [qwen21-edit-p0-p1-audit-2026-11-28.json](../evidence/qwen21-edit-p0-p1-audit-2026-11-28.json)
- 历史演进证据：[qwen21-first-2026-11-13.json](../evidence/qwen21-first-2026-11-13.json) · [qwen21-bf16-2026-11-13.json](../evidence/qwen21-bf16-2026-11-13.json) · [qwen21-fp8-2026-11-15.json](../evidence/qwen21-fp8-2026-11-15.json) · [qwen21-fp8-optimization-2026-11-16.json](../evidence/qwen21-fp8-optimization-2026-11-16.json) · [qwen-d1-2026-11-17.json](../evidence/qwen-d1-2026-11-17.json) · [qwen-d2-plan-b-2026-11-18.json](../evidence/qwen-d2-plan-b-2026-11-18.json)
- 关键筛选与审计脚本：`probes/qwen21_bf16_screen{1..4}.py`、`probes/qwen21_bf16_last_audit.py`、`probes/qwen21_fp8_audit.py`、`probes/qwen21_fp8_screen{1,2,3,3b,3c}.py`、`probes/qwen21_fp8_p3_screen{,_b,_c,_d}.py`、`probes/audit_qwen21_edit_p0_p1.py`
