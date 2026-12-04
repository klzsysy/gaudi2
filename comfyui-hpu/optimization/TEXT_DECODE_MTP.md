# Qwen3.5 9B 文本解码、GDN 递推与 MTP 投机执行优化

本文整合 MOSS 与 Qwen-Image 2.1 共用的 **Qwen3.5-9B**（24 层 GatedDeltaNet + 8 层 Full Attention + 32 层 MLP + `lm_head [248320, 4096]` + 可选 1 层 MTP 投机头）从 `7.2 tok/s` 到 **`237–280 tok/s`（39× 跨越）** 的全链路优化数据、硬件根因消融、GDN 演进、13 核 TPC-C 套件与失败候选。权重量化见 [TEXT_PRECISION](TEXT_PRECISION.md)。

---

## 1. 物理瓶颈与端到端吞吐演进总表

单 token 解码是典型的 **Memory-Bound** 负载：BF16 单步逻辑权重 `15.87 GB`（算术强度 `~1.0 FLOP/B`）、FP8 单步 `7.93 GB`（`1.82 FLOP/B`），远低于 Gaudi2 FP8 MME 岭点 `353 FLOP/B`；即便引入 MTP（`M=4/8`），算术强度仍仅 `7.1–13.8 FLOP/B`。因此核心优化原则是：**消除主机/recipe 空档 → 压低每层 TPC/GDN 串行耗时 → 用 MTP 摊薄每接受 token 权重读量并抬升小 `M` 带宽**。

| 阶段 / 里程碑（提交） | 权重与模式 | 吞吐 (`tok/s`) | 4096 自然扩写 / 固定轨迹 | HBM 流量/接受 tok | 持续 HBM 带宽 (占 2.45 TB/s) | 关键突破 |
|---|---|---:|---:|---:|---:|---|
| 原始 INT8 ConvRot | INT8 单步 | `7.2` | `102 s` (737 tok) | — | — | 每层重复反量化 + 缺编译 |
| BF16 常驻 + 区域编译 (`dfca7cd6`) | BF16 单步 | `42.8` | `41.7 s` (1784 tok) | `18.43 GB/t` | `0.801 TB/s` (`32.7%`) | MLP/Attn/norm/conv+delta 编译 |
| BF16 直接 GDN+SDPA+整步 (`92d15ff7`) | BF16 单步 | `70.8–84.4` | `25.18 s` (1784 tok) | `16.56 GB/t` | `1.17–1.41 TB/s` (`47.7–57.5%`) | 省 8 槽 deferred、`306→84` recipes/t |
| FP8 整步解码 (`07fedda3`) | FP8 单步 | `70.0` | `27.27 s` (1909 tok) | `8.73 GB/t` | `0.630 TB/s` (`25.7%`) | 权重减半，但受图外控制与空档制约 |
| 4-tok 回读 + 专用 RoPE + 动态 KV (`a5308be1`) | FP8 单步 | `100–105` | `20.71–20.92 s` (2094 tok) | `8.71 GB/t` | `0.893 TB/s` (`36.4%`) | `18` recipes/t，新容量首步 `53 s → 0.6 s` |
| **PE+MTP M2 模块化编译 (`96a337d5`)** | FP8+MTP (`auto`) | **`132–141`** | **`14.43 s`** (`tree3s1 13.80 s`) | **`5.32 GB/t`** (`-38.9%`) | `0.802 TB/s` (`32.7%`) | 6 模块编译 + `[B,T,C]` GDN + 树 SDPA，冷启 `89.7→33.6 s` |
| **PE+MTP M3 13 核 + 8 步批量 (`ca0d82e0`)** | FP8+MTP (`auto`) | **`237–280`** | **`5.97 s`** (`thinking=False 2.74 s`) | **`4.72 GB/t`** (`-45.8%`) | **`1.323 TB/s` (`54.0%`, MME 突发 `92.8%`)** | 13 核 TPC-C + `state_i32[19]` 8 步片上批量，**同 shape 下界 `83.43%`**，8189 整图 `32.2→17.1 s` |

---

## 2. 单 Token 解码根因消融与关键修复

### 2.1 真实第 33 步组件带宽与跳过消融（BF16 `dfca7cd6`，核心基线 `20.85 ms`）
- **独立组件带宽实测**：32 层已编译 MLP（`9.66 GB`）已达 **`2.005 TB/s`（81.8% 峰值）**，`lm_head`（`2.03 GB`）已达 **`2.200 TB/s`（89.8% 峰值）**；但 72 个 GDN 小投影仅 `0.628 TB/s`（25.6%）、32 个 Attention 小投影仅 `0.401 TB/s`（16.4%）。这证明**大矩阵本身已接近满带宽，整段平均 33% 是被 24 层 GDN 核心 + 8 层 Attention + 306 recipes/token 串行等待拉低**。
- **跳过消融（核心 `20.85 ms`）**：跳过 24 层 GDN 核心降 `-5.06 ms`（最大项）、跳过 32 层 MLP `-3.54 ms`、跳过 8 层 Attention `-2.11 ms`、跳过 GDN 投影 `-1.44 ms`、跳过 `lm_head` `-0.86 ms`；**同时跳过 GDN 核心与 Attention 暴降至 `9.57 ms`（`-11.29 ms`）**。
- **9 路径单 token 消融（固定 427-token BF16，基线 `10.228 s`）**：仅 GDN 直接更新 `9.347 s (-8.6%)`、仅整步编译 `9.909 s (-3.1%)`、**GDN 直接更新 + 整步编译协同跃至 `6.644 s (-35.0%)`**、叠加 FP32-softmax `FusedSDPA` 达 **`6.533 s (-36.1%)`**（logits RRMSE `0.988%`，2MP 1784-token PE `41.69 → 25.18 s`）。

### 2.2 关键执行期优化与 55s 冷编译根治
- **4-token 批量回读**：消除每步 `.item()` 同步，2MP 1909-tok 交错 PE `27.55 → 26.25 s`（−4.72%，扩写与像素逐元素一致）；8-token 回读收益接近波动，选 4-token。
- **专用原生 RoPE + 紧凑频率表**：保留独立编译边界 `comfy_hpu::qwen35_rope`（相比整图内联反慢 35–39%），交错 1909-tok PE `26.84 → 19.07 s`（−29.0%），整图 `44.37 → 36.59 s`（logits RRMSE `5.18%`）。
- **提示词编辑 55 s 停顿修复（`a5308be1`）**：KV 按 `input_len + max_length` 精确分配导致改一个字或切 `thinking` 触发静态整图重编译（`52.4–53.6 s`）；同时普通 `.clone()` 保留 RoPE 切片 singleton 维步长引起二次 guard 失配。对 KV 容量维做 `mark_dynamic(..., 2)` + RoPE 切片改用 `clone(memory_format=torch.contiguous_format)` 后，13 次跨容量（`4095–19187`）仅编译 1 次，**新容量首个 decode `53 s → 0.56–0.63 s`**，整图编辑 `78.9/89.0 → 26.5/35.3 s`，热态几乎零损耗（`+0.33%`），`batch_as_strided` 归零，1909 行 logits 逐元素一致。

---

## 3. GDN 递推演进（从 19 ms 参考路径到 33.5 µs TPC-C）

1. **MOSS 阶段奠基（`60da4e33` → `a8f42df2`）**：
   - 区域编译使 deferred conv `6.60 → 0.45 ms`、GDN `19.13 → 0.93 ms`；
   - Prefill 采用 2 的幂静态分桶（至少 64，beta/v/log-decay 补零实现恒等更新，避开 SymEngine `evalf` 崩溃），1970-tok 单层 `74.48 → 5.47 ms`，FP32 编码 `1.80 → 0.36 s`（RRMSE `≤2.93e-7`）；
   - FP32 有限 nilpotent 级数并行递推（≤8 行）+ 8 行扩区使固定 MTP 文本 `5.72 → 4.87 s`（4 行需在编译区外 `x.clone()` 避开 `synStatus 26`）。
   - *历史教训（2026-11-12）*：早期 4 列 GDN TPC 核虽局部 `0.185 → 0.084 ms`，但因未对齐累积舍入，导致完整 FP8/BF16 logits RRMSE `5.68% / 1.07%` 及自然样图“茶壶双把手”缺陷而撤回（[补丁](../patches/moss-gdn-tpc-rejected-2026-11-12.patch)）。
2. **M2 布局重构（`96a337d5`）**：原 `[B, 8192, 11]` 最内维 `index_select(dim=2)` 触发标量 gather（仅 conv 耗 `6.41 ms`）；改为**通道末维 `[B, T, 8192]` + 预归一化 FP32 乒乓状态**后，24 层 GDN 核心从 `15.02 → 4.56 ms`（`3.3×`）。
3. **M3 生产 TPC-C 核（`ca0d82e0`，`gdn_recurrence.c`）**：采用 **4×16 打包 FP32 乒乓状态**（消除 24× `2 MB` EDMA 拷贝）+ 合并 BF16 `in_proj_ab` + 1 周期 `v_f32_shuffle_b` + 4 指令 `sum_4_groups` + 10 KiB VLM，24 层单层由 M2 PyTorch `~170 µs` 压至 **`33.5–42.5 µs/L`**，且相对 CPU FP64 **`state_rrmse = 8.72e-8`、`out_rrmse = 1.77e-7`**，彻底解决早期精度问题。

---

## 4. PE + MTP 投机执行（M0 → M2 → M3）硬件审计

跨 checkpoint 复用已有 `qwen3.5_9b` 的 15 个 `mtp.*` 张量（初始 BF16 隔离试验即证实 512-tok 接受率 `1.82–2.10 tok/verify`、吞吐 `+39–42%`），经 M2/M3 彻底工程化：

### 4.1 关键架构跃迁
- **M2（模块化编译，消除 32 层单片退化）**：Habana 1.24.2 在 32 层单片 MTP 图上严重退化（单 verify `34.4 ms`、编译 `74 s`、换容量 `8.33 s`）；拆分为 **6 个原始张量元组复用图**（`8×gdn3 + 8×attn + tree_mask + verify_head + mtp_draft_chain + kv_commit_slot`）后，单 verify 降至 `11.15 ms`、冷编译 `~5 s`、换容量首步 `<0.9 s`；同时融合逆 CDF 采样（`1.355 → 0.085 ms`）、2D 扁平 RoPE 表（`1.00 → 0.127 ms`）、8 层编译式 KV sibling 提交（`2.549 → 0.105 ms`，`24×`）、`FusedSDPA` 树验证（提速 `32%`）及采样步级 `torch.hpu.Event` 计时。
- **M3（13 核 TPC-C + 8 步片上批量环）**：引入 13 枚 TPC-C 核（完整清单元见 [GAUDI2_KERNEL_PLAYBOOK](GAUDI2_KERNEL_PLAYBOOK.md#11-qwen35-9b-pe--mtp-套件13-核提交-ca0d82e0)），将控制状态收敛至单个片上 `int32` 向量 `state_i32[19]`，默认连续排队执行 **`batch_steps=8`** 轮后仅回读 1 次，把 20 个 recipe 间空档压至 **`1.3–3.5 µs`**（`batch_steps=1` vs `8` `256/256` 逐位一致；96-tok 固定轨迹 M3 vs M2 `top-1 = 94/96`，logits RRMSE `5.90%`）。

### 4.2 真实 4096 窗口校准 BMON & 原生时间线对比（扰动 ≤ 1.6%）

| 硬件指标（真实 4096 窗口，`kv_cap=6940`） | M0 基线单步 | M2 `auto` (`96a337d5`) | **M3 `auto` (`ca0d82e0`)** | 变化（M3 vs M0 / M2） |
|---|---:|---:|---:|---|
| 采集扰动 | `-0.70%` | `+0.78%` | **`+0.357%`** | 几乎零扰动 |
| 稳态 Verify 耗时 / 吞吐 | `~10.0 ms` (`100 t/s`) | `15.22 ms` (`150.6 t/s`) | **`8.582 ms/v` (`280.4 t/s`)** | 单 token `3.57 ms` |
| 每接受 Token HBM 流量 | `8.706 GB/t` | `5.324 GB/t` | **`4.719 GB/t`** | 较 M0 **−45.8%** |
| **口径 A：持续 HBM 带宽（占 2.45 TB/s）** | `0.893 TB/s` (`36.4%`) | `0.802 TB/s` (`32.7%`) | **`1.323 TB/s` (`54.0%`)** | MME 突发达 **`2.273 TB/s` (`92.8%`)** |
| **口径 B：同 shape MME+SDPA 下界 (`7.16 ms`)** | — | `47.0%` | **`83.43%`**（600-tok 窗 `87.0%`） | **突破 80% 同架构可持续上限** |
| 设备覆盖率 / 空档 | `62.2%` / `37.8%` | `67.1%` / `32.9%` (`5.03 ms`) | **`86.83%` / `13.17%` (`1.125 ms`)** | 空档 **−77.6%** |
| MME / TPC / EDMA（每 verify） | — | `6.01 / 4.48 / 0.97 ms` | **`5.00 / 2.48 / 0.054 ms`** | EDMA **−94.4%**，TPC **−44.8%** |
| Recipes 提交数 / 功耗 | `18.0/t` / `182 W` | `31.0/v` (`13.5/t`) / `181 W` | **`20.25/v` (`8.42/t`) / `234 W`** | 峰 `299 W`, `44°C`, `1650 MHz` |
| **8189 2MP 完整重算热态（5 轮交错）** | `32.192 s` | `25.660 s` | **`17.135 s`** (`cold 72.0 s`) | **−15.06 s (−46.8%)**，重载快 `2.3×` |

> **剩余 M4 杠杆**：M3 每轮 2 步 draft 仅全词表 `lm_head`（`1.017 GB × 2`）占 draft 流量 `65%`（`0.863 ms`）；若引入 32K–64K Draft Shortlist（不改变目标验证分布），预计可将稳态推进至 `~7.8 ms/verify`（`~300+ tok/s`）。

---

## 5. 文本解码淘汰候选清单（防重踩）

| 淘汰候选 | 实测结果 | 否决原因 |
|---|---|---|
| **32 层单片 MTP 整步编译** | 单 verify `34.4 ms`、冷编译 `74 s`、换容量 `8.33 s` | Habana 1.24.2 调度严重退化，改用 6 模块编译快 `3.09×` |
| **2/4/8 步静态展开 / Lazy HPUGraph** | 4/8 步冷编译 `155–1381 s`（FX 分区旧版占 63 GB RSS）；4 步函数式 Graph `4.17 s` vs eager `2.88 s` | 编译爆炸且热态不如模块化 eager + 8 步片上批量环 |
| **粗粒度 KV 分桶切片 (`256/512/1024`)** | M3 `kv_bucket=512` 反慢 **`+0.75 ms/verify`** (`9.80 vs 9.05 ms`)，M2 `kv_bucket=1024` 冷启飙至 `125 s` | `c.key[:, :, :vcap]` 非连续拷贝叠加冷编译抵消收益 |
| **`FusedSDPA` `valid_seq_len` / `"fast"` / `"None"`** | `valid_seq_len` 出现 **`~100%`** 相对误差；`"None"` 仅省 `2.3 µs/L` 却增 `6.3e-3` RRMSE、`"fast"` 增 `2.8e-2` | 必须保持 `("fp32", False)` + 显式有效前缀 mask |
| **`fuse_stage4=True`** | M3 慢 `1.3%`（`9.05 vs 8.94 s`），M2 换容量重编译慢 `350 ms` | 保持 `gdn3` 与 `attn` 分离编译 |
| **原公式/原生 RoPE 内联进整步编译** | 256-tok 变慢 **`+35.3%..+38.8%`** 且 logits 差 `4.0–4.5%` | 必须保留独立 RoPE 边界或 `qk_norm_rope.c` TPC 核 |
| **单步整 GDN 扩区 / 未初始化 proj 边界** | 吞吐增但两端 GEMM 舍入致 logits RRMSE `~0.99%`；`hpu.rms_norm` 对 FP64 误差增 `1.71×` | 保留正确舍入边界或走高精度 FP32 TPC 核 |
| **两阶段精确 top-k / sparse-parent gather / 单行 deferred commit** | 两阶段 top-k 改变 BF16 同分 tie-break；gather `0.183→0.220 ms`；单行 commit 无净收益 | 均淘汰，采用 3 段分块精确 Top-K TPC 核 |

## 5. Qwen3-VL 8B（FP8 Scaled & BF16）HPU 适配与解码优化（2026-12-03，提交 `11dcfcc6`）

针对 `qwen3vl_8b_fp8_scaled.safetensors`（36 层 GQA、`hidden=4096, inter=12288, 32Q/8KV, hd=128`，252 层 `F8_E4M3` + BF16 `lm_head`，无 MTP 权重）与 `qwen3vl_8b_bf16.safetensors` 在 `TextGenerate` 中的严重退化（原 `3.95 / 5.95 tok/s`，原因：无 `torch.compile`、动态 KV 切片每步变 shape、eager `head_dim=128` RoPE、`readback_size=1` 每步同步及 252 个 eager FP8 Linear）：

- **架构实现**（`comfy/text_encoders/hpu_qwen3vl.py`、`qwen3vl.py`、`llama.py`）：
  1. **模块化编译 + 8 步片上批量环**：6 层/段（共 7 recipes/tok），`pos_i32`/`tok_buf`/`ring_toks[16]`/`pen_mask_u8` 全部驻留设备端，零步间 CPU 同步。
  2. **按需连续增长分桶 KV 缓存 + 共享 `attn_mask` + MME `FusedSDPA("fp32")`**：首分配 `align256(prompt_len + 512)`（WF#11 2778-tok 仅 `3328` 而非 `6898`），超长生成时连续拷贝扩充（`+1024`）且依赖 `mark_dynamic(kc, 2)` 实现零重编译；全 36 层共享每步 1 次计算的 `attn_mask`。
  3. **净胜 TPC 组合（实测消融筛选）**：启用 `rmsnorm_quant`（FP8 `store_norm=0` `-0.99 ms/tok`；BF16 `store_norm=2` `-0.43 ms/tok`，`!add_one` 全 FP32 权重乘对齐 `F.rms_norm`）+ `qwen3vl_qk_norm_rope`（`-0.37 ms/tok`）+ `topk` + `qwen3vl_sample_step`（`-0.13 ms/tok`）；默认关闭 `silu_mul_quant`（保留 Synapse MME↔TPC SRAM 捆绑），删除算力受限的纯 TPC `gqa_decode`。
  4. **预填充优化**：`llama.py` `past_len == 0` 启用原生 RoPE + `FusedSDPA`，并在 Q/K/V 与 gate/up 共享一次动态 FP8 输入量化。

| 模型 | 原 eager 基线 | WF#11 (`pos=2778, cap=3328`) | 短 prompt (`cap=768`) | M=1 Linear 硬件上限 | 32 端口 AXI BMON 读/写 & 带宽 | 8189 整图热态 / `TextGenerate` | 精度（贪婪 / TF Top-1） |
|---|---:|---:|---:|---:|---|---|---|
| **`qwen3vl_8b_fp8_scaled`** | `3.95 tok/s` (`56.0 s`) | **`169.4 tok/s`** (`5.903 ms`, **`42.9×`**) | **`176.3 tok/s`** (`5.671 ms`, **`89.5%`**) | `197.1 tok/s` (`5.074 ms`) | `8.672 / 0.013 GB/tok`（理论 `8.681 GB`），**`1.496 TB/s`**，MME `70.8%` / TPC `8.4%` | **`8.06 s`**（508 tok **`165.1 tok/s`**，峰 `167.7`） | `32/32` 精确 / `31/31` |
| **`qwen3vl_8b_bf16`** | `5.95 tok/s` (`36.0 s`) | **`122.6 tok/s`** (`8.156 ms`, **`20.6×`**) | **`127.4 tok/s`** (`7.851 ms`, **`90.7%`**) | `140.5 tok/s` (`7.120 ms`) | `15.553 / 0.013 GB/tok`（理论 `15.630 GB`），**`1.931 TB/s`**（`77.9%` 峰值），MME `88.1%` / TPC `4.4%` | **`6.87 s`**（219 tok **`117.9 tok/s`**，稳态 `121.7`） | `32/32` 精确 / `31/31` (`cos≥0.9984`) |

## 证据入口
- Qwen3-VL 8B FP8 & BF16 解码适配（提交 `11dcfcc6`）：[qwen3vl-decode-audit-2026-12-03.json](../evidence/qwen3vl-decode-audit-2026-12-03.json)
- PE+MTP M2 & M3：[qwen-pe-mtp-m2-2026-11-19.json](../evidence/qwen-pe-mtp-m2-2026-11-19.json) · [qwen-pe-mtp-m3-2026-11-19.json](../evidence/qwen-pe-mtp-m3-2026-11-19.json)
- 单 token 根因、执行验证与 55s 修复：[qwen21-bf16-single-token-2026-11-15.json](../evidence/qwen21-bf16-single-token-2026-11-15.json) · [qwen21-decode-root-cause-2026-11-15.json](../evidence/qwen21-decode-root-cause-2026-11-15.json) · [qwen21-execution-2026-11-15.json](../evidence/qwen21-execution-2026-11-15.json) · [qwen80-pe-execution-2026-11-16.json](../evidence/qwen80-pe-execution-2026-11-16.json) · [qwen-decode-startup-fix-2026-11-17.json](../evidence/qwen-decode-startup-fix-2026-11-17.json)
- MOSS 早期 GDN / RoPE：[moss-bf16-next-2026-11-11.json](../evidence/moss-bf16-next-2026-11-11.json) · [moss-quality-preserving-2026-11-12.json](../evidence/moss-quality-preserving-2026-11-12.json) · [moss-three-stage-2026-11-13.json](../evidence/moss-three-stage-2026-11-13.json)
