# DiT Attention 精度、布局与片上 RMW SRAM 数据流

本文汇总 MOSS 与 Qwen-Image 2.1 在单卡 Gaudi2 上全部 DiT Attention 路线演进、精度规律、多块 K Flash-RMW 架构与失败候选。底层 Synapse RMW / TPC-C 铁律见 [GAUDI2_KERNEL_PLAYBOOK](GAUDI2_KERNEL_PLAYBOOK.md)，文本 KV Attention 见 [TEXT_DECODE_MTP](TEXT_DECODE_MTP.md)。

---

## 1. 核心数据流演进总览

PyTorch/Bridge 默认编译态下，`sdpa_recomp_fwd` / `QK→softmax→AV` 存在**生产端按 K 分块、消费端按 Q 分块的正交冲突**，迫使完整 `scores` 矩阵落盘 DRAM（2MP 单层 `~9 GB`、4MP 单次前向写放大 `>2 TB`），且非 128 对齐长度存在 `1.455×` MME AXI 写放大。本项目历经 6 代演进，最终通过 **公开 Synapse C API 16 MiB 单 `rmw_s` + 自定义 0-spill TPC-C `expmax` + 零拷贝多块 K Flash-RMW** 彻底解决 DRAM `scores` 往返与高分辨率编译/显存悬崖：

| 演进代际 | 提交 | 目标模型 | 核心技术与数据流 | 关键实测收益与数值特征 |
|---|---|---|---|---|
| **1. 编译单 Head + 混合 FP8 AV** | `700bdb6d` / `f67e7f3f` / `69fe4a54` / `ef16c195` | MOSS BF16 / FP8 V4.1 | 单 head 编译；BF16 `QK` + `softmax_fp8(scale=128)` + FP8 `AV`（`scores` DRAM、`P` SRAM）；移除 8192 上限 + 1536 行整除分批 | 1024² MOSS FP8 DiT `13.07 → 11.36 s`；1088×1936 整图 `35.75 → 28.89 s`（18 组 RRMSE `1.76–3.07%`） |
| **2. Qwen D1：K 中心化 + 128 对齐拆分** | `22e3972a` | Qwen2.1 FP8 | FP32 K 中心化 + 128 对齐主段/尾段 `FusedSDPA fast` + 统计合并（首层保留原路径） | 2MP DiT `15.24 → 11.00 s`（−27.9%）；HBM `1.386 → 0.873 TB`（−37.0%）；76 组 FP64 误差 `≤2.78%`，16 步轨迹 RRMSE `≤7.73%` |
| **3. Qwen D2 方案 A：公开 Synapse RMW** | `0818699b` | Qwen2.1 FP8 | 4-Persistent 基地址 + 逻辑 `split/concat` + 双槽 16 MiB RMW (`SOFTMAX_HF8_1C`) + 尾段合并；BF16 `q` 预缩放对齐 D1 舍入 | 单层 `9.41 → 8.23 ms`，HBM 写 **`-41.3%`**，MME+SM 重叠 **`+106.4%`**，**76/76 与 D1 逐位一致 (`MAE=0`)** |
| **4. MOSS RMW 1B → `moss_expmax_fp8`** | `f0a3235c` → `0050e880` | MOSS FP8 V5.5 | 初期 128 对齐哨兵列 `qk_dim=192` + `SOFTMAX_HF8_1B`；P1 升级为 `moss_expmax_fp8`（16 KiB VLM 0 spill）+ **单 `rmw_s` / 4 槽 `psec`** + `gh=6, tile=480, qk_dim=128` | 单层 `9.26 → 4.68 ms` → Attention 内 MME 活跃 **`97.7%`**，`tpc_softmax` MME 外露 `24.3 → 3.9 ms`，42L RRMSE `6.46%` 优于 P0 |
| **5. Qwen BF16 多块 K Flash-RMW** | `f4746b31` | Qwen2.1 BF16 | **0-VLM 原地 RMW** `qwen_expmax_bf16` (`inputsReusability=1, ws=256B, sym4` 尾数修正) + 零拷贝多块 K (`K_blk≤10240`, `B_k=1/2/3`) + `gh=2/1` | 2/3/4MP 8 步 DiT `1.61–1.92×`，2MP HBM 写 **`-85.2%`**，4MP 显存 `78.9 → 18.4 GiB`，32L vs FP32 `cos=0.99917` |
| **6. Qwen FP8 多块 K Flash-RMW (P2→P3)** | `6c980e93` → **`72eef976`** | Qwen2.1 FP8 | 单 `rmw_s` + 4 槽 `p_secs` 启用 **FP8 MME `P×V` (`865 TF/s`)**；P3 以 **0-LUT 解锁 27 KiB VLM** (`k_pad≤14336`) + 12 指令直接 `u8` FP8 编码/精确量化求和 + `256` 对齐（3MP 1 块 / 5MP 2 块） | 2/3/4MP DiT `8.98/17.38/29.80 → 6.59/11.36/17.47 s`（5MP `26.01 s`），`tpc_softmax` 外露 **`-89.2%..-97.0%`**，2MP PSNR 反升 **`29.27 → 30.53 dB`** |

```mermaid
flowchart LR
    QK["BF16 QK^T (MME, d=128)"] --> S["BF16 S (Single <=16 MiB RMW SRAM, 2 slots)"]
    S --> EM["0-spill TPC expmax (0-LUT 27 KiB VLM / 0-VLM)"]
    EM --> P["FP8 P (4-slot non-RMW p_secs) or BF16 P inplace"]
    P --> PV["FP8 / BF16 P x V (MME) -> Multi-K-Block Merge"]
```

---

## 2. 关键硬件与精度规律

### 2.1 为何 `QK^T` 保留 BF16 而仅 `P×V` 走 FP8？
1. **精度硬约束**：MOSS 18 组真实层实测全 FP8 `QK/AV` 在敏感末层 RRMSE 达 **`18.5%–48.1%`**（加逐 head/逐行 scale 与 K 中心化最佳仍 `8.57%`）；P1 复测 42 层 FP8 `QK^T` 使 RRMSE 由 `6.5%` 恶化至 **`9.99%`**。
2. **窄头维 `d=128` 无算力红利**：MOSS P1 实测 `d=128` 下 FP8 `QK^T` 与 BF16 `QK^T` 单层 MME 耗时几乎完全持平（**`3.203` vs `3.204 ms/L`**）。保留 BF16 `QK^T` + 启用 FP8 `P×V` 兼顾了画质与极限速度。
3. **Attention MME 活跃期效率天花板**：即便在 Qwen FP8 Phase-3 中 MME 时间线活跃度高达 **`78–87%`**、Linear 活跃效率达 `92–96.5%`，Attention MME 活跃期算力效率仍停留在 **`37–40%`**——这是 `d=128` 窄收缩/输出维低算术强度与 `16 MiB` RMW 容量的硬件物理约束。

### 2.2 数值精度与缩放设计要点
- **BF16 预缩放 ULP 陷阱与 `sym4` 修正**：纯 BF16 若将 `128*log2(e)` 直接预乘入 `Q/K`，BF16 差值量化会造成 `~2%` RRMSE；改为预乘 `sqrt(128*log2(e)/185)`、在 TPC 内做完 `m_cur - x` 后再乘 `185.0f` 并配移位对称二次尾数修正 `0.2269791*t^2 + 0.94233699`，可将单层误差中位数压至 **`0.326%`**（32L vs FP32 `RRMSE=4.08%`，与基线 `3.41%` 同级）。
- **FP8 直接 `u8` 位编码与精确配分函数求和**：Phase-3 改用 `QWEN_FP8_EXPMAX_Q_SCALE = 8*log2(e)/sqrt(128)` 与安全偏置 `bsafe = (118.9057 - mf) - 0.004*|118.9057 - mf|`（确保 `u8 ≤ 119 = 240.0` 永不溢出 `120 = NaN`），并用 `v_convert_f8_to_bf16_all_b(pf)` 对**实际进入 MME `P×V` 的量化后权重**求和，一举消除分母偏差，使 2MP 8 步 VAE RGB PSNR 相对原 FP8 基线从 `29.27 dB` 升至 **`30.53 dB`（`+1.26 dB`）**。
- **厂商 `softmax_fp8` 既有误差边界**：高分散高斯输入下厂商 `softmax_fp8` 相对 FP32 softmax 误差达 `6.63–8.83%`（CPU 显式 FP8 量化参考 `2.75%`）；且 `softmax_fwd_hf8` 的 `FUSED_ADD` 模式忽略 `-inf` 掩码，不能直接用于非 128 对齐零填充键（误差 `2.92%`）。

### 2.3 多分辨率扩展与防编译悬崖调度
- **多块 K 零拷贝分块**：当 `KV` 超过单块上限（BF16 `K_blk ≤ 10240`，FP8 Phase-3 `K_blk ≤ 14336`）时，按 `k_head_stride_elems` 零拷贝绑定逐块 K/V 切片并增量合并，确保 2MP–8MP+ 维持 `tile ≥ 384`。Phase-3 支持 `256` 对齐 `tail_256` 后，**3MP 并入单块 (`13568`)**、**5MP 缩为双块 (`11008+10752`)**。
- **`group_heads` 降档**：大分辨率保持 `gh=4`（2MP）/ `gh=2`（3MP/4MP）/ `gh=1`（5MP+），避免 Synapse 编译二次方爆炸（4MP `gh=8` 曾耗 **`282 s`**，5MP `gh=4` 耗 **`128 s`**），将 4MP 冷启由基线 `83.4 s` 压至 **`19.4 s`**。

---

## 3. 已证伪的 Attention 淘汰候选总表

| 淘汰候选 | 实测数据与现象 | 否决原因 |
|---|---|---|
| **PyTorch/Bridge 编译器引导（26 组配置）** | 覆盖 flash slicing、layered pipeline、attention seeds、32/40 MiB SRAM、user_bundle_id、query 折叠；耗时 `9.29–11.05 ms` | 全部无法消除 scores 落 DRAM；`24 MiB` SRAM 甚至破坏逐元素一致 |
| **共享动态 SDPA** | 单测通过，真实第 6 步 `SIGSEGV`（[补丁](../patches/rejected-shared-dynamic-sdpa.patch)） | 运行时崩溃，改用模型所属区域编译 |
| **厂商 `FusedSDPA` 默认 / `softmax_fwd_bf16`** | MOSS BF16 `3.60 vs 3.39 ms`；Qwen RMW 精确 `softmax_fwd_bf16` 达 `18.23 vs 9.41 ms` | 均慢于最终路径 |
| **FP32 softmax / FP16 输入** | Qwen 2MP 分别达 `64–65 ms` / `77 ms`（对照 `18.2 ms`） | 慢 `3.5–4.2×` |
| **全 FP8 `QK^T` (`d=128`)** | MOSS `3.203 vs 3.204 ms/L`，RRMSE 恶化至 `9.99%`（早期 `18.5–48.1%`） | 无速度增益且画质恶化 |
| **16 MiB RMW 内同放 `S+P` / 2 个 RMW Section** | 同放 `S+P` 慢 `+23..+50 ms`；双 RMW Section `4.3 → 7.5 ms/L` | 迫使 `tile` 缩至 `192–288` 或插入全卡屏障 |
| **2-block K Flash-RMW 用于 2MP MOSS** | `4.36–4.58 ms/L` 慢于单块 `psec4` | 单块已在 16 MiB 甜点内 |
| **单块 K (`B_k=1`) 用于 4MP/5MP Qwen** | `tile` 缩至 `216/168`，`MME:av` 慢 `2×`（`30.6 vs 15.2 ms`） | 必须启用多块 K 保持 `tile ≥ 384` |
| **`pv256`（V 补 128 列 1 让 MME 算 `P@1`）** | 32 层 `attn +8..10 ms`、`pre +29..56 ms`、`post1 +208..429 ms` | V/O 宽度与 HBM 流量翻倍，三子图全败 |
| **单次读 `row_vlm` 用于 BF16 `expmax`** | 触发 38 次 VRF spill（`19.2 KiB > 16 KiB`），4MP 慢 `+46%`（`46.1 vs 31.5 ms`） | BF16 用 0-VLM 2-pass 更快；FP8 需 0-LUT 才能无 spill 解锁 27 KiB |
| **2048-query 切分 + 8160 整 block（D2 首轮）** | `MaxInUse +11.31 GiB`，蓝衣变体 MAE `7.334`，scores 仍落 DRAM | 副作用与收益失衡，已撤回（[补丁](../patches/qwen-d2-withdrawn-2026-11-17.patch)） |
| **Prefix 稳定缓冲 / 分段 KV 合并** | 稳定缓冲省 `≤0.34%`（~`0.01 s/图`）却增 `8.56 GB` 显存；分段 KV 反慢 `13–16%` | 保留原 prefix cat 物化 |
| **直接 SCAL/QMAN 原型** | 核心 `6.63 ms`，但 `gates.cpu()` 同步 + staging copy 致端到端 `11.6–14.0 s` | 破坏框架异步流水，慢于公开 Synapse RMW |
| **FP8 概率 `scale=2048` / 早期 256–2048 短序列切块 / 倒序 head** | `scale=2048` 产生 NaN；短序列切块慢 `7–12%`；倒序 head 慢 `4–11%` | 全部淘汰 |

## 证据入口
- MOSS 早期/断点/三阶段：[moss-fp8-deep-2026-11-12.json](../evidence/moss-fp8-deep-2026-11-12.json) · [moss-resolution-fix-2026-11-12.json](../evidence/moss-resolution-fix-2026-11-12.json) · [moss-three-stage-2026-11-13.json](../evidence/moss-three-stage-2026-11-13.json)
- Qwen D1 / D2 方案 A & B：[qwen-d1-2026-11-17.json](../evidence/qwen-d1-2026-11-17.json) · [qwen-d2-2026-11-17.json](../evidence/qwen-d2-2026-11-17.json) · [qwen-d2-plan-b-2026-11-18.json](../evidence/qwen-d2-plan-b-2026-11-18.json)
- MOSS P1 / Qwen BF16 / Qwen FP8 P2 & P3：[moss-fp8-dit-p1-2026-11-23.json](../evidence/moss-fp8-dit-p1-2026-11-23.json) · [qwen21-bf16-dit-opt-2026-11-23.json](../evidence/qwen21-bf16-dit-opt-2026-11-23.json) · [qwen21-fp8-dit-p2-2026-11-26.json](../evidence/qwen21-fp8-dit-p2-2026-11-26.json) · [qwen21-fp8-dit-p3-2026-11-26.json](../evidence/qwen21-fp8-dit-p3-2026-11-26.json)
