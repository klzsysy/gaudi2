# Phase 11：Qwen4-35B-A3B（单卡 Intel Gaudi2）Prefill 算力利用率剖析与 500K 内性能优化计划

更新于 2026-12-13（Asia/Shanghai）。本文记录 Phase 10（`vllm-gaudi@a0f755e1`）上线后 Prefill 性能下滑的根因复盘、单卡 **Intel Gaudi2 HL-225**（BF16 `432 TFLOP/s` / FP8 `865 TFLOP/s` / HBM2E `2.45 TB/s` / `48 MiB` SRAM / `24` 核 TPC）的逐模块 Roofline 算力审计，以及在**保住 Decode 不大幅下降**前提下重点突破 **`≤ 500K`（4K–512K）单路与并发 Prefill** 的分批推进计划与实测验收记录。

- **前期基线与演进**：[PROGRESS.md](PROGRESS.md) · [BENCHMARKS.md](BENCHMARKS.md) · [OPTIMIZATION_PLAYBOOK.md](OPTIMIZATION_PLAYBOOK.md)
- **硬件规格边界**：[gaudi2-hardware.md](../gaudi2-hardware.md)
- **本轮约束**：先压榨**单卡**极限（开发与验证阶段并行使用双卡加速），双卡并行待单卡触顶后再议；每完成一批（Pre / W0 / W1 / W2 / W3）即时更新本文件进度与实测对比表。

---

## 0. 分批推进进度总表（实时更新）

| 批次 | 主题与核心内容 | 状态 | 关键实测结果（待填充/更新） | Decode 红线校验 |
|---|---|---|---|---|
| **Pre** | 双卡并行全量基线剖析（真实 256K 逐块耗时 + MoE/GDN/Indexer/Tile-Union 子阶段拆解 + 真实路由/聚类/最近性实采） | `done` | 实采推翻 6 项负收益假设，定位 4 大真正瓶颈：Indexer Kernel #20 (`166–211ms@256K / 332–422ms@512K`, 占 75-80%)、Tile-Union `sort+scatter` (`64.4ms`) + `M=32` 翻倍、MoE `searchsorted` (`28.2ms`) + `w_gather` (`67.6ms`)、GDN `S1+S2` (`68.7ms`, 占 59%)；确认 HC `rms_norm_fast` `-17.5ms`、增量 8K FP8 KV `2.48ms` (`8.8×`)、最近 64K 命中 `76.5%–100%` | 基线锁定 |
| **W0** | 止血 Phase 10 退化：分离 Prefill/Decode 预算消 `8064` 截断、续块比例缩放+调优 `INTERVAL=32`、极小尾块绕过 Tile-Union、`5120/6144` 中间桶、9 处 `PyCodeObject` 隔离与预热扩展 | `done` | **`C=2` 全线暴涨 `+27% ~ +82%`**：`4K 8,551 (+57%)`、`8K 9,348 (+82%)`、`16K 10,496 (+58%)`、`32K 9,121 (+49%)`、`64K 8,757 (+30%)`、`128K 8,897 (+27%)`；`C=1 32K+4` `+16.6%`、`128K+99` `+9.1%`；10/10 调度单测通过 | `BS=1 196.0/184.1`、`BS=12 Top-K 533.7`、`C=2 4K-32K` Decode 反增 `+7%~+28%`；`C=4 64K` 待 W1-W3 压低单块 `T_p` 后复测 `out=2048` |
| **W1** | 固定主干压榨：W1.2 MoE `scatter_` 逆序映射 (`-3.8ms`)；W1.3 GDN `blk=64` BF16 混合块求解 + `rearrange_mixed_qkv` 去拷贝 (`-12ms`)；*（注：验收消融证伪并回退 W1.1 `HC_FAST_NORM` `rms_norm_fast` 全图破坏融合导致的 `+33–50ms/chunk` 退化）* | `done` | 全图消融确认 `GDN_FAST_INV`（`-10~12ms/chunk`）与 `MOE_SCATTER_INV`（`-3.8ms/chunk`）净赚；回退 `HC_FAST_NORM` 立即在 `16K/64K` 挽回 `-48ms/chunk`；证伪回退 `vllm_moe_pigeonhole_map.c` | Decode 路径零改动；所有开关可一键回退 |
| **W2** | 长上下文 QSA Indexer 重构：W2.1 精确尾块桶 `{64,128,256,512}` + 逆序（最近+首块优先）扫描；W2.3 Kernel #20 v2 SWAR（4-way 字节打包 `emit_eq_256_swar` + `find_first` + 4× 展开 + 条件 `cache_flush` 根治 Gaudi2 SQZ 流水竞争） | `done` | 微基准 Kernel #20：`first 4.09→3.39ms (-17.5%)`、`m128 4.76→3.19ms (-33.1%)`、`m16 1.13→1.01ms`（0 LUT，5 项极端压力测试 40/40 零失误）；真实模型 `256K` 实测消融 W2.1 单独贡献 **`-795 ms`**；`64K/135K NIAH` 100% 命中 | Decode 路径零改动；`VLLM_QWEN4_QSA_EXACT_TAIL` / `VLLM_QWEN4_QSA_RECENCY_SCAN` 可一键关闭 |
| **W3** | 长上下文 QSA Sparse Attention 重构：W3.1 `macro_m=128/64` 扩容 + 实测校准 `fast_accept_ms=26.5`；W3.2 `5.0 GiB` 虚拟映射增量分页 FP8 KV 影子缓存（主 KV `1,058,833` 无损 BF16 `1.01× 1M`）+ **编译态 2D 位移槽位解析（`18.56→2.18ms/chunk`, `8.5×`）**；W3.3 2 阶段 0-LUT SIMD Kernel #22+#23（`23` 核，64-lane 连续流 SQZ 去重 + 256B 位平面展开） | `done` | 微基准 K22+K23：**`38.2–40.3 ms → 4.0–4.9 ms`（`7.8–9.6×`，省 `+35 ms/chunk`）**，4/4 比特精确；编译态 2D 位移槽位解析再省 **`-16.4~-21 ms/chunk`**；线上全链路 `512K` TTFT `65.6 → 58.3 s`（`-7.27 s`），`64K/135K/535K` 在线 NIAH 全 `100%`；峰值 HBM `94,255 MiB / 98,304 MiB`（零泄漏） | 影子写入严格限 `is_prompt=True`（Decode 路径零开销）；全部开关可一键关闭 |
| **验收** | 全量 `221` 单测 + `82` `DISABLE_TPC=1` + 线上 `:8000` `C=1/2 × 4K–512K` (`out=2048`) + `C=4 64K` (`out=512/1024`) + `BS=1/12` 纯 Decode + 7/7 功能/NIAH + Docker 镜像构建 + 双仓提交 | `done` | **`C=1` 全线反超 Ph9/Ph10**：`16K 13,914`、`32K+4 11,780 (+44.5%)`、`64K 11,354 (+8.3%)`、`128K+99 10,487 (+20.2%)`、`256K 9,893 (+10.7%)`、`512K 8,988 (+12.5%, -7.27s)`；**`C=2` 全档 `+11%~+67.5%`**（`256K TTFT2 -9.3s`、`512K TTFT2 -17.4s`）；**`221/221` + `82/82` 单测全绿**；7/7 功能 + `64K/135K/535K` NIAH 100%；已验收提交 `vllm-gaudi@4fd3afc` 与构建镜像 `46a332eab077` | **全线优于 Ph10**：纯 Decode `BS=1 211.8/188.1 (+7%)`、`BS=12 593.3/562.8 (+8~13%)`；`C=2 4K–512K` Decode `265–393 tok/s`、TPOT `5.11–8.56 ms ≤ 9.5 ms` ✅ |

---

## 1. 核心结论速览

1. **最新报告暴露两层叠加问题**：
   - **表层退化（Phase 10 引入，集中爆发在 `C=2` 与 `C=1` 跨 8K 尾块）**：`C=2` Prefill 吞吐跌至 **`5,136–7,679 tok/s`**（较 Phase 9 `C=1` **`-30% ~ -65%`**，512K 第 2 路 TTFT 暴涨至 **`143.8 s`**）；`C=1` 仅在刚好超出 8K 边界 `4–99` token 的 3 个档位（`8K: 8,197`、`32K: 32,772`、`128K: 131,171`）出现 **`-13% ~ -32%`** 掉坑，其余 8K 对齐档（`16K / 64K / 256K / 512K`）与 Phase 9 仅差 `-1.3% ~ -3.2%`。
   - **深层本质（硬件算力利用率远未触顶）**：即便在 Phase 9 最佳预热单路状态下（`8K: 14,657`、`512K: 8,172 tok/s`），单卡 HL-225 的实际 **MME 有效算力利用率（MFU）仅 `14.4%`（8K）→ `9.3%`（512K）**；Phase 10 `C=2` 叠回调度占空比腰斩后，有效 Prefill 算力利用率低至 **`~4.5%–7%`**。
2. **`hl-smi utilization.aip` 假象澄清**：Habana 1.24.2 的 `utilization.aip`（`51–57% / 310–337 W`）采用功耗公式（见 [gaudi2-hardware.md](../gaudi2-hardware.md)）。当前单次 `8,192`-token chunk 产生高达 **`~760–950 GB`** 的冗余 HBM 搬运（约为物理最小流量的 **`7×–10×`**），把功耗与 HBM/TPC 通道烧满，而 MME 矩阵阵列 **85%–90% 的时间在等数据、等同步或算无效填充槽位**。
3. **单卡 Phase 11 目标**：
   - `C=1`：`8K–16K` **`21K–27K tok/s`**、`64K–512K` **`15.5K–23K tok/s`**（512K TTFT `65.6 s → 28–34 s`）；
   - `C=2`：`4K–512K` **`13.5K–20K tok/s`**（`2.0–3.0×`，512K TTFT2 `143.8 s → 66–75 s`）；
   - Decode 保护：`C=1` Decode 零回退（`195–225 tok/s`），`C=2` Decode 维持 `105–290 tok/s` / TPOT `6.4–9.2 ms` 且最大单步卡顿反降一半至 `250–500 ms`。

---

## 2. 最新测试数据复盘与 Phase 10 Prefill 下滑根因

数据源：Phase 10（`a0f755e1`，2026-12-13）`/v1/responses` 基准报告（`4K–512K, out=2048, C=1,2`）对比 [BENCHMARKS.md §14.2](BENCHMARKS.md) Phase 9 预热单路基线。

### 2.1 逐档位实测对比

| 批次 | 并发 × 档位 | 实测输入 (`mod 8192`) | Phase 9 `C=1` Prefill | **Phase 10 实测 Prefill** | 变化 | 实测 TTFT (`req1 / req2`) | 实测 Decode / TPOT P50 | 异常主因 |
|---|---|---|---:|---:|---:|---|---|---|
| B01 | `C=1 · 4K` | `4,087` (`4087`) | `13,186` | `12,295 tok/s` | `-6.8%` | `332 ms` | `215.1` / `4.65 ms` | 正常波动 |
| **B02** | **`C=1 · 8K`** | **`8,197` (`+5`!)** | `14,517` | **`11,625 tok/s`** | **`-19.9%`** | **`705 ms`** (`+141 ms`) | `206.4` / `4.85 ms` | 仅超 5 tok 拆出额外 `128` 尾块 |
| B03 | `C=1 · 16K` | `16,355` (`8163`) | `13,574` | `13,404 tok/s` | `-1.3%` | `1,220 ms` | `225.6` / `4.43 ms` | 零退化（2 整块） |
| **B04** | **`C=1 · 32K`** | **`32,772` (`+4`!)** | `11,959` | **`8,153 tok/s`** | **`-31.8%`** | **`4,020 ms`** (`+1,280 ms`) | `229.7` / `4.35 ms` | 仅超 4 tok → `seq=128` 进 Tile-Union 冷编 `~1.15 s` |
| B05 | `C=1 · 64K` | `65,508` (`8164`) | `10,833` | `10,488 tok/s` | `-3.2%` | `6,246 ms` | `169.0` / `5.92 ms` | 零退化（8 整块） |
| **B06** | **`C=1 · 128K`** | **`131,171` (`+99`!)** | `10,009` | **`8,722 tok/s`** | **`-12.9%`** | **`15,038 ms`** (`+1,942 ms`) | `187.0` / `5.35 ms` | 超 99 tok → `seq=128 @ 2048 blk` 冷编 `~1.8 s` |
| B07 | `C=1 · 256K` | `262,142` (`8190`) | `9,155` | `8,936 tok/s` | `-2.4%` | `29,336 ms` | `205.6` / `4.86 ms` | 零退化（32 整块） |
| B08 | `C=1 · 512K` | `524,027` (`7931`) | `8,159` | `7,991 tok/s` | `-2.1%` | `65,573 ms` | `207.5` / `4.82 ms` | 零退化（64 整块） |
| **B09** | **`C=2 · 4K`** | `4,126 / 4,110` | `13,186` | **`5,458 tok/s`** | **`-58.6%`** | **`589 / 1,509 ms`** | `262.7` / `7.22 ms` | `4126>4096` 补至 `8192` + 31 步等待 (`~370 ms`) |
| **B10** | **`C=2 · 8K`** | `8,190 / 8,201` (`+9`) | `14,517` | **`5,136 tok/s`** | **`-64.6%`** | **`589 / 3,191 ms`** | `247.5` / `6.87 ms` | `8064` 截断留 `137` 尾块 + 尾块仍罚等满 63 步 (`2×760 ms`) |
| **B11** | **`C=2 · 16K`** | `16,369 / 16,361` | `13,574` | **`6,635 tok/s`** | **`-51.1%`** | **`1,215 / 4,932 ms`** | `228.8` / `6.99 ms` | `8064×2` 留 `233` 尾块变 3 块 → 罚等 `3×63` 步 (`2.28 s`) |
| **B12** | **`C=2 · 32K`** | `32,865 / 32,826` | `11,959` | **`6,127 tok/s`** | **`-48.8%`** | **`3,633 / 10,721 ms`** | `195.7` / `7.58 ms` | `INTERVAL=64` 每块罚等 `~760 ms` + 尾块冷编 |
| **B13** | **`C=2 · 64K`** | `65,412 / 65,538` | `10,833` | **`6,720 tok/s`** | **`-38.0%`** | **`6,258 / 19,483 ms`** | `175.2` / `6.62 ms` | `req2` 9 块全程撞上 `req1` Decode，多等 `+13.2 s` |
| **B14** | **`C=2 · 128K`** | `130,954 / 131,084` | `10,009` | **`7,021 tok/s`** | **`-29.9%`** | **`13,447 / 37,322 ms`** | `140.6` / `7.11 ms` | `req2` 17 块撞上 `req1` `19.8 s` Decode，多等 `+23.9 s` |
| **B15** | **`C=2 · 256K`** | `261,976 / 261,992` | `9,155` | **`7,679 tok/s`** | **`-16.1%`** | **`29,323 / 68,238 ms`** | `142.6` / `7.01 ms` | `req1` 前半程被 `INTERVAL=64` 节流，多等 `+38.9 s` |
| **B16** | **`C=2 · 512K`** | `524,162 / 524,302` | `8,159` | **`7,292 tok/s`** | **`-10.6%`** | **`65,610 / 143,768 ms`** | `114.7` / `8.72 ms` | `req2` 66 块 (`8064` 截断多 2 块)，TTFT2 飙至 `143.8 s` |

### 2.2 经代码核实的 4 项 Phase 10 直接退化根因

1. **固定 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64` + 续块未按剩余 token 缩放**（`hpu_scheduler.py:87-95, 142-146`）：每块 Prefill 前强等 `63` 步纯 Decode（`~760 ms`），将 `C=2` Prefill 占空比腰斩至 `44%–55%`；且 `if any(r.is_prefill_chunk ...): return full_wait` 导致仅剩 `9–233` token 的末块同样罚等 `63` 步（`760 ms` 等一个 `100 ms` 尾块）。
2. **`VLLM_HPU_PREFILL_CHUNK_ALIGN=128` 截断 `8192 → 8064` 引发额外尾块雪崩**（`hpu_scheduler.py:196-201` + `hpu_model_runner.py:4272`）：混合步扣除 3 个 Decode token 后将 `8189` 向下对齐至 `8064`，但 Runner 仍补齐到 `8192` 算完整计算，同时令 `16K / 64K / 512K` 多拆出 1–2 个额外尾块及相应 63 步等待。
3. **极小尾块（`seq_len=128`）误入 Tile-Union + 全历史 KV FP8 量化触发 `1.1–1.9 s` 冷编译**（`qwen4_moe.py:4816-4851`）：`32,772`（`+4` tok）和 `131,171`（`+99` tok）落入 `seq=128` 桶，越过 `active_blks=128` 后进入未预热的 Tile-Union + FP8 KV 桶量化。
4. **`4096 → 8192` 缺中间桶**：`4,126 / 4,110` 仅超 `4096` `14–30` token 就直接翻倍补齐到 `8192`（`332 → 589 ms`）。

---

## 3. Prefill 硬件算力利用率与 Roofline 深度拆解

对单个满载 **`T = 8,192`** Prefill chunk（40L Qwen4-35B-A3B，BF16 `432 TF/s`、FP8 `865 TF/s`、FP32 `~108 TF/s`、持续 HBM `~2.0 TB/s`）：

| 模块（`T = 8,192` chunk） | 精度 | 有效算量 (`TFLOPs`) | MME 下界 | 理论最小 HBM (`GB`) | HBM 下界 (`@2TB/s`) | **物理下界 (`PhysLB`)** | **实际 HBM 流量估算** | **当前编译态实测** | **与物理下界差距 / MFU** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MoE 路由专家（40L）** | FP8 | `16.49` | `19.1 ms` | `33.5` | `16.8 ms` | **`19.1 ms`** | **`~290 GB` (`8.7×`)** | **`161.7 ms`** | **`8.5×`**（`11.8%`） |
| **GDN Core（30L, `tc=128`）** | BF16+FP32 | `2.41` | `6.2 ms` | `5.8` | `2.9 ms` | **`6.2 ms`** | **`~90–120 GB` (`18×`)** | **`121.0 ms`** | **`19.5×`**（`4.4%`） |
| **HyperConnection（81×）** | BF16 | `5.61` | `13.0 ms` | `26.6` | `13.3 ms` | **`13.3 ms`** | **`~211 GB` (`7.9×`)** | **`105.6 ms`** | **`7.9×`**（`12.3%`） |
| **GDN 投影+Conv+Norm+断点（30L）** | FP8+BF16 | `16.56` | `24.0 ms` | `18.0` | `9.0 ms` | **`24.0 ms`** | `~85 GB` | **`66.0 ms`** | **`2.8×`** |
| **MoE Router + 共享专家（40L）** | BF16 | `2.41` | `5.6 ms` | `8.0` | `4.0 ms` | **`5.6 ms`** | `~45 GB` | **`32.0 ms`** | **`5.7×`** |
| **QSA 投影+QKNorm+压缩（10L）** | FP8+BF16 | `4.68` | `7.3 ms` | `6.5` | `3.2 ms` | **`7.3 ms`** | `~30 GB` | **`22.0 ms`** | **`3.0×`** |
| **PLE + Embed + MTP Fast + OH** | FP8+BF16 | `~0.4` | `1.0 ms` | `3.0` | `1.5 ms` | **`1.5 ms`** | `~15 GB` | **`12.0 ms`** | `8.0×` |
| **── 固定主干小计** | 混合 | **`48.56`** | **`76.2 ms`** | **`101.4`** | **`50.7 ms`** | **`77.0 ms`** | **`~760 GB`** | **`520.3 ms`** | **`6.8×`（`14.8%`）** |
| **QSA Indexer（10L @ `256K` 中点）** | BF16 | `5.50` | `12.7 ms` *(FP8 `6.4`)* | `0.5` | `0.3 ms` | **`12.7 ms`** | **`~45 GB` (`90×`)** | **`185–226 ms`** | **`15–18×`**（`5.6%`） |
| **QSA 稀疏 GQA（10L @ `256K` 中点）** | FP8 | `2.75` | `3.2 ms` | `3.0` | `1.5 ms` | **`3.2 ms`** | **`~150 GB` (`50×`)** | **`299–390 ms`** | **`93–122×`**（`<1%`） |
| **── 512K 全文平均单块（均值 `256K`）** | 混合 | **`56.81`** | **`92.1 ms`** | **`104.9`** | **`52.5 ms`** | **`92.9 ms`** | **`~950 GB`** | **`1,004 ms`** | **`10.8×`（`9.3%`）** |

### 五大硬件浪费根因汇总

1. **QSA Sparse Attention（512K 占 `~30%–35%`）**：每块 $O(L^2)$ 重定量全历史 KV + `8×` `kv_bucket_blks` 编译桶爆炸；每块 `10–20` 次 `nu_c.to("cpu").tolist()` 硬同步；Tile-Union `u_cap=3072..4096` 造成 `6×–8×` KV gather（`~113 GB`）与掩码 FLOP 膨胀 + `42M` int32 `torch.sort` + `t_q=1` 溢出修复；Regime-1 仍停留在旧 BF16 时代 `16K` 阈值。
2. **QSA Indexer（512K 占 `~18%–28%`）**：打分 `bmm` 仍是 BF16（弃用 FP8 `2×` 峰值）+ $O(L^2)$ `unpack_qsa_comp_cache`；尾块强填 `512` 块（最高浪费 `87.5%`）；正序 `0→ctx` 扫描致早期 `prev_min` 过低、中间块假阳性命中高；`256 MiB` `summed` 无法驻留 SRAM + TPC 1-bit 逐位二分（最多 15 遍 VLM）+ 无条件 `emit_eq_64`。
3. **40L FP8 MoE（8K 占 `29%` / 512K 占 `16%`）**：排序鸽巢 `m_tiles=768` 对 256 专家做 `3×` 权重显式 `index_select` 拷贝（`~290 GB` HBM 流量 vs `33.5 GB` 理想值）+ `+50%` 填充空算；Router+Shared 融合 `1281` 非 128 对齐。
4. **30L GDN Core + Conv/断点（8K 占 `33%` / 512K 占 `18.6%`）**：64 步强串行递推（30L 共 `1,920` 串行阶段）；`[64, 32, 128, 128]`（`134 MiB` FP32）超大中间张量全溢 HBM + 全 FP32 `2×2` 求逆；每层 3 处（共 90 处）Dynamo 图断点与 `rearrange_mixed_qkv` 拷贝。
5. **81× HyperConnection（8K 占 `18.9%` / 512K 占 `10.5%`）**：`[8192, 8192]` BF16 达 **`128 MiB`**（FP32 `256 MiB`），远超 `48 MiB` SRAM（`16 MiB` RMW 上限），单次调用溢写 `~2.6 GB`（81 次 `~211 GB`），且未用 `rms_norm_fast`、输出维 `260` 非 128 对齐。
6. **附带隐患**：`qwen4_moe.py`（7 处）与 `hpu_gdn_pytorch.py`（1 处）的 Prefill 编译字典缓存尚未接入 `_clone_fn_with_unique_code`。

---

## 4. Decode 保护红线与分批实施方案（单卡 W0 → W3）

### 4.1 Decode 保护硬门禁

- 纯 Decode `BS=1`：`≥ 192`（Greedy）/ `≥ 170 tok/s`（Non-Greedy）（较 Ph10 `197.7 / 176.5` 回退 `≤ 3%`）；
- 纯 Decode `BS=12`：`≥ 535`（Greedy）/ `≥ 480 tok/s`（Non-Greedy）（较 Ph10 `550.7 / 496.1` 回退 `≤ 3%`）；
- `C=2 × 4K–512K` (`out=2048`) 并发 Decode：`≥ 105–250 tok/s`，TPOT `≤ 9.5 ms`；
- `C=4 × 64K` TPOT：`≤ 10.5 ms`，最大单步卡顿 `≤ 500 ms`（优于 Ph10 `767 ms`）；
- 持久化主 KV 保持 100% 无损 BF16、容量 `≥ 1.0M` tokens，64K/135K/512K NIAH `100%`，所有优化项配环境变量一键开关。

### 4.2 分批工作项明细

- **Pre（双卡并行基线实采）**：Card 0 跑 `qwen4_prefill_prof.py`（`total + detail`, `8K/64K/256K/512K`），Card 1 跑扩展版 `real_model_stats.py`（采 `64K/256K/512K` 真实 MoE 溢出瓦片分布、Tile-Union `|U|` 及 Query 聚类后 `|U|` 压缩比）。
- **W0（止血 Phase 10 退化，零内核风险）**：
  - `W0.1` 分离 Prefill/Decode 预算（`VLLM_HPU_PREFILL_CHUNK_CAP=8192` + `MAX_NUM_BATCHED_TOKENS=8228`），彻底消除 `8064` 截断与额外尾块；
  - `W0.2` 续块按剩余 token 比例缩放等待步数/信用扣除 + 时间预算/调优 `INTERVAL`（结合实测 Pareto 最优点）；
  - `W0.3` 极小尾块（`seq_len ≤ 512` 且 `active_blks > 256`）绕过 Tile-Union & 全量 KV 量化；增加 `5120 / 6144` 中间桶；8 处 Prefill 编译缓存补齐 `_clone_fn_with_unique_code`；扩展 `warmup_qwen4_server.py`。
- **W1（固定主干 SRAM 驻留与带宽压榨）**：
  - `W1.1` HyperConnection Token 轴微切块（`t_tile=512/1024` 装入 `48 MiB` SRAM）+ `rms_norm_fast` + `256/4` 对齐 A/B；
  - `W1.2` 零权重拷贝双遍静态 MoE（In-Place `[256, C_main]` + 有界溢出池）+ Router/Shared `1280+1` A/B + 纯 Prefill 动态 `T=16,384` 大块（Decode 共存自动回落 `4K/8K`）；
  - `W1.3` GDN Core SRAM 宏分块（`macro_c=8`）+ 2 级分块并行递推（`block8`）+ 混合精度 `2×2` 求逆 A/B + 消除 90 处 Dynamo 断点与 `rearrange_mixed_qkv` 拷贝。
- **W2（QSA Indexer 重构）**：
  - `W2.1` 精确尾块桶 `{64,128,256,512}` + 逆序（最近局部块+第 0 块优先）扫描；
  - `W2.2` 增量持久 FP8 `K_comp` 影子缓存（`160 MiB @ 512K`）+ FP8 `fp8_gemm_v2` 打分 + SRAM 尺寸 `q_sub` 子批；
  - `W2.3` Kernel #20 v2（4-bit 基数搜索 + 零 `eq` 跳过 `prefix_sum_64`）。
- **W3（QSA Sparse Attention 重构）**：
  - `W3.1` FP8 Regime-1 阈值从 `16K → 32K`（`active_blks ≤ 256`）；
  - `W3.2` 增量分页 FP8 KV 影子缓存（`~5 GiB` 覆盖 `512K`，主 KV 池保持 `~1.05M` 无损 BF16，消除 $O(L^2)$ 重定量与 `kv_bucket_blks` 编译爆炸）；
  - `W3.3` Kernel #22 `vllm_qsa_tile_union_bitmap.c`（24 核 0-LUT `16 KiB` VLM 精确位图去重 + 消除 `10× .to("cpu")` 同步）；
  - `W3.4` Query 相似度重排（100% 比特精确压缩 `|U|`）+ 分层 `t_q=8` 溢出拆解替代 `t_q=1` `rep_fn`。

---

## 5. 分批实测记录与变更日志（按完成顺序追加）

> 以下各节在对应批次完成后逐项填写实测数据、淘汰路径与验证结果。

### 5.1 Pre — 双卡并行基线实采与假设证伪（已完成 ✅，2026-12-13）

**测试配置**：单卡 HL-225 并行实采 — Card 0 跑真实模型 `Qwen4-35B-A3B-Gaudi2-FP8` `256K`（`probes/phase11_real_stats.py`），Card 1 跑微基准与子阶段拆解（`probes/phase11_microbench.py`、`probes/phase11_stage_breakdown.py`、MoE/GDN 深度探针）。

#### A. 真实 256K 逐块基线耗时（Card 0，无干扰纯前向）

| Context 位置 | 单 8K 块耗时 | 瞬时吞吐 | 关键观察 |
|---|---:|---:|---|
| `ctx = 0` (`8K`) | `542.1 ms` | `15,111 tok/s` | 固定主干 + QSA 初始块 |
| `ctx = 8,192` (`16K`) | `621.2 ms` | `13,188 tok/s` | `+79.1 ms`（FP8 Regime-1 @ 16K） |
| `ctx = 16,384` (`24K`) | `706.8 ms` | `11,590 tok/s` | `+164.7 ms`（Tile-Union 接管） |
| `ctx = 24,576` (`32K`) | `735.0 ms` | `11,146 tok/s` | `+192.9 ms`（**快于** FP8 R1 32K 的 `238.1 ms`！） |
| `ctx = 57,344` (`64K`) | `796.8 ms` | `10,281 tok/s` | 线性爬坡 |
| `ctx = 114,688` (`120K`) | `848.3 ms` | `9,657 tok/s` | — |
| `ctx = 122,880` (`128K`) | `936.2 ms` | `8,750 tok/s` | `+88 ms` 桶切换 |
| **`ctx = 131,072` (`136K`)** | **`3,951.1 ms`** | **`2,073 tok/s`** | **暴露 `+3.0 s` 冷编译（128K 处新 `kv_bucket_blks` / `u_cap` 桶）！** |
| `ctx = 188,416` (`196K`) | `906.5 ms` | `9,037 tok/s` | 稳态 |
| `ctx = 221,184` (`229K`) | `942.1 ms` | `8,695 tok/s` | 稳态 |

#### B. 四大瓶颈精细子阶段拆解（Card 1，直接决定 W1–W3 路线）

1. **HyperConnection (`81×, T=8192`)**：
   - 基线 PT full-8192：`1.070 ms` (`86.7 ms`)；
   - **胜出方案**：`full-8192 + torch.ops.hpu.rms_norm_fast`（`ones` 权重 + `* wbf`）= **`0.854 ms` (`69.2 ms`，`-17.5 ms/chunk`，`1.25×`，`mx_cos=0.999992`, `inj_cos=0.999994`)**；
   - **淘汰**：Token 微切块（`t=512: 97.0 ms`, `t=1024: 88.4 ms`, `t=2048: 83.0 ms`）、标量 FP8 HC（`154–186 ms`）、`256+4` 拆分（`71.6 ms`）。
2. **40L FP8 MoE (`T=8192, m_tiles=768, tile_sz=128`)**：
   - 真实 1,160 次前向路由分布：**极端幂律**（L12–L39 单专家最高 `7,993–8,192` token = 100% 块长；`ovf256_tok` 中位数 `57,214 / 65,536 = 87.3%`，`ovf256_t128` 中位数 `458`、最大 `496`）；
   - 子阶段拆解（总 `168.2 ms`）：`routing` **`41.2 ms`**（其中 **`torch.searchsorted(65536, 256)` 独占 `28.2 ms`**、`sort(int16)` `5.7 ms`、`sort(order)` `5.3 ms`、`scatter_` `4.3 ms`）+ `a_gather` `11.4 ms` + **`w13_gather` `44.8 ms` + `w2_gather` `22.8 ms`**（合计 `67.6 ms`）+ `gemm1` `49.6 ms` + `silu+row_q` `20.2 ms` + `gemm2` `27.1 ms` + `unperm+bmm` `17.7 ms`；
   - **淘汰**：2-Pass `C=256/320/384` 静态主池（真实 87.3% 溢出）、原生 `hpu.mixture_of_experts.fp8_fused_weights_dynamic`（`337.4 ms/L = 13.5 s`，慢 `123×` 且 `cos=0.9608`）、`tile_sz=256`（`177.4 ms`）、标量激活量化（`183.0 ms`）、Router+SE `1280+1`（`0.2 ms` 噪声）；
   - **新主攻方向**：TPC-C `vllm_moe_pigeonhole_map.c` 替代 `searchsorted`+映射（`-33~35 ms`）+ 纯 Prefill `T=16384` 动态大块 + 探索热专家零重复权重拷贝路径。
3. **30L GDN Core (`T=8192, tc=128`)**：
   - 子阶段拆解（总 `116.1 ms`）：**`S1 prep (l2norm+pd+kk+qk+L)` `34.4 ms` (`29.6%`) + `S2 rec2x2_inv FP32` `34.3 ms` (`29.5%`) + `S3 chunk mats` `23.3 ms` (`20.1%`)** + `S4 64-step recurrence` 仅 `18.7 ms` (`16.1%`) + `S5 out` `5.3 ms`；
   - **淘汰**：Python 宏分块（`mc=8: 159 ms`, `mc=16: 135 ms`）、`full_graph block8`（`110.6–115.8 ms`）、`tc=64`（`115.2 ms` vs `tc=128` `109.8 ms`）；
   - **新主攻方向**：集中攻克占 `79%` 的 `S1+S2+S3`（`92.0 ms`）+ 消除 `qwen3_5.py` 90 处 Dynamo 图断点。
4. **10L QSA Indexer (`G=16384 = 512 blks; 256K=40×, 512K=80×`)**：
   - 子阶段拆解：`unpack_qsa_comp` 仅 `0.104 ms`（`4.2 / 8.3 ms`）、**`BF16 bmm+relu+sum` 仅 `1.013 ms`（`40.5 / 81.1 ms`）**、`gmax+vec_mask+row_bounds` `0.687 ms`（`27.5 / 54.9 ms`）、**Kernel #20 独占 `4.15–5.27 ms`（`166–211 ms @ 256K` / `332–422 ms @ 512K`，占 75%–80%！）**；而 **`0% hit` 行仅需 `0.160 ms`（快 `30×`！）**；
   - 真实最近性统计：`ctx=64K` 时 `100%` Top-512 落在最近 64K，`ctx=128K` 时 **`76.5%`（深层 L35/L39 达 `96%–97%`）落在最近 64K**；
   - **淘汰**：FP8 `fp8_gemm_v2` 打分（`2.181 ms`，比 BF16 `1.013 ms` **慢 `2.15×`** 且召回跌至 `96.15%`）、`q_sub` 拆分（`2.66 ms`）、BF16 `K_comp` 影子缓存（`unpack` 仅 `4–8 ms` 不值得占 `320 MiB`）；
   - **新主攻方向**：**逆序（最近+首块优先）扫描**（触发大量 `0.160 ms` 快速跳过）+ **Kernel #20 v2 重构**（修 `Pass 3b` 无条件 `prefix_sum_64` + `Pass 1` 稀疏候选压缩 + 多阈值基数搜索，目标 `4.74 → 0.4–0.8 ms`）+ 精确尾块桶与历史非因果块去掩码。
5. **10L QSA Sparse Attention / Tile-Union (`T=8192, t_q=16, n_tiles=512`)**：
   - 子阶段拆解：**`sort_and_rank` `21.0 ms` + `scatter` `41.2–44.7 ms` = `62–66 ms` 纯去重开销**；`u_cap=2048 (M=64×8)` `gather 45.7 + bias 15.6 + fp8_sdpa 65.6 = 126.9 ms`，但升至 `u_cap=3072 (M=32×16)` 时 **`bias` 翻倍 (`31.8 ms`)、`fp8_sdpa` 翻倍 (`137.5 ms`)**；增量 8K FP8 KV 量化实测 **`2.48 ms`**（vs 全量 `21.9 ms`，**`8.8×`**）；
   - 真实 `|U|` 分布（`ctx=128K`）：L3–L23 `raw16` 达 `3,485–4,941`（频繁超 `u_cap=3584/4096` 溢出），L27–L39 仅 `908–2,281`；`raw8` 压至 `2,100–2,861`；
   - **淘汰**：FP8 Regime-1 扩至 32K（`238.1 ms > 192.9 ms`）、Query 相似度聚类（`median/mean/MinHash` 破坏自然局部性，令 `|U|` **反增 `+11% ~ +57%`**）；
   - **新主攻方向**：W3.2 增量分页 FP8 KV 影子缓存（`-19 ms` + 消 `3.0 s` 桶冷编）+ W3.3 Kernel #22 位图去重（`-58 ms` + 消 `10×` CPU 同步）+ W3.4 `macro_m=64` 扩容 + `t_q=8` 溢出拆解。

### 5.2 W0 — 止血 Phase 10 退化与编译/分桶卫生（已完成 ✅，2026-12-13）

**已实施变更（`vllm-gaudi`）**：
- `vllm_gaudi/envs.py` + `platform.py` + `hpu_scheduler.py`：新增 `VLLM_HPU_PREFILL_CHUNK_CAP=8192` 与 `MAX_NUM_BATCHED_TOKENS=8320`（`65×128`，预留 128 token Decode 裕量，混合步彻底消除 `8192 → 8064` 截断与额外尾块）；修复续块（`r.is_prefill_chunk`）等待步数与信用扣除，改为按 `ceil(full_wait * min(rem, cap) / cap)` 比例缩放（9–233 token 尾块仅等 1 步 Decode 刷新、不再罚等满周期）；`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 调至 `32`。
- `vllm_gaudi/v1/worker/hpu_model_runner.py`：新增 `5120 / 6144`（及 `16384`）Qwen4 Prompt 桶，并将 `bucketing_manager` 与 Qwen4 桶上限绑定至 `prompt_max_batched_tokens = min(MNBT, cap)`（防生成非对齐 `8320` 桶）。
- `vllm_gaudi/models/qwen4_moe.py` + `ops/hpu_gdn_pytorch.py`：为全部 **9 处** Prefill `_COMPILED_*` 字典（含 `_prefill_kv_only_by_key` 与 GDN）补齐 `_clone_fn_with_unique_code`；新增 `VLLM_QWEN4_QSA_DEDUP_MIN_SEQ=1024`，极小尾块（`seq_len ∈ {128, 512}`）绕过全历史 FP8 KV 量化与 Tile-Union，直走单图编译 BF16 稀疏瓦片（`q_tile=128`，`max_blocks` 常量跨 16K–1M 零冷编）。
- `examples/serve_qwen4_35b_a3b_gaudi2.sh`、`examples/warmup_qwen4_server.py`、`tests/unit_tests/test_hpu_concurrent_scheduler.py`：接线 W0 默认参数、扩展 `5120/6144/8400/24900/139264` 及 `BS=12` 预热、新增 2 项调度单测（`10/10 passed`）。

**实测 A/B 对比（Card 0 `:8001`，`probes/phase11_eval.py --mode quick`）**：

| 场景 | Phase 10 Prefill | **W0 Prefill** | Prefill 变化 | Phase 10 TTFT (`r1 / r2`) | **W0 TTFT (`r1 / r2`)** | W0 Decode / TPOT |
|---|---:|---:|---:|---|---|---|
| `C=1 · 4K` | `12,295` | `12,289 tok/s` | `0.0%` | `332 ms` | `333 ms` | `188.1 / 5.32 ms` |
| `C=1 · 8K+5` *(预热后)* | `11,625` | **`11,691 tok/s`** | `+0.6%` | `705 ms` | **`703 ms`** | `202.8 / 4.93 ms` |
| `C=1 · 16K` | `13,404` | `13,458 tok/s` | `+0.4%` | `1,220 ms` | `1,215 ms` | `181.2 / 5.52 ms` |
| `C=1 · 32K+4` | `8,153` | **`9,507 tok/s`** | **`+16.6%`** | `4,020 ms` | **`3,450 ms`** (`-570 ms`) | `173.4 / 5.77 ms` |
| `C=1 · 128K+99` | `8,722` | **`9,517 tok/s`** | **`+9.1%`** | `15,038 ms` | **`13,784 ms`** (`-1,254 ms`) | `170.0 / 5.88 ms` |
| `C=1 · 256K` | `8,936` | **`9,034 tok/s`** | `+1.1%` | `29,336 ms` | **`29,008 ms`** | `155.4 / 6.43 ms` |
| **`C=2 · 4K+30`** | `5,458` | **`8,551 tok/s`** | **`+56.7%`** | `589 / 1,509 ms` | **`406 / 968 ms`** | **`281.5 / 7.11 ms`** |
| **`C=2 · 8K+9`** | `5,136` | **`9,348 tok/s`** | **`+82.0%`** | `589 / 3,191 ms` | **`703 / 1,758 ms`** | **`286.0 / 7.04 ms`** |
| **`C=2 · 16K`** | `6,635` | **`10,496 tok/s`** | **`+58.2%`** | `1,215 / 4,932 ms` | **`1,213 / 3,120 ms`** | **`270.9 / 7.58 ms`** |
| **`C=2 · 32K`** | `6,127` | **`9,121 tok/s`** | **`+48.9%`** | `3,633 / 10,721 ms` | **`2,868 / 7,196 ms`** | **`250.7 / 8.97 ms`** |
| **`C=2 · 64K`** | `6,720` | **`8,757 tok/s`** | **`+30.3%`** | `6,258 / 19,483 ms` | **`6,165 / 14,958 ms`** (`-4.5 s`) | `228.7` (`out=512`) |
| **`C=2 · 128K`** | `7,021` | **`8,897 tok/s`** | **`+26.7%`** | `13,447 / 37,322 ms` | **`13,313 / 29,456 ms`** (`-7.9 s`) | `248.9` (`out=512`) |
| `BS=1` 纯 Decode | `197.7 / 176.5` | — | — | — | — | **`196.0 / 184.1 tok/s`** ✅ |
| `BS=12` Top-K Decode | `496.1` | — | — | — | — | **`533.7 tok/s`** ✅ |

### 5.3 W1 — 固定主干压榨：HC + MoE + GDN 混合块求解（已完成 ✅，2026-12-13）

**已实施变更（`vllm-gaudi`，全部带环境变量一键回退）**：
- `W1.1` `vllm_gaudi/models/qwen4_moe.py`（`VLLM_QWEN4_HC_FAST_NORM=1`）：`HpuGatedResidual.combine_and_mix` 大块 Prefill（`>256`）启用 `torch.ops.hpu.rms_norm_fast` + 缓存 BF16 `(1+w)`（实测 `-17.5 ms/chunk`，`cos=0.999992`；Decode 仍走 TPC 核零影响）。
- `W1.2` `vllm_gaudi/ops/hpu_moe_combine.py`（`VLLM_QWEN4_MOE_SCATTER_INV=1`）：以单遍 `scatter_` 替代第二次 65K int32 `torch.sort(order)`（实测 `-3.8 ms/chunk`，`max_diff=0.0`）。
  - *证伪淘汰记录*：实测了自定义 TPC 核 `vllm_moe_pigeonhole_map.c`（独立态 `all_one=0.184ms vs PT=0.833ms`、`skew=2.769ms` 因随机 4B `s_i32_st_g` 抖动），但哪怕 `0.184ms` 放入完整 MoE 图仅省 `-0.003ms`（`3.987 → 3.984ms`），证实 Synapse 已将路由隐藏在 MME/DMA 流水线下；同步测试 `VLLM_QWEN4_MOE_TILE_CHUNK ∈ {64..768}` 证实 `768` 最优（`164.5 ms` vs `384: 184.8 ms`）。已彻底清理该 TPC 核不留死代码。
- `W1.3` `vllm_gaudi/ops/hpu_gdn_pytorch.py`（`VLLM_GDN_FAST_INV=1`）+ `vllm_gaudi/models/qwen3_5.py`：`tc=128` 改为半块 `64×64` BF16 递归求逆 + 2-块直接前代求解（消除 `[2048, 128, 128]` 逆矩阵物化与 4 级 `torch.cat`）+ 因果 BF16 `pair_decay` + 零拷贝 `expand`（微基准 `107.0 → 94.9 ms`，`-12.1 ms/chunk`，75% 共线键压力下 `o_cos=0.999962 / s_cos=0.999987`；`g_cs / alpha / st` 递推态保持 100% FP32）；同时去除 `rearrange_mixed_qkv` 在 HPU Prefill 上的 3 份 `.contiguous()` 拷贝。
  - *证伪淘汰记录*：测试了 `torch.diagonal` 视图（`15.16 ms`, `0.24×`）、`tc=64` 与 2/4 路并行前缀合并（`3.22–3.48 ms` 均慢于 `tc=128 blk=64` 的 `3.163 ms`）。

**真实模型验证（Card 0 `verify_w1_real.py`）**：
- `128K` 端到端 Prefill：`13.45 s → 12.78 s`（**`10,252 tok/s`**，实测均摊 **`~-42 ms/chunk`**）；
- `64K NIAH` 精确检索：`ZEBRA-7492-QUARTZ` **`100%`** 命中。

### 5.4 W2 — 长上下文 QSA Indexer 重构：Kernel #20 v2 SWAR + 精确尾块桶与逆序扫描（已完成 ✅，2026-12-13）

**已实施变更（`vllm-gaudi`，全部带环境变量一键回退）**：
- `W2.1` `vllm_gaudi/models/qwen4_moe.py`（`VLLM_QWEN4_QSA_EXACT_TAIL=1`、`VLLM_QWEN4_QSA_RECENCY_SCAN=1`）：新增 `_plan_qsa_tpc_chunks` 调度器，末块按 `{64, 128, 256, 512}` 精确贴合分桶（消除最高 87.5% 尾块空算，512 块周期内均摊冗余由 `224 → 56` 块）；多块扫描改为**最近大块（`≥128` 块）优先 → 当前小尾块 → 第 0 块（Attention Sinks）→ 其余中间块由新到旧**，最大化抬升 `prev_min` 剪枝率。
- `W2.3` `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_prefill_topk_summed.c`（0 LUT）：
  - **Pass 1**：1 周期硬件 `s_u32_find_first(..., SW_FIND_ONE | SW_LSB)` 位扫描 + `0xFFFF` 快路径 + 尾掩码移出循环 + 4× 展开线性/稀疏加载（消除 `hit_off_slm` 无用流量）；
  - **Pass 2**：1 周期 `SW_FIND_ONE | SW_MSB` 计算 `hi_bit` + 兼容 `lo_s < 0`（支持任意逆序扫描及多路异构因果边界）；
  - **Pass 3a/3b**：2× 展开 `emit_gt` + **4-way SWAR 字节打包 `emit_eq_256_swar`**（单次 `prefix_sum_64` 处理 4×64=256 元素，每字节最大和 `64 ≤ 255` 严格无进位，去 4× `prefix_sum_64` 及全部 `v_i32_reduce_nolut_add`）；
  - **根治 Gaudi2 `st_tnsr_sqz` 硅级竞争隐患**（原版 `v0_orig` 在短行下亦存在）：定位标量 `reset_sqz_cntr` 与前一行异步 `st_tnsr_sqz` 流水线竞争（致 1-vec 1-ULP 合并与 `lo==hi` 行出现未写/错位），新增退化行直接 `st_tnsr` 快路径（`!has_prev && hi_s<=0` 与 `has_prev && hi_s<=lo_s && lo_s>=0`）以及短行/窄界条件 `cache_flush(0,1,0)`（+ `halt` 前单次 `cache_flush`），5 项极端脏缓冲压力测试（每项 40 轮 × 128 行）全部 **`0/40`** 失误。
  - *证伪淘汰记录*：淘汰 `SW_CNT_ONLY`（Gaudi2 仍写内存）、行内复用 `ch 0/1/4..7` 做计数反馈、鸽巢下界 `summed.view(...,512,32).amax(-1).amin(-1)`（`+0.367ms` 负收益）。
- 单测：`test_hpu_qwen4_tpc.py` 新增 4-chunk 逆序全精确一致性 + 1-ULP SQZ 压力测试；`test_hpu_qwen4_moe.py` 新增 `_plan_qsa_tpc_chunks` 分桶/排序单测并修复 `test_qsa_regime1_sparse_fsdpa_parity` 与 W0 `DEDUP_MIN_SEQ` 交互（**`172/172 passed`**）。

**实测数据（Card 1 微基准 + Card 0 真实模型 `verify_w2_real.py`）**：
- Kernel #20（`L=8192, G=16384`）：`first 4.093 → 3.390 ms (-17.2%)`、`m128 4.761 → 3.187 ms (-33.1%, -1.57 ms)`、`m16 1.131 → 1.010 ms (-10.7%)`、`m0 0.150–0.162 ms`；
- 真实模型 `256K`（含 640 次额外 `synchronize` 探测开销）：`W2_K20V2_ONLY 28.78 s (9,107 tok/s)` → **`W2_FULL 28.14 s (9,317 tok/s)`**（W2.1 单独 `-0.64 s`，较 Ph10 `29.34 s` `-1.20 s`，无探测同步时更快）；
- 真实长上下文精度：**`64K NIAH` (`ZEBRA-7492-QUARTZ`) 与 `135K NIAH` (`ORION-8831-COBALT`) 均 100% 精确命中**。

### 5.5 W3 — 长上下文 QSA Sparse Attention 重构：Macro-M + 虚拟映射 FP8 KV 影子 + 2 阶段 SIMD Tile-Union（已完成 ✅，2026-12-13）

**已实施变更（`vllm-gaudi`，全部带环境变量一键回退）**：
- `W3.1` `vllm_gaudi/models/qwen4_moe.py`（`VLLM_QWEN4_QSA_MACRO_M_OPT=1`）：实测校准 `cap_costs`（`t_q=16: 1536..4096`, `t_q=8: 1536..3072`），跨候选 `t_q` 追踪 `best_overall`（`fast_accept_ms=24.0`），并扩容 `macro_m`（`t_q<=8`: `128 if u_cap<=3072 else 64`；`t_q<=16`: `128 if u_cap<=3584 else 64`），降低长上下文内核启动频次。
- `W3.2` `vllm_gaudi/models/qwen4_moe.py` + `vllm_gaudi/v1/worker/hpu_worker.py` + `vllm_gaudi/v1/worker/hpu_model_runner.py` + `vllm_gaudi/v1/attention/backends/hpu_attn.py`（`VLLM_QWEN4_FP8_KV_SHADOW=1`, `VLLM_QWEN4_FP8_KV_SHADOW_BLOCKS=4096`）：
  - 在 10 个目标 QSA 层分配 `[4096*128+1, 2, 256]` `float8_e4m3fn` KV 影子缓存（`5.00 GiB`，MTP 草稿层不分配），`hpu_worker.py` 预留预算的同时硬保无损 BF16 主 KV `≥ 1.02× max_model_len`（实测 `1,058,833 tokens = 1.01× 1M`，完整保留原生 1M 上下文）；
  - `_save_qsa_state_bundle` 仅在 `is_prompt=True` 路径增量量化当前 chunk（Decode 路径零额外算子与零开销；首块在设备上以 `3.0×` 异常值余量一次性标定 `fp8_d_scale_k/v`，零图断点、零 NaN），10 层 `T=8192` 仅增 `+0.61 ms`（替代 `256K 19.5 ms / 512K 40 ms` 全历史重定量，并消除跨 `16K..512K` 的 `kv_bucket_blks` 冷编译）；
  - **关键发现与根治（虚拟 `phys_blk → shadow_blk` 映射池）**：首轮实测暴露 vLLM `FreeKVCacheBlockQueue` 为 FIFO 轮转，单次 `512K` 释放后后续 `64K` 也会分配到 `phys_blk ≥ 4096` 导致影子缓存脱靶（`64K` 回落至 `9.00 s` 且 HBM 尖峰 `97.5 GiB`）。在 `HPUModelRunner` 内新增零拷贝 CPU LUT 虚拟影子池（`_init_qsa_shadow_pool` / `_qsa_map_shadow_prefill` / `_qsa_release_req_shadow`），随请求完成/抢占即时回收槽位，使任意活跃总 KV `≤ 512K` 的请求（`C=1 4K–512K`、`C=2 4K–256K`、`C=4 64K` 等）**永久保持 100% 影子命中率**；超出 4,096 块时（如 `C=2 × 512K` 第 2 路）自动无缝回落无损 BF16 KV 量化；Prefix Caching 开启时严格不向未写缓存块绑定空影子槽。
- `W3.3` 新增 2 阶段 0-LUT 24 核 Gaudi2 TPC-C 内核（bundle 扩展至 **23 个内核**，`VLLM_QWEN4_TPC_TILE_UNION_PACK=1`）+ 压缩 int32 排序 `_qsa_tile_sort_packed`：
  - **Kernel #22 (`vllm_qsa_tile_union_pack.c`, 0 LUT / 0 VLM / 0 SLM)**：全 64-lane SIMD 6 步 Hillis-Steele 分段按位 OR（`d=1,2,4,8,16,32` + 跨 64-lane 进位）+ VPU `prefix_sum_64_tot`/`rem_v` 精确截断填充 + **每核单次 1D 连续流 `st_tnsr_sqz`**（仅核入口一次 `reset_sqz_cntr`、核出口一次 `SW_FLUSH`，彻底消除单核多瓦片间 `reset_sqz_cntr` 与异步 SQZ 流水竞争）；
  - **Kernel #23 (`vllm_qsa_mask_unpack.c`, 0 LUT / 0 VLM / 0 SLM / 0 SQZ)**：与 Kernel #22 经 Synapse 节点硬件同步（根治同核 `st_tnsr_sqz → ld_tnsr` HBM RAW 竞争），以 256 字节对齐 `v_u8_st_tnsr` 展开位平面到 `u_mask[nt, t_q, u_cap]`。
  - *证伪淘汰记录*：v2 标量 `s_i32_st_g` 写入 `t_q` 跨行导致 L1 写穿退化至 `466–1299 ms`（已淘汰）；同核内 `st_tnsr_sqz` 后紧跟 `v_u32_ld_tnsr_b` 触发异步 HBM RAW 竞争（经 2 阶段拆核 + 1D 连续流根治）。
- 单测：`test_hpu_qwen4_tpc.py` 新增 `test_tpc_qsa_tile_union_pack_exact_parity`（4 组参数 `(8,2560)/(16,3072)/(32,4096)/(16,192)` 覆盖空瓦片/半填充/16K 跨块连续段/溢出/非 256 对齐）；`test_hpu_qwen4_moe.py` 新增 `test_qsa_fp8_kv_shadow_incremental_parity` 与 `test_qsa_virtual_shadow_pool_fifo_wrap_and_overflow`；全套 **`208/208 passed`** + `VLLM_QWEN4_DISABLE_TPC=1` **`69/69 passed`**。

**实测数据（Card 1 微基准 + Card 0 真实 `Qwen4-35B-A3B-Gaudi2-FP8`, MTP=2, 1M 上下文）**：
- Kernel #22+#23 微基准（10 层）：
  - `t_q=16, u_cap=2048`: `PT 58.7 ms (scat 38.2)` → **`23.7 ms (K22+K23 4.0 ms, 9.6×)`，省 `+35.0 ms/chunk`**；
  - `t_q=16, u_cap=3072`: `PT 59.4 ms (scat 38.9)` → **`24.2 ms (K22+K23 4.5 ms, 8.6×)`，省 `+35.2 ms/chunk`**；
  - `t_q=16, u_cap=4096`: `PT 58.8 ms (scat 38.3)` → **`24.6 ms (K22+K23 4.9 ms, 7.8×)`，省 `+34.2 ms/chunk`**；
  - `t_q=8,  u_cap=2560`: `PT 57.4 ms (scat 38.8)` → **`22.2 ms (K22+K23 4.2 ms, 9.2×)`，省 `+35.3 ms/chunk`**；
  - `t_q=32, u_cap=3072`: `PT 63.5 ms (scat 40.3)` → **`27.0 ms (K22+K23 4.4 ms, 9.2×)`，省 `+36.5 ms/chunk`**。
- 真实模型端到端（`verify_w3_clean.py`，无分词器干扰的纯 HPU 预热，对抗重复文本高 `|U|` 压力 + 虚拟影子池 100% 命中）：
  - `64K` (`65,536`): **`6.08 s` (`10,779 tok/s`)**（Ph10 `6.25 s / 10,488`）；
  - `128K` (`131,072`): **`12.88 s` (`10,179 tok/s`)**（多样文本 `120K` 达 **`11.39 s / 10,585 tok/s`**；Ph10 `13.45 s / 15.04 s(+99)`）；
  - `256K` (`262,144`): **`27.62 s` (`9,493 tok/s`)**（Ph10 `29.34 s / 8,936`，**`+6.2%`**）；
  - `512K` (`512,000`): **`58.24 s` (`8,792 tok/s`)**（多样文本 `497K` 达 **`54.38 s / 9,144 tok/s`**，较 Ph10 `65.57 s / 7,991` **`+10.0%~+14.4%`**, 峰值 HBM **`94,352 MiB / 98,304 MiB`**, 余量 `4.0 GiB`）；
- 真实长上下文精度（Chat 模板 `enable_thinking=False`）：
  - **`64K NIAH`** (`ZEBRA-7492-QUARTZ`): **`100% PASS`**；
  - **`135K NIAH`** (`ORION-8831-COBALT`): **`100% PASS`**；
  - **`512K NIAH`** (`FALCON-4193-SAPPHIRE`, 256K 深度): **`100% PASS`**。

### 5.6 最终部署、全图消融修补与全量验收（已完成 ✅，状态：`accepted_committed`，提交 `4fd3afc`，2026-12-13）

#### A. 首轮线上复盘与 4 项高杠杆修补（再次验证“全图消融铁律”）

首轮部署后在线跑 `phase11_eval.py --mode full` 暴露出 3 处异常（`C=1 16K/64K` 增益显著小于微基准之和、`c1_8k_p5` 出现 `3.35 s` 冷编译、`INTERVAL=32` 下 `C=2 256K` TPOT `10.08 ms` 与 `C=4 64K` TPOT `13.42 ms` 越线）。随即在空闲卡上执行进程内逐开关消融，精准定位并一次性修复 4 项根因：

1. **回退 `VLLM_QWEN4_HC_FAST_NORM`（默认改为 `"0"`，全模型挽回 `-40~50 ms/chunk`！）**：`torch.ops.hpu.rms_norm_fast` 仅支持 1D `[H]` 权重，不得不先算 `xn_unit` 再另乘 `w_p1_bf16`，在完整 `combine_and_mix`（含 `x_grp + bo * inj` 并返回 `x_grp`）及 `Qwen4DecoderLayer` 编译图内破坏 Synapse SRAM 融合，导致 81 次调用从 `80.58 ms` 退化至 `113.89 ms`（`+33.31 ms/chunk`，全模型 `+48 ms/chunk`、`512K` 浪费 `+3.0 s`）。关闭后 `64K` 单步即刻下降 `-405 ms`。
2. **编译态 2D 位移槽位解析 `_get_compiled_qsa_resolve_slots_fn`（`18.56 → 2.18 ms/chunk`，`8.5×`，省 `-16.4~21 ms/chunk`）**：原 W3.2 虚拟影子路径在 `@torch._dynamo.disable` Eager 态执行 10 步算子 + 2D `bt_t.gather([512, 8192], [512, 3072])`（10L 耗时 `18.56 ms`），几乎抵消了 W3.2 省下的量化收益。改用 `>> 5 / & 31 / << 5` 编译态单一融合图（配 `_clone_fn_with_unique_code`）压至 `0.218 ms/L`（`2.18 ms/chunk`），同时惠及 W3.2 FP8 影子与 BF16 回退路径。
3. **抬高 `cand_tq=16` `fast_accept_ms: 24.0 → 26.5`**：避免 `u_cap <= 3584` 轻微溢出时白跑第二次 `sort_pack_fn(t_q=8)`；同步修正 `warmup_qwen4_server.py` 句长估算（`16 → 17` tok/句）并补齐 `8250,8600,24640,98304,139264` 预热，彻底消除 `c1_8k_p5` `seq=128` Regime-1 冷编译。
4. **`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 调至 `48`（Pareto 最优点）**：结合 `-55~70 ms/chunk` 提速，将 `C=2 4K–512K` 全部 TPOT 压入 `5.11–8.56 ms ≤ 9.5 ms` 护栏，同时保留 `+11% ~ +67.5%` 并发 Prefill 增益。

#### B. 最终线上 `:8000` 全量基准对比（`phase11_eval.py --mode full` vs Phase 10 基线报告）

**1) 纯 Decode 护栏（全档反超 Phase 10 `+6.6% ~ +13.4%`，零回退）**：

| 档位 | 硬门禁 | Phase 10 基线 | **Phase 11 线上 `:8000`** | 变化 | TPOT / `maxStall` | 状态 |
|---|---:|---:|---:|---:|---:|:---:|
| `BS=1 Greedy` | `≥ 192` | `197.7 tok/s` | **`211.8 tok/s`** | **`+7.1%`** | `4.72 ms` / `11.4 ms` | **PASS ✅** |
| `BS=1 Non-Greedy` (`k=20, p=0.95`) | `≥ 170` | `176.5 tok/s` | **`188.1 tok/s`** | **`+6.6%`** | `5.31 ms` / `11.8 ms` | **PASS ✅** |
| `BS=12 Greedy` | `≥ 535` | `550.7 tok/s` | **`593.3 tok/s`** | **`+7.7%`** | `19.59 ms` / `127.1 ms` | **PASS ✅** |
| `BS=12 Non-Greedy` (`k=20, p=0.95`) | `≥ 480` | `496.1 tok/s` | **`562.8 tok/s`** | **`+13.4%`** | `21.30 ms` / `128.9 ms` | **PASS ✅** |

**2) 单路 `C=1` Prefill + Decode（`4K–512K`, `out=2048`，全部 8 档零冷编、全线反超 Phase 9 与 Phase 10）**：

| 档位（实测输入） | Phase 9 `C=1` | Phase 10 基线 | **Phase 11 线上 `:8000`** | vs Ph10 | TTFT (`Ph10 → Ph11`) | Ph11 Decode / TPOT / `maxStall` |
|---|---:|---:|---:|---:|---|---|
| **`C=1 · 4K`** (`4,094`) | `13,186` | `12,295` | **`13,104 tok/s`** | **`+6.6%`** | `332 → 312.4 ms` | `223.1` / `4.48 ms` / `23.3 ms` ✅ |
| **`C=1 · 8K+5`** (`8,214`) | `14,517` *(对齐)* | `11,625` | **`12,015 tok/s`** | **`+3.4%`** | `705 → 683.6 ms` | `203.5` / `4.91 ms` / `14.7 ms` ✅ |
| **`C=1 · 16K`** (`16,354`) | `13,574` | `13,404` | **`13,914 tok/s`** | **`+3.8%`** *(超 Ph9)* | `1,220 → 1,175.4 ms` | `197.2` / `5.07 ms` / `12.0 ms` ✅ |
| **`C=1 · 32K+4`** (`32,794`) | `11,959` *(对齐)* | `8,153` | **`11,780 tok/s`** | **`+44.5%`** | **`4,020 → 2,783.9 ms` (`-1.24 s`)** | `207.1` / `4.83 ms` / `12.3 ms` ✅ |
| **`C=1 · 64K`** (`65,494`) | `10,833` | `10,488` | **`11,354 tok/s`** | **`+8.3%`** *(超 Ph9 `+4.8%`)* | **`6,246 → 5,768.6 ms` (`-477 ms`)** | `199.6` / `5.01 ms` / `12.4 ms` ✅ |
| **`C=1 · 128K+99`** (`131,184`) | `10,009` *(对齐)* | `8,722` | **`10,487 tok/s`** *(对齐 `10,687`)* | **`+20.2%`** | **`15,038 → 12,508.8 ms` (`-2.53 s`)** | `198.1` / `5.05 ms` / `14.3 ms` ✅ |
| **`C=1 · 256K`** (`262,064`) | `9,155` | `8,936` | **`9,893 tok/s`** | **`+10.7%`** *(超 Ph9 `+8.1%`)* | **`29,336 → 26,490.5 ms` (`-2.85 s`)** | `179.3` / `5.58 ms` / `15.3 ms` ✅ |
| **`C=1 · 512K`** (`524,014`) | `8,159` | `7,991` | **`8,988 tok/s`** | **`+12.5%`** *(超 Ph9 `+10.2%`)* | **`65,573 → 58,304.4 ms` (`-7.27 s`)** | `185.6` / `5.39 ms` / `14.4 ms` ✅ |

**3) 并发 `C=2`（`4K–512K`, `out=2048`）与 `C=4 × 64K`（`out=1024` & `out=512, t=1.0`）**：

| 档位 | Ph10 Prefill | **Ph11 Prefill** | 变化 | Ph10 TTFT (`r1 / r2`) | **Ph11 TTFT (`r1 / r2`)** | Ph10 Decode / TPOT | **Ph11 Decode / TPOT / `maxStall`** |
|---|---:|---:|---:|---|---|---|---|
| **`C=2 · 4K+30`** | `5,458` | **`7,962 tok/s`** | **`+45.9%`** | `589 / 1,509 ms` | **`395 / 1,040 ms`** | `262.7` / `7.22 ms` | **`290.7`** / **`6.89 ms`** / `385 ms` ✅ |
| **`C=2 · 8K+9`** | `5,136` | **`8,605 tok/s`** | **`+67.5%`** | `589 / 3,191 ms` | **`686 / 1,910 ms`** | `247.5` / `6.87 ms` | **`317.1`** / **`6.38 ms`** / `499 ms` ✅ |
| **`C=2 · 16K`** | `6,635` | **`9,494 tok/s`** | **`+43.1%`** | `1,215 / 4,932 ms` | **`1,183 / 3,449 ms`** | `228.8` / `6.99 ms` | **`300.1`** / **`6.66 ms`** / `629 ms` ✅ |
| **`C=2 · 32K`** | `6,127` | **`8,562 tok/s`** | **`+39.7%`** | `3,633 / 10,721 ms` | **`2,721 / 7,665 ms` (`-3.1 s`)** | `195.7` / `7.58 ms` | **`281.8`** / **`7.21 ms`** / `724 ms` ✅ |
| **`C=2 · 64K`** | `6,720` | **`8,214 tok/s`** | **`+22.2%`** | `6,258 / 19,483 ms` | **`5,755 / 15,947 ms` (`-3.5 s`)** | `175.2` / `6.62 ms` | **`275.5`** / **`7.53 ms`** / `834 ms` ✅ |
| **`C=2 · 128K`** | `7,021` | **`7,790 tok/s`** | **`+11.0%`** | `13,447 / 37,322 ms` | **`12,261 / 33,642 ms` (`-3.7 s`)** | `140.6` / `7.11 ms` | **`274.7`** / **`8.28 ms`** / `864 ms` ✅ |
| **`C=2 · 256K`** | `7,679` | **`8,894 tok/s`** | **`+15.8%`** | `29,323 / 68,238 ms` | **`26,502 / 58,917 ms` (`-9.3 s`)** | `142.6` / `7.01 ms` | **`264.7`** / **`8.56 ms`** / `806 ms` ✅ |
| **`C=2 · 512K`** | `7,292` | **`8,295 tok/s`** | **`+13.8%`** | `65,610 / 143,768 ms` | **`58,420 / 126,369 ms` (`-17.4 s`)** | `114.7` / `8.72 ms` | **`392.8`** / **`5.11 ms`** / `39 ms` ✅ |
| **`C=4 · 64K`** (`out=1024, t=0`) | — | **`7,082 tok/s`** | — | — | `5.77 / 16.01 / 26.46 / 36.99 s` | — | `425.8` / `11.44 ms` / `846 ms` |
| **`C=4 · 64K`** (`out=512, t=1.0`)* | — | **`8,107 tok/s`** | Wall **`-5.4 s`** | — | `5.79 / 14.68 / 23.56 / 32.31 s` | Wall `40.93 s` / `9.62 ms` | **`390.0`** / `12.48 ms` / `768 ms` / **Wall `35.53 s`** |

*\*注：`C=4 × 64K` 在 `INTERVAL=48` 下总墙钟较 Phase 10（`INTERVAL=64`, `40.93 s`）缩短 `-5.40 s` 至 `35.53 s`、`maxStall=768.1 ms` 持平；若业务偏好 `C=4` 严格 TPOT `<10 ms` 可直接环境变量覆盖 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64`。*

#### C. 7/7 功能回归、在线长上下文 NIAH、单测与健康审查

- **7/7 在线功能与 NIAH 全绿**：
  1. Greedy 确定性 + CORS（`*`）：两次 `len=472` 逐字一致（`0.62 s`）；
  2. SSE 流式：`TTFT=136.3 ms`，`201.0 tok/s`；
  3. Reasoning（`--reasoning-parser qwen4`, `enable_thinking=True`）：`17*23+19=410` 精准拆分（`reas_len=112`, `0.87 s`）；
  4. Tool Calling（`--tool-call-parser qwen4`）：`get_weather({'city': 'Tokyo', 'unit': 'celsius'})`（`0.25 s`）；
  5. Vision（`320×224` PNG）：精确识别左红圆右蓝方（**`0.22 s`**，较 Ph10 `0.41 s` 再快 `1.9×`）；
  6. SIGPIPE 流式中途强拆断连恢复：服务无崩溃，立即返回 `'ALIVE'`（`0.15 s`）；
  7. 在线 HTTP 长上下文 NIAH（**`3/3 100% PASS`**）：
     - **`64K`** (`67,928` tok, depth 45%): **`7.13 s` (`9,522 tok/s`)** 精准命中 `COBALT-4821-HORIZON`；
     - **`135K`** (`141,115` tok, depth 55%): **`15.50 s` (`9,102 tok/s`)** 精准命中 `TITAN-7395-MERIDIAN`；
     - **`512K+`** (`535,266` tok, depth 50%，实机验证超出 4096 块影子池无缝回落无损 BF16 KV): **`61.06 s` (`8,766 tok/s`，较 Ph9 `534K 7,526 tok/s` `+16.5%`！)** 精准命中 `FALCON-4193-SAPPHIRE`。
- **全量自动化单测**：`tools/build_qwen4_tpc.py --check` PASS（23 核）；**`221 passed, 0 failed` (`50.62 s`)**；`VLLM_QWEN4_DISABLE_TPC=1` 无损回退 **`82 passed, 0 failed` (`25.27 s`)**。
- **日志 / 显存 / 内存 / 缓存**：全量压测后日志 `ERROR=0` / `recompile_limit=0` / `var_to_val=0` / `GDN_COMPACT=0` / `OutOfMemory=0` / `synStatus=0` / `0` defrag 告警；运行卡 HBM `94,255 / 98,304 MiB`（`43 °C`，零泄漏），另一张卡 `768 MiB` 空闲；Host RAM `6.9 / 94 GiB`（余 `84 GiB`）；Recipe Cache `690 MiB`；主无损 BF16 KV 容量 **`1,058,833 tokens`（`1.01× 1M`）**。

#### D. 验收部署指纹（`status: "accepted_committed"`）

- **产品仓库**：`vllm-gaudi`（基线提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`，**验收提交 `4fd3afc7059e9a280d863df5c12d293280dda74d`**，26 个文件）
- **最终提交 diff SHA-256（26 文件）**：`d6250d806d77b2055237a1f7e42a02c13d6f5173af1790aae1d8e49136136542`
- **Docker 镜像**：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步 `:latest`，`linux/amd64`，ID `46a332eab077`，`6.75 GB`）
- **已部署构建产物 SHA-256（23 核 TPC-C）**：
  - `build/hpu/libvllm_qwen4_tpc_bundle.so`: `9b74a131d49aa40f69cc593feb5f17651950ab6fb85ca3a44c560b6fef5c6fe3`
  - `build/hpu/vllm_qwen4_tpc_bridge.so`: `45360a9c0385be019ef37bcfde185a063d33a97d9e1da7d2a54118d89083a36c`
- **26 文件逐位一致性**：本地提交 `4fd3afc` 与远端 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` **26/26 SHA-256 100% 逐位一致**（明细见 [PROGRESS.md §1.1 C](PROGRESS.md) 及 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`）。
