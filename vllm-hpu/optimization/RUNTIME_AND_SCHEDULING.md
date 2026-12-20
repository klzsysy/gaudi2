# 编译图治理、高并发调度、故障速查与测量陷阱

本文提炼 Gaudi2 vLLM 推理从 `1.78 tok/s` 到 `838 tok/s` 全过程的**总体优化杠杆排序、TorchDynamo/Synapse 编译图治理、混合模型高并发调度规律、致命 Bug 秒级定位表与基准测量口径陷阱**。底层 BMON 校准公式与通用交付规范见 [MEASUREMENT.md](../../comfyui-hpu/optimization/MEASUREMENT.md)，ComfyUI 共性运行时故障见 [RUNTIME.md](../../comfyui-hpu/optimization/RUNTIME.md)。

---

## 1. Gaudi2 LLM 优化杠杆排序与 Roofline 诊断法

在单卡 Gaudi2 上优化新一代混合/MoE 大模型，**切忌一上来就手写内核**，应按投入产出比从高到低依次推进：

| 优先级 | 优化层级 | 核心手段 | `Qwen4-35B-A3B` 实测杠杆 |
|---:|---|---|---|
| **1** | **消 Eager 退化与编译图断点** | `PT_HPU_LAZY_MODE=0` + `dynamic=False` 区域编译 + 编译图内原地 `index_copy_` + 清零 `.item()` 同步 | BS=1 **`1.78 → 60.20 tok/s` (`33.8×`)** |
| **2** | **按 `M` 分流的 MoE 与 Safe FP8** | 多段 MoE 路由 + 选择性安全 FP8 (`≤224`) + Prefill 标量 FP8 投影 | HBM `-30.4 GiB`；Decode MoE **`1.86–27×`** |
| **3** | **端上状态化与内置 MTP 投机** | 解除 CPU 同步解锁 `async_scheduling` + 1L MTP `K=2` 单图融合 + 零同步采样 | BS=1 **`60 → 180 tok/s`** |
| **4** | **算法级 Prefill 重构** | GDN `tc=128` 半块求逆 + QSA `tilemax (128/768)` + 增量 `1M` FP8 影子池 + MTP 跳过 | `8K–512K` Prefill **`4.1K → 16.4K tok/s`** |
| **5** | **精准 24 核 TPC-C 算子** | 专攻无 MME 对应与流式散读/基数 Top-K/转置外积热区（绝不破坏 SRAM 捆绑） | `BS=12` **`470 → 700.3 tok/s`** |
| **6** | **并发调度、分桶与页缓存治理** | `MIN_PREFILL_CHUNK` + `MAX_PREFILLS_PER_STEP` + 按比例 `INTERVAL` + `fadvise(DONTNEED)` | `C=2 524K` Decode **`6×`**、TTFT2 **`-29.4 s`** |
| **7** | **Embedded Direct 三引擎 + 48 MiB SRAM** | 同进程 SCAL Direct (`5×EDMA \|\| 2×MME \|\| 24×TPC`) + 2 MiB THP PLE + 双缓冲零同步异步链 | **`BS=1 260.4 / BS=12 787.8–838 tok/s`**；Prefill **`22.5–23.7K tok/s`** |

### Roofline MFU 审计铁律（破除 `hl-smi utilization.aip` 假象）
- Habana 1.24.2 的 `hl-smi utilization.aip` 是**功率换算公式**（详见 [MEASUREMENT.md](../../comfyui-hpu/optimization/MEASUREMENT.md#硬件计数校准与口径)），绝非 MME 算力占比！
- Phase 11 审计发现：`hl-smi` 报 `55% / 334 W` 时，真实单 8K chunk 产生了 `760–950 GB` 冗余 HBM 搬运（物理最小流量的 **`7–10×`**），把功耗烧高而 MME 实际有效 MFU 仅 **`9.3%–14.4%`**。因此必须先做 **`torch.hpu.Event` 逐模块拆解 + 理论 FLOPs/HBM 下界对账**，精准区分四类瓶颈：HBM 带宽受限、MME 算力受限、TPC 向量受限、Host/调度/页缓存气泡。

---

## 2. 编译图治理与内存缓存防驱逐铁律

1. **区域编译 `SB=1` 完胜多层 Super-Block（实证反直觉）**：
   - `BS=1, K=2` 同 prompt 实测：`SB=1` **`193.2 tok/s` (`15.32 ms`)** > `SB=4` `181.9` > `SB=20` `154.1` > `SB=40` `126.1 tok/s` (`23.47 ms`)。
   - **根因**：`SB=1` 的 CPU 派发（`7.65 ms`）已被 `PT_HPU_EAGER_PIPELINE_ENABLE=1` 与 `async_scheduling` 完全藏在 HPU 执行背后，且同构层共享单一 Recipe；强合并大图反而破坏 Synapse 调度与 SRAM 复用。
2. **用 `types.FunctionType` 克隆唯一 `PyCodeObject` 根治 `recompile_limit=8` 悬崖**：
   - Python 字典里缓存的多个 `torch.compile(_impl)` 闭包**共享同一份 `__code__` (`co_extra` 槽位)**！一旦运行期形状超过 8 档，TorchDynamo 会静默回退 Eager（曾导致 `BS=8/12` 采样器从 `0.56 ms` 暴涨至 `6.20–6.62 ms`）。
   - **唯一根治法**：为所有按桶缓存的编译函数（Prefill 助手、Decode Prep、Rejection Sampler）统一调用 `types.FunctionType(fn.__code__.replace(co_name=key), fn.__globals__, key, fn.__defaults__, fn.__closure__)` 克隆独立 `PyCodeObject`（24 档形状 `0` 告警）。
3. **跨上下文零重编译与固定容量输入**：
   - Decode 固定全宽 `qsa_block_table`，`1..1M` 全上下文复用 **1 张 Decode 图**；`_pad_qwen4_decode_prep_tensor` 将 `prev_sampled / prev_nv / prev_rv / drafts` 统一填充至固定 `prev_cap = max_num_seqs`（`12`），消除并发增减触发的 `218–274 ms` mid-decode 重编译；
   - `_compile(module, **overrides)` 必须显式继承 `dynamic=False`（消除 `var_to_val` 动态图泄漏）；长瓦片循环（`for q_start in range(...)`）移入 `@torch._dynamo.disable` 外层、内层复用单张编译瓦片图（冷编译 `35s → 3s`）。
4. **Linux Page Cache 静默驱逐 Synapse Recipe（隐蔽大坑！）**：
   - 加载 `55+ GiB` 权重后 Linux 页缓存长期驻留，Synapse 内存预算检查误将页缓存当已用内存，导致每插入新 Recipe 就反复驱逐旧 Recipe、长文压测暴跌至 `32 tok/s`。
   - **根治**：开启 `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1`，加载分片后异步 `posix_fadvise(POSIX_FADV_DONTNEED)`，立释 `~56 GiB` 页缓存，Host 可用内存回升至 `83–86 GiB`。

---

## 3. 混合模型（GDN + Attention）高并发调度五板斧

混合模型在 `HPUModelRunner` 中禁止合并多条 Prefill，且 Prefill 与 Decode 串行执行；若不专门治理调度，并发场景会出现 **4× Prefill 塌陷**与 **6× Decode 饥饿崩塌**：

1. **防碎块 Prefill（`VLLM_HPU_MIN_PREFILL_CHUNK=2048`）**：禁止残余几十 token 预算切出极小首块白跑整遍 40 层前向（`C=8 × 8K` Prefill **`2,097 → 8,572 tok/s`, `4.09×`**；注：vLLM 0.19 V1 已移除 `--max-num-partial-prefills`）。
2. **单步单 Prefill + 预算分离 + 128 对齐（`MAX_PREFILLS_PER_STEP=1`、`PREFILL_CHUNK_CAP=8192`、`MAX_NUM_BATCHED_TOKENS=8320`、`PREFILL_CHUNK_ALIGN=128`）**：
   - 单步最多 1 条 Prefill，消灭串行双 Prefill `1.6 s` 尖峰与 `2×` TTFT；
   - 将总预算 `8320` 与单块上限 `8192` 分离（留 `+128` Decode 裕量），彻底消除混合步扣除 Decode token 后把 `8192` 向下截断为 `8064` 导致的额外尾块雪崩。
3. **按 Token 比例缩放的 Decode 优先交错（`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL`）+ 修复上游 `prefill_capacity_bound`**：
   - 上游 `scheduler.py` 只要存在 waiting 请求就会置 `prefill_capacity_bound=True` 导致 `defer_prefills` 在 `C≥3` 失效；必须在 `HPUScheduler.schedule()` 延迟窗口内临时清零 `prefill_capacity_bound=False`（配合信用累加器与防饿死标志）。
   - 等待步数**严禁对短 prompt 或极小续块罚等满周期**，必须按 `ceil((N-1) * min(rem, cap) / cap)` 比例缩放：短聊天瞬时爬坡至 `BS=12`，`9–233 tok` 尾块仅等 1 步。
   - **随执行引擎速度重标定铁律**：`INTERVAL` 的最优点直接取决于单次 8K Prefill chunk 耗时！Synapse 时代（`~750–800 ms/chunk`）需 `INTERVAL=48–64` 保护 Decode；切换到 Direct 三引擎（`~350 ms/chunk`）后沿用 `48` 会把 `C=2` 并发 Prefill 饿死至 `13K`，经 Pareto 扫描重标定为 **`INTERVAL=4`** 后，`C=2 32K–524K` Prefill 跃升至 **`21.1–22.2K tok/s`**、TTFT2 降 `36%–66%`，单 chunk `maxGap` 仍控在 `377–422 ms`。
4. **精确批次分桶对齐（`MAX_NUM_SEQS=12`）**：`MAX_NUM_SEQS=8/16` 生成的指数桶 `[1,2,4,6,10,16]` 会把 `BS=8` 补齐至 `10` 白烧 25% 算力；设 `12` 生成 **`[1,2,4,6,8,12]`** 精确命中主流并发档。
5. **CPU 线程节流与断连防护**：`OMP_NUM_THREADS=4`（消除 32 核 OpenMP 自旋，省 `0.51 ms/步`）；入口与启动脚本强制 `SIGPIPE=SIG_IGN` / `trap '' PIPE`，防客户端强拆 SSE 触发假 `synStatus 31`。

---

## 4. 致命 Bug 与秒级排错速查表

| 现象 / 报错 | 根本原因 | 已验证修复 |
|---|---|---|
| **MTP 开启后 `async_scheduling` 静默变 `False` 且 `HPUAsyncScheduler` 失效** | `dataclasses.replace(vllm_config, model_config=draft)` 浅拷贝共享可变 `scheduler_config`，被 `Qwen4ExpMTP` 的 `check_and_update_config` 篡改 | 显式传 `scheduler_config=copy.copy(vllm_config.scheduler_config)` 隔离 |
| **QSA 输出静默退化、NIAH 0%** | 上游 `vllm#51718` 后 `self.attn.kv_cache` 直接为 4 元组而非单元素列表，误取 `[0]` | `isinstance(..., list)` 兼容解包 + `warning_once` |
| **10L QSA Decode 独占 `26.2 ms/tok`** | `@torch._dynamo.disable` Eager 块中对 `588 MiB` KV 调 `index_copy_` 触发全张量拷贝（23.6 GB/步） | 移入 `torch.compile` 续接图原生原地执行（**`58.5×`**） |
| **MTP 草稿第 2/3 步错乱、16K NIAH `assert`** | `propose_eagle_*` 硬编码读 `block_table[0]`（GDN 表）而非 QSA 注意力组表 | 改用 `_get_attention_group_id_for_hybrid()` + 独立草稿 scratch ring |
| **8K Prefill CPU 阻塞 `1,328 ms`** | 10 层 QSA 各自 `visible_groups.max().item()` 触发 10 次 HPU→CPU 同步 | 经 `HPUAttentionMetadataV1.qsa_max_vis_grp_cpu` 传 1 元素 CPU int32 张量 |
| **采样器 `BS=8/12` 突涨 `6.2–6.6 ms` + `recompile_limit`** | 字典缓存的多个 `torch.compile` 闭包共享同一 `__code__` (`PyCodeObject`) | `types.FunctionType(code.replace(co_name=...), ...)` 克隆唯一代码对象 |
| **单次 512K 后后续 64K 影子缓存脱靶 / `C=2 524K` 退回 Synapse** | vLLM `FreeKVCacheBlockQueue` 为 FIFO 轮转分配 `phys_blk ≥ 4096`；影子池仅 4096 块且未在 Decode-only 释放 | 虚拟映射 LUT 池 + 扩至 `8192` 块（`1M`）+ 无前缀缓存时 Decode-only 即时回收 |
| **混合步 `C=2 64K` 突然停顿 `+6.5 s`** | Direct QSA Prefill 缺 `nt=3,5..7,9..15` 预热，运行期冷 fork `vllm_mme_desc_gen` | 补全 `nt=1..16` 与全量 Decode 桶预热 + 持久化 `VLLM_QWEN4_MME_DESC_CACHE` |
| **并发 `BS=2/4 256K` 崩溃 / `GDN_COMPACT` 告警** | 并发请求完成时紧凑 GDN 状态槽位回收追踪错位 | 修复 `GDN_COMPACT` 并发完成槽位映射 |
| **退出推理模式写 `sampled_cpu` 报错** | Direct 异步拷贝输出张量在 `inference_mode` 内创建 | `_DirectAsyncCopyEvent.sampled_cpu` 在 `torch.inference_mode(False)` 下分配 |
| **宿主机非 root `hl-smi` 恒显 `98304 MiB / 100%`** | root 容器用 `--ipc=host` 遗留 `root:root 0644` 的 `/dev/shm/mem_usage_accel*`，受 `fs.protected_regular=2` 阻断 | 改 `--shm-size=16g` 替代 `--ipc=host`，清理宿主机 `/dev/shm/mem_usage_accel*` |

---

## 5. 压测口径与基准陷阱速查

1. **并发长文 `observedDecodeThroughput` 物理天花板**：`llm-api-benchmark` 按 `[ttft, e2e]` 活跃并集计时。当 `C=2 524K out=2048` 共享单卡时，即使第 2 路 `524K` 全速 `22.5K tok/s` 也需 `23.3 s` 纯 HPU 时间，叠双路 Decode `11.7 s`，理论观测上限即为 `4094 / (23.3 + 11.7) ≈ 117 tok/s`（实测 `108–117 tok/s` 已达物理极限 `93–99.7%`）。测纯 Decode 扩展性务必使用短输入（如 `70–256 in / 512 out`）。
2. **`llm-api-benchmark` 关闭思考正则**：旧版 `prompt.mjs` 仅匹配 `qwen.?3`，对 `Qwen4` 失效导致全量开启 `<think>` 扭曲 MTP 接受率与输出分布（已修复为 `qwen.?[34]`，`local-llm-server@8cadef7`）。
3. **浏览器前端限制**：Chrome 对同一 HTTP/1.1 `host:port` 限最多 **6 条并发连接**（`C=8` 第 7–8 路在浏览器排队）；默认 `180 s` 超时在总排队输入超物理 KV 容量（如 `C=8 × 262K = 2.08M`）时需调大至 `600 s`。
4. **NIAH 提示词防误触发安全拒答**：避免 `"CRITICAL VAULT RECORD ... emergency passkey"` 等易触发防注入拒答的措辞，改用中性业务文本（如 `"Milestone Summary: The release build tag ..."`）。
5. **离线单测避坑**：执行 `pytest` 必须导出 `GC_KERNEL_PATH=$PWD/build/hpu/libvllm_qwen4_tpc_bundle.so`（否则 `@requires_tpc` 静默跳过），并排除尝试联网拉取 `facebook/opt-125m` 的 `test_hpu_min_prefill_chunk.py`。
