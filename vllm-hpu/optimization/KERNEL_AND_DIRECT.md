# Gaudi2 TPC-C 内核与 Embedded Direct 三引擎工程手册

本文沉淀在单卡 **Intel Gaudi2 HL-225（Habana 1.24.2 / PyTorch 2.13）** 上开发 **27 枚 Stage 0 TPC-C 算子** 与 **Embedded Direct 三引擎（64 枚 0-LUT Direct 核 + 48 MiB SRAM）** 过程中经实机验证的底层硬件规律、架构设计与踩坑经验。通用 ComfyUI 29 核与公开 Synapse RMW 经验见 [GAUDI2_KERNEL_PLAYBOOK.md](../../comfyui-hpu/optimization/GAUDI2_KERNEL_PLAYBOOK.md)，硬件规格边界见 [gaudi2-hardware.md](../../gaudi2-hardware.md)。

---

## 1. 两层定制执行栈的分工与构建机制

在 Gaudi2 上优化 LLM 推理应遵循渐进路线：**先在 PyTorch/Synapse 栈内用定制 TPC-C 算子打穿非 MME 热点（Stage 0），仅当 Synapse 自身的结构天花板成为主导瓶颈时，再引入同进程 Embedded Direct 三引擎**，同时始终保留一键无损回退开关：

| 层级 | 源码与产物 | 定位与回退开关 |
|---|---|---|
| **Embedded Direct 三引擎（默认主力）** | `vllm_gaudi/ops/hpu_direct/`（**64 枚 0-LUT Direct `.c` 核** + `_vllm_qwen4_direct.so` + `vllm_mme_desc_gen`），`tools/build_qwen4_direct.py` | 突破 Synapse 四大结构墙：① 突破 `16 MiB` 单 RMW 上限，显式管理整块 **48 MiB SRAM**；② 启用 **`5×EDMA \|\| 2×MME \|\| 24×TPC`** 真三引擎并发；③ 消除 `120+` Recipe 调度与逐算子动态量化税；④ 通过 `2 MiB` THP Host PMMU 实现 0 HBM 异步直查 PLE。设 `VLLM_QWEN4_DIRECT_ENGINE=0` 一键无损回退 Stage 0 |
| **Stage 0 单文件代理 TPC-C（回退与通用层）** | `vllm_gaudi/ops/hpu_qwen4_tpc/`（**27 枚 `.c` 核** + `libvllm_qwen4_tpc_bundle.so` + `vllm_qwen4_tpc_bridge.so`），`tools/build_qwen4_tpc.py` | 透明嵌入标准 `torch.compile(backend="hpu_backend", dynamic=False, fullgraph=True)`（全部 27 核 **0 图断点**），无需私有 SCAL 即可适配任意新模型。设 `VLLM_QWEN4_DISABLE_TPC=1` 一键回退纯 PyTorch 编译路径 |

### 单文件代理库构建铁律（兼容磁盘持久化 Recipe Cache）
- **痛点**：`PT_HPU_RECIPE_CACHE_CONFIG` 持久化缓存要求 `GC_KERNEL_PATH` 指向**单一常规文件**；若用冒号拼接 `libtpc_kernels.so:libcustom.so`，磁盘缓存会静默失效。
- **解法**：以 `-DVLLM_QWEN4_TPC_BUNDLE=1` 编译 `libvllm_qwen4_tpc_bundle.so`，对自定义 `vllm_qwen4_*` GUID 直接返回 `.incbin` 内嵌 ELF，其余官方 GUID 通过 `dlopen("/usr/lib/habanalabs/libtpc_kernels.so")` 透明转发；`glue.cpp` 返回 `"*****"` 通用布局，并将全部内嵌 ELF 的 **FNV-1a 校验和**混入 `GetLibVersion()`，任意 `.c` 改动自动触发 Synapse 缓存失效。
- **ABI 与指纹快检**：bridge 固定链接 eager 的 `libhabana_pytorch2_plugin.so`；构建脚本写入 `qwen4_tpc.fingerprint`（源码 SHA-256 + Python/Torch 路径 + `.so` stat），启动前 `--check` 数十毫秒即可校验一致性。

---

## 2. 27 枚 Stage 0 Gaudi2 TPC-C 算子速查（按子系统归类）

> **VLM 与 `-vlm 80` 精确规则**：`build_qwen4_tpc.py` 传 `-vlm 80 -max-tensors 16` 之所以安全，是因为**所有 VLM > 16 KiB 的核（`#13` 72 KiB、`#17` 19 KiB、`#19` 30 KiB、`#20` 35 KiB、`#3` 重写后 76 KiB）均严格 0 VPU LUT**；含 LUT 指令的核严格 `≤ 12.75 KiB`。任何 VLM > 16 KiB 的核一旦误用 LUT 必触发硬件 DFA `synStatus 31`。

| 子系统 | 内核编号与源码 | VLM / 0-LUT | 可复用核心设计与实测效果 |
|---|---|---:|---|
| **GDN 线性注意力** | `#1 vllm_gdn_conv_silu.c`<br>`#2/#3 vllm_gdn_rec_norm[_bf16].c` | `0 B` / `76 KiB` (0-LUT) | `#1` 槽位索引 4-tap 因果卷积直出 `st_len=5`；`#2/#3`（Ph12 重写）全 0-LUT 多项式/NR3 解锁 76 KiB VLM 预洗牌 `k_sh/q_sh` + **1 周期硬件 `[even64, odd64]` 原生 BF16 转换**（替代 34 周期 `SW_LINEAR`），`B=1..12` 提速 **`1.37–1.56×`**（`B=12 -2.81 ms/30L`） |
| **稀疏 MoE (256E)** | `#6 moe_silu_mul_quant`<br>`#7 moe_router_topk8`<br>`#10/#11 moe_fp8_w13_silu / w2_reduce`<br>`#18/#19 moe_bin_pack / unpermute_reduce`<br>`#24–#27 moe_{plan256,w13_trans,w2_trans,sum_k}` | `0–30 KiB` (大核 0-LUT) | `#10/#11` 流式 FP8（4 路 VPU 流水掩盖 4 周期 MAC）；`#24–#27` 升级为**转置 `[E,K,N]` 24-TPC 外积 `SW_L0CS` + O(1) SLM 去重**（`1.83–2.06 TB/s`，`T=36 -4.50 ms`、`T=128 1.42×`）；`#18` 24 核无竞争分片 + SLM 写指针 + 8 路 `ld_g`；`#19` 0-LUT 384 worker 流式反置换与溢出兜底 |
| **QSA 稀疏注意力** | `#8 qk_norm_rope`<br>`#12 qsa_compress`<br>`#13/#14 qsa_idx_s1 / s2`<br>`#17/#20 qsa_prefill_{score_topk,topk_summed}`<br>`#22/#23 qsa_{tile_union_pack,mask_unpack}` | `0–72 KiB` (全大核 0-LUT) | `#12` 单波次 4-tok ring 压缩直写 Layout-B（`210→<5 µs/L`）；`#13` 2D 网格融合 3-query 单次 HBM 扫描 + 5-pass 128-lane 基数（`1.29×`）；`#20` v2 读 4× 减流 `summed` + 1 周期 `find_first` + **4-way SWAR `emit_eq_256_swar`**（`-17%..-33%`）；`#22/#23` 64-lane Hillis-Steele OR + **1D 连续流 SQZ + 2 阶段 Synapse 同步拆核**（`39→4.0–4.9 ms`, `7.8–9.6×`） |
| **HC / PLE / 量化 / 采样** | `#4/#5 hc_{combine_rmsnorm,gate_mix}`<br>`#9 quant_fp8`<br>`#15/#16 ple_{lookup_fp8,dilated_conv_silu}`<br>`#21 vocab_topk_bf16` | `0–12.75 KiB` | `#4/#5` 24 核 1D 负载均衡；`#9` 单遍 VLM 安全量化（`≤0x76`，快于 `cast_to_fp8_v2` `1.22–1.29×`）；`#15` 端上 64 位回绕哈希 + Barrett 取模直查 `20.5 GB` HBM；`#21` 24 核无拷贝精确词表 Top-K（`k=64/256`，采样提速 **`3.0–3.4×` vs PT / `7.6–11×` vs Eager 悬崖**） |

---

## 3. Gaudi2 TPC-C 硅级实战铁律（可直接复用于任意新算子）

以下规律全部由真机反汇编、微基准与硅级排错证实，开发新 TPC-C 核前必须逐条核对：

1. **0-LUT 解锁 80 KiB VLM（`rcp_nolut_f32` / `silu_nolut_f32`）**：
   - 需大 VLM（`>16 KiB`）且要倒数/激活时，用 **IEEE-754 魔数 `0x7EF127EA` + 3 步 Newton-Raphson**（相对误差 `<1e-7`）替 `v_f32_rcp`，用 **范围缩减 `exp(-x)` + 5 阶多项式**（`<2e-7`）替 `tanh`/`exp` LUT，零 `synStatus 31` 风险。
2. **避开 `SW_LINEAR` 34 周期伪指令宏——数据布局预排换 1 周期原生转换**：
   - `v_convert_f32_to_bf16_all_b(..., SW_LINEAR)` 在 `tpc-clang` 中展开为 34 条无 VLIW 打包的串行伪指令，曾导致半流量的 BF16 GDN 状态反比 FP32 慢 `1.7×`。
   - **解法**：在状态打包/解包边界将通道预排为 `[even 64, odd 64]`，核内直接调用 1 周期硬件原生 `convert.bf16/f32 all_lanes`，立赚 `1.37–1.56×`。
3. **`tpc-clang` 前端与 ISA 隐蔽陷阱**：
   - **`v_convert_bf16_to_f8_all_b` 的 `switches` 必须是编译期常量**：传入运行期三元变量会触发 `tpc-clang` `APInt::countLeadingZerosSlowCase` 空指针崩溃（exit 139），必须写显式 `if/else` 常量分支（`SW_RHNE` vs `SW_RHNE | SW_LINEAR`）。
   - **`s_i32_popcnt(x)` 在 Gaudi2 上默认计 0-bit（非 1-bit）**！小位宽（16-bit）直接标量移位，或用 1 周期 `s_u32_find_first(..., SW_FIND_ONE | SW_LSB/SW_MSB)`。
   - **`torch.cumsum(int32)` 默认静默升 `int64`**：喂给 TPC-C 索引核前必须显式 `dtype=torch.int32` 并在 `bridge.cpp` 中 `TORCH_CHECK(t.scalar_type() == at::kInt)`。
   - **`tpc-clang` 禁止 `int64`/`short128` 下标 `v[0]`**；`update_sqz_cntr` / `flush_sqz_cntr` 仅 Gaudi3 支持。
4. **`st_tnsr_sqz` 硬件 FIFO / RAW 冒险与 1D 连续流根治法**：
   - 非零 `coords[0]` 处 `v_i32_st_tnsr_sqz` 有跨迭代 FIFO 偏移携带，且同核内 `st_tnsr_sqz` 后紧跟 `ld_tnsr` / `s_i32_ld_g`（即使加 `cache_flush; aso; cache_invalidate`）仍可能读到旧值并慢 `+1 ms`；单核多瓦片每片 `SW_FLUSH` + `reset_sqz_cntr` 也会触发异步 ST 流水竞争。
   - **两条可靠范式**：① 需按桶分散写时，放弃 `sqz`，改为 **24 核 disjoint 输入分片 + 1 周期 SLM 写指针 + 8 路展开 `s_i32_ld_g`**（`#18`）；② 需每瓦片定长压缩输出时，用 VPU `rem_v` 精确控制输出长度，**全核只向 1D `[nt * u_cap]` 连续流写入（入口 1 次 `reset_sqz_cntr`、出口 1 次 `SW_FLUSH`）**，再零拷贝 `.view` 交下一独立 Synapse 节点读取（`#22+#23`，`7.8–9.6×`）。
5. **4-Way SWAR 字节打包与 `prefix_sum_64` 精确截断**：
   - 对含大量同分/全零并列值的基数 Top-K，纯阈值筛选会越界写穿；必须用 64-lane `prefix_sum_64` 精确截断至 `k`。当单 lane 计数 `≤ 64 ≤ 255` 时，可将 4 组 64 元素掩码打包进单条 `int32` 向量执行 1 次 `prefix_sum_64`（`emit_eq_256_swar`），省去 4× `prefix_sum_64` 与全部归约。
6. **VRF 40 槽（8 ARF）、L0D 2 次幂组冲突与 SRAM 标量写惩罚**：
   - Gaudi2 VRF 仅 40 槽（8 个 `float256` ARF）；外积核组长超过 `M=2`（如 `M4_P2` 占满 8 ARF）会致 `tpc-clang` `SIGSEGV`。
   - 跨 token 交替 `s_u32_ld_g_inc` 读取 `H=2048`/`I=512` 2 次幂步长激活会触发 L0D 组冲突（降速 `2.4–12.6×`）；应先用 `prefetch` + 8 路流水顺序暂存至 1 周期 4 KiB SLM，再读 SLM 计算。
   - **绝不向 SRAM 做纯标量 `s_i32_st_g` 写穿**：实测反慢 **`3.7×`**（`45 → 168 µs`）；改为 8 路预取入 SLM + 12 KiB VLM 256B 向量刷写（`direct_moe_plan256_fast.c`）可 100% bit-exact 提速 `1.10–1.12×`。
7. **区分 VPU 流水线受限 vs HBM 带宽受限，且绝不盲目替换已捆绑 SRAM 的算子**：
   - 内积洗牌型 TPC MoE 是 VPU 流水线受限（强做专家分组反慢 `0.40–0.76×`，而 4 行同步 VPU 流水赚 `1.18×`，改为转置 `[E,K,N]` 外积 + `SW_L0CS` 彻底消除洗牌直达 `2.0 TB/s`）；QSA Decode `s1` 是 HBM 扫描受限（2D 网格 3-query 共享单次扫描赚 `1.29×`）。
   - **何时不要写 TPC**：大 `T` Prefill 下原生长向量 LUT（如行主序 `Conv1d + F.silu` `14.3 ms` 击败手写 TPC `18.0 ms`）及被 Synapse 与相邻 MME 捆绑进 SRAM 的小算子（如 `HC_FAST_NORM` `rms_norm_fast` 孤立省 `-17.5 ms`、进全模型图破坏融合反慢 **`+48 ms/chunk`**；`vllm_moe_pigeonhole_map.c` 孤立快、进全 MoE 图被 MME/DMA 隐藏仅省 `-0.003 ms`）。**一切自定义核必须过完整编译态全模型 A/B 门禁**。

---

## 4. Embedded Direct 三引擎架构与硅级经验（Phase 12 核心护城河）

### 4.1 为什么“嵌入式 Direct + vLLM”优于纯 Synapse 也优于独立自研引擎？
- **相比纯 Synapse（Phase 11）**：突破 `16 MiB` 单 RMW 上限、释放整块 **48 MiB 片上 SRAM**（44 MiB Rolling-SRAM Ping-Pong FP8 MoE + C128-PP 双缓冲 GDN + Direct FP8 QSA FlashAttention）、真正并发驱动 **`5×EDMA || 2×MME || 24×TPC`**、将每行 FP8 量化融进上游 TPC VRF epilogue 直接写 SRAM（337 稠密层全 FP8 无额外量化开销）、单链硬件执行消除 `120+` Recipe 调度气泡。实测 Prefill 提速 **`+45–50%`**（`22.6–23.7K tok/s`），Decode 提速 **`+13–29%`**。
- **相比独立单流自研引擎（如 `GaudiInfer`）**：通过 `SCAL_CFG_FILE_PATH` + `synDeviceGetInfoV2` → `scal_get_handle_from_fd` 与 `htexp._data_ptr(t)` 在 **`vllm-gaudi` 同进程内零拷贝共存**，既保留完整 vLLM 生态（OpenAI API、PagedAttention、Vision、Reasoning/Tool Parser），又实现**真多请求连续批处理 Direct Decode (`B=1..12`)**——`BS=1` 反超 `GaudiInfer` `+8.5–14%`（`260.4 tok/s`），`BS=12` 达 **`787.8–838 tok/s`（`3.2× GaudiInfer`）**，且 `5×EDMA` 与 `2 MiB` THP PMMU 彻底解放 24-TPC 与 HBM。

### 4.2 Direct 三引擎 6 条硅级硬规则（实机踩坑提炼）

1. **SCAL `ARCFARM_0` 单次提交上限 `64 KiB`**：
   - 在 2 MiB CCB 环内，单次 `ARCFARM_0` 提交不可超过 64 KiB；必须按 **`≤ 52 KiB` 分片无等待背靠背提交**（`VLLM_QWEN4_DIRECT_ASYNC_NOWAIT_SLICE=1`），彻底消除步内 Host 等待。
2. **Gaudi2 SM2 多写 Monitor 必须 4-slot 对齐**：
   - 保留 Monitor 池尾 `term_mon_2w = ((base + size - 4) & ~3)` 作为 4 槽对齐双写监控器，在单次硬件触发中原子递增 `hfc_so` 与 `kChainFenceId`，杜绝并发多写错位。
3. **双缓冲零同步 Async Pipelined Direct Decode（Host 提交 `0.13–0.31 ms`, `sync=0`）**：
   - 分配 `2×256 KiB` Pinned Host PMMU 环 + `2×256 KiB` 持久化 HBM QMAN 槽，缓存 `fgd_mid_cache_`（拒绝+MTP 固定段），每步仅构建 `~5 KiB` 动态 `pro+epi` 计划，通过一条硬件链串联 `pre_h2d → 40L Target → lm_head → Reject（含 Non-Greedy TopK/P）→ K-step MTP → 512 B post_d2h(Host PMMU)`，与 vLLM EngineCore Python 调度 100% 重叠。
   - **PyTorch 交互细节**：`_DirectAsyncCopyEvent.sampled_cpu` 必须在 `torch.inference_mode(False)` 下分配（避免退出推理模式写报错）；封装 `_get_qwen4_direct_gids()` 解包多层 `HpuModelAdapter`；通过 `has_active_non_argmax_logitsprocs()` 跳过 vLLM V1 常驻但空置的 `MinTokens`/`LogitBias` 处理器。
4. **GDN Direct Prefill 尾块 MME `FENCE` 竞态铁律**：
   - 14 步 `G==3` 流水线**仅可在满 `8+8+8` 波次启用**（若 `nw1 < 8` 会导致 `su(1, nw1-1)` 提前触发 `oi(1)` 的 MME `FENCE3` 错位）；对 `Y2/i64/sub1` 必须无条件发射 MME→MME `FENCE2`（不可按 `G<3` 省略）。
   - **验证纪律**：任何手写 MME/TPC 异步同步链必须覆盖全部非对齐尾块长度（实测 45 种 `T∈[1..8192]` + 9 组 `has_init=True` 共 **`54/54 PASS`**，`mean_err=1e-5, max_err≤3.1e-4`）。
5. **2 MiB THP Host PMMU 零拷贝片上直查**：
   - 对大容量、极低单步访存的表（如 `19.07 GiB` 20.5B PLE N-gram 表），分配 **2 MiB 透明大页（THP）Pinned Host RAM** 并经 PMMU 直接映射给 HPU TPC 核读取，实测单步仅微秒级、释放 **`+19.07 GiB` HBM** 给无损 BF16 KV，且 **0 CPU 参与、100% 兼容 `async_scheduling`**。
6. **全形状 MME 描述符预热与容器持久化缓存**：
   - 缺失任意分桶的 `.mmedesc`（如 QSA Prefill `nt=3,5..7,9..15`）会在并发首次命中时触发 `vllm_mme_desc_gen` 子进程 `+6.5 s` 冷 fork。启动时须全量预热 QSA `nt=1..16` 与全部 Decode/QSA 桶，并将 `VLLM_QWEN4_MME_DESC_CACHE` 挂载至宿主机持久卷（容器重启后 **`~180 ms`** 即可复原全部描述符）。
