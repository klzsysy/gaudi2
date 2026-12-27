# 环境、构建、容器运维与环境变量参考（vLLM-Gaudi）

本文档为单卡/双卡 Gaudi2 上部署、构建、转换模型、压测和回归 `vllm-gaudi` 的唯一操作手册。线上状态见 [PROGRESS.md](PROGRESS.md)，验收后容器发布闭环见 [vllm-gaudi-release Skill](../.agents/skills/vllm-gaudi-release/SKILL.md)。

---

## 1. 硬件栈、双卡边界与容器隔离规则

> 实际内网 IP、SSH 目标、内部镜像仓凭证与绝对路径统一保存在本地 `.gitignore` 忽略文件 `comfyui-hpu/deployment/gaudi.env`（模板见 [gaudi.env.example](../comfyui-hpu/deployment/gaudi.env.example)），执行命令前先 `source comfyui-hpu/deployment/gaudi.env`。

| 项目 | 配置与约束 |
|---|---|
| 主机与服务端口 | `$GAUDI_SSH_TARGET` · 线上 OpenAI 服务 `http://<VLLM_HOST>:8000` |
| 双卡分配约定 | **AIP 1（`HABANA_VISIBLE_MODULES=6`）**运行线上 `:8000` 服务；**AIP 0（`HABANA_VISIBLE_MODULES=7`）**保留空闲用于开发对比、离线探针与单测，互不干扰（裸机单卡启动脚本会自动将单数字 `HABANA_VISIBLE_MODULES` 同步至 `HLS_MODULE_ID`） |
| 硬件与软件栈 | Intel Gaudi2 HL-225（`98,304 MiB` HBM2E、48 MiB SRAM）、64 线程 CPU、`94 GiB` Host RAM、NVMe SSD；Habana **`1.24.2-481`**（容器 Ubuntu 24.04 Python 3.12 / 宿主机 Ubuntu 22.04 Python 3.10）、PyTorch **`2.13.0a0+git2469d18`**、纯净上游 `vLLM v0.33.0.dev0`（`937ab3837e`）+ `klzsysy/vllm-gaudi` |
| 目录约定 | 服务端源码 `<SERVER_HOME>/vllm-hpu/vllm-gaudi`（保持与 `origin/main` 洁净同步）、权重 `<SERVER_HOME>/models/Qwen4-35B-A3B-Gaudi2-FP8`、持久化缓存 `<SERVER_HOME>/.cache/vllm-gaudi-qwen4`（含 Recipe Cache 与 `mme_descs/`）、部署元信息 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json` |
| **三大硬运维约束** | ① **`uv.toml` 防护**：排除 `["torch", "torchvision", "torchaudio", "triton", "xformers"]` 防止破坏厂商 Habana PyTorch；② **容器必须用 `--shm-size=16g` 替代 `--ipc=host`**：避免 root 容器在宿主机残留 `0644` 的 `/dev/shm/mem_usage_accel*` 导致非 root 进程 `hl-smi` 恒显 `100%`；③ **持久挂载 `VLLM_QWEN4_MME_DESC_CACHE`**：指向宿主机缓存卷 `/cache/vllm-gaudi-qwen4/mme_descs`，令容器重启后 Direct 3-Engine 在 **`~180 ms`** 内复用全部 `.mmedesc` |

---

## 2. 权重准备、内核构建与服务/容器运维

### 2.1 离线 Gaudi2 Safe FP8 转换（BF16 → FP32 直转 `≤ 224`）
```bash
# 在 vllm-gaudi 目录执行：量化 256E MoE + lm_head + 128 分片标量 FP8 PLE（逐字节断言 <= 0x76）
# 体积由 105.84 GiB 降至 55.67 GiB（未改分片硬链），也可选 --scheme moe_attn_lmhead
python3 examples/convert_qwen4_gaudi2_fp8.py \
  --src <SERVER_HOME>/models/Qwen4-35B-A3B \
  --dst <SERVER_HOME>/models/Qwen4-35B-A3B-Gaudi2-FP8 \
  --scheme moe_lmhead --quantize-ple
```

### 2.2 构建 Stage 0 TPC-C（27 核）与 Direct 三引擎（`83/83` 枚 0-LUT `.o`）
```bash
cd <SERVER_HOME>/vllm-hpu/vllm-gaudi
export PT_HPU_LAZY_MODE=0

# Stage 0 27 核单文件代理库（libvllm_qwen4_tpc_bundle.so + vllm_qwen4_tpc_bridge.so）
python3 tools/build_qwen4_tpc.py --ensure   # 或 --force 重编 / --check 指纹快检

# Embedded Direct 3-Engine（含 83/83 枚 0-LUT Direct .o + _vllm_qwen4_direct.so + vllm_mme_desc_gen；与 27 枚 Stage 0 核合计 110 枚 Qwen4 活跃核）
python3 tools/build_qwen4_direct.py --ensure
```

### 2.3 容器化构建、验证与上线（推荐生产方式）
完整验收后发布闭环详见 [vllm-gaudi-release Skill](../.agents/skills/vllm-gaudi-release/SKILL.md)：
```bash
# 本地构建三标签（:gaudi2-1.24.2 / :gaudi2-1.24.2-qwen4 / :latest）并离线自检
cd ../vllm-gaudi
make build verify STAGING_IMAGE="${INTERNAL_DOCKER_REPO}"
make push-staging STAGING_IMAGE="${INTERNAL_DOCKER_REPO}"   # 先推内网仓并在服务器实机验证后再 make push-public

# 宿主机容器上线后执行全量预热（7 档 Prompt 桶 128..8192 + 长文 QSA + BS=2..12 + Vision，约 47 s）
docker exec vllm-gaudi python3 /workspace/vllm-gaudi/examples/warmup_qwen4_server.py \
  --base-url http://127.0.0.1:8000
```
宿主机裸机运维脚本保留 `<SERVER_HOME>/vllm-hpu/qwen4.sh {start|stop|restart --warmup|status}` 与 `examples/serve_qwen4_35b_a3b_gaudi2.sh`。

---

## 3. 自动化回归与离线探针复现命令

```bash
cd <SERVER_HOME>/vllm-hpu/vllm-gaudi
export HABANA_VISIBLE_MODULES=7   # 务必指向空闲开发卡，避免干扰线上 :8000
export PT_HPU_LAZY_MODE=0
export GC_KERNEL_PATH="$PWD/build/hpu/libvllm_qwen4_tpc_bundle.so"

# 1. 指纹快检 + 全量 Qwen4 HPU+CPU 单元测试（现行 357/357 PASS [含 test_hpu_qwen4_direct.py 35/35]，83/83 Direct 0-LUT 核 + 27 Stage 0 核；离线环境排除联网 opt-125m 用例）
python3 tools/build_qwen4_tpc.py --check
pytest tests/unit_tests/test_hpu_qwen4_*.py tests/unit_tests/test_hpu_concurrent_scheduler.py \
  tests/unit_tests/test_hpu_gdn_decode_count.py -q

# 2. 两级无损回退验证（Direct 关闭退 Stage 0 / TPC 全关退编译态 PyTorch）
VLLM_QWEN4_DIRECT_ENGINE=0 pytest tests/unit_tests/test_hpu_qwen4_moe.py -q
VLLM_QWEN4_DIRECT_ENGINE=0 VLLM_QWEN4_DISABLE_TPC=1 pytest tests/unit_tests/test_hpu_qwen4_moe.py -q
```

---

## 4. 核心环境变量与一键回退开关速查表（唯一权威口径）

| 分组 | 环境变量 | 现行生产默认值 | 作用与回退语义 |
|---|---|---|---|
| **基础运行与缓存** | `PT_HPU_LAZY_MODE` / `PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE` | `0` / `0` | Eager 区域编译；禁用输入复用防原地状态别名损坏 |
| | `PT_HPU_RECIPE_CACHE_CONFIG` | `<dir>,false,4096,false` | 4 GiB 持久化磁盘 Recipe Cache（必配单文件 `GC_KERNEL_PATH`） |
| | `GC_KERNEL_PATH` | `build/hpu/libvllm_qwen4_tpc_bundle.so` | 单文件代理 27 核 Stage 0 TPC-C 算子库 |
| | `VLLM_HPU_DROP_WEIGHT_PAGE_CACHE` | `1` | 权重加载后异步 `posix_fadvise(DONTNEED)` 释放 ~56 GiB 页缓存防 Recipe 驱逐 |
| | `OMP_NUM_THREADS` | `4` | 避免 32 核 OpenMP 自旋（单步省 `0.51 ms`） |
| **Direct 三引擎** | `VLLM_QWEN4_DIRECT_ENGINE` / `_PREFILL` | `1` / `1` | 启用 83 核 Direct 三引擎 Decode 与 40L Rolling-SRAM Prefill；设 `0` 一键回退 Stage 0 |
| | `VLLM_QWEN4_PLE_MODE` | `auto` (`thp` / `hbm` / `cpu` / `disk`) | `auto`：Direct 开启时自动走 `thp`（`19.07 GiB` 2 MiB THP Host PMMU，0 HBM），关闭时回退 `hbm` |
| | `VLLM_QWEN4_MME_DESC_CACHE` / `SCAL_CFG_FILE_PATH` | `${CACHE_BASE}/mme_descs` / `scal_vllm_direct.json` | Direct MME 描述符持久化目录（重启 `~180 ms` 复用）与 48 MiB SRAM SCAL 配置 |
| | `VLLM_QWEN4_DIRECT_ASYNC_PIPE` / `_NOWAIT_SLICE` | `1` / `1` | 双缓冲 Host PMMU 零同步异步流水线（`sync=0`）与 `≤52 KiB` CCB 无等待分片 |
| | `VLLM_QWEN4_DIRECT_FUSED_GREEDY` / `_NONGREEDY` | `1` / `1` | Target+lm_head+Reject（含 `top_k≤64, top_p` 混合批）+MTP 单链零同步融合 |
| | `VLLM_QWEN4_DIRECT_FAST_PLAN256` / `_MOE_DIRECT_TK` | `1` / `24` | 8 路预取 + 12 KiB VLM 向量刷写去重（`1.10–1.12×`）；`M*K≤24` 跳过 planner 直通 |
| | `VLLM_QWEN4_DIRECT_PROFILE` | `0` | 设 `1` 输出 `[DIRECT_PROF]` 步级提交/等待/缓存诊断日志 |
| **Phase 13 P0 显存与统一 KV** | `GPU_MEMORY_UTILIZATION` | `0.94` *(回退 `0.88`)* | Direct-Native + Unified FP8 全静态缓冲模式默认 `0.94`（P3-A+P4' + `16K` 预算下主 KV `4,142,438` tok / `3.95× 1M / 7.90× 512K`，稳态 `93,416/98,304 MiB`、余 `4.77 GiB` HBM；关 P3-A 为 `4.165M`，`8K` 回退 `4.26M`）；关闭回退 `0.88` |
| | `VLLM_QWEN4_UNIFIED_FP8_KV` | `1` | 统一 10L Target + 1L MTP 原生逐块 FP8 主 KV + Path-1 无损 BF16 活跃尾环池（删 `10 GiB` 影子池）；设 `0` 回退 BF16 主 KV + 影子池 |
| | `VLLM_QWEN4_DIRECT_NATIVE_WEIGHTS` | `1` | 在 `mem_get_info` 前预量化静态稠密 LM 权重为 Direct FP8 并释放冗余 BF16/Stage 0 副本（保留 27L Vision） |
| **Phase 13 P1 L1/L2 前缀缓存与轻预热** | `VLLM_QWEN4_PREFIX_CACHE` | `1` | 启用零 fork `Qwen4SparsePrefixConnector`（L1 HBM + L2 Host RAM；L3 NVMe `VLLM_QWEN4_PREFIX_SSD_{GB,DIR}` 预留 TODO）；设 `0` 关闭 |
| | `VLLM_QWEN4_PREFIX_RAM_LIMIT` | `50%` | L2 Host RAM 容量上限：支持可用内存比例（`50%`/`0.5`）或绝对容量（`48G`/`32768M`/`48`），自动扣减 `2 GiB` 余量；设 `0` 禁用 L2（兼容别名 `VLLM_QWEN4_PREFIX_RAM_GB`） |
| | `VLLM_QWEN4_PREFIX_CKPT_STRIDE` / `_L1_CKPTS` | `32768` / `16` | 稀疏 GDN/QSA-Ring/PLE 检查点步长与 L1 HBM 紧凑循环状态检查点槽位数（含 16 MiB 暂存区共固定 `1.016 GiB`） |
| | `VLLM_QWEN4_PREFIX_L2_PMMU` / `_L2_THP` | `1` / `0` | 无锁 PMMU 零拷贝 L2 Slab（488K 恢复 `236.5 ms`）；**`L2_THP=0` 默认 `MADV_NOHUGEPAGE`** 防止宿主机 `THP defrag=[madvise]` 同步紧缩（配合非阻塞异步保存背压保护），设 `1` 切回 2 MiB THP |
| | `VLLM_QWEN4_PREFIX_MSG_BOUNDARY` / `_TAIL_SUBSTRIDE` | `1` / `0` | 自动探测 ChatML 消息边界打点；默认 `0` 启用零拆分 `penult_end + diverge_pos`（显式 `>0` 开启固定尾部子步长） |
| | `VLLM_QWEN4_LIGHT_WARMUP` | `1` | 启用 8 桶轻预热消除服务冷启后首单前缀命中编译毛刺（首单 TTFT `~0.11–0.12 s`） |
| **Phase 13 P2 动态空闲合批与链式零排空** | `VLLM_HPU_IDLE_PREFILL_BATCHING` | `1` *(envs 默认 `0`)* | Decode 感知动态空闲合批总开关：无活跃 Decode 时展开 `16K / 4-Prefill` Lockstep 推进，有活跃 Decode 时即时回落 `8K / 1-Prefill / INTERVAL=4`；设 `0` 一键回退纯 P1 |
| | `VLLM_HPU_IDLE_PREFILL_TOKEN_BUDGET` / `_MAX_PREFILLS_PER_STEP` / `_SINGLE_PREFILL_CHUNK_CAP` | `16384` / `4` / `16384` | 空闲态总预算、单步最大合批数与单请求分块上限（`C=1` 用 `1×16K`，`C≥2` 用 `2×8K` / `4×4K`）；活跃 Decode 存在时自动回落至常规限制 |
| | `VLLM_QWEN4_MULTI_PREFILL` / `_PREFILL_CHAIN` | `1` / `1` | Direct 多序列 1D 紧致合批 Prefill 与跨层 `DirectChainSink` 硬件链式零排空（+ HC `T_slot=720`）；设 `0` 分别回退单序列/逐子模块同步 |
| | `VLLM_QWEN4_MOE_SINGLE_STAGE` / `_GDN_SRAM4` / `_GDN_SCAN4` | `0` / `0` / `0` | 硅上 A/B 门禁保留的可选无损开关：单阶段 48 MiB SRAM MoE（`32K` 省 `>1.16 GiB` scratch）、GDN `nw=4` SRAM 驻留与 0-LUT 4-chunk 并行扫描 |
| **Phase 13 P3-A 2 级 QSA Decode 索引** | `VLLM_QWEN4_QSA_HIER_INDEX` | `1` *(envs 默认 `0`)* | Decode 2 级子块均值 QSA 层次索引总开关（`+175 MiB` BF16 `_comp_summary_cache`、4 阶段 SRAM 驻留流水线与三路闭环维护，Option B `0` 额外 L2 字节）；设 `0` 一键回退 P2 1 级全量扫描 |
| | `VLLM_QWEN4_QSA_HIER_MODE` | `sub2_mean` | 子块均值摘要模式：`sub2_mean`（默认硅上 A/B 胜出，2 向量/块，`+175 MiB`）或可选 `sub4_mean`（4 向量/块） |
| | `VLLM_QWEN4_QSA_HIER_CAND_BLKS` | `256` | Stage 1 粗筛保留候选块数（强制保留块 0 Sink + 末 4 活跃尾块）：`sub2_mean` 默认 `256`，可选 `384` |
| | `VLLM_QWEN4_QSA_HIER_MIN_BLKS` | `1024` | 启用 2 级索引的最小活跃块数门限：`≤1024` 块（`≤64K` 上下文）100% 走 1 级精确索引逐比特一致 |
| **Phase 13 P4' Decode 极限融合** | `VLLM_QWEN4_QSA_SHARED_V_TOPK` | `1` *(envs 默认 `0`)* | `serve/compose` 默认 `1`（`envs.py` 默认 `0`）：`>64K, V>1, FP8 KV` 时启用 Request-Shared Top-512 + `Nk=2048` 5 阶段 MME SDPA；`<=64K` 100% 逐比特无损；设 `0` 回退 P3-A 逐 token QSA Decode |
| | `VLLM_QWEN4_FUSED_MOE_W13_W2` | `1` | 0-LUT 100% 逐比特无损融合 FP8 MoE `w13+w2` 单 24-TPC 核，每 40L 消除 `-960` 个硬件 monitor 同步；设 `0` 回退分离式 `w13` + `w2` |
| | `VLLM_QWEN4_FUSED_MOE_MAX_CNT` | `3` | 6-ARF `cnt<=3` 热专家去重 + 负载均衡 LPT 调度上限；设 `2` 回退 `cnt<=2` |
| | `VLLM_QWEN4_FUSED_LM_ARGMAX` | `1` | 0-LUT 100% 逐比特无损融合 `lm_head` epilogue + argmax，消除全词表 logits HBM 往返；设 `0` 回退分离 `lm_head` + argmax |
| **并发调度与分桶** | `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `12` / **`16384`** *(回退 `8320`)* | 精确 Decode 桶 `[1,2,3,4,6,8,12]`（含 `22` 个原生 `B=3` 桶）；开启空闲合批默认 `16384`，设 `VLLM_HPU_IDLE_PREFILL_BATCHING=0` 自动回退 `8320`（`8192+128` Decode 裕量） |
| | `VLLM_HPU_PREFILL_CHUNK_CAP` / `_MIN_PREFILL_CHUNK` / `_CHUNK_ALIGN` | `8192` / `2048` / `128` | 单块 Prefill 上限、禁碎块门限（`C=8 4.09×`）与非终块 128 对齐 |
| | `VLLM_HPU_MAX_PREFILLS_PER_STEP` / `_PREFILL_SCHEDULE_INTERVAL` | `1` / `4` | 单步最多 1 条 Prefill；Direct 标定比例交错周期 `4`（更低单流抖动可覆盖 `8–16`） |
| **QSA / GDN / MTP** | `VLLM_GDN_COMPUTE_FP32` / `VLLM_COMPACT_GDN` | `1` / 自动 (`1`) | GDN 强制 FP32（禁关）；无前缀缓存时紧凑 GDN 仅占 `1.58 GiB` |
| | `VLLM_QWEN4_QSA_PREFILL_MODE` / `_QTILE` / `_MSEL` | `tilemax` / `128` / `768` | `>16K` 默认帕累托最优 Tile-Max（`≤16K` 及 `<1024` 尾块自动无损）；设 `exact` 一键回退逐 token Top-512 |
| | `VLLM_QWEN4_FP8_KV_SHADOW` / `_BLOCKS` | `1` / `8192` | 仅当 `VLLM_QWEN4_UNIFIED_FP8_KV=0` 回退 BF16 主 KV 时生效的 `10.0 GiB (1M)` 虚拟映射 FP8 KV 影子池 |
| | `MTP_TOKENS` / `VLLM_QWEN4_SUFFIX_DRAFT` | `2` / `0` | 内置官方 1L MTP 默认 `K=2`（`19/20` 项胜 `K=3`）；可选零同步 16-gram 后缀默认关 |
| **Stage 0 回退与细分开关** | `VLLM_QWEN4_MOE_TRANSPOSED` / `_SORT_PIGEONHOLE` / `_TILE_CHUNK` | `1` / `1` / `768` | Stage 0 转置 2 TB/s 外积 MoE（`T≤128`）与排序鸽巢 3D FP8 MoE（`T≤16384`） |
| | `VLLM_QWEN4_PREFILL_FP8_PROJ` / `_PREFILL_FP8_QSA` / `_TPC_TILE_UNION_PACK` | `1` / `1` / `1` | Stage 0 40L 标量 FP8 预填充、QSA FP8 SDPA（上限 `6144` 块）与 `#22/#23` SIMD 去重 |
| | `VLLM_QWEN4_QSA_EXACT_TAIL` / `_RECENCY_SCAN` / `_DEDUP_MIN_SEQ` | `1` / `1` / `1024` | Stage 0 `exact` 路径尾块精确分桶、逆序扫描与极小尾块绕过 Tile-Union |
| | `VLLM_GDN_FAST_INV` / `VLLM_QWEN4_MOE_SCATTER_INV` / `_FAST_GDN_NORM` | `1` / `1` / `1` | Stage 0 GDN 半块求逆、MoE `scatter_` 逆序与 GDN `rms_norm_fast` |
| | `VLLM_QWEN4_HC_FAST_NORM` | `0` *(已证伪默认关)* | `HC` `rms_norm_fast` 破坏全模型融合反慢 `+48 ms/chunk`，保持关闭 |
| | `VLLM_QWEN4_DISABLE_TPC` / `_TPC_{MOE,QSA,PLE,SAMPLER}` | `0` | 整体或分模块关闭全部 27 枚 Stage 0 自定义 TPC-C 算子 |
