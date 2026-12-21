# 性能测量、硬件校准与交付规范

本文汇总单卡 Gaudi2 HL-225 上的性能测量口径、硬件计数器校准公式、质量验收标准、已验证测量陷阱，以及默认交付与人工验收流程。环境与复现命令见 [ENVIRONMENT](../ENVIRONMENT.md)。

---

## 默认交付与人工验收

除用户特别说明外，后续优化任务在 `gaudi2` 与兄弟仓库 `ComfyUI-Gaudi` 统一按以下五步执行（见 [AGENTS.md](../../AGENTS.md)）：

1. **实现与验证**：完成产品代码、自动化回归、性能/精度/硬件计数验证，并将方法、结果与失败路径记录到 `gaudi2` 仓库。**中间测试与迭代可直接使用服务器裸机环境**（`$SERVER_COMFYUI_GAUDI` 下的 `.venv`、`./init-hpu.sh`、`./start-hpu.sh`、`pytest`；共卡时先停 Docker 服务）以提升效率。
2. **双仓库暂存**：在 `gaudi2` 与 `ComfyUI-Gaudi` 分别执行 `git add` 暂存本轮改动（含代码、测试、脚本、文档与证据），人工验收前不创建或修改 commit。
3. **部署与实机核验**：最终提交人工验收前，必须构建并校验 **Docker 镜像**（先推内部暂存仓，验收通过后再推 Docker Hub），在 **Docker Compose 线上 `:8189` 服务**完成端到端复验，保持裸机服务停止（`./stop-hpu.sh`）、Docker 服务在线，**确保裸机环境与 Docker 环境均能正常运行**（无单侧回归）。核对镜像 digest / 源文件 SHA256 与普通端到端工作流，保存回退备份与清单，向用户提供访问入口、关键性能与质量对照。
4. **等待人工验收**：将部署状态标记为 `deployed_awaiting_human_acceptance`（通过基线 commit、暂存树/patch SHA256 及部署文件 SHA256 追溯）。如用户提出修改，则修改→验证→暂存→重部署再审。
5. **验收后提交**：仅在收到用户明确验收通过指令后，分别提交两个仓库本轮改动，并在服务器 `.run/deployed-version` 与部署 manifest 关联正式 commit。

---

## 硬件计数校准与口径

### 1. Gaudi2 HL-225 统一基准分母
- **稠密矩阵峰值**（FMA 计 2 FLOPs，FP32 累加）：BF16 **`432 TFLOP/s`**、FP8 **`865 TFLOP/s`**。
- **HBM2E 峰值**：理论 **`2.45 TB/s`**（产品对照表四舍五入为 `2.46 TB/s`，本仓库统一采用 `2.45 TB/s`）；本机实测同步 copy 可持续带宽为 **`1.982 / 2.096 / 2.148 TB/s`**（128 / 512 / 2048 MiB，5 组 × 50 轮），独立大 GEMV 读取可达 **`2.207–2.232 TB/s`**。
- **片上容量**：96 GiB HBM2E、48 MB SRAM（Synapse 单图全部 RMW Section 合计硬上限 `16 MiB`）、24 TPC（每核 80 KiB VLM，使用 VPU LUT 时受限为 16 KiB）。

### 2. `hl-smi utilization.aip` 功率派生口径（非算力占比）
对本机驱动 `1.24.2-52a555d` 加载模块反汇编（SHA256 `21fa94a8...`）及 531 组功率配对（516 组严格落在两端公式整数区间内，全部误差 ≤ ±1 pp）确认，`hlthunk_get_device_utilization` 实际使用板卡功率换算：

```text
AIP = floor(100 × (clamp(curr_power_mW, 60000, 550000) - 60000) / 490000)
```

`utilization.aip` 仅作为功率派生观察量，`utilization.memory` 描述内存占用；真实算力与带宽效率必须采用工作量 FLOPs、设备时间线和经校准的 BMON 字节计算。

### 3. BMON HBM 有效载荷 AXI 返回 Beat 校准公式
旧 `BMON BW` 请求侧字段与大窗口存在 `1.25–1.5×` 偏高或严重低计，且 `b12/b13` 在本机 schema 缺失（可用 `b10/b11`）。2026-11-15 完成计算路径校准：启用 `bmon_AXI_Completion_Bandwidth`，采集 16 个 DDR HMMU 端口的 Input Read/Write Response（共 32 通道），关闭压缩，设置 **`bandwidth_window=255`**、**`capture_window=4095` 或 `16383`**，回算公式为：

```text
bytes = Σ Avg_beats × (capture_window + 1) / (bandwidth_window + 1) × 128
```

独立控制负载验证（各 20 轮，buffer 远超 48 MB SRAM）：

| 控制负载 | 读取回算 / 已知量 | 写入回算 / 已知量 |
|---|---:|---:|
| copy 128 / 512 / 2048 MiB | `99.711% / 99.636% / 99.620%` | `99.625% / 99.614% / 99.614%` |
| sum 512 MiB / fill 512 MiB | `99.664%` / 少量运行时读 | 含归约写 / `99.560%` |
| GEMV 128 / 512 / 2048 MiB | `99.572% / 99.716% / 99.744%` | 小输出受整数 beat 取整影响 |

- 读取回算误差 **`-0.43% .. -0.26%`**，大块写入 **`-0.44% .. -0.37%`**，idle 积分为 `0`。
- 独立 PDMA 传输绕过 HMMU 计数，不计入此统计；每个非零 `Max` 窗口补 1 个 `Avg` beat 可给出整数取整敏感性上沿。
- 仅需引擎时间线（MME/TPC/EDMA 占空比与重叠）时使用 **`HABANA_PROFILE=profile_api_light`**（`ports=0`，扰动 `+0.15% .. +1.08%`）；开启 32 端口 BMON 时硬件环形缓冲约 **`1.3–1.45 s`**，单次前向超过该时长（如 4MP BF16 DiT）会产生尾段截断，需注明 `full_capture=True/False` 或拆分纯时间线采集。

### 4. 四维硬件效率报告口径
评估高强度优化是否逼近硬件上限（如 80% 目标）时，需同时区分四类指标，避免混淆：

| 口径 | 定义 | 适用场景 |
|---|---|---|
| **理论资源利用率** | 有效 HBM 字节/无探针时间/`2.45 TB/s`，或逻辑有用矩阵 FLOPs/时间/对应 dtype 峰值 | 衡量相对芯片理论峰值的绝对效率 |
| **同 shape 可持续效率** | 实际组件吞吐 / 同精度同布局真实权重轮换微基准 | 剥离窄维/小 M 硬件物理折损，定位实现差距（如 PE M3 达 `83.43%`） |
| **引擎时间线占比** | 多 engine/lane 区间并集：`MME`、`TPC 独占`、`MME∩TPC 重叠`、`EDMA`、`Gap` | 定位串行瓶颈与 MME/TPC 掩盖程度 |
| **端到端用户体验** | 无探针完整重算 wall（cold + warm 中位与范围）、缓存命中、跨分辨率、提示词编辑首步延迟 | 严禁以增加无效流量“刷高带宽占比”，必须同步降低绝对耗时 |

---

## 工作量控制、计时与质量门槛

### 1. 计时与工作量隔离
- **固定工作量 vs 自然流程分开报告**：
  - 文本扩写对比采用 **固定 teacher / 固定 MTP 轨迹**（每步真实执行前向与采样再代入指定 token）隔离输出长度漂移；自然生成同时记录实际输出 token 数与文本内容。
  - DiT 对比采用 **固定正负 caption + 同 latent seed** 隔离扩写波动。
- **正式计时规则**：至少 1 cold + 5 warm（或 3–5 轮交错 A/B/A，增益 `<3%` 必做交错）；通过修改计算节点 fingerprint 并断言 `execution_cached` 排除缓存干扰；正式 wall time 严禁开启 profiler、逐算子同步或 logits 导出。
- **显存生命周期口径**：区分独立进程 `InUse`、`MaxInUse`（注意 `MaxInUse` 为进程历史累计高水位，跨请求不自动重置；混合 A/B 进程含多套 recipe 不可与单路径混比）与 `/free` 卸载稳定值（全 BF16 大模型卸载需观察 **40–60 秒** 才稳定，25 秒前读数仍在下降）。

### 2. 数值与视觉验收标准
- **分层参考**：局部算子以同输入 CPU FP64/FP32 为参考，比较“候选 vs 基线”以及“两者各自对高精度参考的误差比”；文本看固定轨迹全词表 logits RRMSE / top-1 一致率 / 平均 KL；图像看同 caption/seed 配对 RGB MAE（0–255）/ PSNR、冷热 A/A（`MAE=0`）、`/free` 重载复现（`MAE=0`）及人工原图目视检查。
- **合理把握逐元素一致边界**（2026-11-15 复盘修正）：逐元素一致是强验证证据，但**不得在用户未要求时将其自行升级为所有性能候选的统一硬门槛**；排除状态/数学 bug 后，存在合理浮点舍入差异（如 FP8 融合核省去中间 BF16 往返）的候选应进入完整自然出图与配对图人工验收。
- **必须覆盖的回归边界**：512²/1024²/2MP/3MP/4MP、`Q<4096` 回退、128/256/512 对齐边界、连续 KV 容量动态切换（新容量首 decode `<1 s`）、蓝→红→蓝提示词回切（同长度不同内容）、`system_prompt` 变更失效、hooks/LoRA `weight_function`/训练态/`COMFY_HPU_DISABLE_QWEN35_TPC=1` 回退、`batch_as_strided == 0`、`recompile_limit == 0`。

---

## 已验证测量陷阱速查（12 类）

| # | 陷阱现象 | 根因与修正方法 |
|---|---|---|
| 1 | warm 请求保存 logits 慢 `1.3–2.0 s` | CPU D2H 拷贝与序列化污染计时；logits 导出移入独立诊断轮，排除出正式统计 |
| 2 | 2 步文本 profiler 扰动高达 `31–46%` | 短窗口放大采集与 GC 费用；GC 移出窗口并扩至 16–64 token 窗口，扰动可压至 `<1–5%` |
| 3 | 负条件 trace 多出 `~2 s` `Cache Lookup` | 采集窗口内触发 Python GC；采样前执行 `gc.collect()` 并在窗口期禁用 GC |
| 4 | 文本详细 trace 突增 `0.22 → 53.5 s` | 编译区内切换 `record_function` 分支触发重编译；使用 `--no-region-labels` 直接采集已预热编译图 |
| 5 | `DUMP_POST_GRAPHS` 报文件 `rename` / `size mismatch` | 多线程并发写同一 post-graph 目录；正式计时关闭 dump，图导出采用串行独立配置 |
| 6 | 运行中热替换 custom-op 导致 logits 偏差 `43.7%` | 虽回调执行但编译/状态缓存失真；改为每进程固定单一实现后恢复逐元素一致 |
| 7 | `functools.partial` 候选筛选触发 `recompile_limit (8)` | 多候选共用同一外层 Dynamo wrapper 退回 eager 并报错；改为各候选独立 code object |
| 8 | 仅设 Synapse 环境变量做筛选未生效 | API 读回显示配置未改变；任何 Synapse 调参必须记录 Init/Set/Get 读回值验证生效 |
| 9 | 直接向 Synapse PDMA 传入 PyTorch `data_ptr()` | 引发 PDMA 读写响应错误与驱动自动复位；独立 DMA 基准必须在纯 Synapse 进程申请设备内存 |
| 10 | 百万级 trace 事件直接求和超过墙钟时间 | 多 engine/lane 并发嵌套；必须按区间并集计算，并剔除起止名不匹配的 `START_EVENT`/`MMEH_WB1_MON_TS_*`/`TPC_SPU_START*` 标记 |
| 11 | HTTP 执行线程启动 `torch.profiler` 报 `External init callback` | 客户端线程与注册线程不匹配，且 30s 超时中止服务；改为主线程独立重放 |
| 12 | 独立孤立微基准快但合入完整编译图反慢 | 自定义 TPC 破坏 Synapse GC 对邻接 MME 的片上 SRAM 捆绑（详见 [GAUDI2_KERNEL_PLAYBOOK](GAUDI2_KERNEL_PLAYBOOK.md)）；**所有内核候选必须在完整编译态子图上最终定夺** |

## 证据与工具入口
- BMON AXI 校准证据：[qwen21-bf16-single-token-2026-11-15.json](../evidence/qwen21-bf16-single-token-2026-11-15.json) · 脚本：`probes/qwen_hbm_jobs.py`、`probes/qwen_hbm_summary.py`、`probes/qwen_native_timeline.py`
- AIP 驱动反汇编与早期预算证据：[moss-evidence-boundaries-2026-11-12.json](../evidence/moss-evidence-boundaries-2026-11-12.json)
- 原始 trace 解析采用 `synprof_parser` / Perfetto SQL / `probes/moss_fp8_dit_audit.py`（TensorBoard Habana 插件与 `habana_perf_tool` 在本栈存在 `MMEEvents` 兼容问题）。
