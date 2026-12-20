# 运行时、执行模式与故障定位手册

本手册记录单卡 Gaudi2 HL-225（Habana 1.24.2、eager）上的执行模式实测边界，以及历次实机故障的精确根因与修复方案，避免后续优化重复踩坑。环境命令见 [ENVIRONMENT](../ENVIRONMENT.md)。

---

## 1. 执行模式与主机配置边界

| 机制 / 参数 | 实机验证数据 | 工程结论 |
|---|---|---|
| **Eager + 区域/模块化 `hpu_backend`** | 当前生产主力 | 默认最佳路径；配合 `PT_HPU_EAGER_PIPELINE_ENABLE=1`（默认）维持异步流水 |
| **关闭 Eager 流水线 (`=0`)** | 固定 427-token 文本 `10.259 → 32.620 s`（**慢 `3.18×`**） | 严禁关闭 eager pipeline |
| **Lazy + HPUGraph（DiT）** | 42 层逐请求 capture+replay 预算 `15.24 s` vs eager `14.14 s`（RRMSE `2.3–3.4%`）；lazy+`hpu_backend` 缺 `GraphStorage::get()` ABI | eager 模式下 `hpu/graphs.py` 拒绝 HPUGraph；逐请求 capture 得不偿失 |
| **Lazy + 持久 HPUGraph（文本 Decode）** | 单步核心 `17.804 ms` vs eager 整步 `17.825 ms`（几乎持平）；4 步函数式状态 Graph 256-tok `4.17 s` vs eager 最终方案 `2.88 s`（原地状态报 `target node not found`） | 模块化 eager 编译 + 片上 8 步批量环在热态、冷启、兼容性上全面优于 Lazy HPUGraph |
| **PyTorch CPU 线程数** | 32 核 64 线程单 NUMA 主机；32 → 16 线程整图 `21.060 → 21.168 s` | 保持默认 32 线程，无额外调参收益 |
| **非交互 SSH 缺 `GC_KERNEL_PATH`** | attention 编译及 HPU 随机初始化报 `synStatus 26`（54 项回归失败） | 任何独立脚本/测试必须显式导出 `GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so` 与 `PT_HPU_LAZY_MODE=0` |

---

## 2. 线上与开发故障根因速查表

### 2.1 高危运行时故障（已根治）

| 故障现象 | 根本原因 | 已验证修复 |
|---|---|---|
| **MOSS 15 步采样 ~33% 概率间歇性全黑 NaN** | `hpu_attention.py` 中 RMW Attention 通过 raw `synLaunch` 绕过 `HPUCachingAllocator` 生命周期跟踪；CPU 派发超前导致 `qh/kh/vh` 在设备仍在执行 Layer 22 `tile=480` 时被回收覆写（UAF） | 为 `_RMWFP8AttentionRuntime` 与 `_RMWAttentionRuntime` 加入原生 `synEvent` 驱动的 `_InflightTracker(max_inflight=2)`，并在 `model_management.py` 的 `synchronize()`/`soft_empty_cache()` 接入 `release_inflight()`（47/47 独立压测 + 7/7 线上零 NaN） |
| **浏览器取消下载后，后续加载报 `synStatus 31 Host malloc failed`** | Habana 初始化覆盖了 Python 的 `SIGPIPE` 忽略策略；客户端断连触发 `sendfile64` `exception 13 Broken pipe`，使运行时进入 fatal 状态，后续分配误报 Host OOM（当时主机剩 89 GiB） | 在 HPU/节点初始化后、HTTP 启动前显式恢复 `SIG_IGN`（`441d459d`）。**经验：遇 `synStatus 31` 必先查最早 DFA 日志！** |
| **提示词改一个字/切 thinking 触发 ~55 s 扩写停顿 + `hpu::batch_as_strided` 告警** | KV 按 `input_len + max_length` 精确分配并参与静态整图编译；且普通 `.clone()` 保留 RoPE 切片 singleton 维总表步长，触发频繁重编译；编译器 `pass_batch_as_strided_groups` 合并视图报别名警告 | 标记 KV 容量维动态 `mark_dynamic(..., 2)` + RoPE 切片 `clone(memory_format=torch.contiguous_format)` + `@torch._dynamo.disable` 置于视图前（`a5308be1`、`0818699b`）；新容量首 decode `53 s → 0.6 s`，别名与重编译告警清零 |
| **ComfyUI-Manager 更新自定义节点后重启报错 `habana_frameworks.autoload AssertionError`** | Manager 默认 `use_uv=True`；`uv` 不解析 `.pth`（忽略 `gaudi-base.pth`）且 Habana `torchvision 0.16.2` 声明 `torch==2.1.2`，触发 `uv` 装入 PyPI CUDA `torch==2.14.1+cu130` 遮蔽厂商 PyTorch | 根目录新增 3 行 `uv.toml`（`exclude-dependencies = ["torch", "torchvision", "torchaudio", "triton", "xformers"]`）、`start.sh` 导出 `UV_CONFIG_FILE` 与 `--enable-manager`、`init-hpu.sh` 自动安装 `manager_requirements.txt`（`33cf2d55`）；实测 `/dev/accel/*` 带 `FD_CLOEXEC=True`，`/v2/manager/reboot` 原地 `os.execv` 正常 |
| **系统升级内核 `5.15.0-202` 重启后 `hl-smi` 无设备** | 仅旧内核 186 安装了 Habana DKMS，新内核自带模块缺 Gaudi2 PCI alias | 修复驱动安装脚本遍历全部有效 `/boot/vmlinuz-*` 并核验 5 个模块 vermagic/alias 与 initramfs（补丁 [install-gaudi2-all-boot-kernels.patch](../patches/install-gaudi2-all-boot-kernels.patch)） |
| **`hl-smi` 启动或运行后恒显 `98304MiB / 100%`，但 `/system_stats` 实际显存正常** | `synDeviceAcquire`（SCAL）在驱动层整卡预占 `97536 MiB`；正常依赖 PyTorch `HlMlMemoryReporter` 每秒写 `/dev/shm/mem_usage_accel<N>` 供 `hl-smi` 显示真实 `InUse`。当 `root` + `--ipc=host` 容器（如 `vllm-gaudi`）残留 `root:root 0644` 的 `/dev/shm/mem_usage_accel*` 时，Linux `fs.protected_regular=2` 阻止非 root 用户 `shm_open`（`errno 13: Permission denied`），`hl-smi` 超过 20s 回退为驱动层 100% | `sudo rm -f /dev/shm/mem_usage_accel*` 后重启 ComfyUI；将 `vllm-gaudi` Docker 配置改为隔离共享内存 `shm_size: 16gb` / `--shm-size=16g`（移除 `ipc: host` / `--ipc=host`） |

### 2.2 编译器、算子与工具链故障清单

| 故障现象 | 定位与处理 |
|---|---|
| **`tpc-clang -vlm 80` 运行期报 `synStatus 31`** | 不可用 `-vlm 80` 强扩 VLM；含 VPU LUT 核严格 `≤ 16 KiB`，需要大 VLM 时采用 **0 VPU LUT**（自动开放 80 KiB 且无 `-vlm` 参数） |
| **MTP3 四行 GDN 报 `synStatus 26`** | 异步错误栈误落 attention/MLP；逐段同步 + 逐组重建定位为激活 `x` 别名问题，在编译区外对 4 行 `x.clone()` 解决（补 8 行仅过离线无法修复完整图） |
| **小 M FP8 Linear 额外动态编译重载 `synStatus 26`** | 同步模式可运行但伴随 `0.0703` 数值差异与异步重载失败，整个候选撤回 |
| **共享动态 SDPA 真实第 6 步 `SIGSEGV`** | 单测通过、真实图崩溃；撤回共享范围（[rejected-shared-dynamic-sdpa.patch](../patches/rejected-shared-dynamic-sdpa.patch)），改为模型专属区域编译 |
| **RoPE 原地临时 view 编译崩溃** | 改用非原地 `torch.addcmul` + `decomposition_mode=none` + 单次注册（[moss-rope-inplace-rejected-2026-11-13.patch](../patches/moss-rope-inplace-rejected-2026-11-13.patch)） |
| **HPU `Conv2d` 输出直连自定义 TPC 失败 / 原地残差损坏** | `Conv2d` 带 4D `WHCN` 布局 metadata；禁用原地残差加，自定义 TPC 包装器以 `reshape(b,c,h*w).view(b,c,h,w)` 剥离元数据 |
| **自定义节点 `Label (rgthree)` 缺失且前端查 CNR 404** | `start.sh` 旧版默认 `--disable-all-custom-nodes` 跳过了已安装的 `rgthree-comfy` 纯前端虚拟节点；移除该参数并启用 `--enable-manager` |
| **Device acquire failed** | 单卡被前序未完全退出的进程持有；`stop-hpu.sh` 返回不代表卡已释放，必须等待持卡 PID 退出再启动下一任务 |
| **调查进程退出 `tcache` 异常 / `prompt_worker` 退出段错误 / `runpy` 导入锁死锁** | profiler 退出析构偶发 `tcache`/段错误（数据导出与卸载不受影响，普通入口无此问题）；调查启动器改为稳定模块导入后显式调 `main()` 避免导入锁死锁与 Dynamo `__main__` 解析失败；独立 probe 退出前显式同步 + Dynamo reset + 卸载 + GC 消除 `ModelPatcher.__del__` 告警 |
| **国内镜像缺 `comfyui-workflow-templates-media-assets-02`** | 默认 SUSTech 镜像同步滞后，使用服务器已有 `http_proxy_enable` + 官方 PyPI 补装 |

## 证据入口
- `SIGPIPE` 复现：`probes/hpu_sigpipe.py`、`probes/hpu_server_recovery.py`
- RMW 异步生命周期与 P0 根治：[moss-fp8-dit-p0-2026-11-22.json](../evidence/moss-fp8-dit-p0-2026-11-22.json)
- 55s 冷编译与缓存隔离：[qwen-decode-startup-fix-2026-11-17.json](../evidence/qwen-decode-startup-fix-2026-11-17.json) · [qwen-cache-acceptance-2026-11-17.json](../evidence/qwen-cache-acceptance-2026-11-17.json)
- 四行 GDN / Graph / 重载故障：[moss-bf16-completion-2026-11-11.json](../evidence/moss-bf16-completion-2026-11-11.json) · [moss-bf16-next-2026-11-11.json](../evidence/moss-bf16-next-2026-11-11.json) · [moss-fp8-system-2026-11-12.json](../evidence/moss-fp8-system-2026-11-12.json)
