# ComfyUI Gaudi2 优化知识库与基准数据索引

面向单卡 **Intel Gaudi2 HL-225**（Habana 1.24.2、PyTorch `2.13.0a0+git2469d18`、eager `PT_HPU_LAZY_MODE=0`）的 ComfyUI 适配、性能优化经验、实测基准数据与失败路径档案。

当前线上服务（地址见本地忽略配置 `deployment/gaudi.env` 中的 `$COMFYUI_URL`，如 `http://<COMFYUI_HOST>:8189`）以 Docker Compose 运行公开镜像 `docker.io/klzsysy/comfyui-gaudi:v0.49.0`（ComfyUI **`v0.49.0`**，最新已验收提交 **`2ea6ee4f`**，涵盖 Krea2 FP8 Phase 1–4、多格式自动晋升/转码流水线优化、离线 FP8 转换脚本、`ipc: host` 非 root `hl-smi` 显存报告及历次模型优化，详见 [PROGRESS.md](PROGRESS.md)）。普通 PC 单卡驱动方案见 [`klzsysy/gaudi2-single-card-driver`](https://github.com/klzsysy/gaudi2-single-card-driver)。继续实机工作前，按 [AGENTS.md](../AGENTS.md) 依次阅读本索引、[当前状态](PROGRESS.md) 与 [环境与模型清单](ENVIRONMENT.md)。

---

## 核心基准速查（最新已验收热态数据）

| 场景 / 组件 | 规格 | 优化前基线 | 当前已验收 (`2ea6ee4f`) | 加速比 / 硬件亮点 | 详细数据 |
|---|---|---:|---:|---|---|
| **Krea2 FP8 DiT (Phase 4)** | `1MP / 2MP 3:4 / 3MP 9:16`, 8 步 | `45.17 / 55.19 / — s` (DiT) | **`2.36 / 4.81 / 8.64 s`** (DiT) · **`2.93 / 5.85 / 10.00 s`** (8189) | **`19.17× / 11.47×`**（DiT），4 枚 TPC-C 核 + 4:1 GQA RMW FP8 SRAM，MME **`82.9–88.0%`** | [KREA2_DIT](optimization/KREA2_DIT.md) |
| **Krea2 衍生模型自动 FP8** | 裸 FP8 / 普通 INT8 / ConvRot INT8, 1MP / 2MP | `12.79–14.20 s` (1MP) | **`2.97–3.06 s`** (1MP) / **`6.06–6.18 s`** (2MP) | **`4.21–4.69×`**，OpenMP + 双缓冲 pinned 流水线（冷转码 `50.1→13.7 s`）+ 离线转换零转码冷启 `11.1–12.0 s` | [KREA2_DIT](optimization/KREA2_DIT.md) |
| **Qwen-Image 2.1 FP8 DiT** | 2MP (`1088×1920`), 8 步 CFG1.2 | `8.98 s` (独立) / `~10 s` (8189) | **`6.59 s`** (独立) / **`6.44–6.56 s`** (8189) | `1.36×`（较 BF16 `1.59×`），MME 利用率 `>50%`，显存 `-65%` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| **Qwen-Image 2.1 FP8 DiT** | 3MP / 4MP / 5MP, 8 步 CFG1.2 | `17.38 / 29.80 / — s` | **`11.36 / 17.47 / 26.01 s`** | `1.53× / 1.71×`，4MP 冷启 `83.4→19.4 s`，显存 `80.3→11.1 GiB` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| **Qwen-Image 2.1 BF16 DiT** | 2MP / 3MP / 4MP / 5MP, 8 步 | `16.83 / 33.88 / 54.02 / OOM` | **`10.46 / 18.86 / 28.16 / 41.12 s`** | `1.61× / 1.80× / 1.92×`，4MP 显存 `78.9→18.4 GiB`，MME `49–57%` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| **Qwen3.5 9B PE (FP8+MTP)** | 4096 扩写 (`thinking=True`) | `20.92 s` (`100 tok/s`) | **`5.97 s`** (`237–280 tok/s`) | `3.51×`，同 shape 下界 `83.4%`，`4.72 GB/tok`，8189 整图 `32.2→17.1 s` | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| **Qwen3-VL 8B (FP8 / BF16)** | WF#11 2778-tok 扩写 (`TextGenerate`) | `3.95 / 5.95 tok/s` (`56 / 36 s`) | **`169.4 / 122.6 tok/s`** (`1.89 / 1.99 s`) | **`42.9× / 20.6×`**（短 prompt `176.3 / 127.4 tok/s`），BMON 零溢写，8189 整图 `8.06 / 6.87 s` | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| **Wan 2.2 / Qwen2.1 VAE** | 2MP / 4MP BF16 解码 | `1,098 / 2,189 ms` | **`415.6 / 892.2 ms`** | `2.64× / 2.45×`，0 ms 冷启，HBM 写 `-78.3%`，PSNR 反升 `+2.48 dB` | [VAE_WAN22](optimization/VAE_WAN22.md) |
| **MOSS FP8 DiT (V5.5)** | `1088×1936`, 15 步 CFG3.0 | `17.18 s` (DiT) / `18.83 s` (8189) | **`10.95 s`** (DiT) / **`12.33 s`** (8189) | `1.57× / 1.53×`，MME 活跃 `60→76.7%`，显存 `33.0→6.8 GiB` | [MOSS_DIT](optimization/MOSS_DIT.md) |
| **MOSS BF16 DiT (SFT)** | `1024²`, 25 步 CFG2.5 | `37.92 s` | **`14.13 s`** (缓存整图 `14.39 s`) | `2.68×`，两段静态编译 + 预计算 + BLOCKWISE RoPE + 单 head | [MOSS_DIT](optimization/MOSS_DIT.md) |

---

## 文档导航（按用途快速查询）

### 1. 状态、环境与规范
| 文档 | 核心内容 |
|---|---|
| [当前状态与里程碑](PROGRESS.md) | 线上部署状态、全历史优化里程碑总表、剩余高杠杆优化方向与失败候选重测条件 |
| [环境、模型清单与复现](ENVIRONMENT.md) | 服务器目录约束、Docker Compose 与裸机双环境运维（`init-hpu.sh`/`start-hpu.sh`）、共享模型存储与离线转换命令、烟雾/回归/API 复现 |
| [HPU 后端与正确性适配](ADAPTATION.md) | HPU 后端接入、E4M3 解码表、VAE 原地残差 bug、MOSS/Qwen 采样与 v0.46.0 兼容修复 |
| [Gaudi2 硬件规格边界](../gaudi2-hardware.md) | HL-225 MME/TPC/HBM/SRAM/VLM 实测规格、FP8 范围与原生 INT8 MME 阴性结论 |

### 2. 方法论与 Gaudi2 底层工程手册
| 文档 | 核心内容 |
|---|---|
| [测量方法、硬件校准与交付流程](optimization/MEASUREMENT.md) | 默认“暂存→部署→验收→提交”流程、AXI BMON 字节校准公式、AIP 功率公式、质量门槛与 12 类测量陷阱 |
| [Gaudi2 TPC-C / Synapse / 编译工程手册](optimization/GAUDI2_KERNEL_PLAYBOOK.md) | **33 核 TPC-C 总表**、0-LUT 解锁 80 KiB VLM、Synapse 16 MiB 单 `rmw_s` 铁律、何时不要写 TPC、编译/Dynamo 经验及外部参考源码快照 |
| [运行时、执行模式与故障手册](optimization/RUNTIME.md) | Eager/Lazy/HPUGraph 边界、RMW UAF NaN / `SIGPIPE` / 55s 冷编译 / `uv.toml` / DKMS 等故障根因与修复速查 |

### 3. 分模块优化数据、硬件计数与淘汰路径
| 文档 | 核心内容 |
|---|---|
| [DiT Attention 数据流与精度](optimization/ATTENTION.md) | BF16/FP8 Attention 演进（D1、D2 方案 A、MOSS RMW 1B/`expmax`、Qwen BF16/FP8 多块 Flash-RMW）、精度与淘汰候选 |
| [Qwen-Image 2.1 DiT 优化与基准](optimization/QWEN21_DIT.md) | BF16 与 FP8 DiT 1MP–5MP 全分辨率耗时/BMON/显存/PSNR、D2 撤回复盘与方案 A/B、Phase-2/3 筛选及整图 7 阶段审计 |
| [MOSS DiT 优化与基准](optimization/MOSS_DIT.md) | SFT BF16、Moody V4.1 与 V5.5 FP8 全代际数据、5 处 Graph Break 根因、P0/P1 TPC 演进与 RTX 5090 参考 |
| [Krea2 DiT 优化计划与基准](optimization/KREA2_DIT.md) | Phase 1–4 实测演进（4 枚 TPC-C 核 + 原生 4:1 GQA RMW FP8 SRAM）、多格式自动晋升/转码流水线优化与离线 FP8 转换 |
| [文本量化、权重格式与 INT8 核验](optimization/TEXT_PRECISION.md) | INT8 ConvRot/BF16/FP8/W4A8 格式对比、FP32 直转 FP8、小 M 带宽微基准与原生 INT8 MME 阴性终止证据 |
| [文本解码、GDN 递推与 MTP 投机](optimization/TEXT_DECODE_MTP.md) | 单 token 带宽根因消融、GDN 从并行递推到 4×16 打包 TPC、55s 动态容量修复、MTP M0–M3 13 核与 8 步片上批量环 |
| [Wan 2.2 / Qwen2.1 VAE 优化](optimization/VAE_WAN22.md) | 消除 `DupUp3D` 8D 置换、2 枚 0-VLM TPC 核、512²–4MP 编解码耗时、BMON 降写 78% 与 FP32 PSNR 提升 |

---

## 资产目录与边界

- `evidence/`：48 份与专题文档直接关联的结构化 JSON 验收、计时、BMON 计数与精度证据。
- `probes/`：可复现基准、筛选、BMON 采集与审计脚本。
- `workflows/`：已验证 UI / API 工作流模板。
- `patches/`：驱动补丁及代表性失败/撤回实现补丁（含 `qwen-d2-withdrawn-2026-11-17.patch`、`moss-gdn-tpc-rejected-2026-11-12.patch` 等）。
- `kernel-audit-2026-11-10/`：外部参考源码（bridge/vLLM/INC/1Cat/JChen）固定 commit 与文件哈希。
- **本地环境配置**：复制 [deployment/gaudi.env.example](deployment/gaudi.env.example) 为本地 `deployment/gaudi.env`（已加入 `.gitignore`），存放实际内网 IP、SSH 目标、域名与 `<SERVER_HOME>` 路径。
- **服务器大文件**：`$SERVER_EVIDENCE_ROOT/{performance,audit,deploy}-*`（即 `<SERVER_HOME>/gaudi2/comfyui-hpu/`，本地 `results/` 被 `.gitignore` 忽略）。

## 仓库与执行边界

所有调查、计划、失败路径与基准数据归本仓库；兄弟仓库 `ComfyUI-Gaudi` 仅存放产品代码、便携脚本与测试。实际服务器地址与路径由本地 `deployment/gaudi.env` 提供；服务器原始 `<SERVER_HOME>/ComfyUI` 只读，测试统一使用 `<SERVER_HOME>/ComfyUI-Gaudi`；单卡 HPU 任务串行；默认优化任务遵守 [默认交付与人工验收流程](optimization/MEASUREMENT.md#默认交付与人工验收)。
