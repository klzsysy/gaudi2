# 环境、模型存储与复现指南

本文档为单卡 Gaudi2 验证环境的唯一操作参考，合并原环境说明与模型共享存储规范。当前线上状态见 [PROGRESS](PROGRESS.md)，测量与交付规范见 [MEASUREMENT](optimization/MEASUREMENT.md)。

---

## 1. 服务器、硬件栈与目录边界

> 实际内网 IP、SSH 用户名、可选域名与服务器绝对路径统一放在本地忽略文件 `comfyui-hpu/deployment/gaudi.env`（按模板 [deployment/gaudi.env.example](deployment/gaudi.env.example) 创建，不提交至 Git）。执行本地命令前先 `source comfyui-hpu/deployment/gaudi.env`。

| 项目 | 配置（变量定义见 `deployment/gaudi.env`） |
|---|---|
| 主机与端口 | `$GAUDI_SSH_TARGET`（`<SSH_USER>@<COMFYUI_HOST>`）· 服务绑定 `$COMFYUI_URL`（`http://<COMFYUI_HOST>:8189`） |
| 硬件与软件栈 | Intel Gaudi2 HL-225（96 GiB HBM2E、48 MB SRAM）、Linux `5.15.0-208-generic`、Habana 驱动 `1.24.2`；**线上 Docker Compose**（Ubuntu 24.04、Python `3.12.3`、Habana torch `2.13.0a0+git2469d18`、`torchvision 0.28.0+cpu`、eager `PT_HPU_LAZY_MODE=0`）；宿主机保留 `.venv`（Python `3.10`，裸跑已停） |
| 独立产品 checkout | `$SERVER_COMFYUI_GAUDI`（`<SERVER_HOME>/ComfyUI-Gaudi`，唯一允许修改与部署的服务目录） |
| 原始只读 checkout | `$SERVER_COMFYUI_ORIG`（`<SERVER_HOME>/ComfyUI`，**严禁修改**） |
| 共享模型根目录 | `$SERVER_COMFYUI_MODELS/models`（`<SERVER_HOME>/ComfyUI-Models/models`，两个 checkout 均通过 `extra_model_paths.yaml` 指向此目录） |
| 调查与部署备份目录 | `$SERVER_EVIDENCE_ROOT`（`<SERVER_HOME>/gaudi2/comfyui-hpu/`，存放 `performance-*`、`audit-*`、`deploy-*` 大型日志与回退备份） |

### 共享模型存储规则（2026-11-06 整理）
- 两个 checkout 的 `extra_model_paths.yaml` 均以 `<SERVER_HOME>/ComfyUI-Models` 为 `base_path`，并通过 `models/<分类>` symlink 兼容旧式直接路径读取（覆盖 `checkpoints/configs/clip/clip_vision/diffusion_models/embeddings/loras/text_encoders/unet/upscale_models/vae`；历史备份为 `*.pre-shared-20261106-142147`）。
- 共享目录内的下载、修改和删除会影响两个 checkout。模型下载优先使用服务器已有 `HF_ENDPOINT` / `HF_TOKEN`（不覆盖默认端点，仅在记录实际失败后启用 `http_proxy_enable` 或备源；严禁将 token 写入仓库或日志）。
- **优先复用已有组件**：尤其是 VAE（先核对 header/shape/dtype 再复用，例如 MOSS 直接复用已核对 251 个张量一致的 Flux2 VAE）。衍生权重统一原子发布为新文件并保留 `source_conversion` metadata，绝不覆盖源文件。

---

## 2. 初始化、服务运维与单卡规则

### 2.1 Docker Compose 服务（当前线上运行方式）

自 `71e27578`（`c800dc8a` 修复宿主机 `hl-smi` 100% 误报，ComfyUI `v0.49.0`）起，线上 `:8189` 默认通过 Docker Compose 运行，裸跑 `./start-hpu.sh` 已停止。镜像为 `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}`（预编 **33 枚** TPC-C 内核，直接挂载 `/dev/accel` 与 `/dev/infiniband`），采用 **`ipc: host` + 非 root `user: 1000:1000`**（`COMFYUI_UID`/`COMFYUI_GID`）：既让宿主机 `hl-smi` 实时读取 `/dev/shm/mem_usage_accel*` 真实显存与进程 PID（避免回退 `98304 MiB / 100%`），又保证 `/dev/shm`、`output/`、`user/` 均为非 root 属主（规避 `fs.protected_regular>=1` 权限错误），并将 `HABANA_LOGS` 重定向至可写缓存目录。验证证据见 [docker-compose-v0.49.0-2026-12-20.json](evidence/docker-compose-v0.49.0-2026-12-20.json)。

```bash
source comfyui-hpu/deployment/gaudi.env
ssh "$GAUDI_SSH_TARGET"
cd "$SERVER_COMFYUI_GAUDI"   # <SERVER_HOME>/ComfyUI-Gaudi（本地 ignored .env 配置挂载与端口）

docker compose ps
docker compose logs -f comfyui-gaudi
docker compose restart comfyui-gaudi
docker compose up -d
docker compose down
```

- **持久化薄 venv**：`COMFYUI_PERSIST_VENV=1` 在 `~/.cache/comfyui-gaudi/venv` 创建 `--system-site-packages --without-pip` 薄 venv；`COMFYUI_INSTALL_CUSTOM_NODE_REQS=1` 调用独立 `uv` 并动态生成临时 `uv.toml` 排除镜像内 143 个已有包，仅增量安装缺失的自定义节点依赖（`25` 包），通过 SHA256 stamp 在重启时秒级跳过并校验 Habana PyTorch 未被覆盖。
- **双卡分配提示**：直接透传 `/dev/accel`（未安装 `habana-container-runtime`）时，Synapse 会同时枚举 `hpu:0` / `hpu:1` 并默认落到物理 `module_id=6`，`.env` 中 `HABANA_VISIBLE_MODULES=7` 单独使用不会强制隔离；若需与 `vllm-gaudi` 严格物理隔离单卡，需仅透传对应 `/dev/accel/accelX` 设备节点。

### 2.2 裸跑脚本（仅作调试/回退，默认保持停止）

自 `ca0d82e0` / `33cf2d55` 起，**环境初始化与服务启动已彻底分离**：

```bash
source comfyui-hpu/deployment/gaudi.env
ssh "$GAUDI_SSH_TARGET"
cd "$SERVER_COMFYUI_GAUDI"   # <SERVER_HOME>/ComfyUI-Gaudi

# 1. 初始化环境与编译 33 核 Gaudi2 TPC-C 库（全新 clone 或修改 TPC 源码后执行）
./init-hpu.sh                        # 完整初始化：发现 /opt/gaudi-install/venv-* -> 创建 .venv + gaudi-base.pth -> 安装依赖(含 manager_requirements.txt) -> 编译 build/hpu/*.so
./init-hpu.sh --skip-deps --rebuild-tpc  # 已有 .venv，仅重编 33 核 TPC-C 库

# 2. 启动 / 停止 / 查看日志与已部署版本（start-hpu.sh 固定用 .venv/bin/python，仅 --check 不编译）
./start-hpu.sh
./stop-hpu.sh
tail -f logs/hpu.log
cat .run/deployed-version
```

**关键运维约束**：
- **Habana PyTorch 防护**：根目录 `uv.toml` 声明 `exclude-dependencies = ["torch", "torchvision", "torchaudio", "triton", "xformers"]`，`scripts/gaudi/start.sh` 与 `scripts/gaudi/docker-entrypoint.sh` 自动导出 `UV_CONFIG_FILE` 并启用 `--enable-manager`，防止 ComfyUI-Manager 更新自定义节点时用 PyPI CUDA `torch` 覆盖厂商 Habana PyTorch（详见 [RUNTIME](optimization/RUNTIME.md)）。
- **TPC-C 回退开关**：设置 `COMFY_HPU_DISABLE_QWEN35_TPC=1` 可显式关闭全部 33 枚自定义 TPC-C 核，无损回退至 PyTorch 编译路径。
- **单卡串行占卡**：独立 probe、smoke 测试与 8189 服务严格串行占卡；执行独立实验前先确认 `/queue` 为空并停止服务，等待持卡进程彻底退出再启动下一任务。
- **内核 DKMS 核验**（重启系统前只读检查全部启动内核）：
  ```bash
  sudo bash "$SERVER_DRIVER_REPO/scripts/install-gaudi2.sh" --verify-only --skip-pytorch
  hl-smi
  ```
- **独立运行 HPU probe / pytest 必设环境变量**：
  ```bash
  export PT_HPU_LAZY_MODE=0
  export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
  ```
  默认 32 个 PyTorch CPU 线程（`--disable-comfy-compiler` 可关闭区域编译；严禁在无依据情况下设置 `PT_HPU_EAGER_PIPELINE_ENABLE=0`，会导致 3.18× 退化）。

---

## 3. 已验证模型与工作流清单

所有模型均位于 `<SERVER_HOME>/ComfyUI-Models/models/`（`$SERVER_COMFYUI_MODELS/models/`）：

### 3.1 Qwen-Image 2.1 Turbo（当前主力）
| 组件 | 文件路径（相对 `models/`） | 大小 / 格式 | 说明 |
|---|---|---|---|
| DiT (FP8，主力) | `diffusion_models/qwen_image_2.1_turbo_fp8.safetensors` | `7.25 GB` / 192 E4M3 Linear | 本地转换，支持 Phase-3 27 核 + 多块 RMW SRAM |
| DiT (BF16) | `diffusion_models/qwen_image_2.1_turbo_bf16.safetensors` | `14.23 GB` / 265 BF16 张量 | 纯 BF16，支持 `qwen_expmax_bf16` 多块 RMW SRAM |
| PE (FP8+MTP，推荐) | `text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i_mtp.fp8_from_int8_fp32.safetensors` | `11.13 GB` / 209 E4M3 Linear | FP32 直转 + 嫁接 FP8 MTP 头，支持 M3 13 核（237–280 tok/s） |
| PE (FP8 无 MTP) | `text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.fp8_from_int8_fp32.safetensors` | `10.89 GB` / 201 E4M3 Linear | 同源无 MTP 保留文件（另存有早期 `fp8_from_bf16`） |
| PE (BF16 无 MTP) | `text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.bf16_from_int8.safetensors` | `18.82 GB` / 310 解码层 | INT8 本地解码版本，无 MTP 头（~71–84 tok/s） |
| PE (原 INT8) | `text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors` | `9.47 GB` / 310 INT8 ConvRot | 仅作转换源与回退对照（运行期 ~7 tok/s） |
| CLIP (FP8 / BF16) | `text_encoders/qwen3vl_8b_fp8_scaled.safetensors` / `qwen3vl_8b_bf16.safetensors` | `~9 GB` / `17.53 GB` | Qwen3-VL 8B，FP8 走原生 `fp8_gemm_v2` |
| VAE (BF16) | `vae/qwen_image_2.1_vae_bf16.safetensors` | `0.675 GB` / Wan 2.2 3D | 自动启用 2 枚 0-VLM VAE TPC 核（2MP `416 ms`） |

### 3.2 MOSS Image（SFT BF16 / Moody FP8）
| 组件 | 文件路径（相对 `models/`） | 大小 / 格式 | 说明 |
|---|---|---|---|
| DiT (FP8 V5.5，主力) | `diffusion_models/moss/Moody-Moss-Mix-V5.5_00001__clean-fp8.safetensors` | `4.76 GB` Linear / 185 E4M3 | 自动启用 Phase-2 P1（15 步 1088×1936 `10.95 s`） |
| DiT (FP8 V4.1 / BF16) | `Moody-Moss-Mix-V4.1_00001__clean-fp8.safetensors` / MOSS SFT BF16 | E4M3 / BF16 | 历史 1024²/25 步基线验证模型 |
| 文本编码与扩写 | `text_encoders/qwen3.5_9b_{int8_convrot,bf16_from_int8,fp8_from_int8}.safetensors` | `9.75 / 19.31 / 11.38 GB` | 含 15 个 `mtp.*` 张量（MTP 嫁接来源）；另存 `qwen3.5_9b_bf16.safetensors` |
| VAE | 已有 Flux2 VAE | BF16 | 251 个张量与官方核对一致后复用 |

### 3.3 权重 FP8 转换命令（在 `<SERVER_HOME>/ComfyUI-Gaudi` 执行）
转换脚本自带原子发布与覆盖保护（目标存在时拒绝覆盖）：
```bash
# Krea2 DiT（BF16 / 裸 FP8 / INT8 / INT8 ConvRot -> Gaudi2 安全 FP8 E4M3）
.venv/bin/python -m scripts.gaudi.convert_krea2_fp8 \
  models/diffusion_models/krea2/<src_krea2.safetensors> \
  models/diffusion_models/krea2/<dst_krea2_fp8.safetensors>

# Qwen-Image 2.1 DiT BF16 -> FP8 E4M3（安全范围 224）
.venv/bin/python -m scripts.gaudi.convert_qwen21_fp8 \
  models/diffusion_models/qwen_image_2.1_turbo_bf16.safetensors \
  models/diffusion_models/qwen_image_2.1_turbo_fp8.safetensors

# Qwen3.5 9B PE 从 INT8 ConvRot 经 FP32 直转 FP8 并嫁接量化 MTP 头
.venv/bin/python -m scripts.gaudi.convert_qwen35_fp8 \
  --from-int8-convrot \
  --attach-mtp models/text_encoders/qwen3.5_9b_int8_convrot.safetensors \
  --quantize-mtp \
  models/text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors \
  models/text_encoders/qwen3.5_9b_qwen_image_2.1_pe_t2i_mtp.fp8_from_int8_fp32.safetensors
```

---

## 4. 常用验证与复现命令

```bash
# 先从本地部署配置加载 SERVER_COMFYUI_GAUDI / COMFYUI_URL（见 deployment/gaudi.env.example）
cd "$SERVER_COMFYUI_GAUDI"   # <SERVER_HOME>/ComfyUI-Gaudi
export PT_HPU_LAZY_MODE=0
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so

# TPC 指纹快检（~36 ms，不导入 torch）与基础冒烟
.venv/bin/python scripts/gaudi/build_qwen35_tpc.py --check
.venv/bin/python -m scripts.gaudi.smoke

# 全量 HPU 单元测试（当前 582 passed）
.venv/bin/python -m pytest tests-unit/comfy_test/hpu_*.py tests-unit/comfy_test/model_management_test.py -q

# 提交标准 API 烟雾工作流至线上 8189（COMFYUI_URL=http://<COMFYUI_HOST>:8189）
.venv/bin/python -m scripts.gaudi.submit scripts/gaudi/krea2-api.json --url "$COMFYUI_URL" --result test-results/krea2.json
.venv/bin/python -m scripts.gaudi.submit scripts/gaudi/qwen-image21-turbo-api.json --url "$COMFYUI_URL" --result test-results/qwen21.json
.venv/bin/python -m scripts.gaudi.submit scripts/gaudi/moss-image-sft-api.json --url "$COMFYUI_URL" --result test-results/moss.json
```

关键 UI 工作流位置：
- `user/default/workflows/Qwen-Image-2.1-Turbo-FP8-PE-MTP-HPU.json`（仓库副本 [workflows/qwen21-fp8-pe-mtp.json](workflows/qwen21-fp8-pe-mtp.json)）
- `user/default/workflows/qwen_image_2_1/image_qwen_image_2_1_turbo_t2i.json`（BF16 DiT + FP8-MTP PE，副本 [workflows/qwen21-bf16-t2i-fp8-pe-mtp-2026-11-25.json](workflows/qwen21-bf16-t2i-fp8-pe-mtp-2026-11-25.json)）
- `user/default/workflows/moss/fp8-15setp-image_moss_image_t2i.json`（MOSS FP8 15 步工作流）
