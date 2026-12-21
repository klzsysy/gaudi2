# 当前状态、优化里程碑与后续方向

更新于 2026-12-21（Asia/Shanghai）。本文件汇总线上已验收状态、待验收部署、历次关键优化里程碑，以及面向后续优化的剩余机会与失败候选重测条件。

---

## 1. 当前线上状态

| 项目 | 当前值 |
|---|---|
| 线上服务与目录 | `$COMFYUI_URL`（`http://<COMFYUI_HOST>:8189`，配置见本地 `deployment/gaudi.env`）· **Docker Compose (`comfyui-gaudi`, healthy)** · 代码同步目录 `<SERVER_HOME>/ComfyUI-Gaudi`（已转为干净 git 仓库与本地 `HEAD` 一致；裸跑已停止；原始 `<SERVER_HOME>/ComfyUI` 只读） |
| 基线产品提交 | **`2ea6ee4f7838c7b6ef586d38280d7c103e0a46d5`**（Krea2 在线转码流水线加速 + OpenMP 并行字节扫描 + 离线转换修复；已发布 `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}`，`digest: sha256:59de3f3052dd9a4eaf86f9d300bfde89f39f54e0ee99376450b6a08debbb65f5`） |
| 当前部署状态 | **`accepted_committed`**（已通过人工验收、推送 Docker Hub 与 GitHub，服务器 `<SERVER_HOME>/ComfyUI-Gaudi` 已同步且线上 `:8189` 运行公开 Docker Compose 镜像） |
| 备份目录（服务端） | `<SERVER_HOME>/gaudi2/comfyui-hpu/deploy-backups/pre-krea2-phase4-20261220`（另有 `pre-krea2-phase3-20261220`、`pre-krea2-phase2-20261220`、`pre-rebase-11dcfcc6-20261220` 及 `cleanup-backup-20261220`） |
| 运行环境 | 双卡 Gaudi2 HL-225、Docker `28.1.1` / Compose `v2.35.1`、Habana `1.24.2`（Ubuntu 24.04 基础镜像）、Python `3.12.3`、Habana torch `2.13.0a0+git2469d18`、torchvision `0.28.0+cpu`、eager、`comfy-kitchen 0.2.44`、`comfy-aimdo 0.6.2`、`frontend 1.62.3` |
| 生产 TPC-C 算子库 | **33 核**（13 Qwen3.5 PE/MTP + 2 Qwen3-VL 解码 + 1 Qwen BF16 expmax + 6 MOSS FP8 + 2 Wan VAE + 5 Qwen FP8 DiT + 4 Krea2 FP8 DiT），`./init-hpu.sh` 编译、`./start-hpu.sh` 仅校验 |
| 自动化回归 | `build_qwen35_tpc.py --check` PASS，`scripts.gaudi.smoke` PASS，双卡并行全量 HPU 单元测试 **`641 passed, 0 failed`**（含 55 项 Krea2 单测、7 段 Phase 4 编译区 `graph_break_count == 0`） |
| 默认 UI 工作流 | `Qwen-Image-2.1-Turbo-FP8-PE-MTP-HPU.json`（自动启用 Phase-3）；`qwen_image_2_1/image_qwen_image_2_1_turbo_t2i.json`；`Qwen3-VL-8B`（FP8 & BF16）作为 `TextGenerate` PE 或 CLIP 编码自动走 HPU 加速；Krea2 FP8（`redcraftKrea2RedMix3.0` / `krea2_turbo_fp8_scaled`）自动启用 Phase 4 |

### 1.0 最新验收交付记录（Krea2 在线转码流水线加速 + 6 模型离线 FP8 转换，提交 `2ea6ee4f`）

- **状态**：`accepted_committed`（已于 2026-12-21 通过人工验收并提交推送；基线 `5ae22785b5e0fb6b94e3a33ad8d5d885baf35fc9` → 产品提交 **`2ea6ee4f7838c7b6ef586d38280d7c103e0a46d5`**；Docker Hub `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}` digest `sha256:59de3f3052dd9a4eaf86f9d300bfde89f39f54e0ee99376450b6a08debbb65f5`；全部 6 个旧模型文件完整保留未动；详情见 [KREA2_DIT.md](optimization/KREA2_DIT.md) §4.8，证据见 [krea2-transcode-pipeline-2026-12-21.json](evidence/krea2-transcode-pipeline-2026-12-21.json)）
- **核心改动**：
  - `comfy/quant_ops.py`：`e4m3_max_finite_mag_u8` 与 `e4m3_needs_rescale_u8` 并行化（16 线程 OpenMP `reduction`，1 亿元素 `15.31 ms` / `4.76 ms`）。
  - `comfy/ldm/krea2/hpu.py`：按文件偏移排序 + 滑动窗口 `MADV_WILLNEED`（`lookahead=4`）预读 + 双缓冲 pinned H2D/D2H 流水线（单槽上限 `128 MiB`，超大层自动回退），逐位对齐原直接转码。
  - `scripts/gaudi/convert_krea2_fp8.py`：修复 `--device hpu` 独立运行导入 `habana_frameworks.torch`，补充偏移排序、`MADV_WILLNEED` 与 pinned H2D/D2H。
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`：新增 3 项测试（OpenMP 大张量、流水线逐位一致与超大回退、`convert(..., device="hpu")`）；`89 passed` + `test_hpu_init_and_start_scripts_separation` `1 passed`。
- **实测结果**：
  - `redcraft23INT8INT4FP8_2Krea2Edition`（在线冷读退化盘 `0.52 GiB/s`）：线上转码 `50.11 →` **`13.73 s`（`3.65×`）**、总冷启 `66.74 → 24.70 s`；热态转码 `6.99 →` **`3.71 s`（`1.88×`）**。
  - 6 个离线转换 `*-gaudi2-fp8.safetensors`：`O_DIRECT` 纯盘读全部恢复至 **`3.16–3.76 GiB/s`**（最高 `10.25×`），线上 `:8189` 零转码冷启 **`11.11–12.02 s`**（图编译就绪后）、热态 **`3.00–3.08 s`**。
- **已提交与同步文件 SHA256**（`ComfyUI-Gaudi`）：
  - `comfy/quant_ops.py`: `b145efee9bc9f11ee6a724698e8bdbb3c33bdbeaf6ec8e086d4473e7830ef877`
  - `comfy/ldm/krea2/hpu.py`: `5de0bc9cfd0d34da391548212ecdc16a8edb2554292942e435aed70f3b8fe3e0`
  - `scripts/gaudi/convert_krea2_fp8.py`: `0aed3fea684c674240a097b8ffa3601c0a1660bc5c31f90253832dd0e55c7439`
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`: `8b79c92985985b7611e425ea14af1cd09fba9963628c9bfc37a4f8a7ec8d875a`

### 1.0a 上一轮验收交付记录（多格式 Krea2 FP8 自动晋升 / 转码 + 离线转换脚本，提交 `5ae22785`）

- **状态**：`accepted_committed`（已于 2026-12-21 通过人工验收并提交推送；基线 `c800dc8ab5eb96dbaef08acf74a9ad1c84c5f522` → 产品提交 **`5ae22785b5e0fb6b94e3a33ad8d5d885baf35fc9`**；Docker Hub `docker.io/klzsysy/comfyui-gaudi:{v0.49.0,v0.49.0-gaudi2-1.24.2,latest}` digest `sha256:97ab783fb4a1b52854d257bc3f063e7b31b44902f64c424c779349cd6bf0c608`；详情见 [KREA2_DIT.md](optimization/KREA2_DIT.md) §4.7，证据见 [krea2-multiformat-fp8-2026-12-20.json](evidence/krea2-multiformat-fp8-2026-12-20.json)）
- **核心改动**：
  - `comfy/quant_ops.py` & `comfy/ops.py`：C/OpenMP 字节 LUT 算子（`hpu_e4m3_pow2_scale_for_gaudi2`、`hpu_int8_to_e4m3_direct`）+ FP8 `weight_scale` 规范化。
  - `comfy/ldm/krea2/hpu.py` & `comfy/sd.py`：`prepare_krea2_hpu_fp8_state_dict` 自动将无缩放裸 FP8 无损 2 的幂晋升、普通标量 INT8 直接 LUT、ConvRot INT8（内联/metadata）经 HPU FP32 逆 Hadamard 旋转转码至原生 HPU FP8（非块层转 BF16），保留 `COMFY_HPU_KREA2_DISABLE_INT8_TO_FP8=1` 回退开关。
  - `scripts/gaudi/convert_krea2_fp8.py` & `README.md`：新增便携离线转换脚本；`README.md` 简化为泛指 `Krea2 FP8`（不含具体模型文件名）。
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`：新增 6 项测试（`61/61` Krea2 + `25/25` FP8 通过；其余 `654/655` 通过，仅裸机 `test_hpu_init_and_start_scripts_separation` 因容器无 `ensurepip`/`python3.12-venv` 跳过/失败）。
- **实测结果（1MP / 2MP 热态，`8` 步）**：参考 `redcraftKrea2RedMix3.0` **`3.04 / 6.16 s`**（`MAE=0.0`）；`darkBeast...KREA2FP8` `12.79 →` **`3.04 s`**（**`4.21×`**, 显存 `36,380 → 21,445 MiB`, 2MP **`6.18 s`**, `PSNR=20.79 dB`）；`moodyKrea2Mix_v50` `13.63 →` **`2.97 s`**（**`4.59×`**, 2MP **`6.06 s`**, `PSNR=19.07 dB`）；`redcraft23...2Krea2Edition` `14.11 →` **`3.01 s`**（**`4.69×`**, 2MP **`6.16 s`**, `PSNR=20.07 dB`）；`redcraft23...30Krea2` `14.20 →` **`3.06 s`**（**`4.64×`**, 2MP **`6.17 s`**, `PSNR=30.50 dB`, `/free` 重载 A/A `MAE=0.0`）。4 组并排图目视检查无伪影。回归 `krea2_turbo_fp8_scaled` `3.05 s`、`qwen21` OK、`moss_sft_bf16`（25 步）OK。
- **已提交与同步文件 SHA256**（`ComfyUI-Gaudi`）：
  - `README.md`: `b97b2a802f0067bc8187eb98b903b4fafc0cc97bf331943d7eb59136566a9911`
  - `comfy/quant_ops.py`: `3a0fe994d693a88650c3621a11104932207d15aa2b574177edf2806adb6aa06c`
  - `comfy/ops.py`: `92e21c10f1c19aefb3665d36d61f00c31b359357de14204d69c78762085e460f`
  - `comfy/ldm/krea2/hpu.py`: `ef808d2206572095ee51ae4464182696399e03fdac91b28a37dfed7034c8af95`
  - `comfy/sd.py`: `bc6ec4310fdbb3595f1a921bce62ed6350caff84d5a71a6b83d85c90577685e5`
  - `scripts/gaudi/convert_krea2_fp8.py`: `7bfac8e20e0c5e1684396516a11052104ccb62665a8518d81dc3fb11cec860c0`
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`: `849e935fbd55976fe70b2c3f992a65914047bd794f708d3a2380e2107cd3d230`

### 1.1 上一轮验收交付记录（Krea2 FP8 DiT Phase 4：4 枚定制 Gaudi2 TPC-C 内核 + 跨块残差链，提交 `b0f042ad`）

- **状态**：`accepted_committed`（已于 2026-12-20 通过人工验收并提交，未推送；经 5 组 P0 vs P4 多分辨率对比人工目视确认及 25 步原生 MOSS SFT 复验通过；基线提交 `fdcb24fb5ed4970fb41d4b9871a2dc3ea90c824c` → 产品提交 **`b0f042ad8ee2d563bb6bd9333f2b5686d7a551d6`**，专题详情见 [KREA2_DIT.md](optimization/KREA2_DIT.md) §4.6 与 [GAUDI2_KERNEL_PLAYBOOK.md](optimization/GAUDI2_KERNEL_PLAYBOOK.md) §1.5）
- **核心改动**：
  - **4 枚 Krea2 FP8 TPC-C 内核（`comfy/text_encoders/hpu_qwen35_tpc/`，算子库升至 33 核）**：`krea2_res_adaln_quant.c`（48 KiB 0-LUT VLM，跨块延迟残差+RMSNorm+AdaLN+FP8）、`krea2_gqa_qk_rope_fp8.c`（0 B VLM / 0 spill，行优先 + 硬件 LUT `rsqrt_f32`）、`krea2_gqa_v_quant_fp8.c`（0 B VLM / 0 spill，`_V_QUANT_CHUNKS=8`，100% 位精确直写 256 行 `all_lanes`）、`krea2_hnd_gate_quant_fp8.c`（15 KiB 小 VLM + `tanh_bf16` + 8 行向量化 `eff_vlm`，`sum_in` 保 `allRequired=1`）。
  - **淘汰移除 `krea2_expmax_f32_fp8.c`**：实模 `A5` 反慢 `+32.1 / +93.7 ms/step`（1MP/2MP），已删除并回退 `hpu_attention.py`。
  - **`comfy/ldm/krea2/hpu.py` & `model.py`**：缓存 `pe_cs`、7 段零图断 Phase 4 编译区、跨块 `deferred_res` 传递与非 TPC 块/尾部 flush、移除非 `malloc_graph_recording()` 下冗余 `combined.copy_()`、保留 SwiGLU+`cast_to_fp8_v2` 的 PyTorch SRAM 捆绑。
  - **`README.md` & `tests-unit/comfy_test/hpu_krea2_fp8_test.py`**：更新 Krea 2 优化行与 `33-kernel` 说明；单测扩至 55 项（覆盖 4 核独立/边缘精度、位精确 `v_quant`、残差链含 fallback 块、7 段 0 graph break、动态 seqlen 与全部回退开关）。
- **关键实测结果**（证据：[krea2-fp8-phase4-2026-12-20.json](evidence/krea2-fp8-phase4-2026-12-20.json)）：
  - **单卡 1MP 9:16 (`768×1368`, `L=4,932`)**：DiT 8 步热态 `2.602 →` **`2.356 s` (`0.294 s/it`, `19.17×` vs P0)**，standalone **`280.56 ms` (`487.01 TF/s`)**，**`mme_active = 82.92%`**（`+8.89 pp`），`recipes 372→207`，BMON 32 端口总流量 `389.15 →` **`297.65 GB`**（写 **`77.50 GB`**, `-69.0%` vs P2），`step0 vs P2 = 2.5766%`，`PSNR = 26.961 dB`（`+1.04 dB` vs P3）。
  - **单卡 2MP 3:4 (`1224×1632`, `L=8,658`)**：DiT 8 步热态 `5.230 →` **`4.811 s` (`0.601 s/it`, `11.47×` vs P0)**，standalone **`588.91 ms` (`444.99 TF/s`)**，**`mme_active = 87.92%`**（`+8.77 pp`），`recipes 580→415`，BMON **`750.84 GB`**（写 `-27.1%` vs P3），`step0 vs P2 = 2.8884%`，`PSNR = 21.618 dB`。
  - **单卡 2MP 9:16 / 3MP 9:16**：2MP 9:16 `5.508 →` **`5.090 s`（`0.636 s/it`）**；3MP 9:16 `9.234 →` **`8.637 s`（`1.080 s/it`）**、**`mme_active = 87.95%`**、`recipes 891→726`、`nan=0`。
  - **线上 `8189` 端到端与回归**：1MP 热态 **`exec = 2.925 s`（`wall = 3.036 s`, `15.53×` vs 基线 `45.43 s`，`/free` `MAE=0.0, prompt_text_match=True`）**；2MP 3:4 **`exec = 5.849 s`（`9.80×`）**；2MP 9:16 **`exec = 5.985 s`（`1.79×` vs 用户 `10.71 s`）**；3MP 9:16 **`exec = 9.996 s`（破 10 秒！`1.89×` vs 用户 `18.94 s`）**。4 项回归全 HTTP 200 合法 PNG，新鲜 `logs/hpu.log` `LOG_CLEAN`。
- **已部署文件 SHA256**（本地暂存与服务端 `<SERVER_HOME>/ComfyUI-Gaudi` 逐位一致）：
  - `README.md`: `c05c95d5425b936280bb40151c57ac21693e660c19e93df47104c7fb003759b3`
  - `comfy/ldm/krea2/hpu.py`: `d58c012fb9cb6419a2b8e1be3f00cbbf5c39d4fdf2755da05b0ec17c3454ee86`
  - `comfy/ldm/krea2/model.py`: `b0ebaada860ac84e97069ddc20e2a024c6f952c3797e0a2cfec2fbb0b55c40d7`
  - `comfy/text_encoders/hpu_qwen35_tpc/__init__.py`: `6b1752e05001eae00bd59bec208dc5d30e737538dc76c6a571f32f918739a213`
  - `comfy/text_encoders/hpu_qwen35_tpc/bridge.cpp`: `73bbc80f86e6cb5b86ec0c41b3095002459db3dde91ef10587c5cf3e7053ea31`
  - `comfy/text_encoders/hpu_qwen35_tpc/glue.cpp`: `35a3f49b4f59887ed20de36c158f858461a7a8b37d227ee6b6479c5eb8d15583`
  - `comfy/text_encoders/hpu_qwen35_tpc/params.h`: `10e7e54f615b554c89fae63fca0844f34e423fc74fe306a2cc10057366386ef7`
  - `comfy/text_encoders/hpu_qwen35_tpc/krea2_res_adaln_quant.c`: `406b50ba6464a694b1f048e40b0b8a25562f7db1f562088c9be9ddcdfb3f7c17`
  - `comfy/text_encoders/hpu_qwen35_tpc/krea2_gqa_qk_rope_fp8.c`: `1ff85ec931ffa9ae4491b93cc8276da3dbb78fed4fce18f32bd43428006bc143`
  - `comfy/text_encoders/hpu_qwen35_tpc/krea2_gqa_v_quant_fp8.c`: `18f267d6f5138e92684162808f347ade8ca7c1176a0e8512a449226a67e9f40b`
  - `comfy/text_encoders/hpu_qwen35_tpc/krea2_hnd_gate_quant_fp8.c`: `308a73120168d3dc5c34c95ea0fb8eba4255ce5b204a2d74896472b67d958de7`
  - `scripts/gaudi/build_qwen35_tpc.py`: `a364dcb4fbd92012bc221e8155716a4c22d1bbe13685f2459b31d157e6187359`
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`: `9cf8231ba77b1960c2034d0c57c68939ccaddcd562824f94117d8e11c4e71f7d`

### 1.2 上一轮验收交付记录（Krea2 FP8 DiT Phase 3：原生 4:1 GQA 多块 K RMW FP8 SRAM Attention，提交 `fdcb24fb`）

- **状态**：`accepted_committed`（已于 2026-12-20 通过人工验收并提交，未推送；基线提交 `779e9cb7b3d34c6706ade64299462d569b5a2a8b` → 产品提交 **`fdcb24fb5ed4970fb41d4b9871a2dc3ea90c824c`**，专题详情见 [KREA2_DIT.md](optimization/KREA2_DIT.md)）
- **核心改动**：
  - **`comfy/ldm/modules/hpu_attention.py`**：新增 `build_rmw_gqa_fp8_expmax_plan`（`launch_rmw_plan` 支持 `gqa_ratio` 零 KV 复制共享 12 KV 头，复用 27 KiB 0-LUT `qwen_expmax_fp8` TPC 核，单 `rmw_s ≤ 16 MiB` + 4 槽 `p_secs` + `_InflightTracker(2)`）；双卡筛选固化 `max_k_blk=14336, max_tile=768, gh*tph<=84`；保持 `build_rmw_qwen_fp8_expmax_plan` 行为不变。
  - **`comfy/ldm/krea2/hpu.py`**：新增 9 个零图断 Phase 3 编译区（`nopad/pad` × `fp8/strict`、`_permute_v_all_lanes`、`1blk/2blk` × `fp8/strict`）及 `COMFY_HPU_KREA2_DISABLE_RMW_ATTN=1` 回退开关；加入 `_RMW_MIN_SEQLEN=1280` 与基于 `_tensor_version_key`（兼容 inference tensor）的 `_RMW_MAX_QKNORM_PROD=12.0` 门控，自动将全部 10 个 Krea2 权重均存在的极端 QK-norm 层（`b=0, b=26`）路由至 FP32-softmax `FusedSDPA("None")`，其余 26/28 层（92.9%）走 RMW FP8 SRAM。
  - **`tests-unit/comfy_test/hpu_krea2_fp8_test.py`**：扩至 32 项测试（覆盖 4:1 GQA layout/精度/24 次异步交错压力、9 个编译区 `graph_break_count==0`、动态 `seqlen`、`pad_len=0/1/2/>2`、2-block K、`env`/`bs=2` 回退及极端 QK-norm + inference tensor 门控）。
- **关键实测结果**（证据：[krea2-fp8-phase3-2026-12-20.json](evidence/krea2-fp8-phase3-2026-12-20.json)）：
  - **单卡 1MP (`768×1368`, `L=4,932`)**：DiT 8 步热态 `3.581 →` **`2.602 s` (`0.325 s/it`, `17.36×` vs P0)**，`mme_active = 74.03%`，BMON 32 端口总写 **`249.98 → 114.28 GB`（`-54.3%`）**、总流量 `-34.9%`（`1.2507 TB/s`），显存 `21.08 → 16.55 GiB`，`step0 RRMSE=3.1877%`，8 步 `PSNR = 25.925 dB`（vs 基线）。
  - **单卡 2MP 3:4 (`1224×1632`, `L=8,658`)**：DiT 8 步热态 `8.361 →` **`5.230 s` (`0.654 s/it`, `10.55×` vs P0，突破 `10×`！)**，`mme_active = 79.15%`，BMON `1.4089 TB/s`（`65.53%` of `2.15 TB/s`），显存 `43.45 → 29.88 GiB`，`step0 RRMSE=2.0483%`。
  - **单卡 2MP 9:16 (`1088×1928`, `L=9,032`) / 3MP 9:16 (`1328×2368`, `L=13,088`)**：2MP 9:16 `8.808 →` **`5.508 s`（`1.60×`）**；3MP 9:16 `16.761 →` **`9.234 s`（`1.82×`）**、`mme_active = 81.66%`、显存 `79.81 → 49.23 GiB`（**`-30.6 GiB`**）、`step0 RRMSE=2.0072%`、`PSNR = 25.022 dB`。
  - **线上 `8189` 端到端与回归**：1MP 热态 **`exec = 3.163 s`**（`14.36×` vs `45.43 s`，`/free` `MAE=0.0, prompt_text_match=True`）；2MP 3:4 **`exec = 6.266 s`**（`9.15×`）；2MP 9:16 **`exec = 6.387 s`**（vs 用户截图 `10.71 s` 快 `1.68×`）；3MP 9:16 **`exec = 10.606 s`**（vs 用户截图 `18.94 s` 快 `1.79×`）。4 项回归全 HTTP 200 合法 PNG，新鲜日志 0 错误/告警/`NaN`。
- **已部署文件 SHA256**（本地暂存与服务端 `<SERVER_HOME>/ComfyUI-Gaudi` 逐位一致）：
  - `comfy/ldm/modules/hpu_attention.py`: `b1e58538a8924824d267d68dde5dde26b8896c0f2602efe9bca1083e4de380db`
  - `comfy/ldm/krea2/hpu.py`: `bbd01ab98c1d9d38c25ea62da898e059ed6191c168766721e10d73df6a7ff6a1`
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`: `964d32a7eda4224f962afaf8f48c1ac31401749aa05fc7bf9795c672cbd0b333`

### 1.3 上一轮验收交付记录（Krea2 FP8 DiT Phase 0–2 + 上游 v0.49.0 Rebase，提交 `779e9cb7`）

- **状态**：`accepted_committed`（已于 2026-12-20 通过人工验收并提交，未推送；上游 Rebase 基线 `8146e949ca0320c44659694fa0bbc376e7f25ba0` → 产品提交 **`779e9cb7b3d34c6706ade64299462d569b5a2a8b`**，专题详情与消融记录见 [KREA2_DIT.md](optimization/KREA2_DIT.md)）
- **核心改动**：
  - **上游 v0.49.0 Rebase（已提交为干净基线 `8146e949`）**：58 个 HPU 提交 rebase 至 `3c786618`，升级配套依赖，修复 `hpu_gated_delta_test.py`、`KVCacheModel`/`FixedKV.cast`（`llama.py`/`qwen35.py`/`hpu_qwen35.py`）、`hpu_qwen21_prefix_fill_test.py` 及 `wan/vae2_2.py` 非原地 `+`。
  - **Phase 1（E4M3FN 安全缩放与全量逐行动态 FP8，`quant_ops.py` + `ops.py`）**：内容哈希缓存 C/OpenMP AVX2 位运算缩放核（`e4m3_needs_rescale_u8`/`e4m3_halve_u8`，含分块 NumPy `ThreadPoolExecutor` 回退，256 层 `12.5 GB` 仅 `1.067 s`、256 字节 0 误差）；`_TensorCoreFP8LayoutBase.dequantize` 缓存 LUT + `.int()`；全部 `float8_e4m3fn` 层（含 96 个 `full_precision_matrix_mult=true`）迁入 `HPUFP8E4M3Layout`，保留 `COMFY_HPU_KREA2_STRICT_FP_MM=1`、`COMFY_HPU_KREA2_PHASE1_ONLY=1` 与 `COMFY_HPU_DISABLE_KREA2_OPT=1` 回退开关。
  - **Phase 2（缓存 + 两段零图断静态编译 + 原生 4:1 GQA，`krea2/hpu.py` + `krea2/model.py` + `model_base.py`）**：`preprocess_text` + `Krea2.extra_conds`（支持 4D 与 Wan21 5D latent）缓存 `txtfusion+txtmlp` 及 Pairwise RoPE 表（有界 LRU `maxsize=32`）；`run_txtfusion_hpu` 加速文本融合；`_krea2_pre_fp8`/`_krea2_post_fp8`（及 `strict` 变体）两段 `force_static_compile`（`CastBiasWeightContext` 外置、设备侧 FP32 除数 `240.0`、保留 PyTorch SwiGLU+quant SRAM 捆绑、2-block `Event` 限流、`mark_dynamic` 动态 `L`）；原生 4:1 GQA `FusedSDPA`（筛选后默认 `"None"`，支持 `COMFY_HPU_KREA2_SDPA_MODE=fast` 覆盖）。
- **关键实测结果**（证据：[krea2-fp8-baseline-2026-12-20.json](evidence/krea2-fp8-baseline-2026-12-20.json)、[krea2-fp8-phase1-phase2-2026-12-20.json](evidence/krea2-fp8-phase1-phase2-2026-12-20.json)）：
  - **单卡 1MP (`768×1368`, `L=4,932`)**：冷加载 `13.111 → 4.964 s`（`2.64×`）；DiT 8 步热态 **`45.171 → 10.029 (P1) → 3.581 s (P2, 0.448 s/it, 12.61×)`**（`strict_fp_mm` `3.948 s = 11.44×`）；`mme_active` **`2.85% → 67.36%`**（`MME:fp8_gemm_bf16` 占 FP8 下界 `93.2%`），`recipes` `4,277 → 268`；32 端口 AXI BMON（`full_capture=True`）`1.3735 TB/s`（`597.69 GB/步`）；峰值显存 `35.19 → 18.82~21.08 GiB`。
  - **单卡 2MP (`1224×1632`, `L=8,658`)**：DiT 8 步热态 **`55.188 → 19.939 (P1) → 8.361 s (P2, 1.045 s/it, 6.60×)`**，`mme_active = 66.24%`，峰值显存 `59.69 → 43.45 GiB`。
  - **画质与稳定性（请人工重点确认）**：`A1`–`A6` 消融证实 8 步 turbo 模型在零 FP8 提权（`strict_fp_mm`）下亦有 Lyapunov 敏感性（`PSNR=25.238 dB`）；Phase 2 默认 `SDPA=None` `step0 RRMSE = 2.549%`（`cos=0.99966`）、8 步 `PSNR = 22.998 dB (1MP) / 21.886 dB (2MP)`，全组 PNG 目视无伪影。动态 `txtlen`（`128/384/512/804`）零 `recompile_limit` / `batch_as_strided` 告警。
  - **线上 `8189` 端到端与回归**：`krea2-redmix30-last-api.json` 1MP 冷启 `exec = 22.827 s`（基线 `59.23 s`）、3×热态中位 **`exec = 4.124 s` (`wall = 4.293 s`, `11.02×`)**、`/free` 重载 A/A **`MAE = 0.0, prompt_text_match = True`**、2MP 热态 `exec = 9.398 s`（`6.10×`）。四项回归烟雾（`krea2_turbo_fp8_scaled`、`redcraft23INT8INT4FP8_30Krea2`、`qwen21_fp8_pe_mtp`、`moss_sft_bf16`）全部 HTTP 200 通过，新鲜日志 0 推理报错。
- **已部署文件 SHA256**（本地暂存与服务端 `<SERVER_HOME>/ComfyUI-Gaudi` 逐位一致）：
  - `comfy/quant_ops.py`: `33c721e9ed04636bdd74dcc786a924f513e2f848924cc47cf4f72ec46712a235`
  - `comfy/ops.py`: `e23c89c4779e6d379212f586b895fb58ef2006304beaa2cd9048175e51183f96`
  - `comfy/ldm/krea2/hpu.py`: `7e1c852b6e83004e89bc447df0975853c793ca07587d2deb254a4b7ba2af5054`
  - `comfy/ldm/krea2/model.py`: `30fa62b5942b72f3e45e8d1ce9d12f69489dfbd8bbdc618d3fc516b3ead686dc`
  - `comfy/model_base.py`: `292787475bcf562f35d0ed10f8c3dfb879032a0d8118339000ff3bd52b7cfa7a`
  - `tests-unit/comfy_test/hpu_fp8_linear_test.py`: `1dc16d7e591ad39a245b7081706218bedff506aa46ccbf205598ee753844657a`
  - `tests-unit/comfy_test/hpu_krea2_fp8_test.py`: `feedff7ccd39ce13d1d13967849dd275f2996c69d3e463e59dca2989f4eaf454`

### 1.4 上一轮验收交付记录（Qwen3-VL-8B FP8 & BF16 HPU 解码适配，提交 `11dcfcc6`）

- **状态**：`accepted_committed`（已于 2026-12-05 通过人工验收并提交推送；基线 `32d3c526b86d1bacb29c0f33988a62b6a70c6cb4` → 产品提交 `11dcfcc65520e6bb50a791fa98441ee6b27003ae`）
- **核心改动**：
  - **模块化 HPU 编译解码引擎 (`comfy/text_encoders/hpu_qwen3vl.py` + `qwen3vl.py`)**：36 层按 6 层模块化静态编译（7 recipes/tok）、8 步片上批量环（`batch_steps=8`）、步级共享 `attn_mask` + 原生 `FusedSDPA("fp32", False)`、按需连续增长分桶 KV 缓存（`init_slack=512, grow_step=1024, align=256`，动态维 2 零重编译）、克隆 `embeds` 防原地残差污染、完整保留 MRoPE `rope_offset` / `deepstack_embeds` / hooks / LoRA / `COMFY_HPU_DISABLE_QWEN3VL_DECODE=1` 回退。
  - **2 枚新增 + 1 枚扩展 Gaudi2 TPC-C 核（库升至 29 核）**：`qwen3vl_qk_norm_rope.c`（0 spill，融合 Q/K RMSNorm + full-128 split-half RoPE + 查表 + 转置，`-0.37 ms/tok`）、`qwen3vl_sample_step.c`（0 spill，融合 `temp/min_p/top_p/softmax/CDF` 采样 + `pos+1`，配合 `topk` `-0.13 ms/tok`）；扩展 `rmsnorm_quant.c` 支持 `store_norm=2` 纯 BF16 融合残差+RMSNorm（为 BF16 减 `-0.43 ms/tok`）及 `!add_one` 全 FP32 权重乘精度对齐 `F.rms_norm`。
  - **预填充提速 (`comfy/text_encoders/llama.py`)**：`past_len == 0` 即启用 `hpu_bf16_encode`（原生 RoPE + `FusedSDPA`），并在 `Attention`（Q/K/V）与 `MLP`（gate/up）共享一次动态 FP8 输入量化；2,778-tok 预填充降至 `252 ms`（FP8）/ `275 ms`（BF16）。
  - **实测淘汰（未合入）**：自写 TPC 向量 `qwen3vl_gqa_decode_s1/s2` 在 `pos=2778` 陷入 TPC 算力瓶颈（反慢 `+3.6 ms/tok` 于 MME `FusedSDPA`），已按 Playbook 规则删除；`silu_mul_quant` 破坏 Synapse SRAM 捆绑（反慢 `+0.11..+0.19 ms/tok`），在 `hpu_qwen3vl.py` 默认关闭。
- **关键实测结果**（证据：[qwen3vl-decode-audit-2026-12-03.json](evidence/qwen3vl-decode-audit-2026-12-03.json)）：
  - **`qwen3vl_8b_fp8_scaled.safetensors`**（无 MTP 权重）：WF#11 独立解码（`pos=2778, cap=3328`）`3.95 → 169.4 tok/s`（`5.903 ms/tok`，**`42.9×`**；短 prompt `cap=768` 达 **`176.3 tok/s`**，达原生 MME Linear 硬件下界 `5.07 ms` 的 `89.5%`）；自然 WF#11 `TextGenerate` 热态 `56.0 → 1.89 s`（266 tok，`162.0 tok/s`）；**8189 实机热态**整图 `8.06 s`（`TextGenerate` 508 tok **`165.1 tok/s`**、峰值 **`167.7 tok/s`**）；32 端口 AXI BMON `8.672 GB/tok` 读（理论下限 `8.681 GB`、`0.999×`）、`0.013 GB/tok` 写（零溢写）、`1.496 TB/s`；贪婪匹配 `32/32`（且在 step 12 追平 BF16 真值）、teacher-forced `31/31` top-1、KV 增长 `80/80` 精确一致。
  - **`qwen3vl_8b_bf16.safetensors`**：WF#11 独立解码 `5.95 → 122.6 tok/s`（`8.156 ms/tok`，**`20.6×`**；短 prompt 达 **`127.4 tok/s`**，达 MME Linear 硬件下界 `7.12 ms` 的 `90.7%`）；自然 WF#11 `TextGenerate` 热态 `36.0 → 1.99 s`（208 tok，`120.8 tok/s`）；**8189 实机热态**整图 **`6.87 s`**（`TextGenerate` 219 tok **`117.9 tok/s`**、稳态 `121.7 tok/s`）；32 端口 AXI BMON `15.553 GB/tok` 读（理论下限 `15.630 GB`、`0.995×`）、`0.013 GB/tok` 写、持续带宽 **`1.931 TB/s`**（2.45 TB/s 峰值的 **`77.9%`**，MME 占空比 `88.1%`、TPC 仅 `4.4%`）；贪婪匹配 `32/32`、teacher-forced `31/31` top-1（`min_cos=0.9984`）、KV 增长 `80/80` 精确一致。
  - **8189 回归**：标准 `qwen-image21-turbo-api.json` 烟雾 PASS（无回归）。
- **已部署文件 SHA256**（本地暂存与服务端 `<SERVER_HOME>/ComfyUI-Gaudi` 逐位一致）：
  - `comfy/text_encoders/llama.py`: `e9fb79daeeb04662fff4c15386c8887296c62687d2a16f760ffd40092d4f2995`
  - `comfy/text_encoders/qwen3vl.py`: `a6fe6a26aeef2fcb92c4c1c7a34632f83f20e7fbdbd9b18d8c2757ebcf9b25e4`
  - `comfy/text_encoders/hpu_qwen3vl.py`: `c497b943d9cf84280f79b65342de15d696964104489ce6f808ddcb3a302ffb90`
  - `comfy/text_encoders/hpu_qwen35_tpc/__init__.py`: `6055e70f9429138e1e70f8171e18b947243ddd2785eccdf81e1134a6bfa8c86c`
  - `comfy/text_encoders/hpu_qwen35_tpc/params.h`: `61994ed9bb862af04d00903c99da89e4ed5a67b1f04524b71854e305f37faa18`
  - `comfy/text_encoders/hpu_qwen35_tpc/glue.cpp`: `be17190e6265fae26c233cfe199cbf7b56cb63e132051dad2e4c0d8196a3e096`
  - `comfy/text_encoders/hpu_qwen35_tpc/bridge.cpp`: `daf0198ed0716ebb094591ad7f003e165bef6d40b10de2a89cbada20d523b911`
  - `comfy/text_encoders/hpu_qwen35_tpc/rmsnorm_quant.c`: `b71ec757ad7cb624cf579e7c4fc69a98e33d37c11d4a1e6acae5a64560ad2975`
  - `comfy/text_encoders/hpu_qwen35_tpc/qwen3vl_qk_norm_rope.c`: `672f501b9c1238af1521eb52ed8ea54ad70e92fa2123e9d433ca29f1e6dffdbb`
  - `comfy/text_encoders/hpu_qwen35_tpc/qwen3vl_sample_step.c`: `ac3fc60cde0f42e82596233c3dc89ec7e267cae81aaf3f1e5a3d0b3c68ab06be`
  - `scripts/gaudi/build_qwen35_tpc.py`: `4bb381a1ed28378c0fab2b689a2141186c3685c2af9fe975e98ee7fa83ea4bfd`
  - `tests-unit/comfy_test/hpu_qwen3vl_decode_test.py`: `9c99c25ed19f2cdb55a619fb3a3b2f0fb4c2055f9f50a4ce9d014db90765c45f`

### 1.5 上一轮验收交付记录（Qwen-Image 2.1 编辑工作流 P0 + P1，提交 `32d3c526`）

- **状态**：`accepted_committed`（已于 2026-11-29 通过人工验收并提交推送；基线 `0deb7f3eb9ce91a14b81744bbeba36a77f686af7` → 产品提交 `32d3c526b86d1bacb29c0f33988a62b6a70c6cb4`）
- **核心改动**：
  - **P0（文本编码 + Vision）**：`Qwen35VisionModel` HPU BF16 执行、零同步 `fast_pos_embed_interpolate`、CPU 预计算 `lengths`（消除 27× `.tolist()`）、原生 `rotary_pos_embedding` 与 `FusedSDPA`（同时加速 `Qwen3-VL` 与 `Qwen3.5` PE i2i Vision）；`Qwen3VL` 8B LLM HPU BF16 执行、零同步全 1 掩码检测 + 原生 GQA 因果 `FusedSDPA`、连续切片 DeepStack 注入；`TextEncodeQwenImage21` 跨 pos/neg 请求级 Vision 特征复用（`finally` 清理、兼容 `inference_mode`、hook 存在时自动绕过）。
  - **P1（DiT Step-0 prefix fill）**：修复 `prefix_len == N` 时 `_modulated_norm` 重复计算两次 `adaln` 并精简 `_gated_residual`；`block_causal_attention` 对 bool 掩码文本段缓存 BF16 additive mask 走 `FusedSDPA`，对大图像段（`Q >= 4096`）路由至生产 BF16/FP8 RMW SRAM 核；FP8 prefix fill 共享一次 `qwen_res_adaln_quant` 输入量化喂给 Q/K/V。
- **关键实测结果**（证据：[qwen21-edit-p0-p1-audit-2026-11-28.json](evidence/qwen21-edit-p0-p1-audit-2026-11-28.json)）：
  - `TextEncodeQwenImage21`（`qwen3vl_8b_bf16`）：`res=0 (1760²)` 独立热态 `7.496 → 2.121 s`（**`3.53×`**，线上 8189 `7.51 → 2.056 s`，**`3.65×`**）；`res=1024` `1.433 → 0.560 s`（**`2.56×`**，线上 8189 `0.629 s`）；`t2i` `0.366 → 0.294 s`（`1.24×`）；`qwen3vl_8b_fp8_scaled` (`res=1024`) `1.239 → 0.707 s`（`1.75×`）。
  - `Qwen3.5 9B PE i2i` Vision (`1760²`)：`2.461 → 0.963 s`（**`2.56×`**，`cos=0.99242`）。
  - `Qwen-Image 2.1 DiT`（`res=0` 8 步）：BF16 `step0` `2.764 → 1.903 s`（总 `6.12 → 5.260 s`，`PSNR=31.62 dB`，A/A `MAE=0.0`）；FP8 `step0` `1.881 → 1.287 s`（总 `4.084 → 3.496 s`，自然照片 `res=1024` `PSNR=35.12 dB`，A/A `MAE=0.0`）；10 组变化 `prefix_len` 均 `0` 条 `recompile_limit` / `batch_as_strided` 告警。
- **已部署文件 SHA256**（本地暂存与服务端 `<SERVER_HOME>/ComfyUI-Gaudi` 逐位一致）：
  - `comfy/text_encoders/qwen35.py`: `4067e9d131081a42ece5c6495424c7fd7fb5fcb15fc86ed9387599a3011d147e`
  - `comfy/text_encoders/qwen3vl.py`: `e71cc10a13477997d579da0cea141f17f2f5bb982562d3bc9ed3f2e4d30258c2`
  - `comfy/text_encoders/llama.py`: `fa668b9238cc68f4caee4b88f2bd54e2271bd2aae42fbc9b3cf356f12623d113`
  - `comfy_extras/nodes_qwen.py`: `77d1b567f48da9a66f83b8bf6ec3dc01442975545ad39e7b0d3a3ddd1c6e9d0e`
  - `comfy/ldm/qwen_image21/model.py`: `9bb586ae04358f7eba36f62e84800a8383d9901f1af189f35aaa1afd82986486`
  - `comfy/ldm/qwen_image21/hpu.py`: `fdf7657341333c91828c2e2b99635626c09925a70a16f53430e760172933f575`
  - `tests-unit/comfy_test/hpu_qwen_vision_clip_test.py`: `bf9d76f49ce3a445f6cab11076634cf90cbabb823dc6ea3c95ad4bfbe4d1efab`
  - `tests-unit/comfy_test/hpu_qwen21_prefix_fill_test.py`: `a9a2f08e1a35de0846962b6703fb66a491db5e01349326685d67d72940825fc8`

---

## 2. 已验收优化里程碑总表

按时间顺序记录已合入 `ComfyUI-Gaudi` 并通过实机验收的关键版本（各专题详情见下表链接）：

| 日期 | 产品提交 | 优化主题 | 核心改动 | 关键收益与质量结果 | 专题 |
|---|---|---|---|---|---|
| 11-05..07 | `8326476f` / `fc1c891f` / `6db162dd` / `21e98390` | HPU 接入与正确性修复 | 设备探测/内存管理、E4M3 256 值解码表、VAE 非原地残差、MOSS 组合与 Flux2 VAE 复用 | 打通 Krea2 / Qwen2.1 / MOSS 全流程，消除 E4M3 NaN 与 VAE 纹理损坏 | [ADAPTATION](ADAPTATION.md) |
| 11-08..10 | `0690d18f` / `0139b1da` / `60da4e33` / `d49bdd14` / `3fec1143` | 文本去 fallback 与区域编译 | `lm_head` 走层入口、int32 gather、GDN/MLP/KV attention 区域编译、prefill 2 的幂分桶 | MOSS 文本由 97 s 压至 ~5 s 级；修复 KV 同 storage 写丢失 | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| 11-09..11 | `05d2a0a5` / `b1163be0` / `1412e1f7` / `700bdb6d` / `a8f42df2` | MOSS BF16 DiT & GDN 并行 | 两段静态编译、条件预计算、native norm + BLOCKWISE RoPE、单 head attention、FP32 并行 GDN + 8 行扩区 | MOSS BF16 1024² DiT `37.92 → 14.13 s`（缓存整图 `14.39 s`）；独立固定 MTP 文本 `7.48 → 4.87 s` | [MOSS_DIT](optimization/MOSS_DIT.md) |
| 11-11..13 | `2227f7d3` / `148b252a` / `f67e7f3f` / `0995638a` / `69fe4a54` / `ef16c195` / `34e2649e` | MOSS FP8 全栈与长图修复 | 原生 `fp8_gemm_v2`（224 安全范围）、FP8 文本（省 7.5 GiB）、混合 BF16 QK+FP8 AV、移除 8192 上限、1536 行分批、短步 `addcmul` RoPE | MOSS FP8 1024² DiT `205.8 → 10.21 s`（完整 `15.90 s`）；1088×1936 整图 `35.75 → 28.89 s` | [MOSS_DIT](optimization/MOSS_DIT.md) |
| 11-13..15 | `9f2ff96e` / `17b4b231` / `ed9552e5` / `dfca7cd6` / `92d15ff7` | Qwen2.1 BF16 首版与单步执行 | FFN/无 mask attn 编译、原生 RoPE、单 token 直接 GDN+SDPA+整步编译（`dfca7cd6` 8 组人工 A/B 全一致） | 1.2MP DiT `8.09 → 4.01 s`；2MP BF16 PE `41.69 → 25.18 s`（`42.8 → 70.8 tok/s`），HBM 峰值占比 `32.7 → 47.7%` | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| 11-14 | *（阴性终止）* | 原生 INT8 MME 能力验证 | 反汇编 HAL `getSupportedMmeTypes() = 0x7906` + 9 组 Synapse INT8 GEMM 建图全败 | 确认 Gaudi2 无原生 INT8 MME，按用户条件永久终止通用 INT8 开发 | [TEXT_PRECISION](optimization/TEXT_PRECISION.md) |
| 11-15..16 | `07fedda3` | Qwen2.1 FP8 转换与初版达标 | DiT(192L)/PE(201L) 本地 FP8 转换、`--from-int8-convrot` FP32 直转、FP8 PE 整步 + DiT FFN 编译 | 无缓存 warm `71.51 → 23.94 s`（优于同轮 BF16 `25.53 s`），省 20 GiB 显存 | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| 11-16..17 | `a5308be1` | Qwen PE 提速与 55s 冷编译修复 | 4-token 回读、专用原生 RoPE + 紧凑频率表、KV 容量 `mark_dynamic` + `contiguous_format` RoPE | 1909-tok 整图 `44.37 → 36.59 s`；编辑换容量首个 decode `53 s → 0.6 s`，0 别名告警 | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| 11-17..18 | `22e3972a` / `0818699b` / `26a170f9` | Qwen FP8 DiT D1 + D2 方案 A/B | D1 K 中心化+128 对齐拆分 fast SDPA；D2 方案 A 16 MiB RMW SRAM（与 D1 逐位一致）；方案 B 共享 QKV 量化+设备除数+2 窗口限流 | 2MP 固定 caption DiT `15.24 → 11.00 → 10.39 → 8.91 s`；负向 HBM `1.386 → 0.492 TB`，峰值 `40.4 → 35.3 GiB`，20 组图 `MAE=0` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| 11-19 | `96a337d5` → `ca0d82e0` | Qwen PE+MTP M2 & M3 13 核 | 独立 FP8+MTP 权重、6 模块编译、13 核 TPC-C（4×16 打包 GDN）+ 纯 `int32` 8 步片上批量环、`init-hpu.sh` 分离 | 4096 PE `20.92 → 14.43 → 5.97 s`（`237–280 tok/s`，`3.51×`，同 shape 下界 `83.4%`）；8189 整图 `32.19 → 17.14 s` | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| 11-20 | `1b096a20` / `33cf2d55` | 上游 v0.46.0 Rebase 与 Manager 修复 | 45 提交 rebase 至 v0.46.0、新增 3 行 `uv.toml` + `UV_CONFIG_FILE`、默认启用 `--enable-manager` | 防止 ComfyUI-Manager `uv` 覆盖 Habana PyTorch，`os.execv` 重启正常，自定义节点恢复 | [RUNTIME](optimization/RUNTIME.md) |
| 11-22..23 | `f0a3235c` → `05ec0344` → `0050e880` | MOSS FP8 DiT 三轮深度优化 | 128 对齐 RMW 1B → 0 Graph Breaks → 6 枚 MOSS TPC 核（Chebyshev SiTU/`expmax`/16× 批量除）+ 单 `rmw_s`/4 槽 `psec` + RMW `_InflightTracker` 根治 UAF NaN | 1088×1936 15 步 DiT `17.18 → 13.45 → 11.55 → 10.95 s`（8189 `18.83 → 12.33 s`），MME 活跃 `60→76.7%`，47/47 零 NaN，显存 `-79%` | [MOSS_DIT](optimization/MOSS_DIT.md) |
| 11-23 | `f4746b31` | Qwen2.1 BF16 DiT 多分辨率优化 | 0-VLM 原地 RMW `qwen_expmax_bf16` (`sym4`) + 多块 K Flash-RMW + 3 段 BF16 块级融合 | 2/3/4MP 8 步 DiT `16.83/33.88/54.02 → 10.46/18.86/28.16 s`（`1.61–1.92×`，5MP `41.12 s`），4MP 显存 `-60.5 GiB` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| 11-25..26 | `72ff96aa` | Wan 2.2 VAE TPC-C & T2I PE 升级 | 2 枚 0-VLM VAE TPC 核 + 零 8D 置换重写 + BF16 工作流 PE 切 FP8+MTP | 2MP/4MP VAE `1,098/2,189 → 415.6/892.2 ms`（`2.64×/2.45×`），FP32 PSNR `55.15→57.63 dB`；8189 BF16 整图 `17.56→14.77 s`（显存 `-7.3 GiB`） | [VAE_WAN22](optimization/VAE_WAN22.md) |
| 11-26 | `6c980e93` → `72eef976` | Qwen2.1 FP8 DiT Phase-2 & Phase-3 | 5 枚 0-spill FP8 DiT TPC 核 + 多块 K FP8 `P×V` RMW SRAM；P3 以 0-LUT 解锁 27 KiB VLM（`k_pad≤14336`）+ 直接 `u8` FP8 编码/精确求和 + `256` 对齐（3MP 1 块 / 5MP 2 块） | 2/3/4/5MP 8 步 DiT 降至 **`6.59/11.36/17.47/26.01 s`**（较原 FP8 `1.36–1.71×`，较 BF16 `1.58–1.66×`），2MP MME `>50%`，3/4MP MME 活跃 `87%`，PSNR 反升 `29.27→30.53 dB` | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| 11-28..29 | `0deb7f3e` → `32d3c526` | Qwen2.1 编辑流 P0 + P1（Vision/CLIP/Prefix Fill） | `Qwen35VisionModel` BF16+零同步插值+原生 RoPE+`FusedSDPA`；`Qwen3VL` LLM BF16+零掩码原生 GQA 因果 `FusedSDPA`+切片 DeepStack；`TextEncodeQwenImage21` 跨 pos/neg Vision 复用；DiT Step-0 去重 `adaln`+文本段 `FusedSDPA`+图像段 BF16/FP8 RMW SRAM+FP8 QKV 共享量化 | 8189 `TextEncodeQwenImage21` `res=0` `7.51→2.06 s`（`3.65×`）、`res=1024` `0.63 s`（`11.9×`）；PE i2i Vision `2.46→0.96 s`（`2.56×`）；BF16/FP8 DiT `res=0` Step-0 `2.76→1.90 s` / `1.88→1.29 s`（A/A `MAE=0`，10 组动态 `prefix_len` 0 告警） | [QWEN21_DIT](optimization/QWEN21_DIT.md) |
| 12-03..05 | `32d3c526` → **`11dcfcc6`** | Qwen3-VL-8B FP8 & BF16 HPU 解码适配 | 6 层模块化静态编译 + 8 步片上批量环 + 按需连续增长分桶 KV + 步级共享 `attn_mask` + `FusedSDPA("fp32")`；新增 2 核 TPC-C（`qwen3vl_qk_norm_rope`、`qwen3vl_sample_step`）与 `rmsnorm_quant` `store_norm=2` 纯 BF16 路径（库升至 29 核）；`llama.py` 预填充 `past_len==0` 走原生 RoPE/`FusedSDPA` 与共享 FP8 量化 | WF#11 FP8 解码 `3.95→169.4 tok/s`（**`42.9×`**，短 prompt `176.3`，8189 整图 `8.06 s`）；BF16 `5.95→122.6 tok/s`（**`20.6×`**，短 prompt `127.4`，`1.931 TB/s` 占峰值 `77.9%`，8189 整图 `6.87 s`）；BMON 零溢写、贪婪 `32/32` 精确一致 | [TEXT_DECODE_MTP](optimization/TEXT_DECODE_MTP.md) |
| 12-20 | `8146e949` → **`779e9cb7`** | Krea2 FP8 DiT Phase 0–2 + 上游 v0.49.0 Rebase | 58 提交 rebase 至 `v0.49.0`；C/OpenMP AVX2 E4M3FN 位运算缩放核 + 缓存 LUT `.int()`；96 层 `full_precision_mm=true` 迁入逐行动态 FP8；`preprocess_text`/`extra_conds`（兼容 5D Wan21 latent）缓存 + Pairwise RoPE + 两段零图断静态编译 + 原生 4:1 GQA `FusedSDPA("None")` | 1MP 冷加载 `13.11→4.96 s`；DiT 8 步热态 `45.17→3.58 s`（**`12.61×`**，`mme_active 2.85→67.36%`，BMON `1.3735 TB/s`）；2MP `55.19→8.36 s`（`6.60×`）；8189 1MP 热态 `45.43→4.12 s`（**`11.02×`**，`/free` `MAE=0`）；675 单测 0 失败 | [KREA2_DIT](optimization/KREA2_DIT.md) |
| 12-20 | `779e9cb7` → **`fdcb24fb`** | Krea2 FP8 DiT Phase 3（原生 4:1 GQA RMW SRAM Attention） | `launch_rmw_plan` 支持 `gqa_ratio` 零 KV 复制共享 12 KV 头（复用 27 KiB 0-LUT `qwen_expmax_fp8`，单 `rmw_s ≤ 16 MiB` + 4 槽 `p_secs` + `_InflightTracker(2)`）；9 段零图断编译区 + `COMFY_HPU_KREA2_DISABLE_RMW_ATTN=1`；基于 `_tensor_version_key`（兼容 inference tensor）的 `_RMW_MAX_QKNORM_PROD=12.0` 自动将极端 `b=0/26` 回退 `FusedSDPA("None")`，26/28 层走 RMW FP8 SRAM | 1MP DiT 热态 `3.58→` **`2.60 s`**（**`17.36×` vs P0**，`mme_active 74.03%`，总写 `-54.3%`，`PSNR 25.925 dB`）；2MP 3:4 **`5.23 s`**（**`10.55×`** 破 10×，`mme_active 79.15%`，BMON `1.4089 TB/s`）；3MP **`9.23 s`**（`1.82×`，显存 `-30.6 GiB`，`mme_active 81.66%`）；8189 1MP **`3.16 s`**（`14.36×`，`/free` `MAE=0`）；649 单测 0 失败 | [KREA2_DIT](optimization/KREA2_DIT.md) |
| 12-20 | `fdcb24fb` → **`b0f042ad`** | Krea2 FP8 DiT Phase 4（4 枚定制 TPC-C 内核 + 跨块残差链） | 新增 `krea2_res_adaln_quant`（48 KiB 0-LUT VLM，跨块延迟残差）、`krea2_gqa_qk_rope_fp8`（0 B VLM 行优先 + LUT `rsqrt_f32`）、`krea2_gqa_v_quant_fp8`（0 B VLM，位精确直写 `all_lanes`）、`krea2_hnd_gate_quant_fp8`（15 KiB 小 VLM + `tanh_bf16` + 8 行向量化）；淘汰反慢的 `krea2_expmax_f32_fp8`；7 段零图断编译区（库升至 33 核） | 1MP DiT 热态 `2.60→` **`2.36 s`**（**`19.17×` vs P0**，`mme_active 82.92%`，`recipes 207`，`PSNR 26.961 dB`）；2MP 3:4 **`4.81 s`**（**`11.47×`**，`mme_active 87.92%`）；3MP **`8.64 s`**（`mme_active 87.95%`）；8189 1MP/2MP/3MP **`2.93 / 5.85 / 10.00 s`**（`/free` `MAE=0`）；641 单测 0 失败 | [KREA2_DIT](optimization/KREA2_DIT.md) |
| 12-20 | `b0f042ad` → **`71e27578`** → **`c800dc8a`** | Docker 镜像与 `docker-compose` 部署（`v0.49.0`）及宿主机 `hl-smi` 修复 | 对齐 `vllm-gaudi` 新增 `Dockerfile.gaudi2`、`docker-compose.yml`、`Makefile`、`.dockerignore`、`docker-entrypoint.sh`（预编 33 核 TPC-C、`--without-pip` 持久化薄 venv + 动态排除 143 基础包 `uv` 同步）；修复隔离 `/dev/shm` 导致宿主机 `hl-smi` 回退 100%：`ipc: host` + 非 root `1000:1000` + `HABANA_LOGS` 重定向（清预置 root 日志）；打标 `:v0.49.0` / `:v0.49.0-gaudi2-1.24.2` / `:latest`（`c03ad953efa0`，已推暂存仓与 Docker Hub） | 5 自定义节点 0 失败；Krea2 1MP/2MP 热态 **`exec=3.01 / 6.17 s`**；MOSS SFT 25 步 `37.36 s`；宿主机 `hl-smi` 实显 **`19338 / 98304 MiB (19%)`** + PID `609938`（`18570 MiB`）；`/dev/shm/mem_usage_accel1` 与 PNG 均为 `1000:1000` | [ENVIRONMENT](ENVIRONMENT.md) |

---

## 3. 剩余高杠杆优化方向与边界

经过上述优化，核心主干 Linear（BF16 达 `96.5%`、FP8 达 `92–99%`）与 MME 引擎占空比（DiT `77–87%`、VAE `61%`）已逼近当前公开 Synapse/PyTorch 栈的硬件物理边界。后续有价值的投入方向如下：

| 优先级 | 方向 | 现状与剩余空间 | 约束与准入条件 |
|---|---|---|---|
| **P1** | **PE+MTP M4：Draft 高频词表 Shortlist** | M3 每轮 2 步 draft 仅全词表 `lm_head`（`248,320×4096 = 1.02 GB × 2`）占 draft 流量 `65%`（`0.863 ms`）；引入 32K–64K Shortlist 不改变目标验证分布，预计可把 PE 推向 `~300+ tok/s`（`~7.8 ms/verify`） | 需实测接受率保持 `≥95%`，不牺牲目标分布与端到端质量；此前用户指令在 M3 收口，待新需求启动 |
| **P2** | **PNG 保存消除 CPU 空档** | `Qwen3-VL` CLIP 与 Vision 编码已于 11-28 P0 迁移至 HPU BF16 + 原生 GQA `FusedSDPA`（T2I `0.366→0.294 s`，编辑 `7.51→2.06 s / 0.63 s`）；剩余 `SaveImageAdvanced` 纯 CPU 压缩（`0.41–0.88 s`）期间 HPU 闲置 | 若需进一步压缩端到端体感，可异步化 PNG 编码或切 WebP/低压缩等级 |
| **P3** | **DiT Attention `d=128` 窄头维底层突破** | 当前 Qwen FP8 Phase-3 MME 活跃已达 `78–87%`，但 Attention MME 活跃期效率受限于 `d=128` 窄维（`37–40%`）与 `16 MiB` RMW 上限导致 FP8 `P` 经 4 槽 `p_secs` 走 HBM | 纯公开 Synapse/TPC 路线基本见顶；进一步压缩需评估私有 SCAL/QMAN 零同步流水（风险高，需严格避免 `gates.cpu()` 同步退化） |
| **P4** | **未覆盖场景扩展验收** | 已验范围集中于 batch=1 文生图（512²–5MP）；`batch > 1`、多卡、编辑/控制 LoRA、SLG、视频 `T>1` 完整流程、其它自定义节点/VAE 需独立验证 | 复用现有门控和回归框架，确保不影响单卡热态性能 |

---

## 4. 失败/撤回候选何时值得重测

避免重复踩坑，仅当下方**重启条件**满足时才值得重新实验：

| 历史失败/撤回路径 | 实测否决原因 | 重启条件 |
|---|---|---|
| **通用原生 INT8 MME / W4A8** | HAL `getSupportedMmeTypes() = 0x7906` 无 INT8 位，Synapse 9/9 INT8 GEMM 建图失败，`_int_mm` CPU fallback | **已永久放弃**（除非更换支持原生 INT8 MME 的硬件/新架构） |
| **全 FP8 `QK^T`（`d=128`）** | MOSS 实测与 BF16 `QK^T` 同速（`3.203` vs `3.204 ms/L`），且 42 层 RRMSE 恶化至 `9.99%`（早期高达 `18.5–48.1%`） | 仅当 `head_dim ≥ 256` 且具备新精度校准方案时重测 |
| **16 MiB RMW 内同时驻留 `S+P` / 2 个 RMW Section** | 同塞 `S+P` 迫使 `tile` 缩至 `192–288` 反而慢 `+15–50 ms`；双 RMW Section 插入全卡屏障（`4.3 → 7.5 ms/L`） | 仅当新芯片/新 Synapse 放宽 `DEVICE_ATTRIBUTE_MAX_RMW_SIZE > 16 MiB` 且解除跨 Section 屏障 |
| **自写 TPC 替换已被 Synapse SRAM 捆绑的 PyTorch 算子** | `qwen_swiglu_quant` / `silu_deq_24k`、`moss_adaln_quant`、`hnd_merge2` 独立微基准更快，但在编译图中破坏 Synapse MME↔TPC SRAM 捆绑导致 400–800 MB 溢写 HBM、整层反慢 `+8..+45 ms` | 仅当编译器改变捆绑策略，且以**完整编译态子图**（非孤立 eager 微基准）实测净收益 |
| **跨 Attention+FFN 整 Block 大图静态编译** | Qwen D2 首轮整 block 编译导致 `MaxInUse` 暴涨 `+11.31 GiB`、蓝衣变体 MAE `7.334`、触发 `recompile_limit`（已撤回） | 必须配套显存峰值重置验证与分段限流（参考 D2 方案 B `max_inflight=2`） |
| **FP8 小 M 权重拼接（`gate_up`/`qkvz`/`qkv`）** | M0 微基准 `attn_qkv_merged` 慢 37%、`mlp_merged` 引入 `2.2%` 误差；动态行尺度 + per-channel 权尺度触发 `synStatus 26` | 仅当 `fp8_gemm_v2` 完整支持动态行×逐通道 scale 且 M0 微基准先证净收益 |
| **32 层单片 MTP 编译 / 2–8 步静态展开 / Lazy HPUGraph** | 32 层单片 MTP 调度退化（`34.4 ms` / 编译 `74 s`）；4–8 步展开冷编译 `155–1381 s`；Lazy HPUGraph 热态弱于模块化 eager + 8 步片上批量环 | 新版 Habana 编译器消除大图退化或支持 eager 原生 Graph 时重测 |
| **粗粒度 KV 分桶切片（`256/512/1024`）** | `c.key[:, :, :vcap]` 非连续拷贝叠加冷编译，M3 实测单 verify 反慢 `+0.75 ms` | 仅当内核原生支持带步长/动态有效长度零拷贝读取且无精度退化 |
| **`krea2_expmax_f32_fp8`（0-VLM FP32-score RMW）** | Krea2 `b=0/26` 切至 FP32 scores 迫使 `tile` 减半（`768→408` @ 1MP、`480→240` @ 2MP），双遍读 SRAM 反慢 **`+32.1 / +93.7 ms/step`** | 仅当 `DEVICE_ATTRIBUTE_MAX_RMW_SIZE > 16 MiB` 或支持更大 VLM 单遍 FP32 归约时重测 |
| **直接 SCAL/QMAN 注意力流水** | 原型核心 `6.63 ms`，但 `gates.cpu()` + 双重 `synchronize()` 击碎异步流水且静态 staging 拷贝拖慢整图至 `11.6–14.0 s` | 仅当消除全部 CPU 同步判定、实现零拷贝动态基地址绑定后重测 |
| **`pv256`（V 补 128 列 1 算 `P@1`）与 `tanh_bf16`** | `pv256` 使 V/O HBM 流量翻倍三子图全变慢；`tanh_bf16` 使 VAE PSNR 暴跌 `-15.0 dB` | 不建议重测 |
