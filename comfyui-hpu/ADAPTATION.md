# HPU 后端接入与模型正确性修复

本文汇总 ComfyUI 在 Gaudi2 HPU 上的基础接入与各类正确性/兼容性修复经验。性能优化专题从 [README](README.md) 进入，运行故障与环境运维见 [RUNTIME](optimization/RUNTIME.md)。

---

## 1. HPU 后端接入基础

- 初始接入（`8326476f`）：补齐 HPU 设备探测、内存管理、同步、cache、BF16 策略以及 CUDA 专用 offload/pinned-memory 路径门控；通过 BF16 matmul、Comfy attention、ModelPatcher 加载/卸载与 HTTP 接口验证。
- 上游同步（`1b096a20`）：将 45 个 Gaudi2 适配提交完整 rebase 至上游 ComfyUI `v0.46.0`（`995456d0`），适配 DirectML 移除、greedy penalty 重构与 `Qwen35ClipModel` tokenizer 嵌入；后续 `33cf2d55` 移除 `--disable-all-custom-nodes`、启用 `--enable-manager` 并以 `uv.toml` 防止 `uv` 覆盖厂商 PyTorch。
- Diffusers 独立验证：早期 Qwen-Image 2.1 在原版 Diffusers 中因 HPU 不支持复数张量（`view_as_complex`）报错，实数域 `cos/sin` 等价旋转补丁保留于 [Qwen-Image-2.1-Turbo/README.md](../Qwen-Image-2.1-Turbo/README.md)。

---

## 2. 已修复的设备数值与算子正确性问题

| 影响范围 | 故障现象 | 根因与产品修复（提交） | 验证结果 |
|---|---|---|---|
| **Krea2 / 跨平台 E4M3 文件读取** | history 成功但出图异常，Qwen3-VL 第 0 层 `q_proj` 首次出现 `inf`/`nan` | Gaudi2 直接将 E4M3FN 高编码（240–448）转浮点会产生 `inf`/`nan`；HPU 解量化改用完整 256 值 CPU 语义解码表，原生 FP8 计算按 224 安全范围重缩放（`fc1c891f`、`2227f7d3`） | 10 项全编码回归与 CPU 逐值一致；512²/1024² 及重载正常出图 |
| **Wan 2.2 / Qwen2.1 VAE 解码** | 512²/1024² 返回 success 但出现严重纹理损坏；同 latent 交 CPU FP32 正常 | HPU `Conv2d` 带 4D `WHCN` 布局 metadata 的张量在 `strip_apply` 执行原地残差加损坏数值（4/64 通道最大绝对差 48/993，`contiguous()`/`copy_` 均无效）；改非原地 `out + residual`（`6db162dd`），后续 TPC 包装器以 3D `reshape().view()` 剥离布局元数据（`72ff96aa`） | 14+15 项回归通过，HPU BF16 对 CPU FP32 `PSNR = 54.49 → 57.63 dB` |
| **Qwen3.5 `lm_head` CPU fallback** | 普通生成与 MTP verify 每步产生大量 CPU fallback | 输出头直接调用 `F.linear` 绕过量化层策略；改为经 `lm_head` 层自身调用（`0690d18f`） | 短生成 `10.19 → 4.47 s` 且 token 一致，fallback 清零 |
| **Qwen3.5 采样 `int64` gather** | 官方 Auto 扩写触发 `GLUE_INCOMPATIBLE_DATA_TYPE` | HPU `gather` 索引不支持 `int64`；仅在 `gather` 前临时转 `int32`、之后恢复 `long`（`0139b1da`） | 覆盖高词表编号及 `top_k=0/1/64`，26 项回归通过 |
| **Qwen2.1 `presence_penalty` bool mask** | 官方增强器 `presence_penalty=1.5` 报 bool scalar `index_fill_` schema 错误 | Habana 1.24.2 `index_fill_` 不接受 bool 标量；改用整数 `1` 填充（`0c764d59`） | 覆盖普通生成与 MTP 路径，初始与后续重复 token 均正确屏蔽 |
| **Qwen3.5 KV 同 storage 写丢失** | MTP 分支回滚后缓存值异常（最大差 `4.09375`），关编译仍复现 | HPU 同 storage `cache[:, :, dst] = cache[:, :, src]` 在多次 offset 更新后静默丢写；HPU 源行先 `clone()`（`3fec1143`） | 完整分支 commit/rollback 与重载一致 |
| **Qwen3.5 采样掩码重叠 `copy_`** | MTP 树验证采样出现静默丢位 | Habana 1.24.2 布尔掩码重叠 `copy_` 缺陷；改非重叠更新（`96a337d5`） | 32 项 MTP 回归通过 |
| **MOSS 模型组合** | — | 验证 SFT BF16 / Moody FP8 + Qwen3.5 9B + 复用 Flux2 VAE（251 张量核对一致）（`21e98390`） | GDN 17/65/128 对 CPU 最大差 `≤0.00098`，VAE roundtrip 与 512²/1024²/2MP 正常 |

---

## 3. 正确性排查经验

- **逐层隔离胜过仅看 finite**：`history=success` 与输出全 finite 均不能排除布局损坏或高编码溢出；出现异常图像时，优先将同 latent 交由 CPU FP32 VAE 解码（立即区分 DiT vs VAE），再逐层定位首个数值偏离点。
- **验证边界**：当前端到端验收覆盖 Krea2、Qwen-Image 2.1 Turbo（BF16/FP8，512²–5MP）与 MOSS（SFT BF16 / Moody FP8 V4.1 & V5.5）的 batch=1 文生图；编辑/控制 LoRA、SLG、多卡、多 batch、视频 `T>1` 完整流程与其它自定义节点在启用新优化前需独立验证。
