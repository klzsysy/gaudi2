# 文本权重格式、FP8 量化与原生 INT8 MME 能力核验

本文汇总 Qwen3.5 9B 文本编码器/Prompt Enhancer（PE）在 Gaudi2 上的权重格式实测对比、FP8 转换路线、小 `M` 矩阵带宽微基准，以及原生 INT8 MME 能力阴性验证结论。转换命令见 [ENVIRONMENT](../ENVIRONMENT.md)，解码执行与 MTP 优化见 [TEXT_DECODE_MTP](TEXT_DECODE_MTP.md)。

---

## 1. 文本权重格式与实际计算行为对比

Qwen3.5-9B 主干包含 32 层（24 GDN + 8 Full Attention）、201 个语言 Linear（含 `lm_head [248320, 4096]`）；带 MTP 头时额外包含 15 个 `mtp.*` 张量（8 个 Linear + 7 个 norm）。

| 格式与典型文件（PE T2I） | 文件大小 | 主干权重读量/步 | 实际计算路径 | 实测速度特征 | 适用定位 |
|---|---:|---:|---|---|---|
| **INT8 ConvRot（原文件）** | `9.47 GB` | 临时反量化 | `full_precision_mm=True`：每步调用 `weight.dequantize()` + Hadamard 逆旋转 → BF16 `F.linear`，且跳过短步 MLP/Attn 编译 | 仅 **`~7.2 tok/s`**（单图 737 tok 耗时 102 s） | 仅作转换源与对照，不推荐直接运行 |
| **BF16 本地解码（无 MTP）** | `18.82 GB` | `15.87 GB` | 预解码 310 组权重常驻 BF16，命中全步编译 | `42 → 71–84 tok/s` | 仅在强要求纯 BF16 文本时使用 |
| **FP8（BF16 中间 / FP32 直转）** | `10.89 GB` | `7.93 GB` | 201 个语言 Linear 转 E4M3（安全范围 224），逐行动态激活量化 + `fp8_gemm_v2`；embedding/vision/GDN 门控/conv/norm 保留源精度 | 单步 `~70–105 tok/s`，峰值显存比 BF16 省 **`~7.5–20 GiB`** | 轻量无 MTP 基线 |
| **FP8 + 量化 MTP（推荐）** | **`11.13 GB`** | `7.93 GB` + MTP `0.243 GB` | 209 个 FP8 Linear（主干 201 + 嫁接 8 个 FP8 MTP Linear）；FP8 MTP 比 BF16 MTP (`0.487 GB`) 快 `5.7%` 且省 `226 MiB` | M3 达 **`237–280 tok/s`**（每接受 token 仅 **`4.72 GB`**） | **当前推荐生产格式** |
| **W4A8 GPTQ（参考文件）** | `7.34 GB` | — | `asym_w4a8_int8` + group16 + ConvRot256；eager 先解 4-bit 再走 INT8/BF16 解量化，原生 INT8 fallback | 无可用 HPU 原生加速路径 | 未接入 |

### FP8 转换路线与精度对比
1. **FP32 直转优于 BF16 中间路径**（`scripts/gaudi/convert_qwen35_fp8.py --from-int8-convrot`）：直接将 INT8 ConvRot 反量化到 FP32 再量化 E4M3（安全范围 224），相比先解 BF16 再转 FP8，**201 / 201 层全量改善**，全量 `7,929,331,712` 个 FP8 参数对 FP32 参考 RRMSE 从 `2.65482%` 降至 **`2.64975%`**（相对降 `0.191%`，1.64% 编码变化），559 个保护张量逐元素一致。
2. **早期接入教训**：
   - 转换若误处理 167 个一维 norm 权重会触发 HPU `add_stub` 错误，必须排除 norm/embedding/门控/卷积层。
   - 初次接入 FP8 文本曾耗时 `740.7 s`，根因是 `CLIPLoader` 的 force-cast 阻断原生 FP8，修复权重计算入口并保留请求输出 dtype 后恢复正常（MOSS 固定 298-token 1033 行 logits 对 BF16：`top-1 = 974/1033`、平均 KL `0.0119`、RRMSE `6.72%`，峰值降 `7.51 GiB`）。

---

## 2. 小 `M` FP8 矩阵真实形状带宽微基准（M0 定标）

权重轮换集合均大于 48 MB SRAM（避免片上缓存假象），测试 `M = 1 / 4 / 8` 真实 Qwen3.5-9B 形状：

| 算子组（权重轮换总量） | 变体 | `M=1` TB/s (占比) | `M=4` TB/s (占比) | `M=8` TB/s (占比) | 数值 RRMSE | 结论 |
|---|---|---:|---:|---:|---:|---|
| 4L MLP (`604 MB`) | `mlp_sep`（独立量化） | `1.713` (`69.9%`) | `1.667` (`68.0%`) | `1.835` (`74.9%`) | `0.0` | 基线 |
| 4L MLP (`604 MB`) | **`mlp_shared`（共享激活量化）** | `1.702` (`69.5%`) | `1.692` (`69.1%`) | **`1.850` (`75.5%`)** | **`0.0`** | **采纳：零误差且最快** |
| 4L MLP (`604 MB`) | `mlp_merged`（权重拼接） | `1.666` (`68.0%`) | `1.676` (`68.4%`) | `1.804` (`73.6%`) | `0.0221` | **放弃：更慢且增 2.2% 误差** |
| 6L GDN in (`302 MB`) | **`gdn_qkvz_sep`** | `1.508` (`61.5%`) | `1.510` (`61.6%`) | **`1.799` (`73.4%`)** | `0.0` | **采纳共享量化 + 独立权重** |
| 6L GDN in (`302 MB`) | `gdn_qkvz_merged` | `1.181` (`48.2%`) | `1.031` (`42.1%`) | `1.870` (`76.3%`) | `0.0` | `M=1/4/16` 大幅退化，放弃 |
| 6L Attn QKV (`252 MB`) | **`attn_qkv_sep`** | `1.072` (`43.8%`) | `1.263` (`51.6%`) | **`1.464` (`59.8%`)** | `0.0` | **采纳共享量化 + 独立权重** |
| 6L Attn QKV (`252 MB`) | `attn_qkv_merged` | `0.907` (`37.0%`) | `0.740` (`30.2%`) | `0.926` (`37.8%`) | `0.0` | **放弃：全尺寸慢 37%** |
| `lm_head` (`1017 MB`) | `fp8` | `2.145` (`87.5%`) | `2.150` (`87.8%`) | **`2.141` (`87.4%`)** | `0.0` | 已超 80% 理论带宽峰值 |

- **关键结论**：① 按 `M=8` 加权，主干 201 个 FP8 Linear（`7.929 GB`）可持续下界为 **`4.303 ms`（`1.843 TB/s` = 75.2% 峰值）**；② 实测动态行 scale 配合 per-channel 拼接权重 scale 在 Synapse 触发 **`synStatus 26`**，而独立权重在 MME 上已并发重叠达到 `91–93%` 突发带宽，故**文本 FP8 仅共享激活量化、不拼接 FP8 权重**（仅合并 BF16 `in_proj_a + in_proj_b`）；③ K 维填充 `16..512` 均低于原带宽（`1.529 TB/s`），放弃。

---

## 原生 INT8 MME 能力阴性验证（已终止）

2026-11-14 针对用户“仅在具备原生 INT8 MME 能力时才推进通用 INT8 开发”的硬性条件，完成硬件 HAL 与直接 Synapse SDK 两级验证，结论为**明确阴性，通用 INT8 开发已永久停止并放弃**：

1. **反汇编已安装厂商库 `/usr/lib/habanalabs/libSynapse.so`**（Synapse 1.24.2，commit `79e284b`、MME `e90bf0c`、SCAL `d93c3e2`，SHA256 `b2cc6936...`）：
   - `Gaudi2HalReader::getSupportedTypes()` 返回 `0x7f3f`（含 INT8，用于 TPC 整数运算）；
   - **`Gaudi2HalReader::getSupportedMmeTypes()` 返回 `0x7906`**（仅含 BF16/FP32/FP16/TF32/HB_FLOAT/FP8_143/FP8_152，**INT8/UINT8/INT16/INT32 位全为零**）。
2. **直接 Synapse C API 建图验证**（`probes/int8_synapse_capability.cpp`，`synDeviceGaudi2`，128×128 `gemm`）：
   - **BF16×BF16→BF16**：default / inference / inference+quantization 3 组全部建图并编译成功；
   - **INT8×INT8→INT32 / BF16 / INT8**：全部 **9 组均在 `synNodeCreate` 返回 `synStatus 26 (synFail)`**（日志：`Can not add gemm generic node`）。
3. **交叉核对**：PyTorch 本机 `torch._int_mm` 触发 CPU fallback（实测仅 `3.17 TF/s`、103 次 fallback，2-token `1.47 → 12.54 s`），与 Intel 官方文档一致（MME 仅列浮点类型，PyTorch 算子表 `mm/matmul` INT8 为 No）。

复现命令（服务器调查目录 `<SERVER_HOME>/gaudi2/comfyui-hpu/performance-int8-native-2026-11-14`）：
```bash
g++ -std=c++17 -O2 -I/usr/include/habanalabs int8_synapse_capability.cpp -L/usr/lib/habanalabs -Wl,-rpath,/usr/lib/habanalabs -lSynapse -o int8_synapse_capability
GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so ./int8_synapse_capability int8_int32 inference ./int8-test
objdump -d -C --start-address=0x1804ad0 --stop-address=0x1804af0 /usr/lib/habanalabs/libSynapse.so
```

---

## 3. 其它已淘汰的文本量化候选

| 淘汰候选 | 实测结果 | 否决原因 |
|---|---|---|
| 单独缓存 2.03 GiB BF16 `lm_head` | MTP off `16.96→15.92 s`，Auto `10.07→10.62 s` | 方向相反 |
| JChen 式逐通道 FP8 `lm_head` | 32-token `9.58 s` vs BF16 `9.41 s` | 无收益 |
| 小 M FP8 Linear 额外动态编译 | 局部 `4.73→4.60 s`，伴随 `0.0703` 差异与重载 `synStatus 26` | 数值异常与异步重载崩溃，撤回 |
| 全 tensor 激活 scale | Moody 8 组 shape 外推 `3.382` vs 逐行 `3.273 s`（慢 `3.3%`） | 沿用逐行动态 scale |
| 保留 `pe_mtp_bf16`（不量化 MTP 头） | 512-tok `tree3s1` `4.714 s` vs FP8 MTP `4.459 s` | FP8 MTP 快 `5.7%` 且省 `226 MiB` |

## 证据入口
- 原生 INT8 阴性证据：[int8-native-mme-2026-11-14.json](../evidence/int8-native-mme-2026-11-14.json) · [qwen21-int8-slow-2026-11-14.json](../evidence/qwen21-int8-slow-2026-11-14.json)
- FP8 转换与小 M 基准：[moss-fp8-system-2026-11-12.json](../evidence/moss-fp8-system-2026-11-12.json) · [qwen21-pe-fp32-2026-11-16.json](../evidence/qwen21-pe-fp32-2026-11-16.json) · [qwen-pe-mtp-m2-2026-11-19.json](../evidence/qwen-pe-mtp-m2-2026-11-19.json)
