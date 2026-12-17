# 当前状态、优化里程碑与后续方向（vLLM-Gaudi / Qwen4）

更新于 2026-12-17（Asia/Shanghai）。本文件汇总 `vllm-gaudi` 在单卡 Intel Gaudi2 上的线上部署状态、历次关键优化里程碑与完整调查交付记录，以及后续高杠杆优化方向与实测淘汰路径重测条件。

---

## 1. 当前线上状态

| 项目 | 当前值 |
|---|---|
| 线上服务与目录 | `http://<VLLM_HOST>:8000`（单卡 HL-225 AIP 1 `module_id=6`，运行 Docker 容器 `vllm-gaudi` `klzsysy/vllm-gaudi:gaudi2-1.24.2-qwen4` / ID `9f579b03d639`；AIP 0 `module_id=7` 空闲）· 洁净同步代码目录 `<SERVER_HOME>/vllm-hpu/vllm-gaudi`（`origin/main@2142258`，`vllm-gaudi-dev` 已清理）· 模型 `<SERVER_HOME>/models/Qwen4-35B-A3B-Gaudi2-FP8` |
| **当前已验收部署（Phase 12 Post-Direct + 容器化发布）** | **状态：`accepted_committed`**（针对 `llm-api-benchmark` 实测并发 Prefill/Decode 偏低与冷编译刺穿的 4 项闭环修复：① `local-llm-server/llm-api-benchmark` 修复 `Qwen4` 思考自动关闭正则；② `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL` 经 Card 0 Pareto 标定由 `48 → 4`；③ Qwen4 FP8 KV 影子池默认由 `4096 → 8192` 块（`1M` / `10 GiB` 自动 HBM 护栏）+ 无前缀缓存时 Decode-only 及时释放影子块，彻底根除 `C=2 524K` Synapse 回退；④ Direct Prefill/Decode MME 描述符全形状预热 + 全 7 档 Prompt 桶预热，补齐 `Makefile` 一键打包（`:gaudi2-1.24.2` / `:gaudi2-1.24.2-qwen4` / `:latest`）、`VLLM_QWEN4_MME_DESC_CACHE` 持久化及 `direct_hc_gate_mix_quant.c` 常量开关修复。产品提交 **`vllm-gaudi@741d064` → `036a72f` → `21422582c63cc2ecb6267bebfe1d97166e5fea72`**、**`local-llm-server@8cadef7aceab016841fed1bd06c5097d47a2a72a`**，镜像 `9f579b03d639` 已推送内部暂存仓与 Docker Hub 并在 `:8000` 实机容器化上线验收，发布流程固化于 [`.agents/skills/vllm-gaudi-release/SKILL.md`](../.agents/skills/vllm-gaudi-release/SKILL.md)，元信息写入 `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json`） |
| 上一已验收产品提交 | **`9feb3f773f9170cdfda8d34eff6d21afe33aad72`**（Phase 12 Stages 1–3，`accepted_committed`）· 更早：`346c3734`（Phase 12 Stage 0）→ `51cfbe1b` / `4fd3afc`（Phase 11）→ `a0f755e1`（Phase 10）→ `b3a0e531`（Phase 9） |
| 运行环境 | 单卡 Gaudi2 HL-225（`98,304 MiB` HBM2E）、Habana `1.24.2-481`（容器 Ubuntu 24.04 Python 3.12 / 宿主机 Ubuntu 22.04 Python 3.10）、PyTorch `2.13.0a0+git2469d18`、eager `PT_HPU_LAZY_MODE=0`、`async_scheduling=True` + `HPUAsyncScheduler`、`max_model_len=1048576`、`max_num_seqs=12`、`max_num_batched_tokens=8320`、`PREFILL_CHUNK_CAP=8192`、`INTERVAL=4`、`MTP K=2`、`VLLM_QWEN4_DIRECT_ENGINE=1`、`VLLM_QWEN4_DIRECT_PREFILL=1`、`VLLM_QWEN4_PLE_MODE=auto (thp)`、`VLLM_QWEN4_DIRECT_ASYNC_PIPE=1`、`VLLM_QWEN4_DIRECT_FUSED_NONGREEDY=1`、`VLLM_QWEN4_DIRECT_FAST_PLAN256=1`、`VLLM_QWEN4_MME_DESC_CACHE=/cache/vllm-gaudi-qwen4/mme_descs`、无损 BF16 主 KV `1,417,857 tokens`（`1.35× 1M`）+ `10.0 GiB`（`8192` 块 / `1M`）虚拟映射 FP8 KV 影子缓存（Decode-only 实时回收） |
| 生产算子与直连运行时 | **64 枚 0-LUT Direct TPC-C 核** + `_vllm_qwen4_direct.so`（全 MME 形状预热，容器复用缓存 `180.1 ms` 就绪）+ `vllm_mme_desc_gen` + **27 枚 Stage 0 回退 TPC-C 核**（`tools/build_qwen4_tpc.py --check` PASS，一键 `VLLM_QWEN4_DIRECT_ENGINE=0` 无损回退 Stage 0） |
| 自动化回归与健康 | Qwen4 全套 HPU+CPU 单元测试 **`214 passed, 0 failed` (`85.75 s`)**；`llm-api-benchmark` 单元测试 **`27 passed, 0 failed`**；线上 `:8000` 暖态验证 **`not warmed-up=0` / `ERROR=0` / `Synapse fallback=0`**；容器 `vllm-gaudi` 实机 `81 s` 就绪 + `47.2 s` 预热，Thinking OFF/ON、Tool Call、Vision、`/v1/responses` 全绿 |

---

### 1.0 本轮已验收交付记录（Phase 12 Post-Direct：并发调度 `INTERVAL=4` + `1M` 影子池/回收 + 全量 MME 预热 + Benchmark Qwen4 思考修复，提交 `741d064`）

- **状态**：`accepted_committed`（已于 2026-12-16 通过人工验收并完成 `vllm-gaudi`、`local-llm-server`、`gaudi2` 三仓提交与推送）
- **详细标定与实测对比**：见 [BENCHMARKS.md §19](BENCHMARKS.md) 与 [PHASE12_DIRECT_SURPASS_PLAN.md §10](PHASE12_DIRECT_SURPASS_PLAN.md)
- **问题根因与 4 项修复**：
  1. **Benchmark 工具误开思考**（`local-llm-server/llm-api-benchmark`）：`prompt.mjs` 自动关闭思考正则仅匹配 `qwen.?3` 未匹配 `qwen.?4`，导致 `Qwen4-35B-A3B` 全量开启 `<think>`（拉低 `acc`、增大波动）；已扩展正则至 `qwen.?[34]`、补充单测（`27/27 PASS`）并重新构建 `llm-api-benchmark.html`。
  2. **并发 Prefill/Decode 调度间隔滞后**（`examples/serve_qwen4_35b_a3b_gaudi2.sh`）：Phase 11 为旧 Synapse Prefill（`~750 ms/chunk`）标定的 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48` 在 Direct 3-Engine（`~350 ms/chunk`）下导致第 2 并发请求每 chunk 被迫干等 48 步 Decode，在 `llm-api-benchmark` 的 `[ttft, e2e]` 并集统计口径下把 `C=2` 观测 Prefill 拖死至 `13K` 并拉低并发观测 Decode；经 Card 0 四档 Pareto 扫描（`48 / 12 / 8 / 4`），默认切换为 **`4`**（`maxGap` 保持 `377–422 ms` 单 chunk，全档位 `C=2 32K–524K` 与 `C=4 64K` 观测 Prefill/Decode 与 TTFT2 全面最优）。
  3. **FP8 KV 影子池容量不足触发 `C=2 524K` Synapse 回退**（`hpu_worker.py`、`qwen4_moe.py`、`hpu_model_runner.py`）：旧默认 `4096` 块（`512K` / `5 GiB`）在双并发 `524K` 时不足以覆盖活跃 Prefill，导致第 2 路退回慢 Synapse Prefill；默认扩容至 **`8192` 块（`1M` / `10 GiB`）** 并按 HBM 预算自动护栏（保证无损 BF16 主 KV `≥ 1.02× max_model_len`，HBM 紧张场景自动回退 `4096`），同时在 `not use_prefix_caching` 时对已进入 Decode-only 的请求即时释放影子块，保留 `1,417,857` 无损 BF16 主 KV（`1.35× 1M`）且彻底消除 `C=2 524K` Synapse 回退。
  4. **冷态 MME 描述符与 Prompt 桶未预热**（`direct_qsa_prefill.cpp`、`direct_qwen4_decode.cpp` + `qwen4.sh restart --warmup`）：补齐 QSA Prefill `nt=1..16`（覆盖全部 `M=512..8192` 步长 512，消除 `C=2 64K` 触发 `mme_M7680` 的 `+6.5 s` 冷 fork）及 Decode 全量 `decode_m_bucket` / `decode_m4_bucket` / QSA `batch=4..24 step 2` 预热；线上以 `qwen4.sh restart --warmup` 全预热 7 档 Prompt 桶（`128..8192`）+ 长文 QSA + `BS=2..12` 并发与 Vision（预热耗时 `48.0 s`，运行阶段 `not warmed-up=0`）。
- **线上 `:8000` 修复前后核心实测对比**（`out=2048` 除 `C=4 64K out=512`）：
  - `C=1 4K`：Prefill `3,266 → 15,321 tok/s (+369%)`、Decode `198.5 → 209.4 tok/s`
  - `C=2 32K`：Prefill `13,677 → 21,096 tok/s (+54.2%)`、Decode `262.2 → 278.3 tok/s (+6.1%)`、TTFT2 `4.62 → 2.76 s (-40%)`
  - `C=2 64K`：Prefill `8,119 → 21,836 tok/s (+168.9%)`、Decode `221.0 → 253.6 tok/s (+14.8%)`、TTFT2 `15.78 → 5.32 s (-66%, -10.5 s)`
  - `C=2 131K`：Prefill `13,409 → 22,242 tok/s (+65.9%)`、Decode `159.9 → 215.7 tok/s (+34.9%)`、TTFT2 `18.87 → 10.44 s (-45%)`
  - `C=2 262K`：Prefill `15,168 → 21,828 tok/s (+43.9%)`、Decode `133.4 → 163.2 tok/s (+22.3%)`、TTFT2 `33.41 → 21.26 s (-36%)`
  - `C=2 524K`：Prefill `13,838 → 21,211 tok/s (+53.3%)`、Decode `86.7 → 108.3 tok/s (+24.9%)`、TTFT2 `73.11 → 43.75 s (-40%, -29.4 s)`（0 Synapse 回退）
  - 稳态短文纯 Decode（512 tok 多样 4-Prompt）：Greedy `BS=1 242.1 / BS=4 523.2 / BS=12 756.8 tok/s`；Non-Greedy `BS=1 240.6 / BS=4 486.9 / BS=12 699.1 tok/s`；`C=1 524K` Prefill `22,540 tok/s` / Decode `208.6 tok/s`。
- **验收与部署指纹**：
  - `vllm-gaudi`：基线 `9feb3f773f9170cdfda8d34eff6d21afe33aad72` → **验收提交 `741d064fe9f180e6504d219d661c8047a772f2e9`**（9 文件 diff SHA-256 `c8d950c196ad32044cd4997ead71c078cf10d62315c34835cafeec1aaed6d4e5`，与 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` **9/9 逐位一致**）
  - `local-llm-server`：基线 `e55ad05f652d8d5aa68f1155825cd58402b00896` → **验收提交 `8cadef7aceab016841fed1bd06c5097d47a2a72a`**（3 文件 diff SHA-256 `5b33f5d120e4b0ec0766d9cfa4d7d5cbd0c670abf5db9f7e8abd5dd346215aae`）
  - **Docker 镜像、一键打包与发布 Skill**：`vllm-gaudi@036a72f` → `21422582c63cc2ecb6267bebfe1d97166e5fea72` 新增 `Makefile`（`make build/verify/push-staging/push-public/release`）、修复 `direct_hc_gate_mix_quant.c` 回退路径常量开关并持久化 `VLLM_QWEN4_MME_DESC_CACHE`；构建镜像 `docker.io/klzsysy/vllm-gaudi`（全量推送 `:gaudi2-1.24.2`、`:gaudi2-1.24.2-qwen4`、`:latest` 及内部暂存仓，`linux/amd64`，ID `9f579b03d639`，`6.77 GB`，digest `sha256:f2235314ef3308fd0cf32c2e8bb19a679a1a77fded5e335dedcccb26324d646a`），已在实机 `:8000` 切换容器版上线并通过全预热（`81 s` 就绪、Direct `180.1 ms`、`47.2 s` 预热、Thinking OFF/ON & `/v1/responses` 全绿）；服务端 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` 已洁净同步至 `origin/main`（`2142258`）并删除 `vllm-gaudi-dev`；固化发布流程至 [`.agents/skills/vllm-gaudi-release/SKILL.md`](../.agents/skills/vllm-gaudi-release/SKILL.md)
  - 构建产物 SHA-256：
    - `build/hpu/_vllm_qwen4_direct.so`: `d6cf0972d669139701627a5be6f160aba2fe31b3f28eb6826ac489bd75a4c831`
    - `build/hpu/vllm_mme_desc_gen`: `d8289616abbf26f40fa65b8cb97318b5375b0c03d052263b764a4149f6d89c8e`
    - `build/hpu/libvllm_qwen4_tpc_bundle.so`: `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`
    - `build/hpu/vllm_qwen4_tpc_bridge.so`: `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`
  - 已部署 9 文件 SHA-256：
    - `README.md`: `4f206d43ef4b6bffd089abc44bc181bc6137ac1fe8f9532d20447e7041e6c3c3`
    - `docker-compose.yml`: `0e7d7e776951b3304e85010316c0d97a42c16f14ac29a3536f4b4b3bcf961ab8`
    - `examples/serve_qwen4_35b_a3b_gaudi2.sh`: `c7fa468a29f0a482eda81ac0f861490b011e70aa28fd89f85d7eed8b41126c30`
    - `tests/unit_tests/test_hpu_qwen4_moe.py`: `4cf535b41404d0d258392a3dc05c2c1303d86baf52b24035651642f9bd73d463`
    - `vllm_gaudi/models/qwen4_moe.py`: `8fb476f028aca829df7a6688e961671a779bfc3aa75c2f45de7ace932c74ea87`
    - `vllm_gaudi/ops/hpu_direct/direct_qsa_prefill.cpp`: `5bd851334377fcd7c4c6c4ba1a88d43e3a33f986193ab459eab97cf2e0f24f5e`
    - `vllm_gaudi/ops/hpu_direct/direct_qwen4_decode.cpp`: `8919334d01211ee645ec370e986d2a55b71b9b2883d55433edcc91ebf61fee85`
    - `vllm_gaudi/v1/worker/hpu_model_runner.py`: `90915d0953b6c53fb63e332869adb938b66e321172f2cd64c1756e72500ee9b8`
    - `vllm_gaudi/v1/worker/hpu_worker.py`: `df67ac8390c6ef36e9efa09d8f7391fbe738f0eb966ba8dea44d368e0c447e8c`

---

### 1.1 上一轮已验收交付记录（Phase 12 Stages 1–3：Direct 3-Engine + 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Greedy & Non-Greedy，提交 `9feb3f7`）

- **状态**：`accepted_committed`（已于 2026-12-16 通过人工验收并完成 `vllm-gaudi` 与 `gaudi2` 双仓提交）
- **专题设计、排错与全维度实测**：详见 [PHASE12_DIRECT_SURPASS_PLAN.md §9](PHASE12_DIRECT_SURPASS_PLAN.md) 与 [BENCHMARKS.md §18](BENCHMARKS.md)
- **验收与部署指纹**：
  - 代码仓：`vllm-gaudi`（基线提交 `346c37344ac0075489409f4f30776a45842f0a96`，**验收提交 `9feb3f773f9170cdfda8d34eff6d21afe33aad72`**，113 文件）；`gaudi2`（基线 `1ef13eee96958ede0b36895574c08feace698161`）
  - `vllm-gaudi` 暂存 diff SHA-256（113 文件，与 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` **113/113 逐位一致**）：`a8370ebd16784f2c7df83ab2617984d5a3973d9dffe2cb12954182ddef32347b`
  - 构建产物 SHA-256：
    - `build/hpu/_vllm_qwen4_direct.so`: `4303cc2291ccccdf4ebf0af3f7818586e50b6469420e7855d1a47d6b4be9f50c`
    - `build/hpu/vllm_mme_desc_gen`: `d8289616abbf26f40fa65b8cb97318b5375b0c03d052263b764a4149f6d89c8e`
    - `build/hpu/libvllm_qwen4_tpc_bundle.so`: `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`
    - `build/hpu/vllm_qwen4_tpc_bridge.so`: `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`
  - 核心关键文件 SHA-256（113/113 全集经 `diff` 零差异核验）：
    - `examples/serve_qwen4_35b_a3b_gaudi2.sh`: `2a1ffed5d09af7310963936b53827d8a59d5561ab247c39cde07562f70800a41`
    - `vllm_gaudi/models/qwen4_moe.py`: `f5a0927177c8ff5af35aadee8db6a8124513a147451af832877a2630a4fb2b6c`
    - `vllm_gaudi/v1/worker/hpu_model_runner.py`: `ebe96934e8f8f003cd0cf46d81534e0e0bb9264ddf70af48a838e87f1062edce`
    - `vllm_gaudi/v1/sample/hpu_rejection_sampler.py`: `ac90ca844bfb0541f04703ce7f97cd38f63e0ccbd6a5a5173b559b95a6466231`
    - `vllm_gaudi/ops/hpu_direct/direct_runtime.cpp`: `65dd5a09730d53e2c0d0017b9eeb16e2a3707a745885a22ae51fd41cd4a50b91`
    - `vllm_gaudi/ops/hpu_direct/direct_qwen4_decode.cpp`: `88d0daf836254c5ba5a1a810178b8eb50c7297ae82c1e337689961d1953ebf18`
    - `vllm_gaudi/ops/hpu_direct/direct_gdn_prefill.cpp`: `9798b6bb8ee3354dd8f87c264001ef936349a77fcbe8e01a76c4db53344dd6d2`
    - `vllm_gaudi/ops/hpu_direct/direct_qwen4_prefill.cpp`: `e34dac9485dad3978572b1fdde749a9bc6af07bb16282c4bc432bc603adc86c6`
    - `vllm_gaudi/ops/hpu_direct/kernels/direct_moe_plan256_fast.c`: `72a161922e2f7dfc3c2d41af944c416eb3808f04ba155a93521d619ab9b21f2a`
    - `vllm_gaudi/ops/hpu_direct/kernels/direct_topkp_reject.c`: `5ed1520d56794d97015c3a1d9a9e24ff84d9353b63b73b3dbdf10d700aadc6f1`
- **关键实测成果（内置官方 1L MTP `K=2`，零外部草稿模型）**：
  - **Decode 全面反超 `GaudiInfer` 与 Stage 0**：稳态 Greedy 512 tok **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**）；多样 4-Prompt Non-Greedy (`t=0.7,k=20,p=0.95`) 512 tok **`BS=1 211.6 / BS=2 370.8 / BS=4 512.1 / BS=8 675.1 / BS=12 757.8 tok/s`**（零同步追平 Greedy，Host 提交仅 `0.13–0.31 ms`, `sync=0`）。
  - **长上下文 Prefill（`8K–512K`）与长文 Decode**：`8K 18.4–19.8K / 32K 22.9–23.0K / 64K 23.4–23.6K / 128K 23.6–23.7K / 256K 23.3–23.5K / 512K 22.6K tok/s`（全面领先 Stage 0 **`+45–50%`**，32K 反超 `GaudiInfer`）；`C=2 64K` **`23,254 tok/s`**；`64K / 256K` 长文 Decode **`204.8 / 182.4 tok/s`**；3-Needle NIAH 扩展至 `356K` 全 **`9/9`** 精确命中。

---

### 1.1 上一轮已验收交付记录（Phase 12 Stage 0：27 核 TPC-C + 2 TB/s 转置 MoE + 0-LUT GDN + Tile-Max QSA Prefill，提交 `346c373`）

- **状态**：`accepted_committed`（已于 2026-12-15 通过人工验收并完成 `vllm-gaudi` 与 `gaudi2` 双仓提交）
- **专题设计、标定与实测日记**：详见 [PHASE12_DIRECT_SURPASS_PLAN.md](PHASE12_DIRECT_SURPASS_PLAN.md) 与 [BENCHMARKS.md §17](BENCHMARKS.md)
- **验收与部署指纹**：
  - 代码仓：`vllm-gaudi`（基线提交 `51cfbe1b21605c9a4c12638804808cc06f59bd4d`，**验收提交 `346c37344ac0075489409f4f30776a45842f0a96`**，20 文件）
  - 暂存 diff SHA-256（20 个文件）：`ff9db946780b54e21c7aad746e8699ea7d9b02598d761d69be74cc36ecd6c816`
  - 构建产物 SHA-256：`build/hpu/libvllm_qwen4_tpc_bundle.so` `a53d1a99726bb00479cd2ca64c0e96d9397c393220db60ca1e2e48d1284fa40f`；`build/hpu/vllm_qwen4_tpc_bridge.so` `d74dba585ac9536af957e7ab96b7d17ca51d08224a14b523d56985080f788152`
- **关键实测结果（同机同 Prompt 对比 Phase 11 `51cfbe1`）**：
  - **并发 Decode 全面跃升**：`BS=4 Greedy 451.0 → 490.5 (+8.8%)`、`BS=8 Greedy 564.7 → 636.6 (+12.7%)`、**`BS=12 Greedy 611.9 → 700.3 tok/s (+14.4%，首次突破 700 tok/s！)`**；Non-Greedy `BS=1 183.9 → 190.2 (+3.4%)`、`BS=8 545.3 → 607.1 (+11.3%，单用户 +16.4%)`、`BS=12 586.3 → 659.5 tok/s (+12.5%)`；TTFT `BS=1..12` 全线提速 **`1.26–1.30×`**；可选单图 `MTP=3` 代码复制达 **`309.4 tok/s`**（BS=1）/ **`659.9 tok/s`**（BS=4）。
  - **长上下文 Prefill（默认 `tilemax q_tile=128, m_sel=768`）**：`32K 15,287 (+18.5%)`、`64K 16,080 (+32.5%)`、`128K 16,362 (+57.2%)`、**`262K 16,149 tok/s (+58.9%，25.80 → 16.23 s 省 -9.57 s)`**；`64K/128K/256K` 3-Needle NIAH **`9/9` 精确命中**，保留 `VLLM_QWEN4_QSA_PREFILL_MODE=exact` 一键无损回退。
  - **已部署 20 文件 SHA-256**（本地暂存与 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` **20/20 逐位一致**）：
    - `Dockerfile.gaudi2`: `1647d57d3433bb1bd20ed0e7695dbb83f92ecddccf3da5707e1c3a62f49c99ee`
    - `examples/serve_qwen4_35b_a3b_gaudi2.sh`: `b0178e98c143ccefd3fd6577be5879933e745f126904b412a939136765e73912`
    - `examples/warmup_qwen4_server.py`: `6966d2d31ee78129e58935885dfeb5a7b258b0aef65cc06371d4096b7cbf6eaf`
    - `tests/unit_tests/test_hpu_qwen4_moe.py`: `696fe4fbaf8c2261e205bb5e46080566a05488f0d3e2d5188d3dbc03cb0e9da7`
    - `tests/unit_tests/test_hpu_qwen4_tpc.py`: `accf88f06188d7def9051641281e959b20b884d8f7b4ae91bd57b1073c1d99de`
    - `tools/build_qwen4_tpc.py`: `190c1a54f1ba20c1ae8d204c8757d533c3bc4a0c9df20162924a4b21b46cba01`
    - `vllm_gaudi/envs.py`: `7305ac7aa102eec4feea68154e40de1dd971b118a550615ad2e23b4932376e27`
    - `vllm_gaudi/models/qwen4_moe.py`: `4c55d00e49d1099b1f3876663191867b58b9b82bc04dd3c990f78d039bb0092e`
    - `vllm_gaudi/ops/hpu_moe_combine.py`: `4c9d93d066171b11383be18a6d21e0cc4890b3a11071a03a2d3f983e9731642c`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/__init__.py`: `6f8f64ac13d4211d27992efcf7e4d43c9d686825763d9a0eb671957c54fa4bce`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/bridge.cpp`: `dbf15ae56d77e48f77bb487fdde4248759dae5a9e1f11fd60ced321eac8859a6`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/glue.cpp`: `f900f92ba0f4327b70f3ae437290d161b9618c2f76975ed5dd602dc0881a45d7`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/params.h`: `7350311038401910dba5c4bc9aebb645bda3f8682c664b332bfceb2cb91178`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_gdn_rec_norm.c`: `67a8fb883e780fcde216ff7020f8c6c2f2c59943d73c294b332bfceb2cb91178`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_moe_fp8_w13_trans.c`: `7cf0f8c27a5c3507f6d0e3c155fa769637714d2df4e21bc0c18bf11a4352c061`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_moe_fp8_w2_trans.c`: `779e1b304b6edf6ac1541aa6ef689ca6aaa27bda35bc854e391d4c29b98c7684`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_moe_plan256.c`: `634c5dc88cc9aa5dd1379b382882e678ff50e32ffa6e1ce3c2a9f9ae5f2ac7d7`
    - `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_moe_sum_k.c`: `4e92c669f6639844a9fe39fd5ae4a7bc4cef72042bb8386b7eeb8cdda32663f8`
    - `vllm_gaudi/v1/spec_decode/suffix_drafter.py`: `c74b024ead43598306686287d02d7ea345198868d811d33f60f1e916ef074f20`
    - `vllm_gaudi/v1/worker/hpu_model_runner.py`: `229cf5ece5019827442987038e3552307c7f8fab4863cfa1b8130b627b91060e`

---

### 1.1 上一轮已验收交付记录（Phase 11：单卡 Prefill `≤500K` 算力重构与 W0–W3 全栈优化，提交 `4fd3afc`）

- **状态**：`accepted_committed`（已于 2026-12-13 通过人工验收，更新 README & 构建最新 Docker 镜像 `46a332eab077` 并在 `vllm-gaudi` 与 `gaudi2` 双仓完成提交）
- **专题分析与分批日记**：完整 Roofline 拆解、假设证伪与 Pre → W0 → W1 → W2 → W3 → 验收 实测见 [PHASE11_PREFILL_PLAN.md](PHASE11_PREFILL_PLAN.md) 与 [BENCHMARKS.md §16](BENCHMARKS.md)
- **验收与部署指纹**：
  - 代码仓：`vllm-gaudi`（分支 `main`，基线提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`，**验收提交 `4fd3afc7059e9a280d863df5c12d293280dda74d`**，26 文件）
  - 最终提交 diff SHA-256（26 个文件）：`d6250d806d77b2055237a1f7e42a02c13d6f5173af1790aae1d8e49136136542`
  - Docker 镜像：`docker.io/klzsysy/vllm-gaudi:gaudi2-1.24.2`（同步 `:latest`，`linux/amd64`，ID `46a332eab077`，`6.75 GB`，内置 23 枚预编译 TPC-C 算子与可配 PyPI 镜像）
  - 构建产物 SHA-256：`build/hpu/libvllm_qwen4_tpc_bundle.so` `9b74a131d49aa40f69cc593feb5f17651950ab6fb85ca3a44c560b6fef5c6fe3`；`build/hpu/vllm_qwen4_tpc_bridge.so` `45360a9c0385be019ef37bcfde185a063d33a97d9e1da7d2a54118d89083a36c`

#### A. 核心落地改动（W0–W3 + 验收消融修补，共 23 个文件）

1. **W0 — 止血 Phase 10 退化与编译/分桶卫生**（`envs.py`、`platform.py`、`hpu_scheduler.py`、`hpu_model_runner.py`、`qwen4_moe.py`、`hpu_gdn_pytorch.py`、`serve_qwen4_35b_a3b_gaudi2.sh`、`warmup_qwen4_server.py`）：
   - 分离 Prefill/Decode 预算（`VLLM_HPU_PREFILL_CHUNK_CAP=8192` + `MAX_NUM_BATCHED_TOKENS=8320`），彻底消除混合步 `8192 → 8064` 截断与额外尾块；续块等待与信用扣除按剩余 token 比例缩放（9–233 tok 尾块仅等 1 步），`INTERVAL` 经 Pareto 标定定为 `48`。
   - 新增 `5120 / 6144 / 16384` Qwen4 桶；极小尾块（`VLLM_QWEN4_QSA_DEDUP_MIN_SEQ=1024`）绕过 Tile-Union & 全量 KV 量化直走共享单图 BF16 瓦片；补齐 9 处 Prefill 编译缓存 `_clone_fn_with_unique_code`；修复 `warmup_qwen4_server.py` 17-tok 估算并覆盖 `8250/8600/24640/98304/139264` 预热。
2. **W1 — 固定主干压榨**（`hpu_moe_combine.py`、`hpu_gdn_pytorch.py`、`qwen3_5.py`）：
   - MoE 单遍 `scatter_` 替代第二次 65K int32 排序（`VLLM_QWEN4_MOE_SCATTER_INV=1`, `-3.8 ms/chunk`, `max_diff=0.0`）；GDN `tc=128` 改半块 `64×64` BF16 递归求逆 + 2-块前代求解（`VLLM_GDN_FAST_INV=1`, `-12 ms/chunk`, `o_cos=0.999962`）+ 去除 `rearrange_mixed_qkv` 3 份 `.contiguous()` 拷贝。
   - *全模型消融回退*：`VLLM_QWEN4_HC_FAST_NORM`（默认改为 `"0"`）因 `rms_norm_fast` 1D 权重拆乘破坏 `Qwen4DecoderLayer` Synapse SRAM 融合导致 `+33–50 ms/chunk` 退化，实测回退立赚 `-48 ms/chunk`；同步证伪淘汰 `vllm_moe_pigeonhole_map.c`。
3. **W2 — QSA Indexer 重构**（`qwen4_moe.py`、`vllm_qsa_prefill_topk_summed.c`）：
   - 精确尾块桶 `{64,128,256,512}` + 逆序（最近大块→尾块→第 0 块→由新到旧）扫描（`VLLM_QWEN4_QSA_EXACT_TAIL=1`, `VLLM_QWEN4_QSA_RECENCY_SCAN=1`，真实 `256K` 实测省 `-795 ms`）；
   - Kernel #20 v2 SWAR（0-LUT）：1 周期 `s_u32_find_first` 位扫描 + 4-way 字节打包 `emit_eq_256_swar` + 退化行直接 `st_tnsr` 快路径 + 短行条件 `cache_flush` 根治 Gaudi2 SQZ 竞争（`first -17.2%`、`m128 -33.1%`，40/40 极端压力零失误）。
4. **W3 — QSA Sparse Attention 重构 + 2 阶段 0-LUT SIMD 内核 #22/#23**（`qwen4_moe.py`、`hpu_worker.py`、`hpu_model_runner.py`、`hpu_attn.py`、`vllm_qsa_tile_union_pack.c`、`vllm_qsa_mask_unpack.c`、`params.h`、`glue.cpp`、`bridge.cpp`、`__init__.py`、`build_qwen4_tpc.py`）：
   - W3.1：`macro_m=128/64` 扩容 + 实测校准 `cap_costs` 与 `fast_accept_ms=26.5`（`VLLM_QWEN4_QSA_MACRO_M_OPT=1`）。
   - W3.2：`5.0 GiB`（4,096 块 = 512K tok）虚拟映射增量分页 FP8 KV 影子缓存（`VLLM_QWEN4_FP8_KV_SHADOW=1`）：主 KV 保持 **`1,058,833` 无损 BF16（`1.01× 1M`）**，仅 `is_prompt=True` 增量写入（Decode 零开销）；`HPUModelRunner` 零拷贝 CPU LUT 虚拟影子池解耦 vLLM FIFO 块轮转保证 `≤512K` 活跃工作集 100% 命中、超池平滑回落 BF16；新增**编译态 2D 位移槽位解析 `_get_compiled_qsa_resolve_slots_fn`**（`18.56 → 2.18 ms/chunk`, `8.5×`）。
   - W3.3：新增 **Kernel #22 `vllm_qsa_tile_union_pack.c`**（64-lane SIMD 6 步 Hillis-Steele 分段 OR + VPU `rem_v` + **1D 连续流 `st_tnsr_sqz`** 每核单次 reset/flush）+ **Kernel #23 `vllm_qsa_mask_unpack.c`**（Synapse 硬件同步后 256B 对齐 `v_u8_st_tnsr` 展开），10L 微基准 **`38.2–40.3 ms → 4.0–4.9 ms`（`7.8–9.6×`，省 `+35 ms/chunk`）**，4/4 比特精确。

#### B. 关键实测结果汇总（线上 `:8000` 暖态，详表见 [PHASE11_PREFILL_PLAN.md §5.6](PHASE11_PREFILL_PLAN.md) 与 [BENCHMARKS.md §16](BENCHMARKS.md)）

- **纯 Decode 全线反超 Phase 10**：`BS=1 Greedy 211.8`（`+7.1%`）、`BS=1 Top-K 188.1`（`+6.6%`）、`BS=12 Greedy 593.3`（`+7.7%`）、`BS=12 Top-K 562.8 tok/s`（`+13.4%`）。
- **`C=1 4K–512K` (`out=2048`) 全线反超 Phase 9 & Phase 10**：`4K 13,104 (+6.6%)`、`8K+5 12,015 (+3.4%)`、`16K 13,914 (+3.8%)`、`32K+4 11,780 (+44.5%, -1.24s)`、`64K 11,354 (+8.3%)`、`128K+99 10,487 (+20.2%, -2.53s；对齐 10,687)`、`256K 9,893 (+10.7%, -2.85s)`、**`512K 8,988 tok/s (+12.5%, 65.57 → 58.30 s 省 -7.27 s)`**。
- **`C=2 4K–512K` (`out=2048`) 并发 Prefill 与 Decode 双赢**：Prefill 全档 **`+11.0% ~ +67.5%`**（`4K+30 +45.9%`、`8K+9 +67.5%`、`16K +43.1%`、`32K +39.7%`、`64K +22.2%`、`128K +11.0%`、`256K +15.8% / TTFT2 -9.3s`、**`512K +13.8% / TTFT2 143.8 → 126.4 s 省 -17.4 s`**）；并发 Decode 全面升至 **`264.7–392.8 tok/s`**、TPOT 全在 **`5.11–8.56 ms ≤ 9.5 ms`**。
- **7/7 功能 + 长上下文 NIAH + 单测**：Greedy/CORS、SSE、Reasoning、Tool Calling (`0.25 s`)、Vision (`0.22 s`)、SIGPIPE 恢复、在线 **`64K` (`9,522 tok/s`) / `135K` (`9,102 tok/s`) / `535K` (`8,766 tok/s`, 超 512K 影子池回落无损 BF16)** NIAH **100% PASS**；单测 **`221/221 PASS`** + `DISABLE_TPC=1` **`82/82 PASS`**。

#### C. 已部署 26 文件 SHA-256（本地提交 `4fd3afc` 与服务端 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` 26/26 逐位一致）

- `Dockerfile.gaudi2`: `7f0f4fe6e7a66e155bdfd248883d88c6954cc11d5cb40369357f6e051a5eed57`
- `README.md`: `04ebe7f487edbc700e73dab749e93605ca05092bedc13a63bd9ff44e1a69ea3e`
- `docker-compose.yml`: `c6bde440595dda2c0c485f8596441eec5f361a9abc198df6757deebc15d35b5d`
- `examples/serve_qwen4_35b_a3b_gaudi2.sh`: `400c01145f5b2dd47dd836dd32c8799162e1d135deed9a952c51ec5f5a157c40`
- `examples/warmup_qwen4_server.py`: `e7e115693f0e440696a1b00e472a16d294b012f8f45db2bce720f1840be7d439`
- `tests/unit_tests/test_hpu_concurrent_scheduler.py`: `2c3f4913623c9c2420b58e956dea99c834ab09aad0d3d6377796285fdc7a221d`
- `tests/unit_tests/test_hpu_qwen4_moe.py`: `8ee12cdbdcca3ab6765d27b6aef658a78268c78daee7581ff187887ba72e81af`
- `tests/unit_tests/test_hpu_qwen4_tpc.py`: `6c89fdcaea38b5f54567dc80eceabd0c01856aa6349aac0e3ff9219d349eeff7`
- `tools/build_qwen4_tpc.py`: `e495626fbc40fdc073d89cdbbe5fc28583595a56ebb8b6afa53aa3be556fe13a`
- `vllm_gaudi/envs.py`: `e877036eadb495e39a55db8dd98ddd7e675fab9176263d17efd22c8f2ae27305`
- `vllm_gaudi/models/qwen3_5.py`: `fead689cc505c2db732aec18afd5539f68d6a35c80bd6fdc750f8887a834522f`
- `vllm_gaudi/models/qwen4_moe.py`: `d962cc4d2f992d93873bae801da4f914d14b97441452b8f9cd28901055c67f3f`
- `vllm_gaudi/ops/hpu_gdn_pytorch.py`: `90f1beb9c99cc0cd52883d2680f7b82292db504b8e1938f9bbb4f2686b33afd4`
- `vllm_gaudi/ops/hpu_moe_combine.py`: `5f68fffc904c7079256d0ab90813d4699603dd220e42291630ecaecf3920154d`
- `vllm_gaudi/ops/hpu_qwen4_tpc/__init__.py`: `95899e26e1a3cff7f5489241734828b59faa2d663201d47f6e6246200abd27d9`
- `vllm_gaudi/ops/hpu_qwen4_tpc/bridge.cpp`: `70e16c1149ebd291636e6ab2488c6691fc7151c20e06e1a59cb046b15fba3cec`
- `vllm_gaudi/ops/hpu_qwen4_tpc/glue.cpp`: `b5631a66fb7f55d333a240aa3b743e5a695dc2f2ac2fb160bbf9802670b50ecc`
- `vllm_gaudi/ops/hpu_qwen4_tpc/params.h`: `9d57afc90c9c12f04323fc1d23caf3a2c89909c0e2d3d64066bdf99e8f5a7224`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_mask_unpack.c`: `092942f163fb0c785ea35b36a83e1e273e2410677fe30989405c3589b82f193b`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_prefill_topk_summed.c`: `48f33c9eb56bc8138c30b12df786afd2e4e1fcfaf3f7342f8abcbc8ae1b6c5da`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_tile_union_pack.c`: `02e417b70941a054baaca33b337d00eba09ea11a21c32019adde43795415049f`
- `vllm_gaudi/platform.py`: `fa613874d0e51acce4eab57a838b5c368f7f99018779382868d12b5c21f4324a`
- `vllm_gaudi/v1/attention/backends/hpu_attn.py`: `441a744ee1cea190e5216d2731150c467e4dab395bf99f8052c419186566566d`
- `vllm_gaudi/v1/core/sched/hpu_scheduler.py`: `4c637a66aefe0fd94a2c1288a7709bb6aa89ca5105c1ce935c1331a4e21cc703`
- `vllm_gaudi/v1/worker/hpu_model_runner.py`: `fac79f76455f443b12afe702615014a16e15990e29f39495e8df25d7e93c85e5`
- `vllm_gaudi/v1/worker/hpu_worker.py`: `fd8a1a489152acffdf67b4464656050320e21b0386c3b4cb4872c2323049aadd`

---

### 1.2 上一轮已验收交付记录（Phase 10：并发 Decode 吞吐崩塌根因调查与 P0–P2 全栈优化，提交 `a0f755e1`）

- **状态**：`accepted_committed`（已于 2026-12-13 通过人工验收并提交；基线 `6c0cb09fa7d722048d0f9aa7427518976f14c108` → 产品提交 **`a0f755e138ea6080d290f7e743dfadbdd73e0556`**）
- **验收与部署指纹**：
  - 代码仓：`vllm-gaudi`（分支 `main`，基线 `6c0cb09fa7d722048d0f9aa7427518976f14c108`，**验收提交 `a0f755e138ea6080d290f7e743dfadbdd73e0556`**）
  - 暂存 diff SHA-256（19 个文件）：`9be202397b39172c207f653f68ed9e505d4c936cb64cc33be11503a36bbbee13`
  - 构建产物 SHA-256：`build/hpu/libvllm_qwen4_tpc_bundle.so` `e63b7026a2d971dc2fc858f5eb7114b33cb9cd08a238c80045bcc9660aa518db`；`build/hpu/vllm_qwen4_tpc_bridge.so` `07703e5b6beb8c1cce2b2f37d3d25bbe1714a754353de8bfd67f8eb93376dfad`

#### A. 问题复现与根因调查日记（双卡服务器空闲 Card 1 实测）

- **待诊断现象**（`llm-api-benchmark-report-2026-12-08T04-23-42-344Z.json`，`out=1024, temp=1.0, top_k=20, top_p=0.95`）：
  - `C=1` 下 `observedDecodeThroughput` 稳定在 `145–187 tok/s`；
  - `C=2` 下随输入上下文增长一路崩塌：`4K: 202.2 → 8K: 233.2 → 16K: 183.9 → 32K: 157.5 → 64K: 110.5 → 128K: 69.1 → 256K: 36.0 → 512K: 17.3 tok/s`，TPOT 从 `9.35 ms` 恶化至 `62.41 ms`，且 `512K` 两条并发请求 TPOT 极度不对称（`114.86 ms` vs `9.96 ms`）。
- **已证伪假设（实测排除）**：
  1. *怀疑 MTP 在 `BS>1` 时接受率损坏*：严格同 prompt A/B 对照下，`BS=1` 贪心接受率 `0.6606 (mean_len=2.321)`，`BS=2` 双请求 `0.6601 (mean_len=2.320)`，4K 异构双请求 `0.5536` 与单请求均值 `0.5474` 一致；历史日志波动仅来自文本内容可预测性差异。
  2. *怀疑 Python Tokenizer 阻塞主循环*：实测 `Qwen4Tokenizer` 编码 `215K` tokens 仅需 `32.9 ms`（`6.5M tok/s`）。
- **经实测确认的 4 层真实根因**：
  1. **【隐蔽前置 Bug，上线验证阶段定位】MTP `draft_vllm_config` 静默篡改主引擎 `async_scheduling = False`**（`vllm_gaudi/models/qwen4_moe.py:6288`）：
     - `dataclasses.replace(vllm_config, model_config=spec_cfg.draft_model_config)` 仅浅拷贝顶层配置，与主引擎**共享同一个可变的 `scheduler_config` 对象**；`VllmConfig.__post_init__` 对 `Qwen4ExpMTP` 再次调用 `HpuPlatform.check_and_update_config(draft_vllm_config)`，因草稿模型 `is_qwen4_model == False` 而命中 `platform.py:394`，**在模型加载阶段静默把主引擎的 `async_scheduling` 改写为 `False`**！这同时导致引擎退回同步 `Scheduler`、绕过 `HPUAsyncScheduler`（使 `VLLM_HPU_MIN_PREFILL_CHUNK=2048` 及 P0 策略失效），并额外损失 `~20–30 tok/s` 异步隐藏收益。
  2. **【主导根因，占长上下文并发跌落 `65–85%`】Prefill-Decode 队头饥饿 + 混合模型串行双 Prefill + 上游 `prefill_capacity_bound` 缺陷**：
     - 混合模型（`num_mamba_like_layers > 0`）禁用 prefill 合并，`HPUModelRunner` 将 prefill 与 decode 串行执行。每步 `8192`-tok prefill 耗时 `750–1,050 ms`（占 `96%`），仅配 `1` 步 `~12 ms` decode（占 `1.4%`），活跃 decode 被冻在 `~2.5–3.1 tok/s`（`C=2 260K` 暖态 `obs_decode = 27.7 tok/s` vs 全员进 decode 后的 `PURE_DECODE = 245.7 tok/s`，`req[0]` 挨 `37` 次 `950.9 ms` 冻屏，TPOT `70.98 vs 7.37 ms`）。
     - 当残余预算塞进第二个 prefill 时，runner 串行跑两次 prefill，导致 `8K C=2` TTFT 直接翻倍（`0.67 → 1.35 s`）及 `C=4 64K` 暖态 `1,647.5 ms` 双倍尖峰；且混合步扣减 `3×BS` 后的 `8189` 非 128 对齐块会触发未预热 QSA Tile-Union 分桶（冷态 `3.45–7.03 s` 编译毛刺）。
     - Card 1 实测 chunk 大小效率证实直接缩 chunk 到 `2048` 会白白损失 `26.8–28.5%` prefill 吞吐（`64K: 10,744 → 9,724 → 7,683 tok/s`，`130K: 9,982 → 8,992 → 7,305 tok/s`）；而零代码试跑上游 `--prefill-schedule-interval 32`（A/B 1）虽立即将 `C=2 260K` 从 `27.7 → 85.9 tok/s`（`3.1×`），却在 `C=4 64K` 暴露上游 `scheduler.py:787` 的 `prefill_capacity_bound = True` 陷阱（仍有 waiting 请求时直接关闭 `defer_prefills`）。修复该条件并限制单步最多 1 个 prefill（A/B 2）后，`C=2 130K` / `C=4 64K` 卡顿与 TPOT 立即大幅改善（见 [BENCHMARKS.md §15.1](BENCHMARKS.md)）。
  3. **【并发中段重编译 & TorchDynamo `recompile_limit=8` 悬崖】**：
     - `hpu_model_runner.py` 的 `_get_compiled_qwen4_decode_prep_fn` 将未分桶的实时 `(prev_B, drafts_bsz)` 编入缓存键，每次并发数增减触发 `218–274 ms` 重编译 + `batch_as_strided` 告警。
     - `hpu_rejection_sampler.py` 即使按形状字典缓存多个 `torch.compile(_impl)` 闭包，由于 Python 闭包**共享同一份 `PyCodeObject` (`__code__`)**，TorchDynamo 跨过 8 档形状即触发 `recompile_limit=8`，`BS=8/12` 非贪心采样静默回退 Eager（暴涨至 `6.20 / 6.62 ms/步`）！
  4. **【纯并发 Decode 算子天花板（`BS=4..12`、`128K–256K`）】**：
     - 暖态纯并发 Decode 步延迟从 `BS=1: 13.16 ms` 升至 `BS=4: 22.14 ms`、`BS=8: 36.16 ms`、`BS=12: 48.11 ms`：40L TPC-C MoE 占 `target_fwd` 增量的 `71%`（`3.40 → 25.15 ms`），10L QSA Decode Indexer 在 `256K` 下因同一请求 `L=3` 投机 token 重复扫描 3 遍 `comp_packed` 从 `1.49 → 11.81 ms`，非贪心全词表 `torch.topk(248320)` 在 `BS=12` 占 `2.73 ms`。

#### B. 核心落地改动（1 项既有 Bug 修复 + P0 + P1 + P2a/P2b/P2c，共 19 个文件）

1. **MTP `draft_vllm_config` 异步调度篡改修复**（`vllm_gaudi/models/qwen4_moe.py`、`vllm_gaudi/platform.py`）：
   - `replace(vllm_config, model_config=spec_cfg.draft_model_config, scheduler_config=copy.copy(vllm_config.scheduler_config))` 隔离可变 `scheduler_config`（保留 `speculative_config` 通过 `EngramConfig` 校验），彻底恢复 Qwen4 `MTP K=2` 真正的 `async_scheduling=True` 与 `HPUAsyncScheduler`；同时 `_maybe_use_hpu_scheduler` 在同步配置下只要设置了任意 `VLLM_HPU_*` 预填充调度环境变量也自动启用 `HPUScheduler`。
2. **P0 — 共享 `HPUScheduler` / `HPUAsyncScheduler` 并发 Decode 优先 + 单步单 Prefill + 128 对齐调度**（`envs.py`、`hpu_scheduler.py`、`hpu_async_scheduler.py`、`serve_qwen4_35b_a3b_gaudi2.sh`）：
   - 新增 3 个默认关闭（生产脚本开启）的环境变量：`VLLM_HPU_MAX_PREFILLS_PER_STEP=1`、`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64`、`VLLM_HPU_PREFILL_CHUNK_ALIGN=128`。
   - **按 Token 比例缩放的等待步数**：对已在进行中的长文续块或 `>= max_batched` 重块要求完整 `N-1=63` 步纯 decode 信用；对 `< max_batched` 新到达短 prompt 按 `required = ((N-1) * min(rem, max_batched)) // max_batched` 线性缩放（`~100 tok` 需 `0` 步、`~1K tok` 仅需 `7` 步），既保住短 prompt 瞬时并发爬坡至 `BS=4..12`（零串行化），又给 `4K–512K` 重预填充提供完整 decode 突发保护。
   - 推迟预填充期间临时清空 `prefill_capacity_bound = False`（根治上游 `C>=3` 失效），通过信用累加器 `_hpu_decode_only_steps` 与防饿死标志 `_hpu_force_release_prefill` 保证无死锁；`_reserve_prefill_lookahead` 内严格限制单步最多 1 个 prefill 并将非终部分 chunk 向下对齐至 `128` 消除 `8189` 尾偏移。
3. **P1 — 固定容量 Decode Prep 填充 + 唯一 `PyCodeObject` 编译**（`hpu_model_runner.py`）：
   - `_pad_qwen4_decode_prep_tensor` 将 `prev_sampled`、`prev_nv_hpu`、`prev_rv_hpu`、`drafts_hpu` 统一填充至固定 `[prev_cap, prev_cols]` `int32`（`prev_cap = max(max_num_seqs, B, ...)` = `12`），保留向后兼容旧 `prev_bsz/drafts_bsz` 签名，并用 `types.FunctionType(code.replace(co_name=...), ...)` 为每个桶克隆独立 `PyCodeObject`，彻底消灭并发切换 `218–274 ms` 重编译毛刺。
4. **P2a — 融合 3-Query 共享扫描 QSA Decode Indexer Stage-1**（`vllm_qsa_idx_s1.c`、`glue.cpp`）：
   - 2D 网格 `[num_chunks, bsz]` 在**单次 `comp_packed` HBM 扫描**中同时完成最多 `L=3` 个投机 query 的打分与 5-pass 128-lane VLM 常驻 BF16 基数筛选（`B_TILE=16`、`72 KiB <= 80 KiB` VLM、严格 **0-LUT**），输出精确 FP32 分数交精确 FP32 `vllm_qsa_idx_s2.c` 合并。10L `qsa_idx_topk512` 在 `256K BS=1..12` 全档提速 **`1.21–1.29×`**（`BS=12`: `11.81 → 9.15 ms`，`-2.66 ms/step`）。
5. **P2b — 4 路 VPU 流水线 `vllm_moe_fp8_w13_silu.c`**：
   - 新增 4 行同时计算 `dot_4rows_pack` 与 4 路交错 `fold16`，掩盖 Gaudi2 VPU 4 周期 MAC 延迟并将 `x_vlm` 读减半。40L 编译态 MoE 在 `T=3..36 (BS=1..12)` 全档提速 **`1.07–1.13×`**（`w13` 单独 **`1.18×`**，`T=36: 24.61 → 22.54 ms`，`-2.07 ms/step`）。
6. **P2c — 第 21 枚 TPC-C 核 `vllm_vocab_topk_bf16.c` + 采样器 `recompile_limit=8` 根治**（`vllm_vocab_topk_bf16.c`、`params.h`、`glue.cpp`、`bridge.cpp`、`__init__.py`、`build_qwen4_tpc.py`、`hpu_rejection_sampler.py`）：
   - 24 核 0-VLM 0-LUT 精确 BF16 Top-K（`k=64/256`）直接按索引读取 `[R_in, V]` logits（消除 `index_select` 拷贝与慢 `torch.topk`，7 组极端边界 `max_val_diff=0.0`，支持 `VLLM_QWEN4_DISABLE_TPC_SAMPLER=1` 回退）；同时以 `_clone_fn_with_unique_code` 彻底消除 TorchDynamo `recompile_limit=8` 悬崖（24 种形状 `0` 告警）。
   - 编译态非贪心拒绝采样（`V=248,320`）：`BS=8` 从原 Eager 悬崖 `6.20 ms`（编译 PyTorch `1.68 ms`）降至 **`0.564 ms`（`2.98×` vs 编译 PT / `11.0×` vs 悬崖）**；`BS=12` 从 `6.62 ms`（编译 PT `2.73 ms`）降至 **`0.876 ms`（`3.11×` vs 编译 PT / `7.6×` vs 悬崖）**！

#### C. 本轮实测淘汰路径（未合入）

- **小瓦片鸽巢 MME（`tile_sz=4/8/16`）用于 `T=3..36`**：`index_select` 权重搬运开销达 `17.6–32.5 ms`，全面败于零拷贝流式 TPC（`2.97–24.6 ms`）。
- **零拷贝专家分组 TPC-C MoE（`w13_grouped` + `w2_grouped`, `G_MAX=4`）**：精度逐位对齐（`cos=0.999998`），但实测反慢 **`0.40–0.76×`**（`T=36` 偏斜 `32.31` vs `24.61 ms`、均匀 `41.48` vs `24.34 ms`），证实低 `T` TPC MoE 是 **VPU 流水线受限**而非纯 HBM 带宽受限。
- **`w2_reduce` 4 行同步 MAC**：与既有 4 路 `q0..q3` 循环叠加引发 VRF 压力，`10.91` vs `10.68 ms` 略慢，已回退。
- **QSA `s1` v2（`k_vlm[32]` 动态广播 `18.92 ms`）/ v3（3D 网格 `10.75 ms`）** 与 **QSA `s2` BF16 基数**（1 BF16 ULP `0.0625` 边界 tie 翻转破坏精确单测且 `s2` 启动受限零收益）：均淘汰，保留 2D 融合 3-query `s1`（`9.15 ms`）+ 精确 FP32 `s2`。
- **平坦（非按 Token 比例）`INTERVAL=64`**：会把 `BS=4 × 100 tok` 并发短聊天串行退化为 `BS=1`，已升级为按 token 比例缩放。

#### D. 关键实测结果汇总（线上 Card 1 `:8000` 暖态，详情见 [BENCHMARKS.md §15](BENCHMARKS.md)）

- **长上下文 `C=2 × 4K–512K`（`out=1024, temp=1.0, top_k=20, top_p=0.95`）vs 原始问题报告**：
  - `C=2 128K`: `obsDecode` `69.1 → 110.7 tok/s`（**`1.60×`**），TPOT `18.93 → 12.09 ms`，总墙钟 `55.17 → 43.77 s`；
  - `C=2 256K`: `obsDecode` `36.0 → 111.9 tok/s`（**`3.11×`**），TPOT `31.94 → 11.86 ms`（**`2.69×`**），卡顿次数 `37 → 8` 次，总墙钟 `104.86 → 79.96 s`；
  - `C=2 512K`: `obsDecode` **`17.3 → 104.8 tok/s`（`6.06×`）**，TPOT **`62.41 → 12.16 ms`（`5.13×`）**，卡顿次数 `64 → 8` 次（max `823 ms`），总墙钟 **`230.77 → 163.97 s`（直降 `66.8 s`）**；
  - `C=1 4K–512K` 零回退（`156.9–198.0 tok/s`，`0` 卡顿，`512K` 墙钟 `122.14 → 81.86 s`）。
- **高并发 `C=4 × 64K` (`out=512, temp=1.0`)**：TPOT 从基线 `53.98 ms` 压至 **`9.62–9.66 ms`（`5.6×`）**，最大单步卡顿从 `4,948 ms` 降至 **`767 ms`（`6.45×`）**，每路均稳态 `103.7–177.4 tok/s`。
- **纯并发 Decode 扩展性（`~70 in / 512 out`，全部 12 档 `0` 次 >200 ms 卡顿）**：
  - Greedy：`BS=1: 197.7`、`BS=2: 351.9`、`BS=4: 424.6`、`BS=6: 507.7`、`BS=8: 513.0`（较 Ph8 `+21.6%`）、**`BS=12: 550.7 tok/s`**（较 Ph8 `470.0` **`+17.2%`**，`maxStall` `1,279 → 161.6 ms` = `7.9×` 更平滑）；
  - Non-Greedy（`temp=1.0, top_k=20, top_p=0.95`）：`BS=1: 176.5`（较 Ph9 `134.4` **`+31.3%`**）、`BS=2: 256.4`、`BS=4: 384.2`、`BS=6: 400.9`、`BS=8: 459.2`（较 Ph8 `+19.8%`）、**`BS=12: 496.1 tok/s`**。
- **交互式短 Prompt 响应性 & 全功能回归**：后台 1024-tok 活跃 decode 期间插入 1K 短 prompt，TTFT 稳定 **`231 ms`**（后台仍维持 `171.7 tok/s`）；Greedy 确定性 / Reasoning / Tool Calling / Vision (`0.41 s`) / CORS / 64K NIAH (`10,828 tok/s`) / 135K NIAH (`8,510 tok/s`) **7/7 ALL PASS**；全量单测 **`211/211 PASS`** + `DISABLE_TPC=1` **`75/75 PASS`**。

#### E. 已部署 19 文件 SHA-256（本地暂存区与服务端 `<SERVER_HOME>/vllm-hpu/vllm-gaudi` 19/19 逐位一致）

- `examples/serve_qwen4_35b_a3b_gaudi2.sh`: `00a63f57057349b1851f0a39ae87601bfc828bfda156025bfda12ec97d9cc264`
- `tools/build_qwen4_tpc.py`: `be1b6b9942edf87111d8b938f5c0ea4e28fea4370e3bbe37fe4042b512fa908d`
- `vllm_gaudi/envs.py`: `caf32a9671eefa4ceb33d6a082e2584301de8ec2141d7c8c85baa0b4b668870c`
- `vllm_gaudi/models/qwen4_moe.py`: `dd3b685e00d72e7a45692b11447cebc8c83ae4dff86bfb78e17f7929d1d726b1`
- `vllm_gaudi/ops/hpu_qwen4_tpc/__init__.py`: `c48b382d165ebc5c3552ac288aba009b4806ebec87debc5a5450565a2597710a`
- `vllm_gaudi/ops/hpu_qwen4_tpc/bridge.cpp`: `ffc7f56cc0e42e43f24611858efa671064ea53fd5f9264fafded48622ecacb57`
- `vllm_gaudi/ops/hpu_qwen4_tpc/glue.cpp`: `e5927e352866e5cb3e15bae778a529ae86abd30c8714dcdd90cb9ae7ee7c8d47`
- `vllm_gaudi/ops/hpu_qwen4_tpc/params.h`: `6961e3a4c365f764f731c4284502773e7be776f9fa75c7482e8a55f3ee17fd58`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_moe_fp8_w13_silu.c`: `2b893399da4e951ecd6f6ae19e2240602087af3c680edfec7ff316b0c8106ba4`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_qsa_idx_s1.c`: `9d687261d2f6f5d683d4202d4e5ca732f9b2a8e58fd75ba548d703f42498ac11`
- `vllm_gaudi/ops/hpu_qwen4_tpc/vllm_vocab_topk_bf16.c`: `adfaa2bcc33f213a0dbef0391c9667e75e440834a58a5307ddd244369963a4b0`
- `vllm_gaudi/platform.py`: `f48a480369fe425f65085cb3d83969f0b8fba0f7be0798cf099a5f490bb8b854`
- `vllm_gaudi/v1/core/sched/hpu_async_scheduler.py`: `61d877f0682341e1c5ef1f14deff441a007018168766fe569b596d3bcc5f2798`
- `vllm_gaudi/v1/core/sched/hpu_scheduler.py`: `c53d2f7fc35ad7736eb71d7a05a5e93b0efe92ef4100edb5bcc704eca579e57f`
- `vllm_gaudi/v1/sample/hpu_rejection_sampler.py`: `4dcf6dab713f3d4eb5cb3c00a22d704749cf9426b932feb9c60bde9d227ea6c0`
- `vllm_gaudi/v1/worker/hpu_model_runner.py`: `4e45e51292c82cd1c130e56c0c9617d5c37c84842a1aa0cce47cce164b15c66e`
- `tests/unit_tests/test_hpu_concurrent_scheduler.py`: `fd474a7649a965e8cbc71566b96a07fccd800f125d86afe2f1ddd70a24de910d`
- `tests/unit_tests/test_hpu_qwen4_decode_prep.py`: `df24c78d16ccaeda18fae4c9d706f1a2d38c3d0d5443f5a79d6a771d2cf92f01`
- `tests/unit_tests/test_hpu_qwen4_tpc.py`: `a15512719db25332df56bf174adc6c3cd50ae0c995f2f685c8d6be73941baf89`

---

### 1.3 更早一轮已验收交付记录（Phase 9：Prefill 算力利用率与长上下文 Roofline 深度优化，提交 `b3a0e531`）

- **状态**：`accepted_committed`（已于 2026-12-08 通过人工验收并合入 `main`；基线 `ebabe124` → `b3a0e531` → Docker 打包与宿主修复 `6c0cb09`）
- **核心改动**：新增 Kernel #20 `vllm_qsa_prefill_topk_summed.c`（`19 → 20` 核，0-LUT，`35 KiB` VLM）、零同步排序鸽巢 3D FP8 Prefill MoE（覆盖 `T<=16384`，`chunk=768`，并修复旧 `moe_bin_pack` 边界错位 bug）、纯 PyTorch SRAM 融合 `HyperConnection`（`T>256`）、行主序零转置 `Conv1d + SiLU`、16H 去重 GDN Prefill、原生 `rms_norm_fast` GDN `RMSNormGated`、单调等价 `topk→softmax` MoE 路由器，以及 QSA Prefill 原生 FP8 `FusedSDPA` + 单张量 K/V 顺序静态编译桶量化（`<=768K`）。
- **关键实测结果**：线上预热 Prefill 全面跃升——4K `13,477`（`2.68×`）、8K `14,657`（`+43.6%`）、64K `10,862`（`+47.8%`）、128K `10,046`（`+54.6%`）、256K `9,177`（`+59.3%`）、512K `8,172 tok/s`（`+64.9%`，TTFT `105.8 → 64.3 s`）；135K NIAH `9,521 tok/s`、534K NIAH `7,526 tok/s` 100% 召回；`198/198` 单测全绿。

---

## 2. 优化里程碑总表（Phase 1–12）

按时间顺序记录 `vllm-gaudi` 对 `Qwen/Qwen4-35B-A3B` 的全栈适配与优化演进（详表见各专题文档）：

| 日期 | 阶段 / 提交 | 优化主题 | 核心改动 | 关键收益与质量结果 | 专题 |
|---|---|---|---|---|---|
| 12-05 | 调研选型 | 推理引擎与 Qwen 审计 | 实证对比 `vllm-gaudi` vs `SGLang`，明确 Habana `1.24.2` 与 `vllm-gaudi` 版本边界及 `Qwen4-35B-A3B` 8 大源码陷阱 | 锁定 `vLLM + vllm-gaudi` 路线与双轨 Roofline 适配计划 | [FRAMEWORK](FRAMEWORK_EVALUATION.md) · [PLAN](QWEN4_35B_A3B_ADAPTATION_PLAN.md) |
| 12-05..06 | Phase 1–2b | HPU 跑通、区域编译与原地 KV | Eager 首跑通 → `PT_HPU_LAZY_MODE=0` 区域编译、零拷贝 `gather_silu_bf16_moe`、融合 HC `down+inject`、编译图内 QSA 原地 `index_copy_`（`58.5×`）、收敛 30 处 GDN 断点 | BS=1 **`1.78 → 40.84 tok/s` (`22.9×`)**；4K–56K NIAH 4/4 100% 精确命中 | [BENCHMARKS §3–4](BENCHMARKS.md) |
| 12-06 | Phase 4 / 4.5 | `dynamic=False` + Selective FP8 + 1L MTP + 1M HBM PLE | 全层 `dynamic=False` 静态图；`moe_lmhead` Safe FP8（`≤0x76` 零 NaN，省 `30.4 GiB` HBM）；1L MTP `K=2` 投机解码；20.5B PLE 量化为 `19.07 GiB` HBM FP8 + 紧凑 GDN（`1.58 GiB`）解锁原生 1M 上下文 | BS=1 `40.84 → 60.20 → 68.1–84.7 tok/s`；Host RAM `45 → 7.4 GiB`（`-83%`）；KV 达 `1.36M` tokens | [BENCHMARKS §2–3](BENCHMARKS.md) · [PLAYBOOK §4–5](OPTIMIZATION_PLAYBOOK.md) |
| 12-06 | Phase 5–6 | 16 枚 TPC-C + 零拷贝 MoE + 2 阶段 QSA + 零重编译 | 单文件代理 `libvllm_qwen4_tpc_bundle.so` 落地 16 核 TPC-C（GDN/HC/MoE/QSA/PLE）；全上下文共享 1 张 Decode 图 + 跳过 16 GiB 死 `attn_bias` + `fadvise(DONTNEED)` 根治页缓存驱逐 Recipe | 短文 BS=1 贪心 **`130.4–145.0 tok/s`**（`~15.3 ms/step`）；消除 8K–262K 退化与显存驱逐 | [PLAYBOOK §2, §6](OPTIMIZATION_PLAYBOOK.md) |
| 12-06..07 | Phase 7 | 17 核 TPC + Prefill 2× 重构 + 融合采样/Prep | Kernel #17 `qsa_prefill_score_topk`（`5.1×`）、Direct-Slice `tc=128` Rec2×2 GDN（`3.19×`）、Regime-1 + Tile-Union 稀疏 GQA、MTP Prefill 快路径（`40×`）、单 DMA+单图 Decode Prep、融合非贪心 Top-K/P 拒绝采样 | BS=1 贪心 **`163–180`** / 非贪心 **`137–162 tok/s`**；Prefill `4,140 → 9,487 tok/s` | [BENCHMARKS §3](BENCHMARKS.md) |
| 12-07 | Phase 8 (`ebabe124`) | 19 核 TPC + 鸽巢 3D MoE + 全 1M Tile-Union + 防碎块调度 | 零拷贝 TPC MoE 提至 `T≤128` + `MAX_NUM_SEQS=12` 精确分桶；`VLLM_HPU_MIN_PREFILL_CHUNK=2048` 防碎块；Kernel #18/#19 鸽巢 3D Prefill MoE；全 1M 双层 `t_q=32/16` 头共享 Tile-Union；40L 标量 FP8 预填充 | 纯 Decode BS=8 `421.8` / BS=12 `470.0 tok/s`；`C=8 8K` Prefill **`4.09×`**；24/24 并发矩阵零失败；193/193 单测 | [BENCHMARKS §3, §13](BENCHMARKS.md) |
| 12-08 | Phase 9 (`b3a0e531` → `6c0cb09`) | 20 核 TPC + Prefill Roofline 压榨 + Docker 打包 | Kernel #20 `qsa_prefill_topk_summed`（0-LUT）；排序鸽巢 MoE 扩至 `T≤16384`；纯 PT HC + 行主序 Conv1d + 16H GDN + `rms_norm_fast`；单张量静态编译 FP8 KV 桶量化 + 原生 `fp8_sdpa`（`<=768K`） | 4K–512K Prefill **`13,477 / 14,657 / 10,862 / 10,046 / 9,177 / 8,172 tok/s`**（`+39%..+168%`）；534K NIAH `7,526 tok/s`；198/198 单测 | [BENCHMARKS §14](BENCHMARKS.md) |
| 12-13 | Phase 10 (`a0f755e1`) | 21 核 TPC + 并发 Decode 优先调度 + P0–P2 + MTP 异步修复 | 修复 MTP `draft_vllm_config` 篡改主引擎 `async_scheduling=False`；按 Token 比例缩放的 Decode 优先调度（绕过上游 `prefill_capacity_bound`）+ 单步单 Prefill + 128 对齐；P1 固定容量 Decode Prep；P2a 3-query 融合 QSA `s1`；P2b 4 路 VPU 流水 `w13_silu`；P2c **Kernel #21 `vllm_vocab_topk_bf16`** + 唯一 `PyCodeObject` 根治采样器 `recompile_limit=8` 悬崖 | `C=2 512K` Decode **`17.3 → 104.8 tok/s` (`6.06×`)**、TPOT `62.41 → 12.16 ms` (`5.13×`)；`C=4 64K` TPOT `53.98 → 9.62 ms` (`5.6×`)；纯 Decode **`BS=12 550.7 / 496.1 tok/s`**（`0` 卡顿）；**`211/211`** 单测全绿 | [BENCHMARKS §15](BENCHMARKS.md) · [PLAYBOOK](OPTIMIZATION_PLAYBOOK.md) |
| 12-13 | Phase 11 (`4fd3afc` → `51cfbe1`) | 23 核 TPC + 500K 内单卡 Prefill 全栈重构（W0–W3） | W0 分离 Prefill/Decode 预算（`CAP=8192/MNBT=8320`）+ 续块比例缩放 + `INTERVAL=48` + 极小尾块绕过 + `5120/6144` 桶 + 9 处 `PyCodeObject` 隔离；W1 MoE `scatter_` + GDN `blk=64` 混合求逆；W2 精确尾块桶/逆序扫描 + **Kernel #20 v2 SWAR**；W3 `macro_m=128/64` + **`5 GiB` 虚拟映射 FP8 KV 影子缓存** + **编译态 2D 位移槽位解析 (`8.5×`)** + **Kernel #22/#23 2 阶段 0-LUT SIMD 去重与位平面展开 (`7.8–9.6×`)** | `C=1` 全线反超 Ph9/Ph10（`64K 11,354`、`256K 9,893`、`512K 8,988 / 58.3s` 省 `-7.27s`）；`C=2` 全档 **`+11%~+67.5%`**；纯 Decode 反升 **`BS=1 211.8/188.1`、`BS=12 593.3/562.8`**；`64K/135K/535K` NIAH 100%；**`221/221`** 单测全绿 | [PHASE11_PREFILL_PLAN](PHASE11_PREFILL_PLAN.md) · [BENCHMARKS §16](BENCHMARKS.md) |
| 12-15 | Phase 12 Stage 0 (`346c373`) | 27 核 TPC + 2 TB/s 转置 MoE + 0-LUT BF16 GDN + Tile-Max QSA | 新增 `#24–#27` 转置 `[E,K,N]` 24-TPC 外积去重 MoE（`1.83–2.06 TB/s`）；重写 0-LUT `76 KiB` VLM 原生 BF16 GDN（`1.37–1.56×`）；实测标定默认 `tilemax (128/768)` QSA Prefill | **`BS=12 Greedy 700.3` / Non-Greedy `659.5 tok/s`**（首次破 700）；Prefill `64K–262K` 跃升 **`16.1K–16.4K tok/s` (`+33%~+59%`)**；3-NIAH `9/9` | [PHASE12 §7–8](PHASE12_DIRECT_SURPASS_PLAN.md) · [BENCHMARKS §17](BENCHMARKS.md) |
| 12-16 | Phase 12 Stages 1–3 (`9feb3f7`) | **Embedded Direct 三引擎（64 核）+ 48 MiB SRAM + 2 MiB THP PLE + Async Pipelined Direct** | 嵌入式 SCAL Direct 运行时直接驱动 `5×EDMA \|\| 2×MME \|\| 24×TPC` 与 48 MiB SRAM（64 枚 0-LUT Direct 核）；`19.07 GiB` FP8 PLE 迁入 2 MiB THP Host PMMU（0 HBM）；40L Streaming Rolling-SRAM Direct Prefill + GDN 尾块竞态根治（`54/54` 数值 PASS）；双缓冲零同步 Async Pipelined Greedy & Non-Greedy Top-K/P Direct Decode（Host 提交 `0.13–0.31 ms`, `sync=0`） | 稳态 Greedy **`BS=1 260.4 / BS=4 556.0 / BS=8 719.8 / BS=12 787.8 tok/s`**（纯 Decode **`838 tok/s`**, 反超 `GaudiInfer`）；多样 Non-Greedy **`BS=12 757.8 tok/s`**；Prefill **`32K–512K 22.6K–23.7K tok/s`**（+45–50%）；356K 3-NIAH `9/9` | [PHASE12 §9](PHASE12_DIRECT_SURPASS_PLAN.md) · [BENCHMARKS §18](BENCHMARKS.md) |
| **12-16..17** | **Phase 12 Post-Direct + Docker 发布 (`741d064` → `2142258`)** | **并发 `INTERVAL=4` + `1M` 影子池/回收 + 全量 MME 预热 + Benchmark 修复 + 容器化发布** | 修复 `local-llm-server/llm-api-benchmark` Qwen4 关思考正则（`8cadef7`）；Pareto 标定 `INTERVAL: 48 → 4`；FP8 影子池扩至 `8192` 块（`1M / 10 GiB` 自动 HBM 护栏）+ Decode-only 实时回收（主 KV `1.42M` 无损 BF16）；补全 Direct MME `nt=1..16` 与全量 Decode 桶预热；修复 `direct_hc_gate_mix_quant.c` 常量开关、持久化 `MME_DESC_CACHE`、新增 `Makefile`（`:gaudi2-1.24.2-qwen4` + 分阶段推送）与发布 Skill | 线上 `:8000` `C=1 4K` **`+369%`**、`C=2 32K–524K` Prefill **`21.1K–22.2K tok/s` (`+44%~+169%`)**、Decode **`+6%~+35%`**、TTFT2 **`-36%~-66%`**（`524K -29.4 s`, 0 Synapse 回退）、`not warmed-up=0`、`214/214` 单测；镜像 `9f579b03d639` 全量推送并在 `:8000` 实机容器化上线 | [PHASE12 §10](PHASE12_DIRECT_SURPASS_PLAN.md) · [BENCHMARKS §19](BENCHMARKS.md) · [Skill](../.agents/skills/vllm-gaudi-release/SKILL.md) |

---

## 3. 剩余高杠杆优化方向与边界

单卡 Gaudi2 HL-225 上，**Embedded Direct 三引擎**已将稳态纯 Decode（`BS=1 260.4 / BS=12 787.8–838 tok/s`）、多样 Non-Greedy Decode（`BS=1 212–241 / BS=12 699–758 tok/s`）、长上下文 Prefill（`32K–512K 22.5K–23.7K tok/s`，`~350 ms/8K chunk`）与单卡并发混排（`C=2 32K–524K` Prefill `21.1K–22.2K tok/s`、`C=2 524K` 观测 Decode `108.3–116.6 tok/s` 达单卡物理下限 `93–99.7%`）全面推近硬件屋顶。后续具备实质杠杆的方向如下：

| 优先级 | 方向 | 现状与剩余空间 | 约束与准入条件 |
|---|---|---|---|
| **P1** | **双卡 Gaudi2 并行扩展（DP=2 或 1P1D 分离）** | 当前服务器配备双卡 Gaudi2（AIP 0 空闲）；单卡下即使 Direct 8K chunk 已压至 `~350 ms`，重 Prefill 与活跃 Decode 仍需分时共享单卡。双卡 **DP=2** 可直接将并发吞吐与长文服务能力翻倍；**1P1D（AIP 0 专跑 Prefill + AIP 1 专跑 Decode + KV 传输）**可彻底消除并发混排时 `~380 ms` 周期性 chunk 间隔并释放单卡 `C=2 524K` 物理限制 | DP=2 接入成本最低、立竿见影；1P1D 需实测双卡间 PCIe / RoCE KV 传输延迟收益 |
| **P2** | **Host RAM 前缀缓存（`64 GiB` 级别）与多轮长文复用** | 当前原生 `1M` 配置默认关闭 `--enable-prefix-caching` 以保单卡 HBM 容量（剩余 ~65 GiB Host RAM 未用作长文 KV 缓存）；多轮超长对话场景接入 Host 前缀缓存可实现秒级 TTFT | 需兼容紧凑 GDN / QSA 压缩索引 / PLE 三套状态的持久化快照与恢复 |
| **P3** | **按语料频次重排的 MTP 词表 Shortlist** | 248K `lm_head` 在 Decode 与 MTP 中仍占可观带宽；此前已证伪朴素前 `64K` ID 截断（丢中文高频词），需离线构造频次重排映射表 | 需实测中英代码多语种接受率损失 `< 1%` 且保持精确目标验证分布 |
| **P4** | **更高并发批次（`BS > 12`）Direct 内存与分桶扩展** | 当前 `MAX_NUM_SEQS=12`（`T≤36`）全部由 Direct 3-Engine 全量预热覆盖；若扩展至 `MAX_NUM_SEQS=24..32`，需同步校准 Direct QSA/MoE 桶与 HBM KV 预算 | 需配合长文并发压力矩阵回归 |

---

## 4. 失败/撤回候选何时值得重测

汇总 Phase 1–12 全部经实机 A/B 否决的方案，避免后续重复踩坑（仅当**重启条件**满足时才值得重新实验）：

| 历史失败/撤回路径 | 实测否决原因 | 重启条件 |
|---|---|---|
| **Direct `MTP_TOKENS=3` & `VLLM_QWEN4_SUFFIX_DRAFT=1`（Ph12）** | Direct 3-Engine 下 `BS=1..12` Greedy + Non-Greedy 20 项实机 A/B 中 `MTP=2` 在 **19/20 项领先 `+6.5%~+17.4%`**；内置 1L MTP 已覆盖高重复场景，16-gram 后缀草稿未带来净收益 | 仅当模型具备 2+ 层原生 MTP 权重或特定超长精确复制任务时重测 |
| **Direct `direct_moe_plan256_fast.c` 纯 `s_i32_st_g` 写 SRAM（Ph12 W2A）** | 标量写 SRAM 在实机微基准反慢 **`3.7×`**（`45 → 168 µs`）；改用 8 路预取入 SLM + 12 KiB VLM 256B 向量刷写后 100% bit-exact 提速 `1.10–1.12×` | 永久放弃标量写穿 SRAM |
| **Direct 下沿用 Synapse 时代 `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=48`（Ph12 Post）** | Direct 8K chunk 仅 `~350 ms`（快于旧 Synapse 2×+），`IV=48` 导致第 2 路并发每 chunk 干等 48 步 Decode，`C=2` 观测 Prefill 跌至 `13K`；经四档 Pareto 扫描重标定为 `4` 后全档位最优 | 仅当单流延迟优先级远高于并发吞吐时按需覆盖为 `8–16` |
| **HyperConnection `rms_norm_fast`（`VLLM_QWEN4_HC_FAST_NORM`, Ph11）** | 孤立 norm 微基准省 `-17.5 ms`，但因 `rms_norm_fast` 仅受 1D 权重需外乘 `w_p1_bf16`，在完整 `combine_and_mix`（返回 `x_grp`）与 `Qwen4DecoderLayer` 编译图内破坏 Synapse SRAM 融合，反慢 **`+33.3 ms`（模块）/ `+48 ms/chunk`（全模型）** | 仅当 `rms_norm_fast` 原生支持多流 2D 权重且可与残差加融合时重测 |
| **自定义 TPC `vllm_moe_pigeonhole_map.c` & 2-Pass MoE 静态主池（Ph11）** | 真实权重路由极端幂律（`ovf256` 中位数 `87.3%`）；TPC 路由核孤立虽快（`0.184 ms`），放进完整 MoE 图仅省 `-0.003 ms`（Synapse 已将路由藏在 MME/DMA 流水线下） | 仅当硬件支持无拷贝 grouped GEMM 时重测 |
| **QSA Indexer FP8 `fp8_gemm_v2` 打分 & Query 聚类重排 & FP8 Regime-1 扩 32K（Ph11）** | FP8 打分 `2.181 ms` 比 BF16 `1.013 ms` **慢 `2.15×`** 且召回跌至 `96.15%`；Query 聚类破坏局部性使 `|U|` 反增 `+11%~+57%`；FP8 R1 @ 32K `238.1 ms` 慢于 Tile-Union `192.9 ms` | 不建议重测 |
| **Kernel #22 标量 `s_i32_st_g` 与单核内 `st_tnsr_sqz → ld_tnsr`（Ph11）** | 标量跨行写穿退化至 `466–1299 ms`；同核 `st_tnsr_sqz` 后紧跟 `ld_tnsr` 触发异步 HBM RAW 竞争，且单核多瓦片每片 `reset_sqz_cntr` 触发 ST 流水竞争；已由 **1D 连续流 SQZ + 2 阶段 Synapse 同步 #22+#23**（`4.0–4.9 ms`）根治 | 永久放弃标量写穿与同核 SQZ 回读 |
| **小瓦片鸽巢 MME（`tile_sz=4/8/16`）用于 `T=3..36`（Ph10）** | `index_select` 拷贝权重至临时张量，40L 耗时 `17.6–32.5 ms`，全面弱于零拷贝流式 TPC（`2.97–24.6 ms`） | 仅当硬件/驱动支持无拷贝 grouped GEMM（指针数组直读分散权重）时重测 |
| **零拷贝专家分组 TPC-C MoE（`w13_grouped` / `w2_grouped`, `G_MAX=4`, Ph10）** | 精度正确（`cos=0.999998`），但实测反慢 `0.40–0.76×`（`T=36` 偏斜 `32.31` vs `24.61 ms`、均匀 `41.48` vs `24.34 ms`），因低 `T` TPC MoE 为 **VPU 流水线受限**，非纯 HBM 带宽受限 | 仅当单批命中同专家 token 数远大于 4（如 `BS≥32`、`T≥96`）且可改用 MME 瓦片时考虑 |
| **`vllm_moe_fp8_w2_reduce.c` 4 行同步 MAC（Ph10）** | 与既有 4 路 `q0..q3` 展开叠加造成 VRF 压力，`10.91` vs `10.68 ms` 略慢，已回退 | 新版 `tpc-clang` 改善 VRF 寄存器分配后可复测 |
| **QSA Decode `s1` v2（`k_vlm[32]` 动态广播）/ v3（3D 网格）& `s2` BF16 基数（Ph10）** | `s1` v2 VLIW 停顿达 `18.92 ms`；v3 `10.75 ms` 慢于最终 2D 3-query 融合版 `9.15 ms`；`s2` BF16 基数因 1 ULP `0.0625` 翻转 3 处边界 tie 破坏精确单测且 `s2` 启动受限 `0.0 ms` 收益 | 不建议重测 |
| **平坦（非按 Token 比例）`VLLM_HPU_PREFILL_SCHEDULE_INTERVAL=64`（Ph10）** | 对 `~100 tok` 并发短聊天施加 63 步等待会把 `BS=4..12` 串行退化为 `BS=1`；改为按 `min(rem, max_batched) / max_batched` 比例缩放后短长通吃 | 不建议重测 |
| **All-Main FP8（Decode 小矩阵全量化，Ph4）** | 动态量化每层增加 `30–45 µs` TPC，BS=1 反慢 `10–13 ms/步`（`47.5` vs `57.2 tok/s`） | 仅在 `M≥1024`（已用双精度 Prefill FP8）或引入静态激活 scale 时考虑 |
| **逐通道 `B_scale [N]` 用于 Prefill `GDN_qkvz`/`QSA_qkv`（Ph8）** | 迫使 Synapse 插入独立 TPC 后缩放 pass，反慢 `+0.8..+7.0 ms`；改 `[1]` 标量尺度后净赚 `1.46–1.57×` | 仅当 `fp8_gemm_v2` 支持内联逐通道 scale 时重测 |
| **Decode Super-Block（`SB=4/10/20/40`，Ph6）** | 破坏 Synapse 调度与 SRAM 复用：`193.2 → 181.9 / 154.1 / 126.1 tok/s` | 新版 Synapse 消除大图退化时重测 |
| **手动 GQA 折叠 `fold=True` / 双遍 LSE / Hot-Cold `HC64` / TPC 算分页 GQA（Ph7–8）** | `fold=True` 令掩码流量暴涨 `16×`；双遍 LSE 重读 KV；`HC64` 真实路由不够集中；TPC 算 `275 GFLOPs` 算力不匹配 | 永久放弃 / 仅对更高稀疏度模型重测 `HC64` |
| **朴素前 `64K` 词表 MTP Shortlist & 1L MTP `K=3`（Ph4–5）** | Qwen4 常用中文延伸至 `~130,560`，前 64K 仅覆盖 `74.51%`；1L `K=3` 第 3 位接受率仅 `9.8–27.5%` | Shortlist 需按语料频次重排；`K=3` 需 2+ 层 MTP 权重 |
| **自定义 TPC `vllm_gdn_conv_prefill_silu.c` & `gdn_out/qsa_out/shared/router` 标量 FP8（Ph9）** | 2× `float64 tanh` TPC (`18.0 ms`) 慢于原生 BF16 LUT `F.silu` 行主序 PyTorch (`14.3 ms`)；外围投影 FP8 净收益 `-3.9..0.0 ms` | 保持纯 PyTorch 行主序与 BF16 投影 |
| **MoE 权重标量 scale & `tile_sz=192/256`（Ph9）** | 标量 scale 仅省 `1.3 ms/40L`；`tile_sz=192/256` 耗时 `180 ms` 慢于 `tile_sz=128, chunk=768`（`161.7 ms`） | 保持逐通道 `scale_inv` + `tile_sz=128, chunk=768` |
