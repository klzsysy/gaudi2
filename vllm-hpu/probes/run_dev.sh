#!/usr/bin/env bash
# Dev-card launcher for offline Qwen4 probes (uses ~/vllm-hpu/vllm-gaudi-dev on a chosen module).
set -euo pipefail
BASE="${HOME}/vllm-hpu"
DEV="${DEV_REPO:-${BASE}/vllm-gaudi-dev}"
export HABANA_VISIBLE_MODULES="${HABANA_VISIBLE_MODULES:-7}"
export PYTHONPATH="${DEV}:${PYTHONPATH:-}"
CACHE="${DEV_CACHE:-${HOME}/.cache/vllm-gaudi-qwen4-dev}"
mkdir -p "${CACHE}/recipes" "${CACHE}/vllm"
export PT_HPU_LAZY_MODE=0
export PT_HPU_ENABLE_SYNAPSE_INPUT_REUSE=0
export PT_HPU_RECIPE_CACHE_CONFIG="${CACHE}/recipes,false,4096,false"
export GC_KERNEL_PATH="${DEV}/build/hpu/libvllm_qwen4_tpc_bundle.so"
export VLLM_CACHE_ROOT="${CACHE}/vllm"
export VLLM_QWEN4_PLE_MODE=auto
export VLLM_GRAPH_RESERVED_MEM=0.05
export VLLM_GDN_COMPUTE_FP32=1
export VLLM_HPU_FSDPA_Q_TILE_ENABLE=1
export VLLM_HPU_BF16_MOE_GATHER=1
export VLLM_HPU_DROP_WEIGHT_PAGE_CACHE=1
export VLLM_HPU_MIN_PREFILL_CHUNK=2048
export OMP_NUM_THREADS=4
export VLLM_SKIP_WARMUP=true
export VLLM_ENABLE_V1_MULTIPROCESSING=0
trap '' PIPE
exec "${BASE}/.venv/bin/python" "$@"
