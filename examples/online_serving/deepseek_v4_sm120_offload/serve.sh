#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-deepseek-ai/DeepSeek-V4-Pro}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4-Pro}"
PROFILE="${PROFILE:-long}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

case "${PROFILE}" in
  short)
    max_model_len=4096
    max_num_seqs=40
    max_num_batched_tokens=16640
    kv_cache_memory_bytes=$((23 * 1024 * 1024 * 1024))
    ;;
  long)
    max_model_len=94208
    max_num_seqs=32
    max_num_batched_tokens=13312
    kv_cache_memory_bytes=$((24 * 1024 * 1024 * 1024))
    ;;
  *)
    echo "PROFILE must be short or long" >&2
    exit 64
    ;;
esac

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,4,1,5,2,6,3,7}"
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_USE_B12X_SPARSE_INDEXER=1
export VLLM_USE_B12X_MHC=1
export VLLM_USE_B12X_FP8_GEMM=1
export VLLM_USE_B12X_WO_PROJECTION=1
export VLLM_USE_B12X_MOE=1
export VLLM_USE_B12X_PCIE_DMA=1
export B12X_PCIE_DMA_INPLACE=1
export VLLM_ENABLE_PCIE_ALLREDUCE=1
export VLLM_PCIE_ALLREDUCE_BACKEND=b12x
export VLLM_DSV4_POST_GEMM_DEFAULT_FIRST=1
export VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=1024
export VLLM_DEEP_GEMM_PDL=1

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 4 \
  --enable-expert-parallel \
  --enforce-eager \
  --numa-bind \
  --max-model-len "${max_model_len}" \
  --max-num-seqs "${max_num_seqs}" \
  --max-num-batched-tokens "${max_num_batched_tokens}" \
  --gpu-memory-utilization 0.94 \
  --kv-cache-memory-bytes "${kv_cache_memory_bytes}" \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --max-num-partial-prefills 1 \
  --max-long-partial-prefills 1 \
  --long-prefill-token-threshold 0 \
  --offload-backend prefetch \
  --offload-group-size 16 \
  --offload-num-in-group 15 \
  --offload-prefetch-step 2 \
  --offload-params \
    w13_weight \
    w2_weight \
    w13_weight_scale \
    w2_weight_scale \
  --moe-backend deep_gemm \
  --linear-backend deep_gemm \
  --all2all-backend allgather_reducescatter \
  "$@"
