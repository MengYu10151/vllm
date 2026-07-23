#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/raid/models/DeepSeek-V4-Pro}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4-Pro}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
TP_SIZE="${TP_SIZE:-4}"
PP_SIZE="${PP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-2}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-70000}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-26624}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.94}"
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES:-32534347776}"
OFFLOAD_GROUP_SIZE="${OFFLOAD_GROUP_SIZE:-16}"
OFFLOAD_NUM_IN_GROUP="${OFFLOAD_NUM_IN_GROUP:-15}"
OFFLOAD_PREFETCH_STEP="${OFFLOAD_PREFETCH_STEP:-2}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,4,1,5,2,6,3,7}"
export VLLM_DSV4_POST_GEMM_DEFAULT_FIRST=1
export VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=1024
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

exec vllm serve "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trust-remote-code \
  --distributed-executor-backend mp \
  --tensor-parallel-size "${TP_SIZE}" \
  --pipeline-parallel-size "${PP_SIZE}" \
  --data-parallel-size "${DP_SIZE}" \
  --enable-expert-parallel \
  --enforce-eager \
  --numa-bind \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY_BYTES}" \
  --kv-cache-dtype fp8_e4m3 \
  --enable-prefix-caching \
  --long-prefill-token-threshold 0 \
  --offload-backend prefetch \
  --offload-group-size "${OFFLOAD_GROUP_SIZE}" \
  --offload-num-in-group "${OFFLOAD_NUM_IN_GROUP}" \
  --offload-prefetch-step "${OFFLOAD_PREFETCH_STEP}" \
  --offload-params \
    w13_weight \
    w2_weight \
    w13_weight_scale \
    w2_weight_scale \
  --attention-backend FLASHINFER_MLA_SPARSE_DSV4 \
  --no-enable-flashinfer-autotune \
  --moe-backend deep_gemm \
  --linear-backend deep_gemm \
  --all2all-backend allgather_reducescatter \
  "$@"
