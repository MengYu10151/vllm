#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/raid/models/DeepSeek-V4-Pro}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4-Pro}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,4,1,5,2,6,3,7}"
export VLLM_DSV4_POST_GEMM_DEFAULT_FIRST=1
export VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=1024
export VLLM_USE_V2_MODEL_RUNNER=0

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
  --max-model-len 94208 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 13312 \
  --gpu-memory-utilization 0.94 \
  --kv-cache-memory-bytes 25769803776 \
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
  --attention-backend FLASHINFER_MLA_SPARSE_DSV4 \
  --moe-backend deep_gemm \
  --linear-backend deep_gemm \
  --all2all-backend allgather_reducescatter \
  "$@"
