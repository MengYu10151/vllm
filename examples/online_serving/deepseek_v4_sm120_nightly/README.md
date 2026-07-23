# DeepSeek V4 Pro on SM120 from vLLM Nightly

This recipe derives from the official vLLM nightly image at commit
`387189c42997b27e2c04b5d97ef8190ffa2bf909`.

The base image already contains:

- DeepGEMM commit `a6b593d2826719dcf4892609af7b84ee23aaf32a`, which includes
  DeepGEMM PR 324 for SM120.
- The upstream FlashInfer sparse MLA implementation for SM120.
- The graph-safe multi-token decode fix from FlashInfer PR 3871.

This derived image adds:

- FlashInfer PR 3817's SM120 sparse-MLA decode dispatch for `topk=256`.
- FlashInfer PR 3834's SM120 sparse-MLA prefill dispatch for `topk=256`.
- No-MTP memory allocation guards for DeepSeek V4.
- Optional default-stream-first post-GEMM scheduling, enabled by
  `VLLM_DSV4_POST_GEMM_DEFAULT_FIRST=1`.
- A memory-safe 64K serve profile that disables the maximum-shape
  FlashInfer autotune warmup while keeping the FlashInfer sparse MLA backend
  enabled.

The old experimental B12X backend is not part of upstream vLLM and is not
included in this image. This recipe tests the official FlashInfer and DeepGEMM
path.

## Build

```bash
docker build \
  -f examples/online_serving/deepseek_v4_sm120_nightly/Dockerfile \
  -t local/vllm-dsv4-sm120:nightly-387189c-topk256-r2-20260723 \
  .
```

## Serve

```bash
docker run --rm --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /raid:/raid \
  local/vllm-dsv4-sm120:nightly-387189c-topk256-r2-20260723 \
  serve-dsv4-sm120
```

The default script profile is the 64K anchor configuration: single-node
TP4/DP2/PP1/EP, a 70000-token model limit, 30.3 GiB fixed KV cache, and 6144
max batched tokens. The smaller prefill chunk keeps the fused qnorm activation
peak within the remaining execution headroom. The official nightly currently
cannot combine the old
94208-token limit with enough warmup headroom on this 96 GB setup, so 90K
inputs need a separate memory-tuning profile. The parallel and memory settings
can be overridden with environment variables, for example
`TP_SIZE=4 DP_SIZE=1` for a four-GPU functional smoke test.

## Strict 64K benchmark

Use the strict runner for the 64K, prefix-ratio 0.8 anchor. It preserves the
original benchmark's `new_compute_length`, concurrency, workload, and
`dp_size` multiplier calculation, but refuses to write a result unless every
HTTP/SSE request succeeds and returns an output token.

Here `--dp-size` keeps the legacy benchmark meaning: it multiplies the number
of client requests and defaults the prefix warmup count to `2 * dp_size`. It
does not describe the server's actual DP topology, which is DP2 in the default
serve profile.

```bash
python3 \
  examples/online_serving/deepseek_v4_sm120_nightly/strict_prefill_benchmark.py \
  --base-url http://127.0.0.1:8000 \
  --model DeepSeek-V4-Pro \
  --input-length-k 64 \
  --prefix-ratio 0.8 \
  --chunk-size-k 64 \
  --dp-size 8 \
  --save-dir /raid/vllm_nightly_dsv4_20260723/results
```
