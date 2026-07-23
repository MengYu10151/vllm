# DeepSeek V4 Pro on one SM120 node

This directory reproduces the single-node DeepSeek V4 Pro prefill benchmark
used for the `dsv4-sm120-offload-repro` branch.

## Source and runtime

- vLLM base commit:
  [`8f86f425`](https://github.com/vllm-project/vllm/commit/8f86f425102cee08745462615d54115eee275f9f)
- CUDA: 13.2
- B12X revision: `fe06f49`
- FlashInfer revision: `801d57a`
- Hardware: one node with eight SM120/SM121 PCIe GPUs
- Model: DeepSeek V4 Pro FP8

The B12X and FlashInfer revisions must be installed in the vLLM environment
before starting the server. Build vLLM from this branch in the same environment:

```bash
uv venv --python 3.12
VLLM_USE_PRECOMPILED=0 uv pip install -e . --torch-backend=auto
```

## Changes in this branch

1. The target hidden-state buffer for MTP is allocated and updated only when
   speculative decoding is configured. With `max_num_batched_tokens=13312`,
   this releases about 0.711 GiB per GPU when MTP is disabled.
2. `VLLM_DSV4_POST_GEMM_DEFAULT_FIRST=1` forces the default-stream Q branch to
   be enqueued before the independent indexer/compressor branches. In an
   isolated 64K A/B run, this changed prefill throughput from 5404.40 to
   5623.52 tokens/s (+4.05%).

## Serving profiles

Both profiles use:

- TP2 / DP4 / PP1 / EP8
- `CUDA_VISIBLE_DEVICES=0,4,1,5,2,6,3,7`
- prefetch weight offload: group size 16, 15 offloaded layers, prefetch step 2
- B12X PCIe DMA with BF16 transfer and in-place staging
- DeepGEMM MoE and `allgather_reducescatter`
- `gpu_memory_utilization=0.94`
- FP8 E4M3 KV cache

The long-context profile is shared by the 4K through 90K points. The 2K point
uses a short-context profile:

| Profile | ISL | Max model length | Max sequences | Max batched tokens | KV cache |
| --- | --- | ---: | ---: | ---: | ---: |
| `short` | 2K | 4096 | 40 | 16640 | 23 GiB |
| `long` | 4K-90K | 94208 | 32 | 13312 | 24 GiB |

Start the long-context service:

```bash
MODEL_PATH=/models/DeepSeek-V4-Pro \
PROFILE=long \
bash examples/online_serving/deepseek_v4_sm120_offload/serve.sh
```

Use `PROFILE=short` to reproduce the 2K point.

## Benchmark

The benchmark uses prefix ratio 0.8. Concurrency is
`ceil(64K / new_compute_length)`, and `BENCH_DP_SIZE=8` is the benchmark's
request-scaling factor, not the model's DP size. Each concurrency slot sends
one request (`WORKLOAD=1`).

In a second terminal, run the long-context sweep:

```bash
MODEL_NAME=DeepSeek-V4-Pro \
ISL_LIST_K="4 8 16 32 40 50 64 90" \
bash examples/online_serving/deepseek_v4_sm120_offload/benchmark.sh
```

After restarting the server with `PROFILE=short`, reproduce the 2K point with:

```bash
MODEL_NAME=DeepSeek-V4-Pro \
ISL_LIST_K=2 \
bash examples/online_serving/deepseek_v4_sm120_offload/benchmark.sh
```

The script downloads the same `prefill_throughput.py` used by the original
experiment, limits the sweep to prefix ratio 0.8, and writes one JSON result per
input length. See `reference_results.csv` for the measured values. The x-axis
value used in reports is:

```text
new_compute_length = prompt_length * (1 - prefix_ratio)
```
