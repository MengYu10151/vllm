# DS V4 SM120 BF16 + DeepGEMM source build

This branch reproduces the source files present in
`local/vllm-dsv4-v16:bf16-deepgemm-dp8-repro-20260730`.

## Pinned components

- vLLM base revision: `8f86f425102cee08745462615d54115eee275f9f`
- DeepGEMM: upstream `a6b593d2826719dcf4892609af7b84ee23aaf32a`
- FlashInfer toolchain: `801d57a08958c13d375ddbb6be3be4808f48a708`
- B12X toolchain: `fe06f494719267fa3b399878b67caffb915dbdc4`
- PyTorch: `2.12.0+cu132`
- CUDA: `13.2`

DeepGEMM itself is unmodified. The vLLM integration layer exposes runtime
controls for DeepGEMM PDL, SM count and tensor-core utilization.

## vLLM changes

1. Allocate and update the MTP hidden buffer only when speculative decoding
   is enabled.
2. Permit the DeepGEMM MegaMoE path on SM120 in addition to SM100.
3. Expose input/post-GEMM default-stream ordering controls.
4. Expose DeepGEMM PDL, SM-count and tensor-core-utilization controls.
5. Add the DS V4 `sqrtsoftplus` Top-K Triton fast path.
6. Add FlashInfer MoE token chunking, empty-input handling and PDL/finalize
   controls.
7. Zero DP-padded input IDs and guard EP fault-tolerance lookup for size-one
   EP groups.

## Build

Clone this private repository and check out this branch, then run from the
repository root:

```bash
DOCKER_BUILDKIT=1 docker build \
  --network host \
  --progress plain \
  -f docker/Dockerfile.dsv4-sm120-bf16-deepgemm \
  -t local/vllm-dsv4-v16:bf16-deepgemm-source-repro .
```

`MAX_JOBS` and `NVCC_THREADS` can be adjusted for the build host:

```bash
DOCKER_BUILDKIT=1 docker build \
  --build-arg MAX_JOBS=32 \
  --build-arg NVCC_THREADS=4 \
  -f docker/Dockerfile.dsv4-sm120-bf16-deepgemm \
  -t local/vllm-dsv4-v16:bf16-deepgemm-source-repro .
```

The Dockerfile rebuilds both DeepGEMM and vLLM from source and validates the
installed vLLM source files against the original image SHA256 manifest.
