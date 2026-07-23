FROM vllm/vllm-openai:nightly@sha256:9894a751bdd23059d922cab4d4a27e826fb0a69dad743bab6346dcb7c801533e

LABEL org.opencontainers.image.source="https://github.com/maureen1111/vllm"
LABEL local.vllm.base_commit="387189c42997b27e2c04b5d97ef8190ffa2bf909"
LABEL local.vllm.patch_commit="02917ee53"
LABEL local.flashinfer.topk256_prs="3817,3834"

COPY vllm/envs.py /usr/local/lib/python3.12/dist-packages/vllm/envs.py
COPY vllm/utils/multi_stream_utils.py \
    /usr/local/lib/python3.12/dist-packages/vllm/utils/multi_stream_utils.py
COPY vllm/models/deepseek_v4/attention.py \
    /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py
COPY vllm/models/deepseek_v4/nvidia/model.py \
    /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py
COPY examples/online_serving/deepseek_v4_sm120_nightly/patch_flashinfer_topk256.py \
    /tmp/patch_flashinfer_topk256.py
COPY examples/online_serving/deepseek_v4_sm120_nightly/serve_offload.sh \
    /usr/local/bin/serve-dsv4-sm120

RUN python3 /tmp/patch_flashinfer_topk256.py && \
    chmod +x /usr/local/bin/serve-dsv4-sm120 && \
    python3 -m py_compile \
      /usr/local/lib/python3.12/dist-packages/vllm/envs.py \
      /usr/local/lib/python3.12/dist-packages/vllm/utils/multi_stream_utils.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/attention.py \
      /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/model.py
