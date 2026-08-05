import hashlib
import importlib.metadata as metadata
from pathlib import Path

import deep_gemm
import flashinfer
import torch
import vllm


SITE_PACKAGES = Path("/opt/venv/lib/python3.12/site-packages")
EXPECTED_FILES = {
    "vllm/models/deepseek_v4/nvidia/model.py": (
        "676a8ddc00893230bd84e58fd2d4935775bb6921391c9c8742473267c9169671"
    ),
    "vllm/models/deepseek_v4/attention.py": (
        "b13383f2019908c66383a05bf1c8c13a021539c8386496c3df8070bacb312478"
    ),
    "vllm/utils/deep_gemm.py": (
        "b0355e1ccece924ed96b14af0edd968b796aeb9193783951774f3d6326443e1a"
    ),
    "vllm/model_executor/layers/fused_moe/experts/flashinfer_cutlass_moe.py": (
        "37e2229f1b371ab6358f4222d22a61ceea1a724511d648cbb21481b51f11df1a"
    ),
    "vllm/model_executor/layers/fused_moe/router/dsv4_topk.py": (
        "7dc46e34b2daa5edaa157e1369c61c0484d85facb17d3a570bbf66fd981ae0ca"
    ),
    "vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py": (
        "ec1e558f042e1069f314542bc48b4288df0c7eb54da3f44e2266df670ae589d5"
    ),
    "vllm/v1/worker/gpu_model_runner.py": (
        "8f880cf098b71ae040189f3a479ce34e48cfd7f2106d8d7bd126030a01725cf0"
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


assert torch.__version__.startswith("2.12.0+cu132"), torch.__version__
assert torch.version.cuda == "13.2", torch.version.cuda
assert flashinfer.__version__ == "0.6.15+cu132", flashinfer.__version__
assert deep_gemm.__version__ == "2.5.0", deep_gemm.__version__
assert "+a6b593d" in metadata.version("deep_gemm"), metadata.version("deep_gemm")

for relative_path, expected_hash in EXPECTED_FILES.items():
    path = SITE_PACKAGES / relative_path
    actual_hash = sha256(path)
    if actual_hash != expected_hash:
        raise RuntimeError(
            f"source mismatch for {relative_path}: "
            f"expected={expected_hash}, actual={actual_hash}"
        )

print(
    "Verified source reproduction:",
    {
        "vllm": vllm.__version__,
        "deep_gemm": metadata.version("deep_gemm"),
        "flashinfer": flashinfer.__version__,
        "torch": torch.__version__,
    },
)
