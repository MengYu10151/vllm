#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4-Pro}"
ISL_LIST_K="${ISL_LIST_K:-4 8 16 32 40 50 64 90}"
RESULT_DIR="${RESULT_DIR:-./dsv4_sm120_prefill_results}"
BENCH_DP_SIZE="${BENCH_DP_SIZE:-8}"
CHUNK_SIZE_K="${CHUNK_SIZE_K:-64}"
WORKLOAD="${WORKLOAD:-1}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
BENCHMARK_URL="${BENCHMARK_URL:-https://taco-1251783334.cos.ap-shanghai.myqcloud.com/zuogan/micro_benchmark/prefill_throughput.py}"

ulimit -n 1048576 2>/dev/null || ulimit -n 65535
mkdir -p "${RESULT_DIR}"

source_file="${RESULT_DIR}/prefill_throughput.py"
patched_file="${RESULT_DIR}/prefill_throughput_prefix08.py"

if [[ ! -f "${source_file}" ]]; then
  curl -fL --retry 3 -o "${source_file}" "${BENCHMARK_URL}"
fi

"${PYTHON_BIN}" - "${source_file}" "${patched_file}" "${WORKLOAD}" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1])
target = Path(sys.argv[2])
workload = sys.argv[3]
text = source.read_text()

prefix_old = "prefix_ratio_list = [0, 0.2, 0.4, 0.6, 0.8]"
prefix_new = "prefix_ratio_list = [0.8]"
workload_old = "workload=5 if concurrency > 1 else 2,"
workload_new = f"workload={workload},"

if prefix_old not in text:
    raise SystemExit("benchmark prefix-ratio anchor was not found")
if workload_old not in text:
    raise SystemExit("benchmark workload anchor was not found")

target.write_text(
    text.replace(prefix_old, prefix_new, 1).replace(
        workload_old, workload_new, 1
    )
)
PY

for input_k in ${ISL_LIST_K}; do
  point_dir="${RESULT_DIR}/input_${input_k}k"
  mkdir -p "${point_dir}"
  echo "Running ISL=${input_k}K, prefix_ratio=0.8"
  "${PYTHON_BIN}" "${patched_file}" \
    --base-url "${BASE_URL}" \
    --model "${MODEL_NAME}" \
    --min-input-length-k "${input_k}" \
    --max-input-length-k "${input_k}" \
    --chunk-size-k "${CHUNK_SIZE_K}" \
    --dp-size "${BENCH_DP_SIZE}" \
    --save-path "${point_dir}" \
    --no-plot
done
