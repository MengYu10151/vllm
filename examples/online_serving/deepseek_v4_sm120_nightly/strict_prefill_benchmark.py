#!/usr/bin/env python3
"""Strict prefill benchmark for the DeepSeek V4 SM120 recipe.

Unlike the original micro benchmark, this runner rejects non-200 responses,
malformed SSE payloads, empty streams, and requests that produce no token.
It writes a result file only after every measured request succeeds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp


@dataclass
class RequestResult:
    ttft_seconds: float
    output_tokens: int
    saw_done: bool


def make_prompts(
    *,
    input_len: int,
    num_requests: int,
    prefix_ids: list[int],
    seed: int,
) -> list[list[int]]:
    rng = random.Random(seed)
    suffix_len = input_len - len(prefix_ids)
    if suffix_len < 0:
        raise ValueError("prefix is longer than the requested prompt")
    return [
        prefix_ids + [rng.randint(42, 10000) for _ in range(suffix_len)]
        for _ in range(num_requests)
    ]


def consume_sse_line(
    line: str,
    *,
    request_start: float,
    first_token_time: float | None,
) -> tuple[float | None, int, bool]:
    line = line.strip()
    if not line or line.startswith(":"):
        return first_token_time, 0, False
    if not line.startswith("data:"):
        return first_token_time, 0, False

    data = line[5:].strip()
    if data == "[DONE]":
        return first_token_time, 0, True

    try:
        payload: dict[str, Any] = json.loads(data)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"malformed SSE JSON: {data[:300]}") from exc

    if payload.get("error"):
        raise RuntimeError(f"server returned SSE error: {payload['error']}")

    output_tokens = 0
    for choice in payload.get("choices") or []:
        text = choice.get("text")
        token_ids = choice.get("token_ids")
        # A generated token may detokenize to an empty string. Count a
        # non-finish completion chunk as a token event even when text == "".
        if text is not None and choice.get("finish_reason") is None:
            output_tokens += 1
        elif token_ids:
            output_tokens += len(token_ids)

    if output_tokens and first_token_time is None:
        first_token_time = time.perf_counter() - request_start
    return first_token_time, output_tokens, False


async def request_completion(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    prompt: list[int],
    output_len: int,
) -> RequestResult:
    payload = {
        "model": model,
        "stream": True,
        "max_tokens": output_len,
        "temperature": 0.0,
        "prompt": prompt,
        "ignore_eos": True,
        "stream_options": {"include_usage": True},
    }
    request_start = time.perf_counter()
    first_token_time: float | None = None
    output_tokens = 0
    saw_done = False
    buffer = ""

    async with session.post(url, json=payload) as response:
        if response.status != 200:
            body = await response.text()
            raise RuntimeError(f"HTTP {response.status}: {body[:1000]}")

        async for chunk in response.content.iter_any():
            if not chunk:
                continue
            buffer += chunk.decode("utf-8", errors="replace")
            while "\n" in buffer:
                line, buffer = buffer.split("\n", 1)
                first_token_time, added, done = consume_sse_line(
                    line,
                    request_start=request_start,
                    first_token_time=first_token_time,
                )
                output_tokens += added
                saw_done = saw_done or done

        if buffer.strip():
            first_token_time, added, done = consume_sse_line(
                buffer,
                request_start=request_start,
                first_token_time=first_token_time,
            )
            output_tokens += added
            saw_done = saw_done or done

    if first_token_time is None or output_tokens < output_len:
        raise RuntimeError(
            "stream ended without the requested output token count: "
            f"received={output_tokens}, requested={output_len}, done={saw_done}"
        )
    if not saw_done:
        raise RuntimeError("stream ended without the [DONE] marker")

    return RequestResult(
        ttft_seconds=first_token_time,
        output_tokens=output_tokens,
        saw_done=saw_done,
    )


async def run_requests(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    prompts: list[list[int]],
    output_len: int,
) -> tuple[list[RequestResult], float]:
    started = time.perf_counter()
    outcomes = await asyncio.gather(
        *(
            request_completion(
                session,
                url=url,
                model=model,
                prompt=prompt,
                output_len=output_len,
            )
            for prompt in prompts
        ),
        return_exceptions=True,
    )
    duration = time.perf_counter() - started

    failures = [result for result in outcomes if isinstance(result, BaseException)]
    if failures:
        samples = "; ".join(str(error)[:500] for error in failures[:3])
        raise RuntimeError(
            f"{len(failures)}/{len(outcomes)} requests failed: {samples}"
        )
    return [result for result in outcomes if isinstance(result, RequestResult)], duration


async def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    prompt_len = int(args.input_length_k * 1024) - args.subtract_tail_tokens
    if prompt_len <= 0:
        raise ValueError("computed prompt length must be positive")
    prefix_len = int(prompt_len * args.prefix_ratio)
    new_compute_len = prompt_len - prefix_len
    concurrency = math.ceil(args.chunk_size_k * 1024 / new_compute_len)
    workload = args.workload if concurrency > 1 else args.single_workload
    num_requests = concurrency * workload * args.dp_size

    rng = random.Random(args.seed)
    global_prompt = [rng.randint(42, 10000) for _ in range(prompt_len)]
    prefix_ids = global_prompt[:prefix_len]
    measured_prompts = make_prompts(
        input_len=prompt_len,
        num_requests=num_requests,
        prefix_ids=prefix_ids,
        seed=args.seed + 1,
    )
    warmup_prefix_requests = (
        args.warmup_prefix_requests
        if args.warmup_prefix_requests is not None
        else args.dp_size * 2
    )
    warmup_prompts = [list(global_prompt) for _ in range(warmup_prefix_requests)]

    timeout = aiohttp.ClientTimeout(total=args.timeout_seconds)
    connector = aiohttp.TCPConnector(limit=0)
    url = f"{args.base_url.rstrip('/')}/v1/completions"
    async with aiohttp.ClientSession(
        connector=connector,
        timeout=timeout,
    ) as session:
        if warmup_prompts:
            await run_requests(
                session,
                url=url,
                model=args.model,
                prompts=warmup_prompts,
                output_len=1,
            )
        request_results, duration = await run_requests(
            session,
            url=url,
            model=args.model,
            prompts=measured_prompts,
            output_len=1,
        )

    throughput = new_compute_len * num_requests / duration
    return {
        "valid": True,
        "model": args.model,
        "base_url": args.base_url,
        "input_length_k": args.input_length_k,
        "prompt_len": prompt_len,
        "prefix_ratio": args.prefix_ratio,
        "prefix_len": prefix_len,
        "new_compute_len": new_compute_len,
        "chunk_size_k": args.chunk_size_k,
        "concurrency": concurrency,
        "workload": workload,
        "dp_size_multiplier": args.dp_size,
        "num_requests": num_requests,
        "warmup_prefix_requests": warmup_prefix_requests,
        "duration_seconds": duration,
        "prefill_throughput_tokens_per_second": throughput,
        "requests": [asdict(result) for result in request_results],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="DeepSeek-V4-Pro")
    parser.add_argument("--input-length-k", type=float, default=64)
    parser.add_argument("--prefix-ratio", type=float, default=0.8)
    parser.add_argument("--chunk-size-k", type=int, default=64)
    parser.add_argument(
        "--dp-size",
        type=int,
        default=8,
        help=(
            "Legacy benchmark request multiplier. This is not necessarily "
            "the server's data-parallel size."
        ),
    )
    parser.add_argument("--workload", type=int, default=5)
    parser.add_argument("--single-workload", type=int, default=2)
    parser.add_argument(
        "--warmup-prefix-requests",
        type=int,
        default=None,
        help="Defaults to 2 * --dp-size, matching the original benchmark.",
    )
    parser.add_argument("--subtract-tail-tokens", type=int, default=100)
    parser.add_argument("--timeout-seconds", type=float, default=6000)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--save-dir", type=Path, default=Path("."))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = asyncio.run(benchmark(args))
    args.save_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_path = args.save_dir / f"{timestamp}_strict_prefill_result.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"VALID throughput={result['prefill_throughput_tokens_per_second']:.2f} "
        f"tokens/s, requests={result['num_requests']}, "
        f"duration={result['duration_seconds']:.3f}s"
    )
    print(f"result={output_path}")


if __name__ == "__main__":
    main()
