# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext

import pytest
import torch

from vllm.utils.multi_stream_utils import execute_in_parallel


class FakeEvent:
    def __init__(self, name: str, calls: list[str]) -> None:
        self.name = name
        self.calls = calls

    def record(self) -> None:
        self.calls.append(f"{self.name}.record")

    def wait(self) -> None:
        self.calls.append(f"{self.name}.wait")


@pytest.mark.parametrize(
    ("enqueue_default_first", "expected_order"),
    [
        (False, ["aux", "default"]),
        (True, ["default", "aux"]),
    ],
)
def test_execute_in_parallel_enqueue_order(
    monkeypatch: pytest.MonkeyPatch,
    enqueue_default_first: bool,
    expected_order: list[str],
) -> None:
    calls: list[str] = []
    start_event = FakeEvent("start", calls)
    done_event = FakeEvent("done", calls)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())

    execute_in_parallel(
        lambda: calls.append("default"),
        [lambda: calls.append("aux")],
        start_event,
        [done_event],
        [object()],
        enable=True,
        enqueue_default_first=enqueue_default_first,
    )

    assert [call for call in calls if call in {"default", "aux"}] == expected_order
