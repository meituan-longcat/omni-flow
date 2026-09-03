# SPDX-License-Identifier: Apache-2.0
"""Tests for public rank-convergent request controls."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from .runtime.distributed import (
    DistributedConvergenceError,
    RankConvergentAbortVector,
)


def test_abort_vector_coalesces_rows_and_removes_aborted_row() -> None:
    flags = {"b": True}
    reductions: list[tuple[bool, ...]] = []
    lock = threading.Lock()

    def reduce(values: tuple[bool, ...]) -> tuple[bool, ...]:
        with lock:
            reductions.append(values)
        return values

    vector = RankConvergentAbortVector(
        ("a", "b", "c"),
        read_flag=lambda request_id: flags.get(request_id, False),
        reduce_flags=reduce,
    )
    with ThreadPoolExecutor(max_workers=3) as pool:
        first = tuple(pool.map(vector.requested, range(3)))
    assert first == (False, True, False)

    flags.clear()
    with ThreadPoolExecutor(max_workers=2) as pool:
        second = tuple(pool.map(vector.requested, (0, 2)))
    assert second == (False, False)
    assert reductions == [(False, True, False), (False, False, False)]


def test_abort_vector_propagates_reducer_failure_to_every_row() -> None:
    vector = RankConvergentAbortVector(
        ("a", "b"),
        read_flag=lambda _request_id: False,
        reduce_flags=lambda _values: (_ for _ in ()).throw(ValueError("collective")),
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = tuple(pool.submit(vector.requested, index) for index in range(2))
    for future in futures:
        with pytest.raises(DistributedConvergenceError, match="collective failed"):
            future.result()
