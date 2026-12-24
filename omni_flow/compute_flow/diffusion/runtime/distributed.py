# SPDX-License-Identifier: Apache-2.0
"""Framework-neutral distributed request convergence helpers."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from threading import Condition
from typing import Any


class DistributedConvergenceError(RuntimeError):
    """Raised when ranks cannot prove the same request control decision."""


AbortFlagReader = Callable[[str], bool]
AbortFlagReducer = Callable[[tuple[bool, ...]], tuple[bool, ...]]


def torch_max_reduce_abort_flags(
    values: Sequence[bool], *, device: Any
) -> tuple[bool, ...]:
    """Converge an ordered abort vector with one PyTorch MAX collective.

    PyTorch is imported only when the execution leaf calls this function.  The
    diffusion control-plane package therefore remains safe to enumerate in an
    environment without an execution framework.
    """

    import torch
    import torch.distributed as dist

    tensor = torch.tensor(tuple(values), dtype=torch.int32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return tuple(bool(value) for value in tensor.cpu().tolist())


class RankConvergentAbortVector:
    """Coalesce local row safe-points into one ordered collective per rank.

    Each active logical row calls :meth:`requested` at the same model safe
    points.  Exactly one local leader reduces the entire request vector, while
    all local rows observe the same resolved generation.  Aborted rows leave
    future generations; surviving rows continue without changing vector
    indices, so every rank executes an identical collective sequence.
    """

    def __init__(
        self,
        request_ids: Sequence[str],
        *,
        read_flag: AbortFlagReader,
        reduce_flags: AbortFlagReducer,
    ) -> None:
        ids = tuple(request_ids)
        if not ids or any(not isinstance(value, str) or not value for value in ids):
            raise DistributedConvergenceError(
                "abort vector request_ids must be non-empty strings"
            )
        if len(set(ids)) != len(ids):
            raise DistributedConvergenceError("abort vector request_ids must be unique")
        if not callable(read_flag) or not callable(reduce_flags):
            raise DistributedConvergenceError(
                "abort vector requires flag reader and reducer callbacks"
            )
        self.request_ids = ids
        self._read_flag = read_flag
        self._reduce_flags = reduce_flags
        self._condition = Condition()
        self._active = set(range(len(ids)))
        self._arrivals: set[int] = set()
        self._departures: set[int] = set()
        self._aborted: set[int] = set()
        self._generation = 0
        self._resolved_generation = -1
        self._failure: BaseException | None = None

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise DistributedConvergenceError(
                "abort-vector collective failed"
            ) from self._failure

    def requested(self, index: int) -> bool:
        """Return the rank-converged abort decision for one logical row."""

        if isinstance(index, bool) or not isinstance(index, int):
            raise DistributedConvergenceError("abort vector index must be an integer")
        with self._condition:
            if index < 0 or index >= len(self.request_ids):
                raise DistributedConvergenceError("abort vector index is out of range")
            self._raise_failure()
            while self._departures:
                self._condition.wait()
                self._raise_failure()
            generation = self._generation
            if index not in self._active:
                return True
            if index in self._arrivals:
                raise DistributedConvergenceError(
                    "logical row entered the same abort generation twice"
                )
            self._arrivals.add(index)
            leader = self._arrivals == self._active
            if not leader:
                while self._resolved_generation != generation:
                    self._condition.wait()
                    self._raise_failure()

        if leader:
            try:
                local = tuple(
                    bool(self._read_flag(request_id)) for request_id in self.request_ids
                )
                reduced = tuple(bool(value) for value in self._reduce_flags(local))
                if len(reduced) != len(self.request_ids):
                    raise DistributedConvergenceError(
                        "abort reducer changed the ordered vector length"
                    )
            except BaseException as exc:
                with self._condition:
                    self._failure = exc
                    self._condition.notify_all()
                raise DistributedConvergenceError(
                    "abort-vector collective failed"
                ) from exc
            with self._condition:
                active_before = set(self._active)
                self._aborted = {item for item in active_before if bool(reduced[item])}
                self._active.difference_update(self._aborted)
                self._departures = active_before
                self._arrivals.clear()
                self._resolved_generation = generation
                self._condition.notify_all()

        with self._condition:
            self._raise_failure()
            aborted = index in self._aborted
            self._departures.remove(index)
            if not self._departures:
                self._generation += 1
                self._resolved_generation = -1
                self._aborted.clear()
                self._condition.notify_all()
            return aborted


__all__ = (
    "AbortFlagReader",
    "AbortFlagReducer",
    "DistributedConvergenceError",
    "RankConvergentAbortVector",
    "torch_max_reduce_abort_flags",
)
