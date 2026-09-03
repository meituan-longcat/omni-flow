# SPDX-License-Identifier: Apache-2.0
"""Narrow synchronous collective seam over startup-injected SGLang handles."""

from __future__ import annotations

from typing import ClassVar, Protocol

from ...parallel.contracts import (
    CollectiveKind,
    CollectiveStep,
    ParallelBinding,
    ParallelContractError,
)
from ...parallel.runtime import CollectiveCompletion


class SglangCollectiveError(RuntimeError):
    """Raised when the injected generic collective seam violates its ABI."""


class SglangCollectiveKernels(Protocol):
    def all_reduce(
        self, value: object, handle_ref: str, *, tensor_role: str
    ) -> object: ...

    def all_gather(
        self, value: object, handle_ref: str, *, tensor_role: str
    ) -> object: ...

    def reduce_scatter(
        self, value: object, handle_ref: str, *, tensor_role: str
    ) -> object: ...

    def all_to_all(
        self, value: object, handle_ref: str, *, tensor_role: str
    ) -> object: ...

    def broadcast(
        self, value: object, handle_ref: str, *, tensor_role: str
    ) -> object: ...


class SglangCollectiveProvider:
    """Uses generic SRT collectives without transferring their lifecycle."""

    _METHODS: ClassVar[dict[CollectiveKind, str]] = {
        CollectiveKind.ALL_REDUCE: "all_reduce",
        CollectiveKind.ALL_GATHER: "all_gather",
        CollectiveKind.REDUCE_SCATTER: "reduce_scatter",
        CollectiveKind.ALL_TO_ALL: "all_to_all",
        CollectiveKind.BROADCAST: "broadcast",
    }

    def __init__(
        self, binding: ParallelBinding, kernels: SglangCollectiveKernels
    ) -> None:
        if not isinstance(binding, ParallelBinding):
            raise ParallelContractError("binding must be ParallelBinding")
        self._binding = binding
        self._kernels = kernels
        missing = tuple(
            method
            for method in self._METHODS.values()
            if not callable(getattr(kernels, method, None))
        )
        if missing:
            raise SglangCollectiveError(
                f"injected collective seam is missing methods: {missing!r}"
            )

    def execute(self, step: CollectiveStep, value: object) -> CollectiveCompletion:
        if not isinstance(step, CollectiveStep):
            raise SglangCollectiveError("step must be CollectiveStep")
        group = self._binding.group(step.group_role)
        if group.ranks != step.participants:
            raise SglangCollectiveError(
                "collective participants differ from bound group"
            )
        method = getattr(self._kernels, self._METHODS[step.kind])
        result = method(value, group.handle_ref, tensor_role=step.tensor_role)
        return CollectiveCompletion(step.signature, result, step.participants)


__all__ = (
    "SglangCollectiveError",
    "SglangCollectiveKernels",
    "SglangCollectiveProvider",
)
