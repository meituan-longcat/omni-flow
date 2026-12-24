# SPDX-License-Identifier: Apache-2.0
"""Request-scoped abort, deadline, and collective convergence contracts."""

from __future__ import annotations

from dataclasses import dataclass

from omni_flow.control_flow.sdk.protocol import RequestKey
from omni_flow.compute_flow.utils.request_cancellation import (
    AbortContractError, AbortReason, AbortRequest, ComponentAbortRegistry, ComponentAbortToken,
)

from ..identity import FrozenParams, RequestGeneration
from omni_flow_data_flow_v2_native import NativeAbortState, NativeAbortError


@dataclass(slots=True)
class CollectiveConvergence:
    signature: str
    participants: tuple[int, ...]
    acknowledged: set[int]

    def __post_init__(self) -> None:
        if not isinstance(self.signature, str) or not self.signature:
            raise AbortContractError("collective signature must be non-empty")
        participants = tuple(self.participants)
        if not participants or len(set(participants)) != len(participants):
            raise AbortContractError(
                "collective participants must be non-empty and unique"
            )
        if not all(
            isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0
            for rank in participants
        ):
            raise AbortContractError(
                "collective participants must be non-negative ranks"
            )
        self.participants = participants
        if not isinstance(self.acknowledged, set) or not self.acknowledged.issubset(
            participants
        ):
            raise AbortContractError("collective acknowledgements are invalid")

    @property
    def converged(self) -> bool:
        return self.acknowledged == set(self.participants)

    def acknowledge(self, rank: int) -> bool:
        if rank not in self.participants:
            raise AbortContractError(f"rank {rank} is not in the active collective")
        self.acknowledged.add(rank)
        return self.converged

    def snapshot(self) -> dict[str, object]:
        return {
            "signature": self.signature,
            "participants": list(self.participants),
            "acknowledged": sorted(self.acknowledged),
            "converged": self.converged,
        }


class RequestAbortToken(ComponentAbortToken):
    """Thread-safe abort token owned by one request generation."""

    def __init__(
        self,
        request_generation: RequestGeneration,
        *,
        deadline_ns: int | None = None,
    ) -> None:
        if not isinstance(request_generation, RequestGeneration):
            raise AbortContractError("abort token requires RequestGeneration")
        if deadline_ns is not None and (
            isinstance(deadline_ns, bool)
            or not isinstance(deadline_ns, int)
            or deadline_ns < 0
        ):
            raise AbortContractError("deadline_ns must be non-negative")
        self.request_generation = request_generation
        self.deadline_ns = deadline_ns
        self.request_key = request_generation.request_key
        self._native = NativeAbortState(deadline_ns)

    def _call(self, method, *args):
        try:
            return getattr(self._native, method)(*args)
        except NativeAbortError as error:
            raise AbortContractError(str(error)) from error

    def check_deadline(self, observed_ns: int) -> bool:
        if isinstance(observed_ns, bool) or not isinstance(observed_ns, int):
            raise AbortContractError("observed_ns must be an integer")
        if observed_ns < 0:
            raise AbortContractError("observed_ns must be non-negative")
        return self._native.check_deadline(observed_ns)

    def enter_unsafe_section(self, section_id: str) -> None:
        if not isinstance(section_id, str) or not section_id:
            raise AbortContractError("unsafe section ID must be non-empty")
        self._call("enter", section_id)

    def leave_unsafe_section(self, section_id: str) -> None:
        self._call("leave", section_id)

    def begin_collective(self, signature: str, participants: tuple[int, ...]) -> None:
        declaration = CollectiveConvergence(signature, participants, set())
        self._call("begin", declaration.signature, declaration.participants)

    def acknowledge_collective(self, signature: str, rank: int) -> bool:
        return self._call("acknowledge", signature, rank)

    def end_collective(self, signature: str) -> None:
        self._call("end", signature)

    @property
    def can_cleanup(self) -> bool:
        return self._native.can_cleanup

    def snapshot(self) -> FrozenParams:
        request, sections, collective = self._native.snapshot()
        return FrozenParams({
            "request_generation": self.request_generation.to_dict(),
            "deadline_ns": self.deadline_ns,
            "request": None if request is None else dict(
                reason=request[0], requested_ns=request[1], detail=request[2]),
            "unsafe_sections": sections,
            "collective": None if collective is None else dict(
                signature=collective[0], participants=collective[1],
                acknowledged=collective[2], converged=collective[3]),
        })


class RequestAbortRegistry(ComponentAbortRegistry):
    """V2 component registry using the rich generation/collective abort token."""

    def __init__(self) -> None:
        super().__init__(
            token_factory=lambda key, generation: RequestAbortToken(
                RequestGeneration(key, generation)
            ),
            token_type=RequestAbortToken,
        )


__all__ = (
    "AbortContractError",
    "AbortReason",
    "AbortRequest",
    "CollectiveConvergence",
    "RequestAbortToken",
    "RequestAbortRegistry",
)
