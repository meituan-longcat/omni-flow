# SPDX-License-Identifier: Apache-2.0
"""Request-scoped abort, deadline, and collective convergence contracts."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import RLock

from omni_flow.control_flow.protocol.ids import RequestKey

from ..identity import FrozenParams, RequestGeneration


class AbortContractError(ValueError):
    """Raised when abort/convergence state is advanced unsafely."""


class AbortReason(str, Enum):
    CLIENT = "client"
    ITERATOR_CLOSED = "iterator_closed"
    DISCONNECTED = "disconnected"
    DEADLINE = "deadline"
    SHUTDOWN = "shutdown"
    INTERNAL = "internal"


@dataclass(frozen=True, slots=True)
class AbortRequest:
    reason: AbortReason
    requested_ns: int
    detail: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.reason, AbortReason):
            object.__setattr__(self, "reason", AbortReason(self.reason))
        if (
            isinstance(self.requested_ns, bool)
            or not isinstance(self.requested_ns, int)
            or self.requested_ns < 0
        ):
            raise AbortContractError("abort requested_ns must be non-negative")
        if not isinstance(self.detail, str):
            raise AbortContractError("abort detail must be a string")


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


class RequestAbortToken:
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
        self._request: AbortRequest | None = None
        self._unsafe_sections: set[str] = set()
        self._collective: CollectiveConvergence | None = None
        self._lock = RLock()

    @property
    def request(self) -> AbortRequest | None:
        with self._lock:
            return self._request

    @property
    def requested(self) -> bool:
        return self.request is not None

    def request_abort(
        self,
        reason: AbortReason,
        *,
        observed_ns: int,
        detail: str = "",
    ) -> bool:
        candidate = AbortRequest(reason, observed_ns, detail)
        with self._lock:
            if self._request is not None:
                return False
            self._request = candidate
            return True

    def check_deadline(self, observed_ns: int) -> bool:
        if isinstance(observed_ns, bool) or not isinstance(observed_ns, int):
            raise AbortContractError("observed_ns must be an integer")
        if observed_ns < 0:
            raise AbortContractError("observed_ns must be non-negative")
        with self._lock:
            if (
                self.deadline_ns is None
                or observed_ns < self.deadline_ns
                or self._request is not None
            ):
                return False
            self._request = AbortRequest(
                AbortReason.DEADLINE,
                observed_ns,
                "request deadline expired",
            )
            return True

    def enter_unsafe_section(self, section_id: str) -> None:
        if not isinstance(section_id, str) or not section_id:
            raise AbortContractError("unsafe section ID must be non-empty")
        with self._lock:
            if section_id in self._unsafe_sections:
                raise AbortContractError(f"unsafe section already active: {section_id}")
            self._unsafe_sections.add(section_id)

    def leave_unsafe_section(self, section_id: str) -> None:
        with self._lock:
            if section_id not in self._unsafe_sections:
                raise AbortContractError(f"unsafe section is not active: {section_id}")
            self._unsafe_sections.remove(section_id)

    def begin_collective(
        self,
        signature: str,
        participants: tuple[int, ...],
    ) -> None:
        collective = CollectiveConvergence(signature, participants, set())
        with self._lock:
            if self._collective is not None:
                raise AbortContractError("another collective is already active")
            self._collective = collective

    def acknowledge_collective(self, signature: str, rank: int) -> bool:
        with self._lock:
            if self._collective is None or self._collective.signature != signature:
                raise AbortContractError(
                    "collective signature does not match active tick"
                )
            return self._collective.acknowledge(rank)

    def end_collective(self, signature: str) -> None:
        with self._lock:
            if self._collective is None or self._collective.signature != signature:
                raise AbortContractError(
                    "collective signature does not match active tick"
                )
            if not self._collective.converged:
                raise AbortContractError(
                    "collective cannot end before all ranks converge"
                )
            self._collective = None

    @property
    def can_cleanup(self) -> bool:
        with self._lock:
            collective_safe = self._collective is None or self._collective.converged
            return (
                self._request is not None
                and not self._unsafe_sections
                and collective_safe
            )

    def snapshot(self) -> FrozenParams:
        with self._lock:
            request = self._request
            return FrozenParams(
                {
                    "request_generation": self.request_generation.to_dict(),
                    "deadline_ns": self.deadline_ns,
                    "request": (
                        None
                        if request is None
                        else {
                            "reason": request.reason.value,
                            "requested_ns": request.requested_ns,
                            "detail": request.detail,
                        }
                    ),
                    "unsafe_sections": sorted(self._unsafe_sections),
                    "collective": (
                        None
                        if self._collective is None
                        else self._collective.snapshot()
                    ),
                }
            )


class RequestAbortRegistry:
    """Thread-safe cancellation ownership for graph component Roles.

    Full diffusion engines use their lifecycle table. Smaller graph-split
    components (encoder/DiT/decoder/mux) only need this registry; it prevents
    duplicate request keys from silently replacing the token that cancel hooks
    must reach.
    """

    def __init__(self) -> None:
        self._tokens: dict[RequestKey, RequestAbortToken] = {}
        self._lock = RLock()

    def begin(
        self, request_key: RequestKey, *, generation: int = 0
    ) -> RequestAbortToken:
        if not isinstance(request_key, RequestKey):
            raise AbortContractError("abort registry requires RequestKey")
        if (
            isinstance(generation, bool)
            or not isinstance(generation, int)
            or generation < 0
        ):
            raise AbortContractError("request generation must be non-negative")
        token = RequestAbortToken(RequestGeneration(request_key, generation))
        with self._lock:
            if request_key in self._tokens:
                raise AbortContractError(
                    "duplicate active request key in component abort registry"
                )
            self._tokens[request_key] = token
        return token

    def token(self, request_key: RequestKey) -> RequestAbortToken | None:
        with self._lock:
            return self._tokens.get(request_key)

    def cancel(
        self,
        request_key: RequestKey,
        *,
        reason: AbortReason = AbortReason.CLIENT,
        observed_ns: int,
        detail: str = "",
    ) -> bool:
        token = self.token(request_key)
        return False if token is None else token.request_abort(
            reason, observed_ns=observed_ns, detail=detail
        )

    def finish(self, request_key: RequestKey, token: RequestAbortToken) -> bool:
        if not isinstance(token, RequestAbortToken):
            raise AbortContractError("finish requires RequestAbortToken")
        with self._lock:
            if self._tokens.get(request_key) is not token:
                return False
            del self._tokens[request_key]
            return True

    def abort_all(
        self,
        *,
        reason: AbortReason = AbortReason.SHUTDOWN,
        observed_ns: int,
        detail: str = "",
    ) -> int:
        with self._lock:
            tokens = tuple(self._tokens.values())
        return sum(
            token.request_abort(reason, observed_ns=observed_ns, detail=detail)
            for token in tokens
        )

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._tokens)


__all__ = (
    "AbortContractError",
    "AbortReason",
    "AbortRequest",
    "CollectiveConvergence",
    "RequestAbortToken",
    "RequestAbortRegistry",
)
