"""Deterministic, cross-loop-safe in-process transport."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence

from omni_flow.control_flow.protocol.events import (
    DataEvent,
    ProtocolEvent,
    ResultEnvelope,
    TerminalStatus,
)
from omni_flow.control_flow.protocol.ids import RequestKey

from .base import (
    HandlerRegistry,
    HandlerSet,
    RetirementLease,
    LeaseEvent,
    SettlementEvent,
    Transport,
    _InflightLedger,
    family_for_event,
    transport_message_fingerprint,
)
from .codec import AdapterRegistry, WireValueAdapter
from .models import (
    AckStatus,
    DeliveryAck,
    DeliveryFailed,
    MessageFamily,
)


@dataclass(frozen=True, slots=True)
class FaultPlan:
    """Deterministic fault injection keyed by stable message id."""

    drop_attempts: Mapping[str, int] = field(default_factory=dict)
    duplicate_deliveries: Mapping[str, int] = field(default_factory=dict)
    delay_seconds: Mapping[str, float] = field(default_factory=dict)
    max_attempts: int = 3

    def __post_init__(self) -> None:
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")


@dataclass(slots=True)
class _Pending:
    message: ProtocolEvent
    family: MessageFamily
    request: RequestKey
    node_key: str
    sender_loop: asyncio.AbstractEventLoop
    result: asyncio.Future


class InMemoryTransport(Transport):
    """Reference transport used by the deterministic runtime tests.

    ``manual=True`` pauses packets after submission.  ``release_pending`` can
    then deliver stable message ids in any requested order.  Senders await the
    real handler ACK; no polling or queue-order inference is involved.
    """

    def __init__(
        self,
        *,
        boot_id: str = "in-memory",
        fault_plan: FaultPlan | None = None,
        manual: bool = False,
        history_max_entries: int = 10_000,
        adapters: Sequence[WireValueAdapter] = (),
    ) -> None:
        if (
            isinstance(history_max_entries, bool)
            or not isinstance(history_max_entries, int)
            or history_max_entries < 0
        ):
            raise ValueError("history_max_entries must be a non-negative integer")
        self.boot_id = boot_id
        self.fault_plan = fault_plan or FaultPlan()
        self.manual = manual
        self.adapters = AdapterRegistry(adapters)
        self.handlers = HandlerRegistry()
        self._inflight = _InflightLedger()
        self._lock = threading.Lock()
        self._pending: List[_Pending] = []
        self._history = deque(maxlen=history_max_entries)
        self._history_dropped = 0

    @property
    def history(self) -> List[tuple[str, int, str]]:
        """Return a list-shaped snapshot of the bounded diagnostic history.

        Mutating the returned list never mutates the transport's internal ring.
        Keeping the historical list shape preserves iteration, indexing,
        slicing, equality, and callers which locally append/clear a snapshot.
        """

        with self._lock:
            return list(self._history)

    @property
    def history_capacity(self) -> int:
        assert self._history.maxlen is not None
        return self._history.maxlen

    @property
    def history_dropped(self) -> int:
        with self._lock:
            return self._history_dropped

    def clear_history(self) -> None:
        """Release retained diagnostics without touching protocol state."""

        with self._lock:
            self._history.clear()
            self._history_dropped = 0

    def _record_history(self, entry: tuple[str, int, str]) -> None:
        with self._lock:
            if self._history.maxlen == 0 or len(self._history) == self._history.maxlen:
                self._history_dropped += 1
            self._history.append(entry)

    def register_handlers(
        self,
        request: RequestKey,
        node_key: str,
        handlers: HandlerSet,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        if self.handlers.graph_id(request) is None:
            # Explicit local-test mode.  Execution engines bind their real,
            # immutable graph id before registering any handler.
            self.handlers.bind_graph(request, "__in_memory__")
        self.handlers.register(request, node_key, handlers, loop=loop)

    def bind_graph(self, request: RequestKey, graph_id: str) -> int:
        return self.handlers.bind_graph(request, graph_id)

    def set_bootstrap(self, callback: Callable[..., object]) -> None:
        """Install the same process bootstrap facade exposed by ZMQ."""

        self.handlers.set_bootstrap(callback)

    def rollback_request_registration(
        self,
        request: RequestKey,
        graph_id: str,
        generation: int,
        retirement_lease: RetirementLease,
    ) -> bool:
        return self.handlers.rollback_request_registration(
            request, graph_id, generation, retirement_lease
        )

    def unregister_handlers(self, request: RequestKey, node_key: str) -> None:
        self.handlers.unregister(request, node_key)

    def mark_terminal(
        self,
        request: RequestKey,
        *,
        terminal_status: TerminalStatus | None = None,
    ) -> None:
        self.handlers.mark_terminal(
            request, terminal_status=terminal_status
        )

    def mark_terminal_status(
        self,
        request: RequestKey,
        terminal_status: TerminalStatus,
    ) -> None:
        """Publish a frozen graph outcome before final transport cleanup."""

        self.handlers.mark_terminal_status(request, terminal_status)

    def begin_closing(self, request: RequestKey) -> None:
        self.handlers.begin_closing(request)

    def begin_retiring(self, request: RequestKey) -> RetirementLease:
        return self.handlers.begin_retiring(request)

    def cancel_retiring(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        self.handlers.cancel_retiring(request, retirement_lease)

    @staticmethod
    def _request(
        message: ProtocolEvent,
    ) -> RequestKey:
        return message.request

    @staticmethod
    def _message_id(
        message: ProtocolEvent,
    ) -> str:
        return message.message_id

    async def _deliver_attempts(
        self,
        message: ProtocolEvent,
        family: MessageFamily,
        node_key: str,
    ) -> DeliveryAck:
        message_id = self._message_id(message)
        drop_count = self.fault_plan.drop_attempts.get(message_id, 0)
        for attempt in range(1, self.fault_plan.max_attempts + 1):
            self._record_history((message_id, attempt, "attempt"))
            delay = self.fault_plan.delay_seconds.get(message_id, 0.0)
            if delay:
                await asyncio.sleep(delay)
            if attempt <= drop_count:
                self._record_history((message_id, attempt, "dropped"))
                continue
            deliveries = 1 + self.fault_plan.duplicate_deliveries.get(message_id, 0)
            fingerprint = self.semantic_fingerprint(message)
            for duplicate_index in range(deliveries):
                graph_id = self.handlers.dispatch_graph_id(
                    self._request(message), family, message_id
                )
                if graph_id is None:
                    raise DeliveryFailed(
                        f"request {self._request(message)!r} has no graph binding"
                    )
                await self.handlers.dispatch(
                    self._request(message), node_key, family, message,
                    graph_id=graph_id,
                    fingerprint=fingerprint,
                )
                self._record_history(
                    (message_id, attempt, f"delivered:{duplicate_index}")
                )
            return DeliveryAck(
                request=self._request(message),
                message_id=message_id,
                receiver_boot_id=self.boot_id,
                status=(
                    AckStatus.DUPLICATE_DELIVERED
                    if deliveries > 1
                    else AckStatus.DELIVERED
                ),
            )
        raise DeliveryFailed(
            f"no delivery ACK for {message_id} after {self.fault_plan.max_attempts} attempts"
        )

    def semantic_fingerprint(
        self,
        message: ProtocolEvent,
    ) -> bytes:
        return transport_message_fingerprint(message)

    async def _send(
        self,
        message: ProtocolEvent,
        family: MessageFamily,
        node_key: str,
    ) -> DeliveryAck:
        request = self._request(message)
        self._inflight.begin(request)
        try:
            if not self.manual:
                return await self._deliver_attempts(message, family, node_key)
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            with self._lock:
                self._pending.append(
                    _Pending(message, family, request, node_key, loop, future)
                )
            return await future
        finally:
            self._inflight.end(request)

    async def send_data(
        self, event: DataEvent, *, target_node: str | None = None, **_: object
    ) -> DeliveryAck:
        result = await self._send(
            event, MessageFamily.DATA, target_node or event.target_node
        )
        assert isinstance(result, DeliveryAck)
        return result

    async def send_settlement(
        self,
        event: SettlementEvent,
        *,
        target_node: str | None = None,
        **_: object,
    ) -> DeliveryAck:
        inferred = getattr(event, "target_node", getattr(event, "node_key", ""))
        result = await self._send(
            event, MessageFamily.SETTLEMENT, target_node or inferred
        )
        assert isinstance(result, DeliveryAck)
        return result

    async def send_lease(
        self, event: LeaseEvent, *, target_node: str, **_: object
    ) -> DeliveryAck:
        result = await self._send(event, MessageFamily.LEASE, target_node)
        assert isinstance(result, DeliveryAck)
        return result

    async def send_result(
        self, event: ResultEnvelope, *, target_node: str, **_: object
    ) -> DeliveryAck:
        result = await self._send(event, MessageFamily.RESULT, target_node)
        assert isinstance(result, DeliveryAck)
        return result

    def pending_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._message_id(item.message) for item in self._pending)

    async def release_pending(
        self, message_ids: Optional[List[str]] = None, *, reverse: bool = False
    ) -> list[DeliveryAck]:
        """Deliver selected paused packets in a deterministic caller-chosen order."""

        with self._lock:
            if message_ids is None:
                selected = list(reversed(self._pending)) if reverse else list(self._pending)
            else:
                by_id: Dict[str, List[_Pending]] = {}
                for pending in self._pending:
                    by_id.setdefault(self._message_id(pending.message), []).append(pending)
                selected = []
                for message_id in message_ids:
                    entries = by_id.get(message_id)
                    if not entries:
                        raise KeyError(f"no pending message {message_id!r}")
                    selected.append(entries.pop(0))
            chosen = {id(item) for item in selected}
            self._pending = [item for item in self._pending if id(item) not in chosen]

        results = []
        for pending in selected:
            try:
                result = await self._deliver_attempts(
                    pending.message, pending.family, pending.node_key
                )
            except BaseException as exc:
                pending.sender_loop.call_soon_threadsafe(
                    self._set_exception, pending.result, exc
                )
                raise
            else:
                pending.sender_loop.call_soon_threadsafe(
                    self._set_result, pending.result, result
                )
                results.append(result)
        return results

    @staticmethod
    def _set_result(future: asyncio.Future, result: object) -> None:
        if not future.done():
            future.set_result(result)

    @staticmethod
    def _set_exception(future: asyncio.Future, exc: BaseException) -> None:
        if not future.done():
            future.set_exception(exc)

    async def send(
        self,
        event: ProtocolEvent,
        *,
        target_node: str | None = None,
    ) -> DeliveryAck:
        """Convenience dispatcher; semantic handler separation remains intact."""

        family = family_for_event(event)
        if family is MessageFamily.DATA:
            return await self.send_data(event, target_node=target_node)  # type: ignore[arg-type]
        if family is MessageFamily.SETTLEMENT:
            return await self.send_settlement(event, target_node=target_node)  # type: ignore[arg-type]
        if family is MessageFamily.LEASE:
            if not target_node:
                raise ValueError("target_node is required for lease events")
            return await self.send_lease(event, target_node=target_node)  # type: ignore[arg-type]
        if family is MessageFamily.RESULT:
            if not target_node:
                raise ValueError("target_node is required for result events")
            return await self.send_result(event, target_node=target_node)  # type: ignore[arg-type]
        raise AssertionError("unreachable")

    async def flush(self, request: RequestKey | None = None) -> None:
        await self._inflight.wait(request)

    def inflight_count(self, request: RequestKey | None = None) -> int:
        return self._inflight.count(request)

    async def cleanup_request(self, request: RequestKey) -> None:
        await self.flush(request)
        self.handlers.cleanup_request(request)

    async def cleanup_remote_request(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        """Complete remote retirement in the shared in-process registry.

        Unlike ZMQ, one InMemoryTransport represents all simulated processes;
        full ``retire_request`` would delete the owner's handlers as well.  The
        registry therefore performs only the generation/fence transition after
        GraphCallContext has removed this participant's own handler nodes.
        """

        await self.flush(request)
        self.handlers.complete_shared_participant_retirement(
            request, retirement_lease
        )


__all__ = ["FaultPlan", "InMemoryTransport"]
