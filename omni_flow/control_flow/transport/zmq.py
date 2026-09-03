"""ZMQ/IPC adapter for the versioned token-path transport protocol."""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import replace
from typing import Any, Mapping, Optional

from omni_flow.data_flow.tmp_buffer_memory_pool.memory_pool import AllocationInfo

from omni_flow.control_flow.protocol.events import (
    DataEvent,
    ProtocolEvent,
    ProtocolInvariantError,
    ResultEnvelope,
    TerminalStatus,
)
from omni_flow.control_flow.protocol.ids import RequestKey

from .base import (
    HandlerRegistry,
    HandlerSet,
    LeaseEvent,
    RetirementLease,
    SettlementEvent,
    Transport,
    _InflightLedger,
    transport_message_fingerprint,
)
from .codec import DecodedEnvelope, TransportWireCodec
from .models import (
    AckStatus,
    BootIdMismatch,
    DeliveryAck,
    DeliveryFailed,
    Endpoint,
    LateBusinessMessage,
    MessageFamily,
)
from .routing import CanonicalRouteCache


logger = logging.getLogger(__name__)


# Kept byte-for-byte compatible where an old public route already existed.
ROUTE_OMNI_FLOW = "/_omni_flow_"
ROUTE_GRAPH_CALL_CALLBACK = "/_graph_call_callback_"
ROUTE_STATUS = "/_role_status_"
ROUTE_CANCEL_GRAPH_CALL = "/_cancel_graph_call_"
ROUTE_TIMELINE_DUMP = "/_timeline_dump_"
ROUTE_TIMELINE_CTRL = "/_timeline_ctrl_"
# 请求级原始 timeline 拉取：仅显式 trace_id，避免常规 dump 携带高频原始事件。
ROUTE_TIMELINE_REQUEST_TRACE = "/_timeline_request_trace_"

# New signals are deliberately not multiplexed through CtrlKind.
ROUTE_CONTROL_FLOW_SETTLEMENT = "/_control_flow_settlement_"
ROUTE_CONTROL_FLOW_LEASE = "/_control_flow_lease_"


_FAMILY_ROUTE = {
    MessageFamily.DATA: ROUTE_OMNI_FLOW,
    MessageFamily.SETTLEMENT: ROUTE_CONTROL_FLOW_SETTLEMENT,
    MessageFamily.LEASE: ROUTE_CONTROL_FLOW_LEASE,
    MessageFamily.RESULT: ROUTE_GRAPH_CALL_CALLBACK,
}


def _ack_to_wire(ack: DeliveryAck) -> dict[str, Any]:
    return {
        "ack_type": "delivery",
        "request": {
            "session_id": ack.request.session_id,
            "gc_id": ack.request.gc_id,
        },
        "message_id": ack.message_id,
        "receiver_boot_id": ack.receiver_boot_id,
        "status": ack.status.value,
        "detail": ack.detail,
    }


def _ack_from_wire(value: Any) -> DeliveryAck:
    if not isinstance(value, Mapping):
        raise DeliveryFailed("remote response did not contain a delivery ACK")
    raw_request = value.get("request")
    if not isinstance(raw_request, Mapping):
        raise DeliveryFailed("ACK request is missing")
    request = RequestKey(raw_request.get("session_id"), raw_request.get("gc_id"))
    if value.get("ack_type") == "delivery":
        return DeliveryAck(
            request=request,
            message_id=value["message_id"],
            receiver_boot_id=value["receiver_boot_id"],
            status=AckStatus(value["status"]),
            detail=value.get("detail", ""),
        )
    raise DeliveryFailed(f"unknown ACK type {value.get('ack_type')!r}")


class ZmqTransport(Transport):
    """Thin adapter around ``ZmqServer.send_request`` and IPC smart routing."""

    def __init__(
        self,
        zmq_server: Any,
        *,
        local_endpoint: Endpoint,
        route_cache: CanonicalRouteCache,
        codec: TransportWireCodec | None = None,
        send_timeout: float = 60.0,
        bootstrap_timeout: float | None = None,
        memory_manager: Any = None,
    ) -> None:
        self._server = zmq_server
        self.local_endpoint = local_endpoint
        self.route_cache = route_cache
        self.codec = codec or TransportWireCodec()
        self.send_timeout = send_timeout
        self._memory_manager = memory_manager
        self.handlers = HandlerRegistry(
            bootstrap_timeout_s=(
                send_timeout if bootstrap_timeout is None else bootstrap_timeout
            )
        )
        self._inflight = _InflightLedger()
        self._origin_lock = threading.Lock()
        self._origins: dict[RequestKey, Endpoint] = {}
        self._request_graphs: dict[RequestKey, str] = {}
        self._request_graph_generations: dict[RequestKey, int] = {}

    def set_bootstrap(self, callback: Any) -> None:
        self.handlers.set_bootstrap(callback)

    def bind_graph(self, request: RequestKey, graph_id: str) -> int:
        with self._origin_lock:
            generation = self.handlers.bind_graph(request, graph_id)
            try:
                current = self._request_graphs.get(request)
                if current is not None and current != graph_id:
                    raise ValueError(
                        f"request graph_id changed from {current!r} to {graph_id!r}"
                    )
                self._request_graphs[request] = graph_id
                self._request_graph_generations[request] = generation
            except BaseException:
                self.handlers.rollback_request_registration(
                    request, graph_id, generation
                )
                raise
        return generation

    def rollback_request_registration(
        self,
        request: RequestKey,
        graph_id: str,
        generation: int,
        retirement_lease: RetirementLease,
    ) -> bool:
        with self._origin_lock:
            # Validate both halves before committing either half.  All graph
            # binding and cleanup paths use this same lock, so a matching
            # generation is a process-local CAS token for these owner maps.
            if self._request_graph_generations.get(request) != generation:
                return False
            if self._request_graphs.get(request) != graph_id:
                return False
            rolled_back = self.handlers.rollback_request_registration(
                request,
                graph_id,
                generation,
                retirement_lease,
            )
            if not rolled_back:
                return False
            self._origins.pop(request, None)
            self._request_graphs.pop(request, None)
            self._request_graph_generations.pop(request, None)
        return True

    def bind_result_owner(self, request: RequestKey, owner: Endpoint) -> None:
        with self._origin_lock:
            current = self._origins.get(request)
            if current is not None and current != owner:
                raise ProtocolInvariantError("request result_owner changed")
            self._origins[request] = owner

    def begin_closing(self, request: RequestKey) -> None:
        self.handlers.begin_closing(request)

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
        """Publish a frozen local outcome without forging SYSTEM_FINISH."""

        self.handlers.mark_terminal_status(request, terminal_status)

    def begin_retiring(self, request: RequestKey) -> RetirementLease:
        return self.handlers.begin_retiring(request)

    def cancel_retiring(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        self.handlers.cancel_retiring(request, retirement_lease)

    def register_routes(self, *, run_in_worker: bool = True) -> None:
        """Register semantically distinct routes on a ZmqServer."""

        for family, path in _FAMILY_ROUTE.items():
            async def handler(request: Any, expected: MessageFamily = family) -> dict:
                raw = await request.json()
                try:
                    return await self._receive_wire(raw, expected)
                except LateBusinessMessage as exc:
                    # Interrupt completion can win a race with an already
                    # dispatched business frame.  Preserve the remote failure
                    # response without escalating this expected terminal-tail
                    # rejection to the generic server's ERROR/traceback path.
                    logger.info("[ZmqTransport] rejected late business frame: %s", exc)
                    return {"success": False, "error": str(exc)}

            self._server.register_route(path, handler, run_in_worker=run_in_worker)

    def register_handlers(
        self,
        request: RequestKey,
        node_key: str,
        handlers: HandlerSet,
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.handlers.register(request, node_key, handlers, loop=loop)

    async def _receive_wire(
        self, wire: Mapping[str, Any], expected_family: MessageFamily
    ) -> dict[str, Any]:
        decoded = self.codec.decode(
            wire,
            local_boot_id=self.local_endpoint.boot_id,
            expected_family=expected_family,
        )
        # Replay is keyed by RequestKey/family/message_id.  Avoid a second
        # canonical walk over the decoded business body on every wire frame.
        semantic_fingerprint = b""
        message = decoded.message
        request = message.request

        def commit_request_maps():
            with self._origin_lock:
                current_origin = self._origins.get(request)
                if (
                    decoded.origin is not None
                    and current_origin is not None
                    and current_origin != decoded.origin
                ):
                    raise ProtocolInvariantError("request result_owner changed")
                inserted_origin = decoded.origin is not None and request not in self._origins
                if decoded.origin is not None:
                    self._origins.setdefault(request, decoded.origin)

            def rollback() -> None:
                with self._origin_lock:
                    if inserted_origin and self._origins.get(request) == decoded.origin:
                        self._origins.pop(request, None)

            return rollback

        await self.handlers.dispatch(
            request, decoded.target_node, decoded.family, message,
            graph_id=decoded.graph_id,
            origin=decoded.origin,
            on_new=commit_request_maps,
            fingerprint=semantic_fingerprint,
        )
        ack = DeliveryAck(
            request=request,
            message_id=message.message_id,
            receiver_boot_id=self.local_endpoint.boot_id,
        )
        return _ack_to_wire(ack)

    async def _endpoint(
        self,
        request: RequestKey,
        node_key: str,
        ordinal: int,
        explicit: Endpoint | None,
    ) -> Endpoint:
        if explicit is not None:
            return explicit
        if node_key == "__result_owner__":
            with self._origin_lock:
                owner = self._origins.get(request)
            if owner is None:
                raise DeliveryFailed(f"no result owner bound for {request!r}")
            return owner
        return await self.route_cache.resolve(request, node_key, ordinal)

    async def _send(
        self,
        message: ProtocolEvent,
        family: MessageFamily,
        node_key: str,
        endpoint: Endpoint,
        *,
        origin: Endpoint | None,
        graph_id: str,
    ) -> DeliveryAck:
        request = message.request
        if endpoint.process_key == self.local_endpoint.process_key:
            if endpoint.boot_id != self.local_endpoint.boot_id:
                raise BootIdMismatch("local instance boot id changed")
            await self.handlers.dispatch(
                request, node_key, family, message,
                graph_id=graph_id, origin=origin,
                fingerprint=self.semantic_fingerprint(message),
            )
            return DeliveryAck(
                request=request,
                message_id=message.message_id,
                receiver_boot_id=self.local_endpoint.boot_id,
            )
        outbound = self._serialize_alloc_info_to_tensor_meta(message)
        wire = self.codec.encode(
            outbound,
            family=family,
            graph_id=graph_id,
            target_node=node_key,
            sender_boot_id=self.local_endpoint.boot_id,
            target_boot_id=endpoint.boot_id,
            origin=origin,
        )
        response = await self._server.send_request(
            host=endpoint.ip,
            port=endpoint.port,
            path=_FAMILY_ROUTE[family],
            json_data=wire,
            log_prefix=f"[TokenPathTransport->{node_key}]",
            http_timeout=self.send_timeout,
            return_error=True,
            ipc_path=endpoint.ipc_path or None,
        )
        if isinstance(response, Mapping) and response.get("error"):
            raise DeliveryFailed(str(response["error"]))
        # ``ZmqServer.send_request(return_error=True)`` wraps successful
        # handler results; small compatible adapters may return the ACK
        # directly, so accept both shapes.
        if (
            isinstance(response, Mapping)
            and set(response).issubset({"result", "error"})
            and "result" in response
        ):
            response = response["result"]
        # IPC dispatch reports a route exception as the successful outer
        # result. Surface that inner failure before parsing the ACK; otherwise
        # the useful error is replaced by the misleading "ACK request is
        # missing" message.
        if isinstance(response, Mapping) and (
            response.get("success") is False or response.get("error")
        ):
            raise DeliveryFailed(
                str(response.get("error") or "remote delivery failed")
            )
        ack = _ack_from_wire(response)
        if ack.receiver_boot_id != endpoint.boot_id:
            raise BootIdMismatch(
                f"ACK came from boot {ack.receiver_boot_id!r}, "
                f"expected {endpoint.boot_id!r}"
            )
        return ack

    def semantic_fingerprint(
        self, message: ProtocolEvent
    ) -> bytes:
        return transport_message_fingerprint(message)

    def _serialize_alloc_info_to_tensor_meta(
        self, message: ProtocolEvent
    ) -> ProtocolEvent:
        """Convert remote DataEvent allocations through the injected MM client.

        This is the token-path outbound half of the legacy ZMQ conversion.
        Local delivery returns before this method, so in-process values retain
        their original ``AllocationInfo`` objects.
        """

        mm = self._memory_manager
        if mm is None or not isinstance(message, DataEvent) or not message.payload:
            return message
        payload = message.payload
        alloc_keys = {
            key for key, value in payload.items()
            if isinstance(value, AllocationInfo)
            or (
                isinstance(value, list)
                and value
                and isinstance(value[0], AllocationInfo)
            )
        }
        if not alloc_keys:
            return message
        alloc_dict = {
            key: (payload[key] if isinstance(payload[key], list) else [payload[key]])
            for key in alloc_keys
        }
        try:
            converted = mm.alloc_info_list_to_tensor_meta(alloc_dict)
            outbound_payload = dict(payload)
            for key, tensor_meta_list in converted.items():
                outbound_payload[key] = tensor_meta_list
            return replace(message, payload=outbound_payload)
        except Exception:
            logger.exception(
                "[ZmqTransport] alloc_info_list_to_tensor_meta failed for node=%s; "
                "sending raw", message.target_node,
            )
            return message

    def _origin_for_outbound(self, request: RequestKey) -> Endpoint:
        with self._origin_lock:
            return self._origins.get(request, self.local_endpoint)

    def _graph_for_outbound(
        self, request: RequestKey, explicit: object | None
    ) -> str:
        graph_id = str(explicit) if explicit is not None else ""
        with self._origin_lock:
            bound = self._request_graphs.get(request)
        if bound is not None and graph_id and bound != graph_id:
            raise ValueError(
                f"request graph_id changed from {bound!r} to {graph_id!r}"
            )
        graph_id = graph_id or bound or ""
        if not graph_id:
            raise ValueError(f"no graph_id bound for request {request!r}")
        return graph_id

    async def send_data(
        self,
        event: DataEvent,
        *,
        endpoint: Endpoint | None = None,
        target_node: str | None = None,
        graph_id: str | None = None,
        **_: object,
    ) -> DeliveryAck:
        node = target_node or event.target_node
        self._inflight.begin(event.request)
        try:
            target = await self._endpoint(
                event.request, node, event.broadcast_ordinal, endpoint
            )
            result = await self._send(
                event, MessageFamily.DATA, node, target,
                origin=self._origin_for_outbound(event.request),
                graph_id=self._graph_for_outbound(event.request, graph_id),
            )
            assert isinstance(result, DeliveryAck)
            return result
        finally:
            self._inflight.end(event.request)

    async def send_settlement(
        self,
        event: SettlementEvent,
        *,
        endpoint: Endpoint | None = None,
        target_node: str | None = None,
        graph_id: str | None = None,
        **_: object,
    ) -> DeliveryAck:
        node = target_node or getattr(event, "target_node", getattr(event, "node_key", ""))
        ordinal = getattr(event, "broadcast_ordinal", 0)
        self._inflight.begin(event.request)
        try:
            target = await self._endpoint(event.request, node, ordinal, endpoint)
            result = await self._send(
                event, MessageFamily.SETTLEMENT, node, target,
                origin=self._origin_for_outbound(event.request),
                graph_id=self._graph_for_outbound(event.request, graph_id),
            )
            assert isinstance(result, DeliveryAck)
            return result
        finally:
            self._inflight.end(event.request)

    async def send_lease(
        self,
        event: LeaseEvent,
        *,
        target_node: str,
        endpoint: Endpoint | None = None,
        graph_id: str | None = None,
        **_: object,
    ) -> DeliveryAck:
        self._inflight.begin(event.request)
        try:
            target = await self._endpoint(event.request, target_node, 0, endpoint)
            result = await self._send(
                event, MessageFamily.LEASE, target_node, target,
                origin=self._origin_for_outbound(event.request),
                graph_id=self._graph_for_outbound(event.request, graph_id),
            )
            assert isinstance(result, DeliveryAck)
            return result
        finally:
            self._inflight.end(event.request)

    async def send_result(
        self,
        event: ResultEnvelope,
        *,
        target_node: str = "__graph_call_origin__",
        endpoint: Endpoint | None = None,
        graph_id: str | None = None,
        **_: object,
    ) -> DeliveryAck:
        self._inflight.begin(event.request)
        try:
            with self._origin_lock:
                origin = self._origins.get(event.request)
            target = endpoint or origin
            if target is None:
                target = await self._endpoint(event.request, target_node, 0, None)
            result = await self._send(
                event, MessageFamily.RESULT, target_node, target, origin=origin,
                graph_id=self._graph_for_outbound(event.request, graph_id),
            )
            assert isinstance(result, DeliveryAck)
            return result
        finally:
            self._inflight.end(event.request)

    async def flush(self, request: RequestKey | None = None) -> None:
        await self._inflight.wait(request)

    def inflight_count(self, request: RequestKey | None = None) -> int:
        return self._inflight.count(request)

    async def cleanup_request(self, request: RequestKey) -> None:
        await self._cleanup_process_request(request, terminal=True)

    async def cleanup_remote_request(
        self,
        request: RequestKey,
        retirement_lease: RetirementLease,
    ) -> None:
        """Retire one process-local remote request without terminating its GC."""

        await self._cleanup_process_request(
            request,
            terminal=False,
            retirement_lease=retirement_lease,
        )

    async def _cleanup_process_request(
        self,
        request: RequestKey,
        *,
        terminal: bool,
        retirement_lease: RetirementLease | None = None,
    ) -> None:
        """Drop live process maps while HandlerRegistry retains exact replay."""

        errors: list[BaseException] = []
        try:
            await self.flush(request)
        except BaseException as exc:
            errors.append(exc)
        try:
            with self._origin_lock:
                if terminal:
                    self.handlers.cleanup_request(request)
                    committed = True
                else:
                    retirement = self.handlers.retire_request_cas(
                        request, retirement_lease
                    )
                    current_generation = self._request_graph_generations.get(
                        request
                    )
                    expected_generation = retirement.generation
                    committed = (
                        retirement.accepted
                        and current_generation == expected_generation
                    )
                if committed:
                    try:
                        self.route_cache.cleanup_request(request)
                    finally:
                        # Handler cleanup is committed. Owner maps must not be
                        # stranded if route-cache cleanup reports an error.
                        self._origins.pop(request, None)
                        self._request_graphs.pop(request, None)
                        self._request_graph_generations.pop(request, None)
        except BaseException as exc:
            errors.append(exc)
        if errors:
            raise RuntimeError("; ".join(
                str(item) or type(item).__name__ for item in errors
            ))


__all__ = [
    "ROUTE_CANCEL_GRAPH_CALL",
    "ROUTE_CONTROL_FLOW_LEASE",
    "ROUTE_CONTROL_FLOW_SETTLEMENT",
    "ROUTE_GRAPH_CALL_CALLBACK",
    "ROUTE_OMNI_FLOW",
    "ROUTE_STATUS",
    "ROUTE_TIMELINE_CTRL",
    "ROUTE_TIMELINE_DUMP",
    "ROUTE_TIMELINE_REQUEST_TRACE",
    "ZmqTransport",
]
