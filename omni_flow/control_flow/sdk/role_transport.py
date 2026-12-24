"""DataFlow payload adapters, receive materialization and injected transport callbacks."""
from __future__ import annotations
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

import asyncio
from collections.abc import MutableMapping
import inspect
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.execution import ObjectBoundary
from omni_flow.control_flow.sdk.payload import encode_fields
from dataclasses import asdict, is_dataclass
from omni_flow.control_flow.sdk.transport import Endpoint
from omni_flow.control_flow._native import RoleRouteCandidate
from omni_flow.control_flow.sdk.transport import ROUTE_STATUS
from omni_flow.control_flow.sdk import graph as graph_define
from omni_flow.control_flow.sdk.graph import LoadBalanceInfo, BatchingStrategyInfo


class _NativeMetaAdapter:
    # Internal graph envelope; there is no corresponding Python metadata DTO.
    tag = 'omni.tensor-meta/v1'

    def can_encode(self, value):
        return False

    def decode(self, value):
        return native().allocation_from_meta(value)


class _AllocationInfoAdapter:
    tag = 'omni.allocation-info/v1'

    def can_encode(self, value):
        from omni_flow.data_flow.client.types import AllocationInfo
        return isinstance(value, AllocationInfo)

    def encode(self, value):
        return value.to_dict()

    def decode(self, value):
        from omni_flow.data_flow.client.types import AllocationInfo
        return AllocationInfo.from_json(value)


class _MediaLeases(MutableMapping):
    def __init__(self, role):
        self.role = role

    def _snapshot(self):
        entries, _ = self.role._payload_boundary()._arena.inbound_snapshot()
        return {key: values for key, values in entries}

    def __getitem__(self, key):
        return self._snapshot()[key]

    def __setitem__(self, key, values):
        self.role._payload_boundary()._arena.set_media_leases(key, values)

    def __delitem__(self, key):
        self[key]
        self.role._payload_boundary().release_inbound_media(key)

    def __iter__(self):
        return iter(self._snapshot())

    def __len__(self):
        return len(self._snapshot())


class MaterializationBoundary:
    def _payload_boundary(self):
        boundary = vars(self).get('_receive_payload_boundary')
        if boundary is None:
            boundary = self._receive_payload_boundary = ObjectBoundary()
            lifecycle = vars(self).get("_native_lifecycle")
            if lifecycle is not None:
                lifecycle.add_arena(boundary._arena)
        boundary.configure_memory(self.memory_manager)
        boundary.configure_media(self._media_store)
        boundary.configure_timeline(self._timeline)
        return boundary

    @property
    def _inbound_media_leases(self):
        return _MediaLeases(self)

    @property
    def _inbound_tensor_copy_flights(self):
        _, entries = self._payload_boundary()._arena.inbound_snapshot()
        result = {}
        for request, key, flight in entries:
            result.setdefault(request, {})[key] = flight
        return result

    @staticmethod
    def _inbound_tensor_payload(event):
        return native().PayloadBoundary.tensor_payload(event.payload)

    @staticmethod
    def _inbound_tensor_copy_may_allocate(event):
        return native().PayloadBoundary.tensor_copy_may_allocate(event.payload)

    async def _copy_inbound_tensor_meta(self, event):
        from omni_flow.data_flow.client.media import contains_media_uri
        from omni_flow.control_flow.sdk.transport import DeliveryFailed
        tensor_payload = self._inbound_tensor_payload(event)
        has_media = contains_media_uri(event.payload)
        if not tensor_payload and not has_media:
            return event
        boundary = self._payload_boundary()
        graph_id = next(iter(self.plans)) if len(self.plans) == 1 else self.transport.graph_id(event.request)
        devices = self.plans[graph_id].input_devices(event.target_node, event.group_id)
        # Keep an actual overridden dataclass constructor observable in its old
        # replacement phase; ordinary construction carries the native fields.
        encoded = boundary._arena.encode_materialization_event(event, encode_fields(boundary, event.request, event.payload))
        arguments = (encoded, devices)
        try:
            # Only the bound native service can convert local values inline.
            # A Python override still needs its business worker/async adapter.
            if (boundary._arena.native_input_enabled
                    and not self._inbound_tensor_copy_may_allocate(event) and not has_media):
                raw = boundary._arena.materialize_inline(*arguments)
            else:
                binding = self._ensure_role_dispatcher(asyncio.get_running_loop())
                with bridge_asyncio.completion_scope(native().NativeCompletionPort) as port:
                    future = boundary._arena.materialize_async(*arguments,
                        event_loop=asyncio.get_running_loop(), port=port, dispatcher=binding.port)
                    raw = await bridge_asyncio.join_owned(future)
        except Exception as error:
            raise DeliveryFailed(f'input resource acquisition failed: {error}') from error
        return raw.decode_materialized(boundary, event.request)


    def _install_inbound_materialization_handler(self):
        transport = self.transport
        if transport is None or transport is vars(self).get('_inbound_materialization_transport'):
            return
        from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport
        if not isinstance(transport, ZmqTransport):
            return
        register = getattr(transport, 'register_handlers', None)
        if register is None:
            return

        def decorated(request, node_key, handlers, *, loop=None):
            on_data = handlers.on_data
            mark = handlers.on_resource_activity
            if on_data is not None:
                async def materialized(event):
                    from omni_flow.data_flow.client.media import contains_media_uri
                    if mark is not None and (self._inbound_tensor_copy_may_allocate(event) or contains_media_uri(event.payload)):
                        value = mark()
                        if inspect.isawaitable(value):
                            await value
                    copied = await self._copy_inbound_tensor_meta(event)
                    value = on_data(copied)
                    return await value if inspect.isawaitable(value) else value
                handlers = handlers.replace(on_data=materialized)
            return register(request, node_key, handlers, loop=loop)

        transport.register_handlers = decorated
        self._inbound_materialization_transport = transport


def _wire(value):
    if isinstance(value, (Endpoint, RoleRouteCandidate, LoadBalanceInfo, BatchingStrategyInfo)):
        return value.to_dict()
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, '__dict__'):
        return vars(value)
    raise TypeError(f'cannot serialize SDK route value {type(value).__name__}')


class _ServiceRouteResolver:
    def __init__(self, role, local):
        self.role, self.local = role, local
        self._native = native().EndpointVerification()
        self._verification_cache = self._native

    async def _probe_candidate(self, candidate):
        async def probe(ipc_path):
            return await self.role.http_server.send_request(
                host=candidate.ip, port=candidate.port, path=ROUTE_STATUS,
                json_data={}, http_timeout=10.0, return_error=True,
                ipc_path=ipc_path,
            )
        response = await probe(candidate.ipc_path or None)
        verdict = self._native.inspect_objects(candidate.to_dict(), response, True)
        if verdict.get('retry_tcp'):
            response = await probe(None)
            verdict = self._native.inspect_objects(candidate.to_dict(), response)
        return tuple(verdict['verified'])

    async def _verify_candidate(self, candidate):
        owner, future, attempt = self._native.begin(candidate.to_dict())
        if owner:
            try:
                verified = await self._probe_candidate(candidate)
            except BaseException as error:
                self._native.fail(attempt, error)
                raise
            self._native.complete(attempt, verified)
        raw = future.result() if future.done() else await asyncio.shield(bridge_asyncio.wrap_future(future))
        result = raw
        if not result['ok']:
            attempt.raise_error(result['error'])
        instance_id, boot_id = result['verified']
        return candidate.replace(instance_id=instance_id, boot_id=boot_id)

    async def resolve_candidate(self, request, node_key, ordinal):
        # Strategy values are copied from declared metadata; Rust normalizes
        # them and chooses the role/count/query and selected candidate.
        strategy = None
        for plan in self.role.plans.values():
            node = plan.interface_nodes.get(node_key)
            if node is not None:
                strategy = getattr(node, 'load_balance', None)
                break
        query = self._native.query('route_query', {
            'node_key': node_key, 'ordinal': ordinal, 'local_role': self.role.name,
            'strategy': _wire(strategy) if strategy is not None else None,
        })
        if query['local']:
            return self.local
        info = query['strategy']
        strategy = getattr(graph_define, info['name'])(**info['details'])
        sdk_query = {query['role']: {node_key: (strategy, query['count'])}}
        registry = self.role.server_register
        route_fn = getattr(registry, 'get_route_candidates', None) or registry.get_route_path
        meta = {'session_id': request.session_id, 'gc_id': request.gc_id}
        if isinstance(registry, native().NativeServiceRegistry):
            routes = await bridge_asyncio.call_native(
                registry.get_route_candidates_async, native().NativeCompletionPort,
                session_id=request.session_id, role_interface_strategy_and_count_map=sdk_query,
                session_role_level_only=True, request_meta=meta, request_key=request)
        else:
            from omni_flow.utils.native_runtime.calls import invoke_business
            routes = await invoke_business(native(), route_fn,
                (request.session_id, sdk_query, True, meta), kwargs={'request_key': request})
        value = self._native.query('select_candidate', {
            'role': query['role'], 'node_key': node_key, 'ordinal': ordinal, 'routes': {name: {node: [
                _wire(item) if isinstance(item, (Endpoint, RoleRouteCandidate)) or is_dataclass(item) or hasattr(item, '__dict__') else item
                for item in values] for node, values in mapping.items()}
                for name, mapping in routes.items()},
        })
        return await self._verify_candidate(Endpoint(**value))
