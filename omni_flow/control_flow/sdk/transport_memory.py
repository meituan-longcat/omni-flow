"""In-process SDK facade for native fault and manual delivery ownership."""
from omni_flow.utils.native_runtime import asyncio as bridge_asyncio

from omni_flow.control_flow import native
FaultPlan = native().FaultPlan
from omni_flow.control_flow.sdk.transport import HandlerRegistry, Transport
from omni_flow.control_flow._native import WireAdapters as AdapterRegistry
from omni_flow.control_flow.sdk.transport import MessageFamily
from omni_flow.control_flow.sdk.transport_zmq import _loop_context, _schedule


class InMemoryTransport(Transport):
    def __init__(self, *, fault_plan=None, manual=False, history_max_entries=10000, adapters=()):
        if isinstance(history_max_entries, bool) or not isinstance(history_max_entries, int) or history_max_entries < 0:
            raise ValueError('history_max_entries must be a non-negative integer')
        from omni_flow.control_flow.sdk.backpressure import BackpressureConfig
        self.fault_plan = fault_plan or FaultPlan()
        self.adapters = AdapterRegistry(adapters)
        self.backpressure = BackpressureConfig()
        self.retry_cancelled = lambda request: False
        self._history_capacity = history_max_entries
        self._handlers = HandlerRegistry()
        self._native = native().MemoryTransport(self._handlers._native,
            self.fault_plan.to_dict(), manual, history_max_entries)
        self._handlers._transport._arena.install_outbound(self._native, '__sdk__')

    def set_admission_callback(self, callback): self._handlers._transport.set_admission_callback(callback)
    def graph_id(self, request): return self._handlers.graph_id(request)
    def wake(self, request=None): self._handlers._transport.wake(request)
    async def wait_capacity(self, request, delay, cancelled):
        await self._handlers._transport.wait_capacity(request, delay, cancelled)

    @property
    def handlers(self): return self._handlers
    @handlers.setter
    def handlers(self, registry):
        self._handlers = registry
        self._native = native().MemoryTransport(registry._native,
            self.fault_plan.to_dict(), self.manual, self._history_capacity)
        self._handlers._transport._arena.install_outbound(self._native, '__sdk__')
    @property
    def manual(self): return self._native.manual
    @manual.setter
    def manual(self, value): self._native.manual = value
    @property
    def history(self): return self._native.history
    @property
    def history_capacity(self): return self._native.history_capacity
    @property
    def history_dropped(self): return self._native.history_dropped
    def clear_history(self): self._native.clear_history()

    def register_handlers(self, request, node_key, handlers, *, loop=None):
        if self.handlers.graph_id(request) is None:
            self.handlers.bind_graph(request, '__in_memory__')
        return self.handlers.register(request, node_key, handlers, loop=loop)
    def unregister_handlers(self, request, node_key): return self.handlers.unregister(request, node_key)
    def bind_graph(self, request, graph_id): return self.handlers.bind_graph(request, graph_id)
    def set_bootstrap(self, callback): return self.handlers.set_bootstrap(callback)
    def mark_terminal(self, request, **kwargs): return self.handlers.mark_terminal(request, **kwargs)
    def mark_terminal_status(self, request, terminal_status): return self.handlers.mark_terminal_status(request, terminal_status)
    def rollback_request_registration(self, request, graph_id, generation, retirement_lease=None):
        return self.handlers.rollback_request_registration(request, graph_id, generation, retirement_lease)
    def begin_closing(self, request): return self.handlers.begin_closing(request)
    def begin_retiring(self, request): return self.handlers.begin_retiring(request)
    def cancel_retiring(self, request, retirement_lease): return self.handlers.cancel_retiring(request, retirement_lease)

    async def _send(self, message, family, node_key, work_id=None):
        self.handlers._sync_clock()
        self._native.retry_interval(self.backpressure.poll_interval_ms / 1000)
        event = self.handlers._transport._event_to_native(message)
        settle = self._settlement_boundary if ('send_work' in self.__dict__ or
                    type(self).send_work is not InMemoryTransport.send_work) else None
        await bridge_asyncio.wrap_future(self._native.send(event, node_key, work_id,
            _loop_context(), settle))

    def _settlement_boundary(self, kind, payload, owner):
        from omni_flow.control_flow.sdk.protocol import event_from_wire
        event = event_from_wire(payload['event'])
        async def invoke():
            await self.send_work(event)
            return None
        return _schedule(invoke(), owner)
    async def send_data(self, event, *, target_node=None, work_id=None, **kwargs):
        return await self._send(event, MessageFamily.DATA, target_node or event.target_node, work_id)
    async def send_settlement(self, event, *, target_node=None, work_id=None, **kwargs):
        return await self._send(event, MessageFamily.SETTLEMENT, target_node or getattr(event, 'target_node', getattr(event, 'node_key', '')), work_id)
    async def send_lease(self, event, *, target_node, work_id=None, **kwargs):
        return await self._send(event, MessageFamily.LEASE, target_node, work_id)
    async def send_result(self, event, *, target_node, **kwargs):
        return await self._send(event, MessageFamily.RESULT, target_node)
    async def send_work(self, event, *, target_node='__work_owner__', **kwargs):
        return await self._send(event, MessageFamily.WORK, target_node)
    async def send(self, event, *, target_node=None):
        from omni_flow.control_flow.sdk.transport import family_for_event
        family = family_for_event(event)
        if family in (MessageFamily.LEASE, MessageFamily.RESULT) and not target_node:
            raise ValueError('target_node is required for ' + family.value + ' events')
        return await getattr(self, 'send_' + family.value)(event, target_node=target_node or ('__work_owner__' if family is MessageFamily.WORK else None))
    def pending_ids(self): return tuple(self._native.pending_ids())
    async def release_pending(self, message_ids=None, *, reverse=False):
        await bridge_asyncio.wrap_future(self._native.release_pending(message_ids, reverse))
    def inflight_count(self, request=None): return self._native.inflight_count(request if request else None)
    async def flush(self, request=None): await bridge_asyncio.wrap_future(self._native.flush(request if request else None))
    async def cleanup_request(self, request):
        await self.flush(request)
        self.handlers.cleanup_request(request)
    async def cleanup_remote_request(self, request, retirement_lease):
        await bridge_asyncio.wrap_future(self._native.flush_retirement(request))
        self.handlers.complete_shared_participant_retirement(request, retirement_lease)


__all__ = ['FaultPlan', 'InMemoryTransport']
