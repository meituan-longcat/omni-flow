"""Historical private context observations backed by the real native owner."""
from types import SimpleNamespace
from omni_flow.control_flow.sdk.protocol import RequestKey, TerminalStatus
from omni_flow.control_flow.sdk.execution import _NativeWait

class _NativeDeadline:

    def __init__(self, owner, hard):
        self._owner, self._hard = (owner, hard)

    def cancel(self):
        self._owner.cancel_retirement_deadline(self._hard)


class _NativeFlag:

    def __init__(self, context, key, waiter, setter=None):
        self.context, self.key, self.waiter, self.setter = (context, key, waiter, setter)

    def set(self):
        if self.setter is None:
            raise TypeError('completion observer is read-only')
        self.setter()

    def is_set(self):
        return bool(self.context._snapshot()[self.key])

    async def wait(self):
        from omni_flow.control_flow.sdk.execution import _await_native
        await _await_native(self.waiter())
        return True


class _ContextWorkLedger:

    def __init__(self, owner):
        self.owner = owner

    def _snapshot(self):
        return self.owner.work_snapshot()

    @property
    def idle(self):
        return self._snapshot()['idle']

    @property
    def _pending(self):
        return set(self._snapshot()['pending'])

    def apply(self, record_id, opened=(), closed=()):
        return self.owner.apply_work(record_id, list(opened), list(closed))

    async def wait_idle(self):
        from omni_flow.control_flow.sdk.execution import _await_native
        await _await_native(self.owner.wait_work_idle(False))


class ContextDiagnostics:
    def __init__(self, owner):
        self.owner = owner

    def __getattr__(self, name):
        return getattr(self.owner, name)

    @property
    def _started_coordinators(self):
        return set(self._snapshot()['started_coordinators'])


    @property
    def _open_leases(self):
        return self._snapshot()['open_leases']


    @property
    def _heavy_state_drained(self):
        return self._snapshot()['heavy_state_drained']


    @property
    def _resource_release_uncertain(self):
        return self._snapshot()['resource_uncertain']


    @property
    def _inbound_delivery_depth(self):
        return self._snapshot()['inbound_delivery_depth']


    @property
    def _work_inputs(self):
        return set(self._snapshot()['work_inputs'])


    @property
    def _work_outputs(self):
        return set(self._snapshot()['work_outputs'])


    @property
    def _work_failed_batches(self):
        from omni_flow.control_flow.sdk.protocol import WorkBatch
        return tuple((WorkBatch(**{**batch, 'request': RequestKey(**batch['request']), 'opened': tuple(batch['opened']), 'closed': tuple(batch['closed']), 'terminal_status': TerminalStatus(batch['terminal_status']) if batch.get('terminal_status') else None}) for batch in self._snapshot()['failed_work_batches']))


    @property
    def _work_flush_task(self):
        return _NativeWait(self._native.wait_remote_idle()) if self._snapshot()['remote_flushing'] else None


    def _nodes_retaining_request_data(self):
        return set(self._snapshot()['retaining_nodes'])


    def _work_quiescent(self):
        return self._snapshot()['work_quiescent']


    def _locally_quiescent(self):
        return self._snapshot()['locally_quiescent']


    @property
    def _idle_release_task(self):
        return _NativeWait(self._native.wait_idle_release(True)) if self._snapshot()['idle_releasing'] else None


    @property
    def _idle_release_pending(self):
        return self._snapshot()['idle_release_pending']


    @property
    def _idle_release_error(self):
        return self._snapshot()['idle_release_error']


    @property
    def _remote_idle_cleanup_handle(self):
        return _NativeDeadline(self._native, False) if self._snapshot()['retirement']['idle_armed'] else None


    @property
    def _remote_hard_orphan_handle(self):
        return _NativeDeadline(self._native, True) if self._snapshot()['retirement']['hard_armed'] else None


    @property
    def _remote_retiring(self):
        return self._snapshot()['retirement']['active']


    @property
    def _closing(self):
        return self._snapshot()['closing']


    def _cancel_remote_retire_timers(self):
        self._native.cancel_retirement_deadlines()


    def _maybe_schedule_remote_idle(self):
        self._native.schedule_retirement()


    def _maybe_schedule_remote_hard_orphan(self):
        self._native.schedule_retirement()


    @property
    def _work_incomplete_event(self):
        return _NativeFlag(self, 'work_incomplete', self._native.wait_work_incomplete, self._native.signal_work_incomplete)


    @property
    def _work_aborted(self):
        return _NativeFlag(self, 'work_aborted', self._native.wait_work_aborted, self._native.signal_work_aborted)


    @property
    def _work_ledger(self):
        return _ContextWorkLedger(self._native)


    @_work_ledger.setter
    def _work_ledger(self, ledger):
        self._native.replace_work_ledger(ledger._native)


    @property
    def _source_task(self):
        return _NativeWait(self._native.wait_source_drained())


    @property
    def _finish_task(self):
        return _NativeWait(self._native.wait_cleanup_completed())


    @property
    def _heavy_drain_task(self):
        return _NativeWait(self._native.wait_heavy_drained())


    @property
    def _finished(self):
        return _NativeFlag(self, 'finished', self._native.wait_finished, self._native.signal_finished)


    @property
    def lifecycle(self):
        from omni_flow.control_flow.sdk.payload import decode_event
        raw = self._snapshot()
        terminal = raw['terminal']
        frames = self._native.handle().results()
        return SimpleNamespace(results=SimpleNamespace(state=raw['result_state'], finished=raw['results_finished'], results=tuple((decode_event(self.engine.boundary, frame, 'result_envelope') for frame in frames))), activity=SimpleNamespace(counts=raw['activity'], terminal=TerminalStatus(terminal) if terminal else None))


    @property
    def _registered_handler_nodes(self):
        handlers = getattr(self.engine.transport, 'handlers', None)
        if handlers is None:
            raise TypeError('transport does not expose its native handler registry')
        return {node for request, node in handlers._handlers if request == self.request}


def context_diagnostics(owner):
    from omni_flow.control_flow.sdk.execution import GraphCallContext
    return ContextDiagnostics(owner) if isinstance(owner, GraphCallContext) else owner
