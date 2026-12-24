"""Python result conversion over native graph-call handles."""
from __future__ import annotations
from omni_flow.control_flow import native


RequestMeta = native().RequestMeta


class GraphCallResult(native().GraphCallResultData):
    # PyO3 has no tp_finalize hook: Python runs this before cyclic GC clears
    # native fields, so callbacks can still inspect or retain the result.
    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


result_from_envelope = GraphCallResult.from_envelope


class GraphCallHandle:
    """Adapt an engine handle to Python frames and mandatory coroutine callbacks."""
    def __init__(self, engine_handle):
        self._handle = engine_handle
        self.request = engine_handle.request
        self._cancel_gate = native().ReleaseGate()

    @property
    def session_id(self):
        return self.request.session_id

    @property
    def gc_id(self):
        return self.request.gc_id

    async def results(self):
        guard = native().ResultStreamGuard()
        try:
            async for envelope in self._handle:
                if guard.observe_and_allow(envelope, self._cancel_gate):
                    yield result_from_envelope(envelope)
            guard.finish()
        finally:
            if not guard.has_terminal:
                await self._handle.cancel('result consumer disconnected')
                envelopes = await self._handle.wait()
                native().ResultStreamGuard.validate_complete(envelopes)

    def __aiter__(self):
        return self.results()

    async def wait(self):
        envelopes = await self._handle.wait()
        native().ResultStreamGuard.validate_complete(envelopes)
        converted = tuple(result_from_envelope(item) for item in envelopes)
        return converted

    async def cancel(self, reason='user_cancel'):
        self._cancel_gate.claim()
        return await self._handle.cancel(reason)

    async def drain(self):
        envelopes = await self._handle.drain()
        return tuple(result_from_envelope(item) for item in envelopes)

    async def _drain_internal(self):
        await self._handle._drain_internal()

    async def request_cancel(self, reason='user_cancel'):
        self._cancel_gate.claim()
        return await self._handle.request_cancel(reason)


__all__ = ['GraphCallHandle', 'GraphCallResult', 'RequestMeta', 'result_from_envelope']
