"""Local tensor/engine projection fixtures; real Rust Registry owns all progress.

Empty rows exercise adapter protocols, not physical import throughput or delay.
"""
import time
from types import SimpleNamespace
from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache

def empty_close():
    return {key: [] for key in ("compute", "batches", "waits", "activations",
                               "checkpoints", "private", "claims", "capabilities", "closes")}


class Runner(RequestCache):
    """Only local compute projection is specialized; real Rust owns progress."""
    def __init__(self, client):
        self.params_manager = SimpleNamespace(_native_client=client)
        self.calls = []

    def plan_request(self, request):
        if request.rid == "failed":
            raise ValueError("invalid input grant")
        return dict(device="cpu", guards=[], bindings=[], activation_capabilities=[],
                    rank=0, ordinal=0, host=True, stream=0)

    def bind_prepared_request(self, request, result):
        assert result[:2] == ([], [])
        assert len(result[2]) == 2

    def record_native_request_completion(self, request):
        self.calls.append(("record", request.rid))

    def _close_request_plan(self, request):
        return empty_close()

    def _complete_request_close(self, request, errors, cancelled, publications):
        if errors:
            raise BaseExceptionGroup("native close failed", errors)
        assert not cancelled and not publications
        self.calls.append(("drain", request.rid))


def drain(queue, condition):
    result = []
    deadline = time.monotonic() + 3
    while not condition(result):
        assert time.monotonic() < deadline
        result.extend(queue.poll())
        if not condition(result):
            queue.wait_for_progress()
    return result



class TerminalGate:
    """Test business callback gate; never a framework Future or MM authority."""
    def __init__(self):
        import threading
        self.release = threading.Event()
        self.failure = None


def terminal_preparation(client, group, request):
    import asyncio
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native
    from omni_flow.compute_flow.llm.backends.sglang.input_preparation import InputPreparation
    gate = TerminalGate()
    class Terminal(Runner):
        async def close_native_requests_async(self, requests):
            while not gate.release.is_set():
                await asyncio.sleep(.001)
            await call_native(self.params_manager._native_client.call_json_async,
                              native.NativeCompletionPort, request='{"method":"health"}')
            if gate.failure is not None:
                raise gate.failure
    queue = InputPreparation(Terminal(client), group)
    queue.finish(request)
    return queue, gate
