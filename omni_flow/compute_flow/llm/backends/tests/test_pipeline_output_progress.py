"""Exercise SRT's real output relay with a bounded CPU transport.

This is a protocol regression, not a CUDA or end-to-end PP qualification.
It demonstrates why a WORLD barrier between iterations cannot certify drain.
"""
from collections import deque
from contextlib import nullcontext
from queue import Queue
from threading import Event, Thread, local as thread_local
from types import SimpleNamespace


def test_pipeline_output_relay_needs_previous_stage_next_iteration(monkeypatch):
    from sglang.srt.managers import scheduler_pp_mixin as pp
    from sglang.srt.model_executor.forward_batch_info import ForwardMode, PPProxyTensors

    monkeypatch.setattr(pp, "_is_npu", False)
    if hasattr(pp, "is_xpu"):
        monkeypatch.setattr(pp, "is_xpu", lambda: False)
    tl = thread_local()
    monkeypatch.setattr(pp, "get_parallel", lambda: SimpleNamespace(pp_rank=tl.rank + 1, pp_size=3, pp_async_batch_depth=0))
    inbox = [Queue(), Queue()]
    receiving = [Event(), Event()]
    first_stage_at_next_iteration = Event()
    last_stage_at_next_iteration = Event()
    allow_next_iteration = Event()
    finished = [Event(), Event()]
    failures = Queue()
    observed = [[], []]
    token = {"next_token_ids": [17]}
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

    class Stage(pp.SchedulerPPMixin):
        def __init__(self, rank):
            self.rank = rank
            self.pp_group = SimpleNamespace(is_last_rank=rank == 1)
            self.copy_stream_ctx = nullcontext()
            self.copy_stream = SimpleNamespace(wait_stream=lambda _: None)
            self.schedule_stream = object()
            self.device_module = SimpleNamespace(
                Event=lambda: SimpleNamespace(record=lambda _: None),
                current_stream=lambda: None,
            )

        def _pp_send_dict_to_next_stage(self, tensors, **kwargs):
            inbox[1 - self.rank].put(tensors)
            return []

        def _pp_recv_dict_from_prev_stage(self):
            receiving[self.rank].set()
            return inbox[self.rank].get(timeout=10), None

        def _pp_prep_batch_result(self, target, metadata, output):
            observed[self.rank].append(output.tensors)
            return SimpleNamespace(logits_output=None)

        def run(self):
            tl.rank = self.rank
            try:
                # Both stages have an in-flight result. The final stage sends
                # it to stage 0, which retains it until its next iteration.
                ready = deque([(None, PPProxyTensors(token))])
                result, *_ = self._pp_send_recv_and_preprocess_output_tensors(
                    0, 1, [batch, batch], [None, None], ready, None)
                if self.rank == 0:
                    first_stage_at_next_iteration.set()
                    if not allow_next_iteration.wait(10):
                        raise TimeoutError("test failed to release next iteration")
                    self._pp_send_recv_and_preprocess_output_tensors(
                        1, 0, [None, None], [None, None], deque(), result)
                else:
                    last_stage_at_next_iteration.set()
            except BaseException as error:
                failures.put(error)
            finally:
                finished[self.rank].set()

    workers = [Thread(target=Stage(rank).run) for rank in range(2)]
    try:
        for worker in workers:
            worker.start()
        assert first_stage_at_next_iteration.wait(10)
        assert receiving[1].wait(10)
        # Waiting for stage 1 to reach this same iteration forms a cycle:
        # stage 1 is still receiving the output held by stage 0. No sleep or
        # timeout is used as evidence; the actual receive dependency proves it.
        assert not last_stage_at_next_iteration.is_set()
        assert not finished[1].is_set()
        assert observed == [[token], []]
    finally:
        allow_next_iteration.set()
        for worker in workers:
            worker.join(12)
    assert all(not worker.is_alive() for worker in workers)
    if not failures.empty():
        raise failures.get_nowait()
    assert last_stage_at_next_iteration.is_set()
    assert observed == [[token], [token]]
