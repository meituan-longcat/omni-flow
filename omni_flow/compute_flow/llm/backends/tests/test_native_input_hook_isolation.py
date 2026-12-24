"""Actual native MM/Entry input-hook isolation, not a mocked resource plan.

The hook is deliberately only numerical: it writes its selected tensor slice
then raises. Host completion exercises the original mounted CopyReceipt and
owner terminal. Actual CUDA stream/fence loss remains a distinct GPU gate.
"""
import pytest
import torch

from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY as EMB


@pytest.mark.parametrize("phase", ["prefill", "decode"])
@pytest.mark.parametrize("bad_index", [0, 1])
def test_actual_hook_failure_is_confirmed_before_healthy_row_continues(phase, bad_index):
    with NativeBatchFixture() as fixture:
        requests = fixture.admit_many([
            (dict(prefill_len=1, max_new_tokens=2,
                  native_input_views=fixture.current({EMB: torch.tensor([[3., 4.]])})), [index + 1], None)
            for index in range(2)
        ])
        if phase == "decode":
            fixture.forward(requests, [(0, 1)] * 2, {EMB: torch.empty((2, 2))})
        calls = []

        def numerical_hook(**kwargs):
            index = next(index for index, request in enumerate(requests) if request is kwargs["req"])
            calls.append(index)
            start = kwargs["buffer_offset"]
            kwargs["buffers"][EMB][start:start + kwargs["length"]].fill_(9)
            if index == bad_index:
                raise TimeoutError("numerical hook failed after its actual selected write")

        buffers = {EMB: torch.full((2, 2), float("nan"))}
        begin = int(phase == "decode")
        fixture.forward(requests, [(begin, 1)] * 2, buffers,
            **{phase: numerical_hook})
        assert calls == [0, 1], "a failed hook must not be replayed or move a healthy row"
        expected = torch.full((2, 2), 9.)
        expected[bad_index].zero_()
        torch.testing.assert_close(buffers[EMB], expected)
        assert requests[bad_index].native_prepared_request.accepted_end == begin
        assert requests[1 - bad_index].native_prepared_request.accepted_end == begin + 1
        for request in requests:
            fixture.finish(request)
        assert fixture.control.active_requests == 0


@pytest.mark.parametrize("bad_index", [0, 1])
def test_actual_hook_error_closes_original_atomic_group_without_replaying_prior_hook(bad_index):
    with NativeBatchFixture() as fixture:
        requests = fixture.admit_many([
            (dict(prefill_len=1, max_new_tokens=0,
                  native_input_views=fixture.current({EMB: torch.tensor([[3., 4.]])})),
             [index + 1], "pair" if index < 2 else None)
            for index in range(3)
        ])
        calls = []

        def numerical_hook(**kwargs):
            index = next(index for index, request in enumerate(requests) if request is kwargs["req"])
            calls.append(index)
            kwargs["buffers"][EMB][kwargs["buffer_offset"]].fill_(7)
            if index == bad_index:
                raise ValueError("selected numerical hook shape failed")

        buffers = {EMB: torch.full((3, 2), float("nan"))}
        fixture.forward(requests, [(0, 1)] * 3, buffers, prefill=numerical_hook)
        assert calls == ([0, 2] if bad_index == 0 else [0, 1, 2])
        torch.testing.assert_close(buffers[EMB], torch.tensor([[0., 0.], [0., 0.], [7., 7.]]))
        assert [request.native_prepared_request.accepted_end for request in requests] == [0, 0, 1]
        for request in requests:
            fixture.finish(request)
        assert fixture.control.active_requests == 0
