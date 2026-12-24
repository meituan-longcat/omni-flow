"""Real Host-MM gates for the startup-bound native embedding endpoint.

Only test tensors/request DTOs are Python. The callable directly admits into
NativeEmbeddingControl's original Entry; prepare/copy/physical close/retire use
its original receipts. There is no Python RPC handler or participant resolver.
Supply the matched native extension and OMNI_FLOW_V2_DAEMON as for the other
standalone native Python integration tests. This file does not run a model.
"""
import asyncio
import gc
from types import SimpleNamespace

import pytest
import torch

import test_native_client as harness
from test_native_resources import adapter, configure


class NumericalRequest(SimpleNamespace):
    """Numeric DTO, with traps for the removed per-request dispatch hooks."""
    @property
    def handler(self):
        raise AssertionError("native embedding admission must not resolve a Python handler")

    @property
    def participant_info(self):
        raise AssertionError("native embedding participant binding is startup-only")


async def _ready(control, *, compute):
    while True:
        steps = control.snapshot()
        assert len(steps) == 1
        step = steps[0]
        assert step.uncertainty is None
        if step.ready:
            assert step.needs_compute is compute
            return step
        await asyncio.sleep(.001)


def test_native_endpoint_uses_original_control_and_real_parent_host_grant():
    with harness.fixture(configure=configure) as (client, config):
        resources = adapter(client)
        worker = harness.native.Client(config["socket"])
        progress = harness.native.NativeAsyncLoop()
        control = harness.native.NativeEmbeddingControl(progress=progress)
        endpoint = control.bind_request_endpoint(worker, participant=0, writer=True)
        assert callable(endpoint)
        assert not control.pending and control.snapshot() == []
        request = client.begin_request("embedding-endpoint-output")
        values = {
            "input_ids": torch.tensor([5, 8], dtype=torch.int32),
            "input_ids_offset": torch.tensor([0, 2], dtype=torch.int32),
            "embs": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        }
        declaration = harness.native.describe_embedding_tensors(values, None)
        bundle = resources.prepare_external_outputs(
            request, None, declaration["names"], declaration["specs"], "cpu")
        dto = NumericalRequest(rid="embedding-endpoint-output", aux_info=dict(
            native_action="write_embedding_outputs", native_embedding_phase=1,
            bundle=bundle))

        async def run():
            assert endpoint(dto) is None
            assert control.pending
            with pytest.raises(RuntimeError, match="join original transactions"):
                control.close()
            step = await _ready(control, compute=True)
            assert step.request is dto
            assert step.failure is None
            prepared = step.begin_compute()
            assert prepared.failure is None
            with pytest.raises(RuntimeError, match="physical close"):
                _ = step.native_result
            step.complete_tensor_outputs(values, stream=0)
            step = await _ready(control, compute=False)
            assert step.failure is None
            assert step.native_result == {"output_dict": {"completed": True}, "error": ""}
            # A completed IO receipt is still the SAME admitted transaction;
            # it is not silently removed before its original retirement.
            assert control.pending
            with pytest.raises(RuntimeError, match="join original transactions"):
                control.close()
            step.retire()
            assert not control.pending and control.snapshot() == []
            control.close()
            progress.close()

        # A timeout is a test failure, never permission to force retire/ACK.
        asyncio.run(asyncio.wait_for(run(), 10))
        wrapped = resources.await_external_outputs(bundle)
        copied = resources.copy_output_to_input(request, None, wrapped)
        resources.release_external_outputs(bundle)
        del wrapped
        actual = asyncio.run(resources.get_real_tensor_async(copied))
        for name, expected in values.items():
            torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)
        del actual, copied
        gc.collect()
        resources.release_tmp_cache(request)
        client.end_request_named("embedding-endpoint-output")
        resources.close_resources()
        worker.close()
        assert harness.call(client, "health")["tmp_used_bytes"] == 0


@pytest.mark.parametrize("metadata", [
    {"native_action": "finish_request"},
    {"native_action": "release_request"},
    {"native_action": "write_embedding_outputs", "native_embedding_phase": True},
    {"native_action": "write_embedding_outputs", "native_embedding_phase": 2},
    {"native_action": "write_embedding_outputs", "native_embedding_phase": 1},
])
def test_native_endpoint_rejects_untrusted_action_before_creating_entry(metadata):
    with harness.fixture(configure=configure) as (client, _):
        progress = harness.native.NativeAsyncLoop()
        control = harness.native.NativeEmbeddingControl(progress=progress)
        endpoint = control.bind_request_endpoint(client, participant=0, writer=True)
        with pytest.raises(ValueError):
            endpoint(NumericalRequest(rid="invalid-action", aux_info=metadata))
        assert not control.pending and control.snapshot() == []
        control.close()
        progress.close()
        assert harness.call(client, "health")["tmp_used_bytes"] == 0


def test_prebound_native_endpoint_cannot_admit_after_original_control_close():
    with harness.fixture(configure=configure) as (client, _):
        progress = harness.native.NativeAsyncLoop()
        control = harness.native.NativeEmbeddingControl(progress=progress)
        # Bind before shutdown, exactly as the actual startup registry does.
        endpoint = control.bind_request_endpoint(client, participant=0, writer=False)
        control.close()
        with pytest.raises(RuntimeError, match="embedding control is closed"):
            endpoint(NumericalRequest(rid="after-close", aux_info={
                "native_action": "describe_embedding_outputs"}))
        assert not control.pending and control.snapshot() == []
        progress.close()
        assert harness.call(client, "health")["tmp_used_bytes"] == 0


@pytest.mark.parametrize("entry", ["endpoint", "direct_control"])
def test_foreign_thread_is_rejected_before_touching_request_metadata(entry):
    import threading
    with harness.fixture(configure=configure) as (client, _):
        progress = harness.native.NativeAsyncLoop()
        control = harness.native.NativeEmbeddingControl(progress=progress)
        endpoint = control.bind_request_endpoint(client, participant=0, writer=False)
        accesses, failures = [], []

        class RequestWithTrap:
            @property
            def aux_info(self):
                accesses.append(threading.get_ident())
                raise AssertionError("foreign thread accessed request before owner rejection")

        request = RequestWithTrap()

        def foreign_call():
            try:
                if entry == "endpoint":
                    endpoint(request)
                else:
                    control.submit_request(client, request, participant=0, writer=False)
            except BaseException as error:
                failures.append(error)

        worker = threading.Thread(target=foreign_call, daemon=True)
        worker.start()
        worker.join(5)
        assert not worker.is_alive(), "local owner rejection must not wait for MM IO"
        assert len(failures) == 1
        assert isinstance(failures[0], RuntimeError)
        assert "original scheduler thread/process" in str(failures[0])
        assert accesses == []
        assert not control.pending and control.snapshot() == []
        control.close()
        progress.close()
        assert harness.call(client, "health")["tmp_used_bytes"] == 0
