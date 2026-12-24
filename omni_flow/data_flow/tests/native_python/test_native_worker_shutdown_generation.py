"""Original worker shutdown quiesces generation without killing RPC delivery.

The MM, generation Entries, retained registry, endpoint receipts and scheduler
socket are real native owners. Python objects below are numerical request/runner
DTOs and test wire observers, never a replacement resource or shutdown state.
This Host test does not establish a CUDA fence or multi-rank agreement.
"""
import asyncio
import json
import time
from types import SimpleNamespace

import msgpack
import pytest
import torch
import zmq

import test_native_client as harness
from test_native_manager_close import manager_for
from test_native_resources import Resources
from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import (
    NumericalRequest, _EngineObserver,
)
from omni_flow.compute_flow.llm.backends.sglang.worker_shutdown import prepare_worker_shutdown
from omni_flow.utils.native_runtime.asyncio import call_native
from omni_flow.utils.native_runtime.scheduler_transport import bind_scheduler_socket


class _Bridge:
    """Weak-referenceable startup locators into the original native owners."""
    def __init__(self, scheduler, rpc, manager):
        self.scheduler = scheduler
        self.rpc = rpc
        self.cache = SimpleNamespace(params_manager=manager)
        self.preparation = None

    @property
    def pending(self):
        return self.rpc.completions.pending or self.rpc.embedding.pending

    def poll(self):
        self.rpc.completions.deliver_ready_owned()


def _wait(condition, progress, *, timeout=15):
    deadline = time.monotonic() + timeout
    while not condition():
        progress()
        if time.monotonic() >= deadline:
            raise AssertionError("original native shutdown/generation receipt deadline")
        time.sleep(.001)


def _request(rid, metadata):
    return NumericalRequest(rid=rid, origin_input_ids=[1, 2, 3, 4],
        input_extra_infos={"omni_flow": metadata}, session_id=None,
        session_params=None, finished_reason=None, finished_output=False,
        output_extra_info={}, return_logprob=False)


def _configure(config):
    config["metadata_domain"] = "native-worker-shutdown-generation"
    config["pools"].extend([
        dict(name="shutdown-tmp", slots=16, page_bytes=32, storage=dict(medium="host")),
        dict(name="weights", slots=8, page_bytes=32, storage=dict(medium="host")),
    ])
    config.setdefault("pool_domains", {}).update({"shutdown-tmp": "tmp", "weights": "weight"})


async def _retained_owner(kind, client, resources, native):
    async def call(owner, method, **values):
        return await call_native(getattr(owner, method + "_async"), native.NativeCompletionPort, **values)
    name = "shutdown-idle-" + kind
    request = await call(client, "begin_request", name=name)
    if kind == "workspace":
        bundle = await resources.prepare_external_outputs_async(request, None,
            ["held"], [{"dtype": "u8", "shape": [4]}])
        capabilities = json.dumps([bundle["capability"]])
        await call(client, "prepare_workspace_grants", capabilities=capabilities,
            ordinal=0, host=True, stream=0, read_only=False)
        async def release():
            await call(client, "finish_workspace_grants", capabilities=capabilities)
            await resources.release_external_outputs_async(bundle)
            await call(client, "finish_request_named", name=name)
        return release

    serving_name = name + "-serving"
    serving = await call(client, "begin_request", name=serving_name)
    await call(client, "register_serving", request=serving,
        declaration_json=json.dumps(dict(revision="v1", participants=[0])))
    kv = dict(resource="state", component="data", pool=None, rank=None,
        independent_groups=True,
        components=[dict(component="data", pool="cpu", rank=dict(rank=0, component=0))],
        resource_groups=[dict(group_id="full", kind="token_pages", components=[0])])
    lease = await call(client, "kv_serving_components_prepare", config_json=json.dumps(kv),
        request=request, intents_json=json.dumps([dict(component_index=0,
            intent=dict(read_page_ids=[], cow_source_page_id=None, private_pages=2))]),
        serving_request=serving, epoch=1)
    slots = json.loads(lease.local_binding_json("cpu"))["slots"]
    producer = client.forward_producer_guard(lease, slots, "cpu")
    await call(producer, "prepare")
    guard = client.forward_worker_guard(lease.export_forward(), producer.ticket_json,
        producer.capabilities_json, ["cpu"], rank=0, ordinal=0, host=True,
        sequence_has_history=False, import_lease=True)
    await call(guard, "prepare")
    guard.prepare_checkpoints()
    guard.retain()
    assert client.held_forward_worker(producer.ticket_json, 0) is not None
    async def release():
        await call(guard, "finish_private")
        assert client.held_forward_worker(producer.ticket_json, 0) is None
        await call(producer, "close")
        await call(lease, "close")
        await call(client, "finish_request_named", name=name)
        await call(client, "finish_request_named", name=serving_name)
    return release


@pytest.mark.parametrize("retained_kind", ["workspace", "worker"])
def test_original_worker_shutdown_quiesces_generation_and_keeps_native_rpc_reply(tmp_path, retained_kind):
    native = harness.native
    assert native is not None and harness.daemon_binary is not None
    with harness.kv_fixture(configure=_configure) as (client, _):
        resources = Resources(client, {"cpu": dict(weight="weights", tmp="shutdown-tmp")},
            model="shutdown-fixture", revision="v1")
        manager = manager_for(resources, client)
        request_id = client.begin_request("shutdown-source")
        bundle = asyncio.run(resources.prepare_external_outputs_async(request_id, None,
            ["value"], [{"dtype": "u8", "shape": [4]}]))
        progress = native.NativeAsyncLoop()
        control = native.NativeComputeControl(client, progress, capacity=2)
        control.bind_generation(client, json.dumps(dict(rank=0, page_size=64,
            kv_pools=[], kv_enabled=False, tp_size=1, attn_tp_size=1,
            default_cuda_ordinal=0)), [], compute_device="cpu")

        context = zmq.Context()
        peer, original_socket = context.socket(zmq.DEALER), context.socket(zmq.DEALER)
        peer.bind(f"ipc://{tmp_path}/shutdown-rpc")
        original_socket.connect(f"ipc://{tmp_path}/shutdown-rpc")
        transport = bind_scheduler_socket(original_socket, duplex=True)
        completions = native.NativeRpcCompletions([0], 0)
        completions.bind_sender(transport.sender_service(), progress)
        embedding = native.NativeEmbeddingControl(progress=progress)
        embedding.bind_collective(completions)
        # No Python RPC operation participates: the physical close response is
        # submitted below to the original native completion/transport owner.
        def unexpected_embedding(request):
            raise AssertionError("shutdown fixture does not submit embedding numerical work")
        rpc = SimpleNamespace(loop=progress, completions=completions,
            embedding=embedding, _embedding_numerics=unexpected_embedding)
        engine = _EngineObserver()
        embedding.bind_sender(engine.native_output_socket.sender_service())
        model = torch.nn.Module()
        runner = SimpleNamespace(device="cpu", model=model)
        engine.tp_worker = SimpleNamespace(model_runner=runner)
        engine.waiting_queue = []
        rpc._native_owner = native.NativeSchedulerRpc(rpc, engine)
        bridge = _Bridge(engine, rpc, manager)
        bridge.handle_embedding_lookup = embedding.bind_request_endpoint(client,
            participant=0, writer=True)
        prepare, close = native.bind_worker_shutdown(
            bridge, prepare_worker_shutdown, [manager], "stage-local")
        bridge.prepare_native_shutdown = prepare
        bridge.close_native_resources = close
        generation = native.NativeGenerationScheduler(control, engine, bridge, [], [0], 0,
            emits_output=True, generation_sender=engine.native_output_socket.sender_service())
        engine.request_bridge = generation
        bridge.preparation = generation

        async def observed(receipt):
            return await call_native(receipt.wait_async, native.NativeCompletionPort)

        active = _request("active", dict(prefill_len=4, max_new_tokens=0,
            native_input_views={"value": dict(device="cpu", native_tmp=dict(
                capability=bundle["capability"], index=0, read_only=False,
                spec={"dtype": "u8", "shape": [4]}))}))
        try:
            generation.admit_batch([active])
            _wait(lambda: active in engine.ready, generation.poll)
            assert control.active_requests == 1
            assert bool(generation)
            with pytest.raises(Exception, match="unconfirmed"):
                asyncio.run(observed(prepare()))
            assert not prepare.started and runner.model is model
            assert control.active_requests == 1

            active.finished_reason = {"type": "length"}
            assert generation.ready_outputs([active]) == []
            _wait(lambda: active in engine.delivered, generation.poll)
            assert control.active_requests == 0
            assert not bool(generation)
            asyncio.run(resources.release_external_outputs_async(bundle))
            asyncio.run(call_native(client.finish_request_named_async,
                native.NativeCompletionPort, name="shutdown-source"))
            assert harness.call(client, "health")["tmp_used_bytes"] == 0

            # An empty generation Entry table does not release idle session
            # owners. Each case leaves a real original Registry ledger live,
            # without an active generation or numerical activation.
            release_retained = asyncio.run(_retained_owner(retained_kind, client, resources, native))
            assert control.active_requests == 0 and not bool(generation)
            with pytest.raises(Exception, match="unconfirmed"):
                asyncio.run(observed(prepare()))
            assert not prepare.started and runner.model is model
            asyncio.run(release_retained())
            assert harness.call(client, "health")["tmp_used_bytes"] == 0
            assert harness.call(client, "health")["global_private_quarantined_pages"] == 0

            asyncio.run(observed(prepare()))
            assert prepare.started and runner.model is None
            # This reaches the real original intake checkpoint, not a Python
            # guard or a test-only accepting flag. No new Entry is created.
            rejected = _request("after-quiesce", dict(prefill_len=4, max_new_tokens=0))
            generation.admit_batch([rejected])
            _wait(lambda: rejected in engine.delivered,
                  lambda: engine.observe_failure_outputs([rejected]))
            assert rejected in engine.delivered
            assert len(engine.failure_outputs) == 1
            output = engine.failure_outputs[0]
            assert output.rid == rejected.rid and not output.abort_all
            assert output.finished_reason["type"] == "abort"
            assert output.finished_reason["status_code"] == 503
            assert "worker has entered terminal resource shutdown" in output.finished_reason["message"]
            assert rejected not in engine.ready
            assert control.active_requests == 0

            # Close must still produce its original correlated RPC reply after
            # generation admission is sealed. Only native code serializes and
            # sends this response through the transferred original socket.
            correlation = b"shutdown"
            rpc_request = SimpleNamespace(rid="shutdown-close", http_worker_ipc=None,
                method="close_native_resources", parameters={}, rpc_correlation=correlation,
                rpc_stage_local=True)
            completions.submit(rpc_request, close())
            assert completions.pending
            _wait(lambda: not completions.pending, completions.deliver_ready_owned)
            assert peer.poll(15000, zmq.POLLIN), "native shutdown RPC response was not delivered"
            frames = peer.recv_multipart()
            assert frames[0] == correlation and len(frames) == 2
            response = msgpack.unpackb(frames[1], raw=False)
            assert response[:5] == ["RpcReqOutput", "shutdown-close", None, True, ""]
            assert response[5] == [b"\x80\x04N."]
            assert not completions.pending and not embedding.pending
            # Cached physical close is idempotent; it does not reopen intake.
            asyncio.run(observed(close()))
            assert control.active_requests == 0
        finally:
            # Do not turn a failed/Unknown original receipt into an ACK. The
            # private MM fixture is the isolation boundary for a failed gate.
            if control.active_requests == 0:
                control.close()
            if not completions.pending:
                completions.close()
            if not embedding.pending:
                embedding.close()
            if control.active_requests == 0 and not completions.pending and not embedding.pending:
                progress.close()
            engine.close_test_sockets()
            transport.close()
            original_socket.close(linger=0)
            peer.close(linger=0)
            context.term()
