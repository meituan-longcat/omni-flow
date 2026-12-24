"""Real Host-MM external endpoints on the original typed RPC FIFO.

Singleton tests isolate the new inventory/core dispatch. The existing TP2 RPC
suite separately checks all-rank admission/partial acceptance; manual delivered
here observes FIFO retirement, not transport socket acceptance.
"""
import asyncio
import gc
import json
import time
from types import SimpleNamespace

import torch

import test_native_client as harness
from test_native_grants import configure
from test_native_resources import Resources
from omni_flow.utils.native_runtime.asyncio import call_native


async def call(owner, method, **kwargs):
    return await call_native(getattr(owner, method + "_async"),
                             harness.native.NativeCompletionPort, **kwargs)


def dispatch(queue, scheduler, method, parameters, *, success=True):
    request = SimpleNamespace(method=method, parameters=parameters,
        rpc_correlation=b"exttyped", rpc_stage_local=True,
        rid="external-typed", http_worker_ipc=None)
    assert queue.dispatch_native(scheduler, request) is True
    deadline = time.monotonic() + 15
    while True:
        rows = queue.ready()
        if rows:
            assert len(rows) == 1 and rows[0][2] is success, rows
            queue.delivered(rows[0][0])
            assert queue.retained_admission_counts() == (0, 0)
            return
        assert time.monotonic() < deadline, "original external receipt did not complete"
        time.sleep(.001)


def bind(client, compute, *, declared=True):
    native = harness.native
    from sglang.srt.integration.rpc import RpcExecutionScope
    def initialize(layout, slots, device):
        return None, None
    def numerical(inputs, prepared, scope):
        compute(inputs["model_extras"], inputs["output"])
    scope = RpcExecutionScope.STAGE_LOCAL
    prepare, forward = native.bind_external_worker_endpoints(
        client, 0, "cpu", False, initialize, numerical, scope)
    scheduler = SimpleNamespace(prepare=prepare, forward=forward)
    queue = native.NativeRpcCompletions([0], 0)
    if declared:
        queue.declare_native_endpoint("prepare", "external.workspace.prepare/v1")
        queue.declare_native_endpoint("forward", "external.forward/v1")
    queue.bind_native_endpoints(scheduler, scope)
    return queue, scheduler


def test_external_prepare_and_forward_use_native_rpc_core_and_real_host_receipts():
    with harness.fixture(configure=configure) as (client, _):
        resources = Resources(client, {"cpu": dict(weight="weights", tmp="cpu")},
                              model="typed-external-fixture", revision="r1")
        request = client.begin_request("external-typed-storage")
        names = ["ids", "slots", "output", "value"]
        specs = [dict(dtype="i64", shape=[1]), dict(dtype="i64", shape=[1]),
                 dict(dtype="f32", shape=[1, 2]), dict(dtype="f32", shape=[1, 2])]
        async def allocate():
            # This operation has one producer participant. X preparation must
            # be its first/only producer import, never reopen a closed parent.
            return json.loads(await call(resources._resources, "prepare_external_outputs",
                request=request, names=names, specs_json=json.dumps(specs), device_name="cpu"))
        bundle = asyncio.run(allocate())
        cap = bundle["capability"]
        calls = []
        def numerical(values, output):
            calls.append(True)
            # Only numerical arithmetic on the original grant's views; no
            # parent producer was separately attached/closed for this input.
            values["value"].copy_(torch.tensor([[3., 5.]]))
            output.copy_(values["value"] * 2)
        queue, scheduler = bind(client, numerical)
        dispatch(queue, scheduler, "prepare", dict(capabilities_by_consumer=[[cap]], native_kv_capabilities=[]))
        def tensor(index):
            return dict(device="cpu", native_tmp=dict(capability=cap, index=index,
                                                       spec=specs[index], read_only=False, prepared=True))
        spec = dict(input_ids_meta=tensor(0), slot_ids_meta=tensor(1), output_meta=tensor(2),
            model_extras=dict(value=tensor(3)), forward_mode="decode", batch_size=1,
            seq_lens=[1], extend_seq_lens=[1], extend_prefix_lens=[0], req_pool_indices=[0],
            capture_hidden_mode="all", output_rank=0, native_kv_capabilities=[],
            native_kv_retained=True, native_kv_workspaces=[cap])
        # A different original Registry claim owns this workspace. The
        # read-only validator may reject only this new invocation; it cannot
        # finish/ACK/replace that still-live holder.
        claim = client.claim_workspace_grant(json.dumps(cap), ordinal=0, host=True, stream=0)
        assert not claim.grant.closed
        dispatch(queue, scheduler, "forward", dict(spec=spec), success=False)
        assert calls == [] and not claim.grant.closed
        claim.finish()  # no numerical IO was performed by this local claim
        del claim
        dispatch(queue, scheduler, "forward", dict(spec=spec))
        assert calls == [True]
        # Release remains the original native Registry close/fence before
        # reading/releasing the parent's original output operation.
        _, release = harness.native.bind_external_release_endpoints(client, 0, "stage-local")
        asyncio.run(call(release(capabilities_by_consumer=[[cap]]), "wait"))
        async def verify_and_close():
            reader = json.loads(await call(resources._resources, "prepare_external_readers",
                                           bundle_json=json.dumps(bundle)))
            grant = await call(client, "attach_owned_grant",
                capability_json=json.dumps(reader["capability"]), ordinal=0, host=True, read_only=True)
            actual = torch.utils.dlpack.from_dlpack(grant.dlpack(2, json.dumps(specs[2])))
            torch.testing.assert_close(actual, torch.tensor([[6., 10.]]), rtol=0, atol=0)
            del actual
            await call(grant, "close")
            await call(resources._resources, "release_external_outputs", bundle_json=json.dumps(reader))
            await call(resources._resources, "release_external_outputs", bundle_json=json.dumps(bundle))
            await call(client, "finish_request_named", name="external-typed-storage")
            await resources.close_resources_async()
        asyncio.run(verify_and_close())
        queue.close()
        gc.collect()
        health = harness.call(client, "health")
        assert health["tmp_used_bytes"] == 0
        assert health["global_private_quarantined_pages"] == 0


def test_external_native_inventory_rejects_bad_parameters_before_numerical_effects():
    with harness.fixture(configure=configure) as (client, _):
        calls = []
        queue, scheduler = bind(client, lambda *args: calls.append(args))
        before = harness.call(client, "health")
        dispatch(queue, scheduler, "prepare", {"unexpected": True}, success=False)
        dispatch(queue, scheduler, "forward", {"spec": {}}, success=False)
        after = harness.call(client, "health")
        assert calls == []
        assert after["tmp_used_bytes"] == before["tmp_used_bytes"]
        assert after["global_private_quarantined_pages"] == before["global_private_quarantined_pages"]
        queue.close()


def test_undeclared_external_native_endpoint_cannot_enter_python_fallback():
    with harness.fixture(configure=configure) as (client, _):
        calls = []
        queue, scheduler = bind(client, lambda *args: calls.append(args), declared=False)
        dispatch(queue, scheduler, "prepare", {"unexpected": True}, success=False)
        assert calls == []
        queue.close()
