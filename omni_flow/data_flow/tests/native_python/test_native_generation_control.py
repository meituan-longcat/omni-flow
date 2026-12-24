"""Original generation owner through the byte-only native service ABI.

These are protocol/real-MM gates, not a Python request runtime. They require
the repository's matching v2 service probe and native bundle. No model forward
or GPU performance claim is made by these Host ownership tests.
"""
import asyncio
import gc
import json
import time
from types import SimpleNamespace

import pytest

import test_native_client as base
from native_service_probe import calls, submit
from test_native_grants import configure
from test_native_resources import adapter


def owner(client, *, capacity=4096):
    native = base.native
    progress = native.NativeAsyncLoop()
    control = native.NativeComputeControl(client, progress, capacity=capacity)
    control.bind_generation(client, json.dumps(dict(rank=0, page_size=64,
        kv_pools=[], kv_enabled=False, tp_size=1, attn_tp_size=1,
        default_cuda_ordinal=0)), [], compute_device="cpu")
    return control, progress, control.export_generation_service()


def command(service, command, **values):
    body = dict(command=command, **values)
    request = json.dumps(dict(protocol="omni.compute.generation.v1", body=body)).encode()
    return json.loads(calls(service, [request], timeout=15)[0])


def admit(service, rid, metadata):
    result = command(service, "admit", identity=dict(rid=rid, group=None), metadata=metadata)
    assert result["response"] == "admitted", result
    return result["id"]


def kinds(failure):
    if failure["error"] == "group":
        return [kind for child in failure["failures"] for kind in kinds(child)]
    return [failure["kind"]]


def finish(service, identifier, *, cancelled=False):
    result = command(service, "terminal", id=identifier, cancelled=cancelled)
    assert result["response"] == "terminal", result
    assert command(service, "retire", id=identifier) == dict(response="retired", id=identifier)
    return result


def close(control, progress):
    assert control.active_requests == 0
    # A startup-bound service retains its original projection between requests;
    # resource-free idle does not cause per-request Python re-registration.
    assert progress.retained_count == 1
    control.close()
    assert progress.retained_count == 0
    progress.close()


def test_native_generation_strict_protocol_and_planning_failure_retains_identity():
    with base.fixture(configure=configure) as (client, _):
        control, progress, service = owner(client, capacity=1)
        admitted = []
        try:
            for request in [dict(protocol="wrong", body=dict(command="describe")),
                            dict(protocol="omni.compute.generation.v1", body=dict(command="describe", extra=1)),
                            dict(protocol="omni.compute.generation.v1", body=dict(command="unknown"))]:
                result = json.loads(calls(service, [json.dumps(request).encode()])[0])
                assert result["response"] == "rejected", (request, result)
                assert control.active_requests == 0
            identifier = admit(service, "invalid-plan", {})
            admitted.append(identifier)
            assert control.active_requests == 1
            ready = command(service, "ready", id=identifier)
            assert ready["response"] == "preparation_failed"
            failure = ready["failure"]
            assert "invalid" in kinds(failure)
            full = command(service, "admit", identity=dict(rid="second", group=None), metadata=dict(prefill_len=0))
            assert full["response"] == "rejected" and "capacity" in kinds(full["failure"])
            with pytest.raises(RuntimeError, match="must drain"):
                control.close()
            terminal = finish(service, identifier)
            assert terminal["primary"] == [failure]
            assert not terminal["cancelled"]
            # Same original service can admit again without Python root mutation.
            second = admit(service, "next", dict(prefill_len=0))
            admitted.append(second)
            assert second != identifier
            assert command(service, "ready", id=second)["response"] == "ready"
            finish(service, second)
        finally:
            # Only physically confirmed terminal receipts may retire. This also
            # closes the retained service root when an earlier assertion fails.
            for identifier in admitted:
                terminal = command(service, "terminal", id=identifier, cancelled=True)
                if terminal["response"] == "terminal":
                    assert command(service, "retire", id=identifier)["response"] == "retired"
                else:
                    assert terminal["response"] == "rejected", terminal
            close(control, progress)


@pytest.mark.parametrize("cancel_before_ready", [False, True])
@pytest.mark.parametrize("read_only", [False, True])
def test_native_generation_actual_workspace_alias_exclusion_and_same_terminal(cancel_before_ready, read_only):
    from omni_flow.utils.native_runtime.asyncio import call_native
    native = base.native
    with base.fixture(configure=configure) as (client, _):
        resources = adapter(client)
        request = client.begin_request("native-owned")
        bundle = asyncio.run(resources.prepare_external_outputs_async(request, None,
            ["value"], [dict(dtype="u8", shape=[32])]))
        source_bundle = bundle
        if read_only:
            async def export_tmp_reader():
                grant = await call_native(client.attach_owned_grant_async, native.NativeCompletionPort,
                    capability_json=json.dumps(bundle["capability"]), ordinal=0, host=True, read_only=False)
                await call_native(grant.close_async, native.NativeCompletionPort)
                return json.loads(await call_native(resources._resources.prepare_external_readers_async,
                    native.NativeCompletionPort, bundle_json=json.dumps(bundle)))
            bundle = asyncio.run(export_tmp_reader())
            assert bundle["operation"] != source_bundle["operation"]
        descriptor = dict(device="cpu", native_tmp=dict(capability=bundle["capability"],
            index=0, read_only=read_only, spec=dict(dtype="u8", shape=[32])))
        control, progress, service = owner(client, capacity=1)
        identifier = admit(service, "native-owned", dict(prefill_len=32,
            native_input_views=dict(left=descriptor, right=descriptor)))
        if not cancel_before_ready:
            assert command(service, "ready", id=identifier)["response"] == "ready"
            # Both Tensor occurrences borrow the canonical original claim.
            with pytest.raises(native.NativeBusy):
                client.claim_workspace_grant(json.dumps(bundle["capability"]), ordinal=0, host=True, stream=0, read_only=read_only)
            assert command(service, "retire", id=identifier)["response"] == "rejected"
        first = command(service, "terminal", id=identifier, cancelled=cancel_before_ready)
        assert first["response"] == "terminal", first
        assert first["cancelled"] == cancel_before_ready
        # Duplicate terminal observes one cached physical receipt. A late
        # cancellation upgrades the original Entry without restarting IO.
        second = command(service, "terminal", id=identifier, cancelled=True)
        assert second["response"] == "terminal" and second["cancelled"]
        assert command(service, "retire", id=identifier)["response"] == "retired"
        assert command(service, "terminal", id=identifier, cancelled=False)["response"] == "rejected"
        close(control, progress)
        asyncio.run(resources.release_external_outputs_async(bundle))
        if read_only:
            asyncio.run(resources.release_external_outputs_async(source_bundle))
        asyncio.run(call_native(client.finish_request_named_async, native.NativeCompletionPort, name="native-owned"))
        assert base.call(client, "health")["tmp_used_bytes"] == 0
        resources.close_resources()


def test_native_generation_import_failure_keeps_primary_and_joins_partial_success():
    from omni_flow.utils.native_runtime.asyncio import call_native
    native = base.native
    with base.fixture(configure=configure) as (client, _):
        resources = adapter(client)
        request = client.begin_request("native-partial")
        bundle = asyncio.run(resources.prepare_external_outputs_async(request, None,
            ["value"], [dict(dtype="u8", shape=[32])]))
        wrong = dict(bundle["capability"])
        wrong["operation"] += 1000000
        def descriptor(capability):
            return dict(device="cpu", native_tmp=dict(capability=capability, index=0,
                read_only=False, spec=dict(dtype="u8", shape=[32])))
        control, progress, service = owner(client)
        identifier = admit(service, "native-partial", dict(prefill_len=32,
            native_input_views=dict(valid=descriptor(bundle["capability"]), rejected=descriptor(wrong))))
        ready = command(service, "ready", id=identifier)
        assert ready["response"] == "preparation_failed", ready
        # No Python binder callback is resolved or invoked on this failure.
        with pytest.raises(RuntimeError, match="preparation failed|not admitted"):
            control.generation_projection(identifier)
        terminal = finish(service, identifier)
        assert terminal["primary"] == [ready["failure"]]
        close(control, progress)
        asyncio.run(resources.release_external_outputs_async(bundle))
        asyncio.run(call_native(client.finish_request_named_async, native.NativeCompletionPort, name="native-partial"))
        assert base.call(client, "health")["tmp_used_bytes"] == 0
        resources.close_resources()


@pytest.mark.parametrize("form", ["method", "inherited", "instance", "async_callable"])
def test_python_resource_override_rejected_before_native_registration(form):
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import validate_preparation_contract
    class Override:
        async def close_native_requests_async(self, requests):
            raise AssertionError("framework must not call Python resource override")
    class Inherited(Override):
        pass
    class Callable:
        async def __call__(self, requests):
            raise AssertionError("framework must not call Python resource callable")
    if form == "method":
        cache = Override()
    elif form == "inherited":
        cache = Inherited()
    elif form == "instance":
        cache = SimpleNamespace(close_native_request=lambda *args: None)
    else:
        cache = SimpleNamespace(close_native_requests_async=Callable())
    gc.collect()
    with pytest.raises(TypeError, match="Python override is unsupported"):
        validate_preparation_contract(cache)


def test_public_terminal_waits_for_original_active_batch_then_retires_without_unknown():
    from omni_flow.utils.native_runtime.asyncio import call_native

    native = base.native
    with base.fixture(configure=configure) as (client, _):
        resources = adapter(client)
        storage = client.begin_request("service-terminal-storage")
        bundle = asyncio.run(resources.prepare_external_outputs_async(storage, None,
            ["hidden_states"], [dict(dtype="f32", shape=[8, 2])], "cpu"))
        descriptor = dict(format="prepared_stream_v1", names=["hidden_states"], max_rows=8,
            allocations_by_rank=[dict(hidden_states=dict(capability=bundle["capability"],
                index=0, spec=dict(dtype="f32", shape=[8, 2]), read_only=False))])
        control, progress, service = owner(client)
        # This is the public standalone channel: Admit supplies the actual id.
        # Never mix ServiceV2 Admit/Retire with a scheduler-bound owner's ledger.
        identifier = admit(service, "service-window", dict(prefill_len=3, max_new_tokens=0,
            native_auxiliary_output_stream=json.dumps(descriptor)))
        assert command(service, "ready", id=identifier)["response"] == "ready"
        request = control.generation_projection(identifier)
        assert request.preserves_resource_group("not-declared") is False
        batch = native.NativeForwardBatch([request], [(0, 3)], [[]], 0, "cpu", 64, False, False)
        batch.begin(None)
        wire = json.dumps(dict(protocol="omni.compute.generation.v1",
            body=dict(command="terminal", id=identifier, cancelled=True))).encode()
        replies = submit(service, wire)
        # A pure local query proves the real Rust Terminal sealed admission;
        # the physical reply must still wait for the original numerical borrow.
        deadline = time.monotonic() + 15
        while True:
            try:
                request.preserves_resource_group("not-declared")
            except native.NativeBusy as error:
                assert "closed" in str(error)
                break
            assert time.monotonic() < deadline, "Terminal never sealed its original request"
            time.sleep(0.001)
        assert control.active_requests == 1
        assert replies.empty(), "Terminal bypassed the original active numerical borrow"
        with pytest.raises(native.NativeBusy, match="closed"):
            batch.accept_outputs([True])
        assert request.accepted_end == 0
        # The synchronous Host attempt has physically returned. Release that
        # same failed borrow; the original owned Terminal performs all MM IO.
        batch.failed()
        del batch
        _, status, value = replies.get(timeout=15)
        assert status == 0, value
        outcome = json.loads(value)
        assert outcome == dict(response="terminal", id=identifier, primary=[],
            cancelled=True, publication_errors=[], output_metadata={})
        assert command(service, "retire", id=identifier) == dict(response="retired", id=identifier)
        close(control, progress)
        asyncio.run(resources.release_external_outputs_async(bundle))
        asyncio.run(call_native(client.finish_request_named_async, native.NativeCompletionPort,
            name="service-terminal-storage"))
        asyncio.run(resources.close_resources_async())
        health = base.call(client, "health")
        assert health["tmp_used_bytes"] == 0
        assert health["global_private_quarantined_pages"] == 0
