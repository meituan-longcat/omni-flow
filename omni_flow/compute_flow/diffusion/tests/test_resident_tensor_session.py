"""The numerical region cannot accidentally perform request MM IO."""
from types import SimpleNamespace
from contextlib import contextmanager
import asyncio
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "data_flow/tests/native_python"))

from omni_flow.data_flow.client.forward.external import NativeTensorSession, resolve_tensor
from omni_flow.utils.native_runtime.calls import run_async


async def native_call(owner, method, **kwargs):
    import omni_flow_data_flow_v2_native as native
    from omni_flow.utils.native_runtime.asyncio import call_native
    return await call_native(getattr(owner, method + "_async"),
                             native.NativeCompletionPort, **kwargs)


@contextmanager
def real_session(*, prepared=False, count=2, attach=True):
    """Use original MM grants; no Python substitute for a physical fence."""
    import test_native_client as harness
    def configure(config):
        config["pool_domains"] = {"cpu": "tmp"}
    with harness.fixture(configure=configure, metadata_mode="local") as (client, _):
        session = NativeTensorSession(client, "cpu", prepared_only=prepared)
        descriptors = []
        async def prepare():
            request = await native_call(client, "begin_request", name="resident-completion")
            for index in range(count):
                capability = dict(owner=harness.owner(client), request=request,
                    operation=client.next_id(), participant=dict(rank=0, component=0))
                spec = dict(dtype="u8", shape=[8])
                await native_call(client, "call_json", request=json.dumps(dict(method="tmp", request=dict(
                    operation="submit_tensor", owner=harness.owner(client), request=request,
                    operation_id=capability["operation"], pool="cpu", names=[f"tensor-{index}"], specs=[spec]))))
                descriptors.append(dict(native_tmp=dict(capability=capability, index=0,
                    read_only=False, prepared=prepared, spec=spec)))
            if prepared:
                await native_call(client, "prepare_workspace_grants",
                    capabilities=json.dumps([item["native_tmp"]["capability"] for item in descriptors]),
                    ordinal=0, host=True, stream=0)
            elif attach:
                for descriptor in descriptors:
                    capability = descriptor["native_tmp"]["capability"]
                    grant = await native_call(client,
                        "attach_owned_grant", capability_json=json.dumps(capability),
                        ordinal=0, host=True, read_only=False)
                    session.index.insert(json.dumps(capability), grant)
        asyncio.run(prepare())
        yield session, client, descriptors


def meta(operation=1, *, prepared=False):
    return {'native_tmp': {'capability': {'owner': {'epoch': 1, 'id': 2},
        'request': 3, 'operation': operation,
        'participant': {'rank': 0, 'component': 0}},
        'index': 0, 'read_only': True, 'prepared': prepared,
        'spec': {'dtype': 'float32', 'shape': [1]}}}


def test_session_prepares_each_capability_once():
    import omni_flow_data_flow_v2_native as native
    with real_session(attach=False) as (session, client, descriptors):
        values = [descriptors[0], {'nested': tuple(descriptors)}]
        values.append(values)
        asyncio.run(run_async(session.prepare_steps(values), native))
        assert len(session.index) == 2
        assert session._grant(descriptors[0])[0].closed is False
        asyncio.run(native_call(session.finish(), 'wait'))


def test_numerical_resolution_rejects_unprepared_io():
    with real_session(count=1) as (owner, client, descriptors):
        session = NativeTensorSession(client, 'cpu')
        with pytest.raises(ValueError, match='prepared asynchronously'):
            session._grant(descriptors[0])
        assert len(session.index) == 0
        asyncio.run(native_call(owner.finish(), 'wait'))


def test_failed_fence_keeps_ownership_and_drains_other_grants():
    import omni_flow_data_flow_v2_native as native
    with real_session() as (session, _, descriptors):
        failed, healthy = tuple(session.grants.values())
        escaped = session.resolve(descriptors[0])
        receipt = session.finish()
        with pytest.raises(native.NativeRpcUnconfirmed):
            asyncio.run(native_call(receipt, "wait"))
        assert healthy.closed and not failed.closed
        assert failed.live_views == 1
        assert not session.grants  # Ownership moved to the original native receipt.
        del escaped
        # Observation is idempotent; it does not retry an unknown physical fence.
        with pytest.raises(native.NativeRpcUnconfirmed):
            asyncio.run(native_call(receipt, "wait"))


def test_prepared_claim_is_local_and_finishes_only_after_fence(monkeypatch):
    with real_session(prepared=True, count=1) as (session, client, descriptors):
        descriptor = descriptors[0]
        import omni_flow_data_flow_v2_native as native
        asyncio.run(run_async(session.prepare_steps(descriptors), native))
        assert len(session.index) == 0  # Stream-local claim still deferred.
        original = session._grant(descriptor)[0]
        receipt = session.finish(value="finished")
        assert asyncio.run(native_call(receipt, "wait")) == "finished"
        assert not session.grants and session.index.claim_count == 0
        capability = descriptor["native_tmp"]["capability"]
        # A new activation can claim only after the original physical join.
        next_claim = client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
        next_claim.finish()
        asyncio.run(native_call(client, "finish_workspace_grants", capabilities=json.dumps([capability])))
        assert original.closed


def test_tensor_resolution_scope_unwinds_on_failure():
    session = NativeTensorSession(SimpleNamespace(), 'cpu', prepared_only=True)
    session.resolve = lambda value: 'resolved'
    with pytest.raises(ValueError):
        with session.activate():
            assert resolve_tensor(meta()) == 'resolved'
            raise ValueError('model failure')
    with pytest.raises(RuntimeError, match='active endpoint'):
        resolve_tensor(meta())


def test_async_finish_scatters_composite_output_before_releasing_grants():
    import torch
    with real_session() as (session, _, descriptors):
        output = torch.arange(4, dtype=torch.float32)
        grants = tuple(session.grants.values())
        session.output_segments = [(output, descriptors)]
        session._flush_outputs()
        # Inspect real MM views before completion, then drop all aliases.
        parts = [session.resolve(item) for item in descriptors]
        torch.testing.assert_close(torch.cat(parts).view(torch.float32), output)
        parts.clear()
        receipt = session.finish()
        asyncio.run(native_call(receipt, "wait"))
        assert not session.output_segments and all(grant.closed for grant in grants)


def test_scatter_failure_still_drains_owned_grants():
    import torch
    with real_session() as (session, _, _):
        grants = tuple(session.grants.values())
        session.output_segments = [(torch.ones(2), ['invalid'])]
        def fail(_):
            raise ValueError('invalid output segment')
        session.resolve = fail
        receipt = session.finish()
        with pytest.raises(BaseExceptionGroup, match='did not drain') as failure:
            asyncio.run(native_call(receipt, "wait"))
        assert isinstance(failure.value.exceptions[0], ValueError)
        assert not session.output_segments and not session.grants
        assert all(grant.closed for grant in grants)


def test_prepared_session_rejects_missing_preparation_before_any_io():
    import omni_flow_data_flow_v2_native as native
    with real_session(attach=False, count=1) as (_, client, descriptors):
        session = NativeTensorSession(client, 'cpu', prepared_only=True)
        with pytest.raises(ValueError, match='request-prepared'):
            session._grant(descriptors[0])
        with pytest.raises(ValueError, match='request-prepared'):
            asyncio.run(run_async(session.prepare_steps(descriptors), native))
        assert session.grants == {}


@pytest.mark.parametrize('parameters', [
    {},
    {'prepared_workspace': object()},
    {'prepared_workspace': object(), 'native_kv_retained': True,
     'native_kv_capabilities': [{'request': 1}]},
])
def test_resident_runtime_rejects_unprepared_forward_before_dispatch(parameters):
    from omni_flow.compute_flow.llm.backends.sglang.resident_runtime import ResidentRuntime
    runtime = object.__new__(ResidentRuntime)
    runtime._loaded = True
    import asyncio
    with pytest.raises(ValueError, match='request-prepared workspace'):
        asyncio.run(runtime.forward_async(input_ids=None, slot_ids=None,
            seq_lens=[], extend_prefix_lens=[], extend_seq_lens=[],
            req_pool_indices=[], **parameters))

@pytest.mark.parametrize('failure_stage', ['live_view', 'typed_unknown'])
def test_native_finish_preserves_unknown_claim_ownership(failure_stage):
    import omni_flow_data_flow_v2_native as native
    with real_session(prepared=True) as (session, client, descriptors):
        for descriptor in descriptors:
            session._grant(descriptor)
        escaped = session.resolve(descriptors[0]) if failure_stage == 'live_view' else None
        original_grants = dict(session.grants)
        assert session.index.claim_count == len(original_grants)
        primary = native.NativeRpcUnconfirmed('original remote completion unknown') if failure_stage == 'typed_unknown' else None
        if failure_stage in ('live_view', 'typed_unknown'):
            receipt = session.finish(primary=primary)
            with pytest.raises(native.NativeRpcUnconfirmed):
                asyncio.run(native_call(receipt, "wait"))
            assert not session.grants and session.index.claim_count == 0
            # Failure never reopens the original prepared grant for reuse.
            capability = descriptors[0]['native_tmp']['capability']
            with pytest.raises(native.NativeBusy):
                client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
            if failure_stage == 'live_view':
                # A healthy sibling completes even though the first is sealed.
                sibling = descriptors[1]['native_tmp']['capability']
                claim = client.claim_workspace_grant(json.dumps(sibling), 0, True, 0)
                claim.finish()
        del escaped


def test_tensor_index_completion_is_single_use_and_snapshot_is_read_only():
    with real_session(count=1) as (session, _, descriptors):
        with pytest.raises(TypeError):
            session.grants['foreign'] = object()
        receipt = session.finish()
        asyncio.run(native_call(receipt, 'wait'))
        with pytest.raises(ValueError, match='submitted completion'):
            session._grant(descriptors[0])
        with pytest.raises(ValueError, match='submitted completion'):
            session.finish()


def test_abandoned_tensor_index_seals_original_prepared_claim():
    import omni_flow_data_flow_v2_native as native
    with real_session(prepared=True, count=1) as (session, client, descriptors):
        session._grant(descriptors[0])
        # Dropping local bookkeeping cannot stand in for the missing fence.
        session.index = native.NativeTensorIndex()
        capability = descriptors[0]['native_tmp']['capability']
        with pytest.raises(native.NativeBusy):
            client.claim_workspace_grant(json.dumps(capability), 0, True, 0)
