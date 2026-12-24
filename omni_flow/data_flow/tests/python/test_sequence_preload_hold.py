import json
from types import SimpleNamespace

import pytest

from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
from omni_flow.data_flow.client.protocol.sequence import MatchAllocManyRequest, PageListIntent


@pytest.fixture
def native_handle(monkeypatch):
    import os
    from pathlib import Path
    import omni_flow_data_flow_v2_native as native
    from omni_flow.data_flow.tests.native_python import test_native_client as harness
    harness.native = native
    harness.daemon_binary = Path(os.environ["OMNI_FLOW_V2_TEST_DAEMON"])
    import socket
    def port():
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            return probe.getsockname()[1]
    monkeypatch.setenv("DFV2_HOLD_TEST_SECRET", "native-hold-test-credential-00000000000000000000")
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    def configure(config):
        config["max_host_bytes"] = 512 << 20
        config["transport"] = dict(kind="mooncake", library=os.environ["OMNI_FLOW_V2_TRANSFER_LIBRARY"],
            host="127.0.0.1", port=port(), protocol="tcp", timeout_ms=5000)
        config["endpoint"] = f"127.0.0.1:{port()}"
        config["remote"] = dict(bind=config["endpoint"], namespace=config["namespace"],
            token_env="DFV2_HOLD_TEST_SECRET", allowed_peers=["127.0.0.1"],
            max_connections=4, handshake_ms=1000, preload_max_metadata_bytes=2 << 20)
    with harness.fixture(configure=configure) as (client, _):
        request = client.begin_request("hold-test", "session")
        yield client
        client.end_request_named("hold-test", "session")


def assert_closed(handle):
    assert json.loads(handle.status_json())["state"] in {"cancelled", "failed", "expired"}


def provider(client):
    def unexpected(*args, **kwargs):
        raise AssertionError("hold must not discover bindings or open a data snapshot")
    return DataFlowV2Sequence(SimpleNamespace(_native_client=client,
        discover_model=unexpected, discover_history=unexpected), {})


def target():
    return dict(role="downstream", endpoint="127.0.0.1:1", parameters=["model:kv"], revision="v1")


@pytest.mark.asyncio
async def test_graph_session_hold_never_opens_data_snapshot(native_handle):
    subject = provider(native_handle)
    held = await subject.hold_session_async(session_id="session", request_id="hold-test",
                                            role="compute", ipc="/tmp/compute")
    assert held is None
    assert subject._host_role == "compute"
    assert subject._handles == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [None, "compute"])
async def test_hold_registers_original_preloads_without_discovery(native_handle, role):
    subject = provider(native_handle)
    held = await subject.hold_session_async(session_id="session", request_id="hold-test",
        role=role, ipc="/tmp/compute" if role else None, preload_targets=[target(), target()])
    handles = subject._handles[("hold-test", "session")]
    assert held is not None and len(handles) == 2
    await subject.release_session_async(held)
    for handle in handles:
        assert_closed(handle)
    # Hold close cannot retire the canonical parent request.
    assert native_handle.resolve_request("hold-test", "session") > 0
    await subject.release_async("hold-test", "session")
    assert subject._handles == {}


@pytest.mark.asyncio
async def test_partial_native_hold_failure_closes_already_submitted_intents(native_handle):
    subject = provider(native_handle)
    invalid = dict(target(), role="")
    with pytest.raises(Exception, match="preload"):
        await subject.hold_session_async(session_id="session", request_id="hold-test",
                                         preload_targets=[target(), invalid])
    handles = subject._handles[("hold-test", "session")]
    assert len(handles) == 1
    assert_closed(handles[0])
    await subject.release_async("hold-test", "session")
    assert subject._handles == {}


@pytest.mark.asyncio
async def test_hold_rejects_partial_subscription_and_never_resurrects_request(native_handle):
    subject = provider(native_handle)
    with pytest.raises(ValueError, match="role and local IPC"):
        await subject.hold_session_async(session_id="session", request_id="hold-test", role="compute")
    with pytest.raises(Exception):
        await subject.hold_session_async(session_id="session", request_id="unknown")
    assert subject._handles == {}


@pytest.mark.asyncio
async def test_native_provider_exposes_common_multi_list_contract():
    subject = provider(lambda **_: pytest.fail("unexpected preload"))
    prepared = []

    async def prepare(request):
        lease = object()
        prepared.append((request, lease))
        return SimpleNamespace(lease=lease, assignment=request.allocation_intent)

    subject.prepare_async = prepare
    subject.match_alloc_async = prepare
    request = MatchAllocManyRequest('s', 'r', (
        PageListIntent('first', 'kv_cache', 4, 'a'),
        PageListIntent('second', 'kv_cache', 4, 'b'),
    ))
    result = await subject.match_alloc_many_async(request)
    assert {name: item.assignment for name, item in result.items()} == {
        'first': 'a', 'second': 'b'}
    assert all(not item.history and item.kv for item, _ in prepared)


@pytest.mark.asyncio
async def test_multi_list_preserves_inherited_prepare_override_without_discovery():
    from omni_flow.data_flow.client.allocation import PageAllocationIntent
    calls = []
    class BusinessProvider(DataFlowV2Sequence):
        async def prepare_async(self, request):
            calls.append(request.binding)
            return SimpleNamespace(assignment=request.allocation_intent)
    subject = BusinessProvider(SimpleNamespace(), {})
    request = MatchAllocManyRequest("s", "r", (
        PageListIntent("a", "first", 2, PageAllocationIntent((), None, 1)),
        PageListIntent("b", "second", 2, PageAllocationIntent((), None, 1)),
    ))
    result = await subject.match_alloc_many_async(request)
    assert tuple(result) == ("a", "b")
    assert calls == ["first", "second"]
