"""Serving profiler controls reuse native RPC and SGLang's request contract."""
import asyncio
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.llm.backends.sglang.engine import SglangEngineAdapter
from omni_flow.compute_flow.llm.backends.sglang.request_bridge import SchedulerBridge


def connect(monkeypatch, profile):
    from omni_flow.compute_flow.llm.backends.sglang import async_rpc
    bridge = object.__new__(SchedulerBridge)
    bridge.scheduler = SimpleNamespace(profiler_manager=SimpleNamespace(_profile=profile))
    engine = SimpleNamespace(tokenizer_manager=None)
    async def exchange(actual, method, **parameters):
        assert actual is engine and method == "control_native_profile"
        return bridge.control_native_profile(**parameters)
    monkeypatch.setattr(async_rpc, "collective_rpc_exchange", exchange)
    return SglangEngineAdapter(engine)


def test_profile_uses_upstream_request_contract(monkeypatch):
    from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
    received = []
    def profile(req):
        assert isinstance(req, ProfileReq)
        received.append(req)
        return SimpleNamespace(success=True)
    adapter = connect(monkeypatch, profile)
    async def scenario():
        await adapter.start_profile(output_dir='/tmp/profile-contract',
            activities=['CPU', 'GPU'], with_stack=False, record_shapes=False,
            profile_prefix='capture', num_steps=8)
        await adapter.stop_profile()
    asyncio.run(scenario())
    request, stopped = received
    assert request.req_type == ProfileReqType.START_PROFILE
    assert stopped.req_type == ProfileReqType.STOP_PROFILE
    assert request.output_dir == '/tmp/profile-contract'
    assert request.activities == ['CPU', 'GPU']
    assert request.with_stack is False and request.record_shapes is False
    assert request.profile_prefix == 'capture' and request.num_steps == 8
    assert isinstance(request.profile_id, str) and request.profile_id


def test_profile_preserves_backend_error(monkeypatch):
    adapter = connect(monkeypatch, lambda _: SimpleNamespace(
        success=False, message='scheduler rejected capture'))
    with pytest.raises(RuntimeError, match='scheduler rejected capture'):
        asyncio.run(adapter.start_profile(activities=['CPU']))
    with pytest.raises(RuntimeError, match='scheduler rejected capture'):
        asyncio.run(adapter.stop_profile())


def test_profile_rejects_invalid_control_without_invoking_scheduler(monkeypatch):
    adapter = connect(monkeypatch, lambda _: pytest.fail('invalid control reached scheduler'))
    with pytest.raises(TypeError):
        asyncio.run(adapter.start_profile(unknown_option=True))


def test_profile_preserves_explicit_identity_and_environment_defaults(monkeypatch):
    received = []
    def profile(req):
        received.append(req)
        return SimpleNamespace(success=True)
    adapter = connect(monkeypatch, profile)
    monkeypatch.setenv("SGLANG_PROFILE_WITH_STACK", "false")
    monkeypatch.setenv("SGLANG_PROFILE_RECORD_SHAPES", "false")
    asyncio.run(adapter.start_profile(profile_id="caller", with_stack=True, record_shapes=True))
    req, = received
    assert req.profile_id == "caller"
    assert req.with_stack is False and req.record_shapes is False
