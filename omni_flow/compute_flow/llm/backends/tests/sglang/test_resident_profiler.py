"""Resident ranks must acknowledge and drain the shared profiler session."""
import asyncio
import sys
from unittest.mock import AsyncMock
from types import SimpleNamespace
import pytest
from omni_flow.compute_flow.llm.backends.sglang.resident_runtime import ResidentRuntime


def runtime(monkeypatch, replies):
    from omni_flow.utils.native_runtime import asyncio as bridge
    from omni_flow.compute_flow.llm.backends.sglang import resident_runtime as resident_mod
    # Native framing/rank validation moved to llm_rpc::resident_control_tests
    # and the real multi-process/MM test_native_resident_service.py. This
    # narrow SDK test observes an already validated DTO or original error.
    def result(*args, **kwargs):
        if isinstance(replies[0], BaseException):
            raise replies[0]
        return list(replies)
    call = AsyncMock(side_effect=result)
    monkeypatch.setattr(bridge, "call_native", call)
    monkeypatch.setattr(resident_mod, "call_native", call)
    # This test exercises lifecycle/ACK validation with a mocked native call;
    # do not accidentally depend on whichever extension is installed globally.
    fake_native = SimpleNamespace(
        NativeCompletionPort=object(),
        exchange_resident_control_async=object(),
        shutdown_resident_group_async=object(),
    )
    monkeypatch.setitem(sys.modules, "omni_flow_data_flow_v2_native", fake_native)
    monkeypatch.setattr(resident_mod, "_native", fake_native)
    owner = object.__new__(ResidentRuntime)
    owner._loaded = True
    owner._tp_size = 2
    owner._group = SimpleNamespace(exchange_async=object(), is_alive=lambda: True)
    return owner, call


def test_partial_start_retains_session_for_coordinator_rollback(monkeypatch):
    replies = [RuntimeError("native rank 1: failed")]
    owner, call = runtime(monkeypatch, replies)
    async def scenario():
        with pytest.raises(RuntimeError, match="rank 1"):
            await owner.profiler_control(dict(action="start", session="one"))
        assert owner._profiler_session == "one"
        await owner.profiler_control(dict(action="stop", session="other"))
        assert call.await_count == 1
        replies[:] = [dict(success=True, running=False)] * 2
        result = await owner.profiler_control(dict(action="stop", session="one"))
        assert len(result) == 2 and owner._profiler_session is None
        assert call.call_args.kwargs["group"] is owner._group
        assert call.call_args.kwargs["command"] == "profiler_control"
        assert call.call_args.kwargs["arguments"] == {"body": {"action": "stop", "session": "one"}}
    asyncio.run(scenario())


def test_failed_stop_cannot_clear_owned_capture(monkeypatch):
    replies = [RuntimeError("native rank 0: still running")]
    owner, _ = runtime(monkeypatch, replies)
    owner._profiler_session = "one"
    async def scenario():
        with pytest.raises(RuntimeError, match="rank 0"):
            await owner.profiler_control(dict(action="stop", session="one"))
        assert owner._profiler_session == "one"
        with pytest.raises(RuntimeError, match="previous"):
            await owner.profiler_control(dict(action="start", session="two"))
        replies[:] = [dict(success=True, running=False)] * 2
        await owner.profiler_control(dict(action="stop", session="one"))
        assert owner._profiler_session is None
    asyncio.run(scenario())


def test_missing_rank_ack_fails_closed(monkeypatch):
    owner, _ = runtime(monkeypatch, [RuntimeError("native acknowledgement does not cover every rank")])
    async def scenario():
        with pytest.raises(RuntimeError, match="every rank"):
            await owner.profiler_control(dict(action="start", session="one"))
        assert owner._profiler_session == "one"
    asyncio.run(scenario())


def test_system_callback_preserves_child_process_and_trace_metadata():
    from omni_flow.control_flow.sdk.profiler import _execute_callback
    reply = [{"success":True,"process":{"pid":123},"path":"/trace.json"}]
    backend = SimpleNamespace(profiler_control=AsyncMock(return_value=reply))
    result = asyncio.run(_execute_callback(None,"diffusion",dict(op="external",body=dict(action="stop",session="one")),[backend]))
    assert result["results"] == [reply] and not result["errors"]


def test_unload_preserves_original_group_when_native_drain_is_unknown(monkeypatch):
    owner, call = runtime(monkeypatch, [RuntimeError('original Registry drain Unknown')])
    group = owner._group
    async def scenario():
        with pytest.raises(RuntimeError, match='Unknown'):
            await owner.unload()
        assert owner._group is group and owner._loaded
        assert call.call_args.kwargs == {'group': group}
        assert call.call_args.args[0] is sys.modules['omni_flow_data_flow_v2_native'].shutdown_resident_group_async
    asyncio.run(scenario())


def test_failed_profiler_stop_still_shuts_down_group_and_reraises(monkeypatch):
    replies = [RuntimeError('actual profiler stop failed')]
    owner, call = runtime(monkeypatch, replies)
    def result(*args, **kwargs):
        if kwargs.get('command') == 'profiler_control':
            raise replies[0]
        return None
    call.side_effect = result
    owner._profiler_session = 'live'
    async def scenario():
        with pytest.raises(RuntimeError, match='stop failed'):
            await owner.unload()
        assert owner._profiler_session is None and owner._group is None and not owner._loaded
        assert call.await_count == 2
        assert call.call_args_list[0].kwargs['command'] == 'profiler_control'
        assert call.call_args_list[1].args[0] is sys.modules['omni_flow_data_flow_v2_native'].shutdown_resident_group_async
    asyncio.run(scenario())
