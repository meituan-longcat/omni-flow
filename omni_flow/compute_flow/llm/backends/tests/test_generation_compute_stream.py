"""Generation preparation binds the stream actually used by numerical scheduling."""
from types import SimpleNamespace as NS

import pytest


@pytest.mark.parametrize("overlap,pp_size", [(False, 1), (True, 1), (False, 2), (True, 2)])
def test_generation_binds_actual_scheduler_compute_stream(monkeypatch, overlap, pp_size):
    import omni_flow_data_flow_v2_native as native
    from omni_flow.compute_flow.llm.backends.sglang import request_bridge, input_preparation
    from sglang.srt import runtime_context
    from sglang.srt.integration import rpc

    scheduler = NS(enable_overlap=overlap, forward_stream=object(), schedule_stream=object())
    cache = NS(tp_group=object(), request_rank=0, params_manager=NS(_native_client=object()))
    closed, captured = [], []
    bridge = NS(rpc=NS(loop=object(), completions=object(), close=lambda: closed.append(True)))
    monkeypatch.setattr(request_bridge, "SchedulerBridge", lambda _: bridge)
    monkeypatch.setattr(request_bridge, "validate_generation_readiness", lambda _: None)
    monkeypatch.setattr(request_bridge, "validate_preparation_contract", lambda _: None)
    monkeypatch.setattr(native, "bind_session_management", lambda *_: (object(), object(), object()))
    monkeypatch.setattr(runtime_context, "get_parallel", lambda: NS(pp_size=pp_size))
    monkeypatch.setattr(rpc, "install_native_rpc_endpoints", lambda *_: None)

    class Captured(Exception):
        pass

    def prepare(*args, **kwargs):
        captured.append(kwargs["compute_stream"])
        raise Captured()

    monkeypatch.setattr(input_preparation, "InputPreparation", prepare)
    with pytest.raises(Captured):
        request_bridge.bind_generation_scheduler(scheduler, cache)
    expected = scheduler.forward_stream if overlap or pp_size > 1 else scheduler.schedule_stream
    assert captured == [expected]
    assert closed == [True]
