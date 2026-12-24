"""Actual RustServer Python boundary; mocks prove no MM/physical completion."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import msgspec
import pytest


def control_sender():
    source = next((parent / "sglang/python/sglang/srt/rust_server/server.py"
                   for parent in Path(__file__).resolve().parents
                   if (parent / "sglang/python/sglang/srt/rust_server/server.py").is_file()), None)
    assert source is not None, "RustServer source not found"
    # Execute the actual method without constructing a model or HTTP server.
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RustServer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "push_control_output")
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {"msgspec": msgspec}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["push_control_output"]


@pytest.mark.parametrize("outcome", [True, False, "throw"])
def test_control_result_requires_actual_ring_acceptance(outcome):
    sent = []
    failure = OSError("original egress failure")
    def push(rid, payload):
        sent.append((rid, msgspec.msgpack.decode(payload)))
        if outcome == "throw":
            raise failure
        return outcome
    send = control_sender()
    owner = NS(server=NS(push_control_result=push))
    request, response = NS(rid="original-rid"), {"success": True}
    if outcome is True:
        assert send(owner, request, response) is None
    elif outcome is False:
        with pytest.raises(RuntimeError, match="transport did not accept"):
            send(owner, request, response)
    else:
        with pytest.raises(OSError) as caught:
            send(owner, request, response)
        assert caught.value is failure
    assert sent == [("original-rid", response)]



def test_embedding_framework_replies_do_not_call_python_ring_codec():
    from omni_flow.compute_flow.llm.backends.sglang.async_rpc import AsyncSchedulerRpc
    events = []
    rpc = AsyncSchedulerRpc.__new__(AsyncSchedulerRpc)
    rpc._embedding_numerics = object()
    rpc.scheduler = NS(rust_server=NS(push_control_output=lambda *a: pytest.fail("Python codec called")))
    rpc._native_owner = NS(poll=lambda: events.append(rpc._embedding_numerics))
    rpc.poll()
    assert events == [rpc._embedding_numerics]
