"""Exact RustServer ingress rejection boundary; no MM or transport mock claim.

These CPU boundary tests inject acceptance outcomes. The native SG generation
sender tests separately exercise original bounded ring capacity/disconnect.
"""
import ast
import logging
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def methods():
    source = next(parent / "sglang/python/sglang/srt/rust_server/server.py"
                  for parent in Path(__file__).resolve().parents
                  if (parent / "sglang/python/sglang/srt/rust_server/server.py").is_file())
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RustServer")
    error = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RustIngressReplyUnconfirmed")
    names = {"_push_ingress_error", "_admit", "drain"}
    body = [error, ast.ClassDef(name="Boundary", bases=[], keywords=[], decorator_list=[],
                               body=[node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names])]
    # Future annotations retains production type annotations without importing
    # model, GPU or server startup machinery.
    module = ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + body, type_ignores=[]))
    class DecodeError(Exception):
        def __init__(self):
            self.rid = "original"
            self.reason = "bad field"
    rejected = []
    def decode(header):
        if header == b"malformed":
            raise DecodeError()
        return NS(rid="original")
    namespace = {"logger": logging.getLogger(__name__), "MsgpackDecodeError": DecodeError,
                 "msgpack_decode_explained": decode,
                 "settle_shm_buffers": lambda buffers, admitted: rejected.append((buffers, admitted))}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["Boundary"], namespace["RustIngressReplyUnconfirmed"], rejected


@pytest.mark.parametrize("source", ["malformed", "attach"])
@pytest.mark.parametrize("outcome", [True, False, "throw"])
def test_ingress_rejection_requires_actual_reply_acceptance_after_shm_cleanup(source, outcome):
    Boundary, Unconfirmed, settled = methods()
    failure = OSError("original ring send failed")
    attempts = []
    def send(rid, message):
        attempts.append((rid, message))
        if outcome == "throw":
            raise failure
        return outcome
    boundary = Boundary()
    boundary._max_per_poll = 1
    boundary._scheduler_loop_started = threading.Event()
    boundary._broadcasts_shutdown = False
    boundary.server = NS(push_error=send, recv_requests=lambda limit: [NS(
        header=b"malformed" if source == "malformed" else b"valid", buffers={"segment": object()})])
    def attach(obj, buffers):
        raise ValueError("invalid buffer")
    boundary._attach_buffers = attach
    if outcome is True:
        assert boundary.drain(1) == []
    else:
        with pytest.raises(Unconfirmed) as caught:
            boundary.drain(1)
        if outcome == "throw":
            assert caught.value.__cause__ is failure
    assert len(attempts) == 1 and attempts[0][0] == "original"
    assert len(settled) == 1 and settled[0][1] is False
