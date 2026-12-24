"""Late native replies must outlive an observer timeout without freed callbacks."""
import ctypes as c
import gc
import os
import queue

import pytest
import native_service_probe as probe


def test_reply_after_timeout_retains_original_context():
    submitted = []
    @probe.Submit
    def submit(context, body, reply, reply_context):
        submitted.append((reply, reply_context))
    table = probe.ServiceV2(2, c.sizeof(probe.ServiceV2), os.getpid(), 2, None, None, None, submit)
    new = c.pythonapi.PyCapsule_New
    new.argtypes = [c.c_void_p, c.c_char_p, c.c_void_p]
    new.restype = c.py_object
    capsule = new(c.addressof(table), b'omni.python_rust_bridge.native_service.v2', None)
    with pytest.raises(queue.Empty):
        probe.calls(capsule, [b'original'], timeout=0.01)
    reply, context = submitted.pop()
    replies, index = probe._pending[context]
    gc.collect()
    data = c.create_string_buffer(b'completed')
    reply(context, 0, probe.Bytes(c.cast(data, c.c_void_p), 9))
    assert replies.get_nowait() == (index, 0, b'completed')
    assert context not in probe._pending
