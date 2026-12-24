"""Exercise the published byte-only C ABI; never inspect a Rust object layout."""
import ctypes as c
import queue
import itertools

class Bytes(c.Structure):
    _fields_ = [('data', c.c_void_p), ('length', c.c_size_t)]
Reply = c.CFUNCTYPE(None, c.c_void_p, c.c_uint32, Bytes)
Submit = c.CFUNCTYPE(None, c.c_void_p, Bytes, Reply, c.c_void_p)
class ServiceV2(c.Structure):
    _fields_ = [('version', c.c_uint32), ('size', c.c_uint32), ('pid', c.c_uint32), ('execution', c.c_uint32),
                ('context', c.c_void_p), ('retain', c.c_void_p), ('release', c.c_void_p), ('submit', Submit)]

# The ABI reply may arrive after the observer times out. A module-owned
# trampoline remains callable; the original queue stays pinned until reply.
_pending = {}
_reply_ids = itertools.count(1)

@Reply
def _reply(context, status, value):
    replies, index = _pending.pop(context)
    replies.put((index, status, c.string_at(value.data, value.length)))


def calls(capsule, requests, *, timeout=30):
    get = c.pythonapi.PyCapsule_GetPointer
    get.argtypes = [c.py_object, c.c_char_p]
    get.restype = c.c_void_p
    table = c.cast(get(capsule, b'omni.python_rust_bridge.native_service.v2'), c.POINTER(ServiceV2)).contents
    # ServiceV2 is a stable prefix; framed/domain capabilities append a tail.
    # This byte-only probe reads only that prefix, as an older consumer does.
    assert table.version == 2 and table.size >= c.sizeof(ServiceV2)
    replies = queue.Queue()
    for index, request in enumerate(requests):
        token = next(_reply_ids)
        _pending[token] = (replies, index)
        body = c.create_string_buffer(request)
        table.submit(table.context, Bytes(c.cast(body, c.c_void_p), len(request)), _reply, token)
    result = [None] * len(requests)
    for _ in requests:
        index, status, value = replies.get(timeout=timeout)
        assert status == 0, value
        result[index] = value
    return result


def submit(capsule, request):
    """Submit through the real ABI and expose its reply queue without waiting."""
    get = c.pythonapi.PyCapsule_GetPointer
    get.argtypes = [c.py_object, c.c_char_p]
    get.restype = c.c_void_p
    table = c.cast(get(capsule, b'omni.python_rust_bridge.native_service.v2'), c.POINTER(ServiceV2)).contents
    # ServiceV2 is a stable prefix; framed/domain capabilities append a tail.
    # This byte-only probe reads only that prefix, as an older consumer does.
    assert table.version == 2 and table.size >= c.sizeof(ServiceV2)
    replies = queue.Queue()
    # Keep the exported provider alive even if an observer drops its queue.
    # The existing module-owned trampoline releases this pin after the reply.
    replies.service = capsule
    token = next(_reply_ids)
    _pending[token] = (replies, 0)
    body = c.create_string_buffer(request)
    table.submit(table.context, Bytes(c.cast(body, c.c_void_p), len(request)), _reply, token)
    return replies
