"""Execution-domain fixture retains borrowed bytes and owners until dispatch."""
import ctypes as c
import json
import os

import pytest
import native_callable_service as service


@pytest.mark.parametrize("discard", [False, True])
def test_queued_callback_owns_input_until_run_or_discard(discard):
    observed, replies, queued = [], [], []
    owner = service.CallableService(lambda value: observed.append(value) or value)
    context = id(owner)

    @service.Dispatch
    def enqueue(_, job):
        queued.append(job)
        return 0

    @service.Reply
    def reply(_, status, value):
        replies.append((status, c.string_at(value.data, value.length)))

    domain = service.DomainV2(2, c.sizeof(service.DomainV2), os.getpid(),
                             None, service._retain, service._release, enqueue)
    payload = b'{"value": 7}'
    borrowed = c.create_string_buffer(payload)
    owner.table.domain.submit(context, c.byref(domain),
        service.Bytes(c.cast(borrowed, c.c_void_p), len(payload)), reply, None)
    assert not observed and not replies
    assert len(queued) == 1 and owner.references == 2
    borrowed.value = b'x' * len(payload)
    owner.close()
    assert owner.references == 1 and context in service._owners
    job = queued.pop()
    (job.discard if discard else job.run)(job.context)
    assert owner.references == 0 and context not in service._owners
    assert job.context not in service._jobs
    assert len(replies) == 1
    if discard:
        assert observed == []
        assert replies == [(1, b'business domain rejected fixture callback')]
    else:
        assert observed == [{"value": 7}]
        assert replies[0][0] == 0
        assert json.loads(replies[0][1]) == {"value": 7}
