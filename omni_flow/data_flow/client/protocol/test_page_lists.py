"""Multi-list sequence admission keeps separate assignments in one lane."""

from types import SimpleNamespace

import pytest

from omni_flow.data_flow.tests.python.test_compute_api import Provider as NativeLifecycle

from omni_flow.data_flow.client.protocol.sequence import (
    MatchAllocManyRequest, PageListIntent, SequenceIO,
    constrain_atomic_prefix,
)


@pytest.mark.asyncio
async def test_match_alloc_many_keeps_independent_page_lists_and_syncs_once():
    calls = []

    class Provider(NativeLifecycle):
        def sync(self, session_id):
            calls.append(("sync", session_id))
            return True

        async def match_alloc_async(self, request):
            calls.append(("match", request.binding, request.allocation_intent))
            return SimpleNamespace(assignment=request.allocation_intent)

        prepare_async = match_alloc_async

    io = SequenceIO(Provider())
    request = MatchAllocManyRequest("session", "request", (
        PageListIntent("cond", "kv", 16, "positive"),
        PageListIntent("uncond", "kv", 16, "negative", {"private": True}),
    ))
    result = await io.match_alloc_many_async(request)

    assert tuple(result) == ("cond", "uncond")
    assert result["cond"].assignment == "positive"
    assert result["uncond"].assignment == "negative"
    assert calls == [
        ("match", "kv", "positive"),
        ("match", "kv", "negative"),
    ]


def test_match_alloc_many_rejects_duplicate_branch_identity():
    with pytest.raises(ValueError, match="unique"):
        MatchAllocManyRequest("s", "r", (
            PageListIntent("cond", "kv", 16, object()),
            PageListIntent("cond", "kv", 16, object()),
        ))


@pytest.mark.asyncio
async def test_match_alloc_many_releases_request_after_later_list_failure():
    calls = []

    class Provider(NativeLifecycle):
        def sync(self, _session_id):
            return True

        async def match_alloc_async(self, request):
            calls.append(("match", request.allocation_intent))
            if request.allocation_intent == "second":
                raise RuntimeError("capacity")
            return SimpleNamespace(assignment="held")

        prepare_async = match_alloc_async

        async def release_async(self, request_id, session_id):
            calls.append(("release", request_id, session_id))

    request = MatchAllocManyRequest("s", "r", (
        PageListIntent("a", "kv", 16, "first"),
        PageListIntent("b", "kv", 16, "second"),
    ))
    with pytest.raises(RuntimeError, match="capacity"):
        await SequenceIO(Provider()).match_alloc_many_async(request)
    assert calls == [("match", "first"), ("match", "second"), ("release", "r", "s")]


def test_atomic_group_rolls_partial_match_back_to_group_start():
    metadata = {"atomic_groups": [{"start": 3, "end": 9}]}
    assert constrain_atomic_prefix(2, metadata) == 2
    assert constrain_atomic_prefix(3, metadata) == 3
    assert constrain_atomic_prefix(7, metadata) == 3
    assert constrain_atomic_prefix(9, metadata) == 9
    with pytest.raises(ValueError, match="ordered"):
        constrain_atomic_prefix(9, {"atomic_groups": [
            {"start": 3, "end": 9}, {"start": 8, "end": 10},
        ]})
