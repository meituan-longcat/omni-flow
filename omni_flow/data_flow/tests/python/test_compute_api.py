"""DTO/business adapter contracts. Publication fence tests live in
native sequence_io_state tests, test_sequence_release_lifecycle and real history CI.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from omni_flow.data_flow.client.protocol.sequence import (
    PrepareRequest,
    PreparedSequence,
    PublishRequest,
    SequenceIO,
    sequence_io,
)


class Provider:
    def __init__(self):
        import omni_flow_data_flow_v2_native as native
        self.state = native.NativeSequenceProviderState()
        self.registry = native.NativePublicationRegistry()
        self.prepares = []
        self.publications = []
        self.completions = []
        self.releases = []

    def native_lifecycle_binding(self):
        return self.state, self.registry, None

    async def prepare_async(self, request):
        return self.prepare(request)

    def prepare(self, request):
        self.prepares.append(request)
        return PreparedSequence(
            "lease",
            3,
            5,
            history_hit_len=5,
            kv_hit_len=4,
            input_ids=(1, 2, 3, 4, 5),
            hash_ids=() if request.history else (1, 2, 3, 4, 5),
            hash_tail=(1, 2, 3, 4, 5)[5 // request.page_size * request.page_size:],
        )

    def publish(self, request):
        raise NotImplementedError("publication tests use real native receipts")


@pytest.mark.parametrize(
    "history,kv", [(True, True), (True, False), (False, True), (False, False)]
)
def test_capabilities_are_independent(history, kv):
    request = PrepareRequest(
        "session",
        "request",
        history=history,
        kv=kv,
        input_ids=() if history else (10, 20),
    )
    assert request.history is history
    assert request.kv is kv


@pytest.mark.asyncio
async def test_pd_session_only_resolves_both_boundaries_in_one_prepare():
    provider = Provider()
    result = await SequenceIO(provider).prepare_async(
        PrepareRequest("session", "decode", history_output_len=None)
    )
    assert len(provider.prepares) == 1
    assert provider.prepares[0].history_input_len is None
    assert (result.history_hit_len, result.kv_hit_len) == (5, 4)


def test_history_free_session_only_cannot_reconstruct_model_inputs():
    with pytest.raises(ValueError, match="real input IDs"):
        PrepareRequest("session", "decode", history=False)


@pytest.mark.asyncio
async def test_current_input_staging_does_not_publish_or_copy_before_generate():
    provider = Provider()
    io = SequenceIO(provider)
    rows = {"input_ids": [6, 7]}
    io.stage_input(
        PublishRequest("s", "r", history=rows, history_start=5, lease="input-lease")
    )
    assert provider.publications == []
    await io.prepare_async(PrepareRequest("s", "r", history_input_len=7))
    request = provider.prepares[0]
    assert request.parent_lease == "input-lease"
    assert request.input_tensors is rows
    assert request.input_start == 5
    assert io._state.staged("s", "r") is None
















@pytest.mark.asyncio
async def test_rejected_native_publication_blocks_later_prepare():
    io = SequenceIO(Provider())
    await io.publish_async(PublishRequest("s", "r"))
    with pytest.raises(ValueError, match="native prepared lease"):
        await io.prepare_async(PrepareRequest("s", "next"))


@pytest.mark.asyncio
async def test_missing_native_provider_never_calls_v1_fallback():
    owner = SimpleNamespace(memory_manager=SimpleNamespace())
    with pytest.raises(NotImplementedError, match="sequence provider is not installed"):
        await sequence_io(owner).prepare_async(PrepareRequest("s", "r"))


def test_generation_checked_publication_keeps_history_tail_separate():
    request = PublishRequest(
        "s",
        "r",
        history={"ids": [11, 12]},
        history_start=4,
        page_ids=(123,),
        slots=(7,),
        kv_start=4,
        kv_end=5,
        lease="epoch/lease",
    )
    assert request.history_start + len(request.history["ids"]) == request.kv_end + 1
    with pytest.raises(ValueError, match="pages/slots"):
        replace(request, slots=())






@pytest.mark.asyncio
async def test_custom_provider_requires_explicit_async_io():
    import asyncio
    from threading import get_ident
    loop_thread = get_ident()
    threads = []

    class SyncOnly(Provider):
        prepare_async = None
        def prepare(self, request):
            raise AssertionError("synchronous MM must not run")

    with pytest.raises((AttributeError, TypeError)):
        await SequenceIO(SyncOnly()).prepare_async(PrepareRequest("s", "r"))

    class Custom(Provider):
        async def prepare_async(self, request):
            threads.append(get_ident())
            await asyncio.sleep(0)
            return PreparedSequence("lease", 3, 5)

    io = SequenceIO(Custom())
    results = await asyncio.gather(*(io.prepare_async(PrepareRequest(str(i), "r")) for i in range(32)))
    assert len(results) == 32
    assert threads == [loop_thread] * 32


@pytest.mark.asyncio
async def test_async_page_list_rollback_attempts_every_lease_and_preserves_primary():
    from omni_flow.data_flow.client.protocol.sequence import (
        SequenceIO, MatchAllocManyRequest, PageListIntent, PreparedSequence,
    )
    calls = []
    class Lease:
        def __init__(self, label):
            self.label = label
        async def close_async(self):
            calls.append(self.label)
            if self.label == "second":
                raise RuntimeError("close unknown")
    class BatchProvider(Provider):
        async def prepare_async(self, request):
            label = request.metadata["label"]
            if label == "third":
                raise ValueError("allocation failed")
            return PreparedSequence(Lease(label), 1, 0)
    request = MatchAllocManyRequest("s", "r", tuple(
        PageListIntent(label, "kv", 1, object(), {"label": label})
        for label in ("first", "second", "third")))
    with pytest.raises(ExceptionGroup, match="page-list preparation and cleanup failed") as caught:
        await SequenceIO(BatchProvider()).match_alloc_many_async(request)
    assert calls == ["second", "first"]
    primary, cleanup = caught.value.exceptions
    assert type(primary) is ValueError and str(primary) == "allocation failed"
    assert type(cleanup) is RuntimeError and str(cleanup) == "close unknown"
