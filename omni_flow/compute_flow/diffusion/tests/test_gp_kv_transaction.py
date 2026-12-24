from __future__ import annotations

import asyncio

from omni_flow.compute_flow.diffusion.tests.test_sequence_provider import SequenceProviderDouble, NativeScopeDouble

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from omni_flow.data_flow.client.allocation import (
    PageSlotAssignment,
)

from ..artifacts import (
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    Ownership,
    PagedKVAccess,
    TensorHandle,
)
from ..attention.layout import (
    AttentionLayout,
    AttentionLayoutError,
    AttentionSegment,
    WithinSegmentVisibility,
    block_causal_layout,
)
from ..cache.global_param import (
    GlobalParamBindingError,
    GlobalParamKVBinding,
    KVAllocationRequest,
    KVAllocationState,
    KVBindingAlias,
    KVPrefixScope,
)
from ..cache.prefix import (
    KVLayoutSpec,
    PrefixBindingError,
    PrefixResolutionMode,
    derive_prefix_page_chain,
)
from ..cache.transaction import (
    CanonicalForwardProof,
    HistoryAppendPlan,
    KVCommitAborted,
    KVCommitCompletionUnknown,
    KVCommitError,
    KVCommitState,
    KVCommitTransaction,
    KVPublicationPlan,
    RankForwardFence,
)
from ..contracts import token_ids_digest
from ..identity import stable_digest
from ..runtime.abort import AbortReason, RequestAbortToken
from .test_contracts_config import _prefix, _request


def _layout(*, historical: bool = True) -> KVLayoutSpec:
    attention = block_causal_layout(
        condition_tokens=2, history_tokens=4, current_tokens=3
    )
    return KVLayoutSpec(
        "test.kv",
        "kv_cache",
        stable_digest("test", "component"),
        stable_digest("test", "local-layout"),
        attention.digest,
        "float16",
        "float16",
        4,
        2,
        4,
        8,
        "float16",
        "clean-forward/v1",
        ("key", "value"),
        historical_kv_timestep_invariant=historical,
    )


def _chain(layout: KVLayoutSpec):
    tokens = tuple(range(6))
    prefix = replace(
        _prefix(),
        prefix_length=len(tokens),
        prefix_token_ids_digest=token_ids_digest(tokens),
        semantic_layout_digest=layout.semantic_attention_digest,
        source_layout_digest=layout.local_layout_digest,
        component_identity_digest=layout.component_identity_digest,
        quantization_identity=layout.quantization_identity,
        page_size=layout.page_size,
        commit_rule_version=layout.commit_rule_version,
    )

    def derive(values, page_size):
        assert tuple(values) == tokens
        assert page_size == 4
        return (100, 101)

    return derive_prefix_page_chain(prefix, layout, tokens, derive)


def _pool(layout: KVLayoutSpec) -> TensorHandle:
    return TensorHandle(
        "gp/kv-pool",
        ArtifactSpec(
            "kv_cache",
            ArtifactKind.KV_CACHE,
            (
                64,
                layout.page_size,
                layout.layer_count,
                2,
                layout.kv_heads,
                layout.head_dim,
            ),
            layout.kv_dtype,
            metadata={
                "page_size": layout.page_size,
                "page_capacity": 64,
                "pool_layout_digest": layout.local_layout_digest,
            },
        ),
        "cuda:0",
        ownership=Ownership.BORROWED,
        ready_fence=FenceRef("gp-pool-ready", producer="global-parameter"),
    )


class _Facade(NativeScopeDouble):
    def __init__(self) -> None:
        self.sequence_provider = SequenceProviderDouble(self)
        self.calls: list[tuple[object, ...]] = []
        self.next_private = 16
        self.fail_publish = False
        self.fail_history = False
        self.invalid_assignment = False

    def allocate_pages(
        self,
        name,
        intent,
        *,
        req_id,
        session_id=None,
        blocking=False,
        timeout=None,
    ):
        self.calls.append(("allocate", name, intent, req_id, session_id))
        if self.invalid_assignment:
            return object()
        matched = [1 + index for index in range(len(intent.read_page_ids))]
        if intent.cow_source_page_id is not None:
            matched.append(self.next_private)
            self.next_private += 1
        private = tuple(
            range(self.next_private, self.next_private + intent.private_pages)
        )
        self.next_private += intent.private_pages
        return intent.bind(tuple(matched), private)

    def publish_global_params(
        self,
        name,
        session_id,
        req_id,
        page_ids,
        slots,
        prefix_len,
        end_len,
        retain_session_mapping=True,
    ):
        self.calls.append(
            (
                "publish",
                name,
                tuple(page_ids),
                tuple(slots),
                prefix_len,
                end_len,
            )
        )
        if self.fail_publish:
            raise TimeoutError("publish response lost")
        return True

    def append_to_global_parameters(
        self,
        param_name,
        session_id,
        req_id,
        update_tensor_dict,
        start_idx=None,
        session_metadata=None,
    ):
        self.calls.append(
            (
                "append",
                param_name,
                start_idx,
                tuple(sorted(update_tensor_dict)),
            )
        )
        if self.fail_history:
            raise TimeoutError("append response lost")
        return True

    def release_tmp_cache(self, req_id, session_id):
        self.calls.append(("release", req_id, session_id))
        return True


def _binding(facade: _Facade, layout: KVLayoutSpec | None = None):
    layout = layout or _layout()
    alias = KVBindingAlias("kv_cache", "kv_cache", layout, _pool(layout), 0, 1)
    return GlobalParamKVBinding(facade, (alias,)), layout


def _allocation(binding, layout, *, branch="cond", scope=KVPrefixScope.HISTORY):
    request = _request()
    return asyncio.run(binding.allocate_async(
        "kv_cache",
        KVAllocationRequest(
            request.request_generation,
            request.request_key.session_id,
            branch,
            3,
            1,
            _chain(layout),
            scope,
        ),
    ))


def _proof(allocation):
    components = allocation.binding.layout.component_names
    return CanonicalForwardProof(
        allocation.allocation_id,
        stable_digest("test", "final-clean-latent"),
        (allocation.request.branch_id,),
        (
            RankForwardFence(0, FenceRef("clean-rank-0"), components),
            RankForwardFence(1, FenceRef("clean-rank-1"), components),
        ),
        True,
        True,
    )


def _publication(allocation):
    return KVPublicationPlan(
        (200, 201),
        6,
        9,
        allocation.binding.layout.component_names,
        True,
    )


def _history():
    return HistoryAppendPlan(
        "history_info",
        6,
        3,
        ("input_ids", "input_hash_ids"),
        {"input_ids": [6, 7, 8], "input_hash_ids": [60, 70, 80]},
    )


def test_block_causal_layout_has_full_current_and_no_history_query_leak() -> None:
    layout = block_causal_layout(condition_tokens=2, history_tokens=2, current_tokens=2)
    assert layout.query_tokens == 2
    assert layout.atomic_ranges == ((4, 6),)
    assert all(layout.visible(4, key) for key in range(6))
    assert not layout.visible(2, 4)

    causal = block_causal_layout(
        condition_tokens=0,
        history_tokens=2,
        current_tokens=2,
        current_within=WithinSegmentVisibility.CAUSAL,
    )
    assert causal.visible(2, 2)
    assert not causal.visible(2, 3)
    assert not causal.atomic_ranges


def test_attention_layout_rejects_future_segment_visibility() -> None:
    with pytest.raises(AttentionLayoutError, match="future"):
        AttentionLayout(
            "bad",
            "bad/v1",
            "absolute",
            (
                AttentionSegment(
                    "first",
                    "query",
                    1,
                    True,
                    ("first", "future"),
                    WithinSegmentVisibility.FULL,
                    atomic=True,
                ),
                AttentionSegment(
                    "future",
                    "future",
                    1,
                    False,
                    (),
                    WithinSegmentVisibility.NONE,
                ),
            ),
        )


def test_prefix_identity_validates_tokens_and_explicit_reshard() -> None:
    layout = _layout()
    chain = _chain(layout)
    assert chain.full_page_ids == (100,)
    assert chain.partial_page_id == 101
    assert chain.resolution_mode is PrefixResolutionMode.LOCAL

    with pytest.raises(PrefixBindingError, match="token IDs"):
        derive_prefix_page_chain(
            chain.prefix_ref,
            layout,
            (9, 8, 7, 6, 5, 4),
            lambda values, page_size: (100, 101),
        )
    foreign_digest = stable_digest("test", "foreign-layout")
    foreign_ref = replace(chain.prefix_ref, source_layout_digest=foreign_digest)
    reshard_layout = replace(layout, reshardable_source_layouts=(foreign_digest,))
    resharded = derive_prefix_page_chain(
        foreign_ref,
        reshard_layout,
        tuple(range(6)),
        lambda values, page_size: (100, 101),
    )
    assert resharded.resolution_mode is PrefixResolutionMode.RESHARD


def test_gp_binding_maps_immutable_prefix_cow_and_private_scratch() -> None:
    facade = _Facade()
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)
    assert isinstance(allocation.assignment, PageSlotAssignment)
    assert allocation.read_slots == (1,)
    assert allocation.writable_slots == (16, 17)
    ranges = allocation.view.ranges
    assert tuple(
        (item.logical_start, item.logical_stop, item.page_ids, item.access)
        for item in ranges
    ) == (
        (0, 4, (1,), PagedKVAccess.READ_ONLY),
        (4, 8, (16,), PagedKVAccess.READ_WRITE),
        (8, 9, (17,), PagedKVAccess.READ_WRITE),
    )
    assert binding.state(allocation) is KVAllocationState.ACTIVE
    asyncio.run(binding.release_async(allocation))
    assert binding.state(allocation) is KVAllocationState.RELEASED


def test_gp_binding_cleans_up_invalid_allocation_reply_and_blocks_identity_reuse() -> None:
    facade = _Facade()
    facade.invalid_assignment = True
    binding, layout = _binding(facade)
    with pytest.raises(GlobalParamBindingError, match="invalid PageSlotAssignment"):
        _allocation(binding, layout)
    assert [call[0] for call in facade.calls] == ["allocate", "release"]
    with pytest.raises(GlobalParamBindingError, match="already exists"):
        _allocation(binding, layout)


def test_gp_binding_reserves_deterministic_identity_before_external_allocation() -> None:
    entered = Event()
    resume = Event()

    class BlockingFacade(_Facade):
        def allocate_pages(self, *args, **kwargs):
            entered.set()
            assert resume.wait(timeout=2.0)
            return super().allocate_pages(*args, **kwargs)

    facade = BlockingFacade()
    binding, layout = _binding(facade)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(_allocation, binding, layout)
        assert entered.wait(timeout=2.0)
        with pytest.raises(GlobalParamBindingError, match="already exists"):
            _allocation(binding, layout)
        resume.set()
        allocation = first.result(timeout=2.0)
    assert [call[0] for call in facade.calls] == ["allocate"]
    asyncio.run(binding.release_async(allocation))


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize("failure", [False, True])
def test_allocation_close_claim_prevents_duplicate_io(monkeypatch, committed, failure):
    facade = _Facade()
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)

    async def run():
        entered, resume = asyncio.Event(), asyncio.Event()
        original = binding._io.close_prepared_async
        calls = []

        async def close(prepared):
            calls.append(prepared)
            entered.set()
            await resume.wait()
            if failure:
                raise RuntimeError("close fence unknown")
            await original(prepared)

        monkeypatch.setattr(binding._io, "close_prepared_async", close)
        action = binding.complete_async if committed else binding.release_async
        pending = asyncio.create_task(action(allocation))
        await entered.wait()
        assert binding.state(allocation) is KVAllocationState.RELEASING
        for duplicate in (binding.complete_async, binding.release_async):
            with pytest.raises(GlobalParamBindingError, match="not active"):
                await duplicate(allocation)
        assert calls == [allocation.prepared]
        resume.set()
        if failure:
            with pytest.raises(RuntimeError, match="close fence unknown"):
                await pending
            assert binding.state(allocation) is KVAllocationState.QUARANTINED
        else:
            await pending
            expected = KVAllocationState.COMMITTED if committed else KVAllocationState.RELEASED
            assert binding.state(allocation) is expected
        with pytest.raises(GlobalParamBindingError, match="not active"):
            await action(allocation)

    asyncio.run(run())


def test_cfg_branches_share_only_immutable_pages() -> None:
    facade = _Facade()
    binding, layout = _binding(facade)
    cond = _allocation(binding, layout, branch="cond")
    uncond = _allocation(binding, layout, branch="uncond")
    assert cond.read_slots == uncond.read_slots == (1,)
    assert set(cond.writable_slots).isdisjoint(uncond.writable_slots)
    asyncio.run(binding.release_async(cond))
    asyncio.run(binding.release_async(uncond))


def test_history_prefix_requires_timestep_invariant_capability() -> None:
    facade = _Facade()
    binding, layout = _binding(facade, _layout(historical=False))
    with pytest.raises(GlobalParamBindingError, match="timestep-invariant"):
        _allocation(binding, layout)
    assert not facade.calls


def test_clean_forward_publish_history_release_order_and_receipt() -> None:
    facade = _Facade()
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)
    transaction = KVCommitTransaction(
        binding, allocation, commit_generation=2, participating_ranks=(0, 1)
    )
    assert [call[0] for call in facade.calls] == ["allocate"]
    with pytest.raises(KVCommitError, match="canonical"):
        asyncio.run(transaction.commit_async(
            _publication(allocation),
            abort_token=RequestAbortToken(allocation.request.request_generation),
            history=_history(),
        ))
    with pytest.raises(KVCommitError, match="before-forward native authority"):
        transaction.record_canonical_forward(_proof(allocation))
    asyncio.run(transaction.begin_canonical_forward_async(device="cpu")).record_completion()
    transaction.record_canonical_forward(_proof(allocation))
    receipt = asyncio.run(transaction.commit_async(
        _publication(allocation),
        abort_token=RequestAbortToken(allocation.request.request_generation),
        history=_history(),
    ))
    assert [call[0] for call in facade.calls] == [
        "allocate",
        "publish",
        "append",
        "release",
    ]
    assert receipt.commit_generation == 2
    assert receipt.history_end_idx == 9
    assert transaction.state is KVCommitState.COMMITTED
    assert binding.state(allocation) is KVAllocationState.COMMITTED


def test_abort_before_publish_rolls_back_without_publishing() -> None:
    facade = _Facade()
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)
    transaction = KVCommitTransaction(
        binding, allocation, commit_generation=1, participating_ranks=(0, 1)
    )
    asyncio.run(transaction.begin_canonical_forward_async(device="cpu")).record_completion()
    transaction.record_canonical_forward(_proof(allocation))
    token = RequestAbortToken(allocation.request.request_generation)
    token.request_abort(AbortReason.CLIENT, observed_ns=1)
    with pytest.raises(KVCommitAborted):
        asyncio.run(transaction.commit_async(_publication(allocation), abort_token=token))
    assert [call[0] for call in facade.calls] == ["allocate", "release"]
    assert transaction.state is KVCommitState.ROLLED_BACK


@pytest.mark.parametrize("failure", ("publish", "history"))
def test_mutation_failure_quarantines_and_never_physical_rolls_back(failure) -> None:
    facade = _Facade()
    facade.fail_publish = failure == "publish"
    facade.fail_history = failure == "history"
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)
    transaction = KVCommitTransaction(
        binding, allocation, commit_generation=1, participating_ranks=(0, 1)
    )
    asyncio.run(transaction.begin_canonical_forward_async(device="cpu")).record_completion()
    transaction.record_canonical_forward(_proof(allocation))
    with pytest.raises(KVCommitCompletionUnknown):
        asyncio.run(transaction.commit_async(
            _publication(allocation),
            abort_token=RequestAbortToken(allocation.request.request_generation),
            history=_history(),
        ))
    assert transaction.state is KVCommitState.QUARANTINED
    assert binding.state(allocation) is KVAllocationState.QUARANTINED
    assert "release" not in [call[0] for call in facade.calls]


def test_canonical_forward_proof_rejects_cache_dit_skip() -> None:
    facade = _Facade()
    binding, layout = _binding(facade)
    allocation = _allocation(binding, layout)
    proof = _proof(allocation)
    with pytest.raises(KVCommitError, match="bypass"):
        replace(proof, acceleration_bypassed=False)


@pytest.fixture(autouse=True)
def adapter_contract_doubles(monkeypatch):
    from .test_sequence_provider import install_adapter_doubles
    install_adapter_doubles(monkeypatch)
