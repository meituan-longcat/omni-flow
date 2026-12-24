from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ..attention.layout import WithinSegmentVisibility, block_causal_layout
from ..attention.reference import (
    ReferenceAttentionError,
    gather_paged_kv,
    materialize_visibility_mask,
    reference_attention,
)
from ..attention.registry import (
    AttentionBackendRegistry,
    AttentionBackendSpec,
    AttentionRegistryError,
)


def test_block_causal_reference_attention_is_full_inside_current_chunk() -> None:
    layout = block_causal_layout(condition_tokens=1, history_tokens=1, current_tokens=2)
    query = torch.zeros((1, 1, 2, 1), dtype=torch.float32)
    key = torch.zeros((1, 1, 4, 1), dtype=torch.float32)
    value = torch.tensor([[[[1.0], [3.0], [5.0], [7.0]]]])
    output = reference_attention(query, key, value, layout)
    torch.testing.assert_close(output, torch.tensor([[[[4.0], [4.0]]]]))
    assert materialize_visibility_mask(layout).tolist() == [
        [True, True, True, True],
        [True, True, True, True],
    ]


def test_current_chunk_can_opt_into_causal_visibility() -> None:
    layout = block_causal_layout(
        condition_tokens=1,
        history_tokens=1,
        current_tokens=2,
        current_within=WithinSegmentVisibility.CAUSAL,
    )
    query = torch.zeros((1, 1, 2, 1))
    key = torch.zeros((1, 1, 4, 1))
    value = torch.tensor([[[[1.0], [3.0], [5.0], [7.0]]]])
    output = reference_attention(query, key, value, layout)
    torch.testing.assert_close(output[0, 0, :, 0], torch.tensor([3.0, 4.0]))


def test_paged_gather_preserves_page_order_and_logical_tail() -> None:
    pool = torch.arange(24).reshape(3, 4, 2)
    gathered = gather_paged_kv(pool, (2, 0), page_size=4, logical_tokens=6)
    expected = torch.cat((pool[2], pool[0]), dim=0)[:6]
    torch.testing.assert_close(gathered, expected)
    with pytest.raises(ReferenceAttentionError, match="outside"):
        gather_paged_kv(pool, (3,), page_size=4, logical_tokens=1)


def test_reference_attention_rejects_layout_shape_mismatch() -> None:
    layout = block_causal_layout(condition_tokens=0, history_tokens=1, current_tokens=2)
    with pytest.raises(ReferenceAttentionError, match="query token"):
        reference_attention(
            torch.zeros((1, 1, 1, 2)),
            torch.zeros((1, 1, 3, 2)),
            torch.zeros((1, 1, 3, 2)),
            layout,
        )


def test_attention_registry_selects_explicit_capabilities_and_fallback() -> None:
    registry = AttentionBackendRegistry()
    reference = AttentionBackendSpec(
        "reference", 0, ("block_causal", "full"), ("float32",), True, True, False
    )
    fused = AttentionBackendSpec(
        "fused", 10, ("full",), ("float16",), False, False, True
    )
    registry.register(reference, reference_attention)
    registry.register(fused, lambda *args, **kwargs: None)
    assert registry.select(layout_id="full", dtype="float16")[0] is fused
    assert (
        registry.select(
            layout_id="block_causal",
            dtype="float32",
            paged_kv=True,
            arbitrary_mask=True,
        )[0]
        is reference
    )
    with pytest.raises(AttentionRegistryError, match="no attention backend"):
        registry.select(layout_id="block_causal", dtype="float16")
