from __future__ import annotations

import pytest
import torch

from omni_flow.compute_flow.utils import sglang_custom_mask as registry


def test_shared_custom_mask_registry_replaces_and_dispatches(monkeypatch) -> None:
    monkeypatch.setattr(registry, "_BUILDERS", {})
    calls = []

    def old(*_args):
        calls.append("old")
        return None, None

    def replacement(*_args):
        calls.append("replacement")
        return "mask", "indptr"

    registry.register_sglang_custom_mask("model", old)
    registry.register_sglang_custom_mask("model", replacement)
    assert tuple(name for name, _fn in registry.sglang_custom_mask_builders()) == (
        "model",
    )
    assert registry.dispatch_sglang_custom_mask(None, None, 1, None) == (
        "mask",
        "indptr",
    )
    assert calls == ["replacement"]


def test_shared_registry_dispatches_compact_attention_metadata(monkeypatch) -> None:
    monkeypatch.setattr(registry, "_BUILDERS", {})
    compact = registry.CompactAttentionMask(
        block_ids=torch.tensor([-1, 4, 4], dtype=torch.int64)
    )
    registry.register_sglang_custom_mask("compact", lambda *_args: compact)
    assert registry.dispatch_sglang_custom_mask(None, None, 1, None) is compact


def test_full_extend_attention_marker_materializes_bidirectional_window() -> None:
    compact = registry.CompactAttentionMask(full_attention=True)
    mask, indptr = registry.materialize_compact_attention_mask(
        compact,
        torch.tensor([0, 3]),
        torch.tensor([5]),
        torch.tensor([3]),
    )
    assert mask.reshape(3, 5).all()
    assert indptr.tolist() == [0, 15]


def test_full_attention_marker_rejects_restrictive_metadata() -> None:
    with pytest.raises(
        registry.CustomMaskRegistryError,
        match="cannot carry restrictive",
    ):
        registry.CompactAttentionMask(
            full_attention=True,
            pad_mask=torch.tensor([True, False]),
        )


def test_uniform_compact_segments_promote_to_full_attention() -> None:
    compact = registry.CompactAttentionMask(
        block_ids=torch.tensor([7, 7, 8, 8, 8]),
        noise_block_ids=torch.tensor([2, 2, 5, 5, 5]),
    )
    assert registry.compact_segments_are_full_attention(
        compact, torch.tensor([0, 2, 5])
    )
    restricted = registry.CompactAttentionMask(
        block_ids=torch.tensor([7, 7, 8, 8, 8]),
        noise_block_ids=torch.tensor([2, 3, 5, 5, 5]),
    )
    assert not registry.compact_segments_are_full_attention(
        restricted, torch.tensor([0, 2, 5])
    )
    mixed_global_after_group = registry.CompactAttentionMask(
        block_ids=torch.tensor([7, 7]),
        noise_block_ids=torch.tensor([2, -1]),
    )
    assert not registry.compact_segments_are_full_attention(
        mixed_global_after_group, torch.tensor([0, 2])
    )
