from __future__ import annotations

from pathlib import Path

import torch

from omni_flow.examples.minimax_h3_pipeline.role_impl.minimax_h3.condition_cache import (
    H3CachedCondition,
    H3CachedReference,
    H3ConditionCache,
    H3ReferenceCache,
    condition_cache_key,
    condition_cache_keys,
    reference_cache_key,
)


def _condition(value: float, *, rows: int = 1) -> H3CachedCondition:
    return H3CachedCondition(
        text_embeddings=torch.full((rows, 2), value),
        text_tags=torch.full((rows,), int(value), dtype=torch.long),
        video_rows=torch.empty(0, 96),
        audio_rows=torch.empty(0, 32),
        metadata={"value": value},
    )


def test_condition_cache_key_is_content_addressed_and_order_sensitive(
    tmp_path: Path,
) -> None:
    image = tmp_path / "image.png"
    audio = tmp_path / "audio.wav"
    image.write_bytes(b"image-v1")
    audio.write_bytes(b"audio-v1")
    refs = (
        {"type": "image", "uri": str(image)},
        {"type": "audio", "uri": audio.as_uri()},
    )
    key = condition_cache_key(variant="ref2va", prompt="prompt", references=refs)
    assert key is not None
    assert key == condition_cache_key(
        variant="ref2va", prompt="prompt", references=refs
    )
    assert key != condition_cache_key(
        variant="ref2va", prompt="different", references=refs
    )
    full_key, media_key = condition_cache_keys(
        variant="ref2va", prompt="prompt", references=refs
    )
    assert full_key == key
    assert media_key == reference_cache_key(variant="ref2va", references=refs)
    assert (
        media_key
        == condition_cache_keys(variant="ref2va", prompt="different", references=refs)[
            1
        ]
    )
    assert key != condition_cache_key(
        variant="ref2va", prompt="prompt", references=tuple(reversed(refs))
    )

    image.write_bytes(b"image-v2")
    assert key != condition_cache_key(
        variant="ref2va", prompt="prompt", references=refs
    )


def test_condition_cache_bypasses_remote_or_untyped_references() -> None:
    assert (
        condition_cache_key(
            variant="ref2va",
            prompt="prompt",
            references=({"type": "image", "uri": "https://example.test/a.png"},),
        )
        is None
    )
    assert (
        condition_cache_key(
            variant="ref2va",
            prompt="prompt",
            references=({"type": "depth", "uri": "/tmp/a.bin"},),
        )
        is None
    )


def test_condition_cache_obeys_lru_entry_budget() -> None:
    cache = H3ConditionCache(max_entries=2, max_bytes=1 << 20)
    first = _condition(1)
    second = _condition(2)
    third = _condition(3)
    assert cache.put("first", first)
    assert cache.put("second", second)
    assert cache.get("first") is first
    assert cache.put("third", third)
    assert cache.get("second") is None
    assert cache.get("first") is first
    assert cache.get("third") is third
    assert cache.resident_bytes == first.nbytes + third.nbytes


def test_condition_cache_obeys_byte_budget_and_rejects_oversized_entry() -> None:
    small = _condition(1, rows=1)
    large = _condition(2, rows=8)
    cache = H3ConditionCache(max_entries=4, max_bytes=small.nbytes)
    assert cache.put("small", small)
    assert not cache.put("large", large)
    assert cache.get("small") is small
    assert cache.resident_bytes == small.nbytes


def test_condition_cache_can_be_disabled() -> None:
    value = _condition(1)
    for cache in (
        H3ConditionCache(max_entries=0, max_bytes=1024),
        H3ConditionCache(max_entries=1, max_bytes=0),
    ):
        assert not cache.put("key", value)
        assert cache.get("key") is None
        assert cache.resident_bytes == 0


def test_reference_cache_reuses_media_across_prompts() -> None:
    value = H3CachedReference(
        video_rows=torch.ones(2, 96),
        audio_rows=torch.ones(4, 32),
        blocks=(
            {
                "kind": "image",
                "latent_t": 1,
                "latent_h": 1,
                "latent_w": 2,
                "audio_t": 2,
            },
        ),
    )
    cache = H3ReferenceCache(max_entries=1, max_bytes=value.nbytes)
    assert cache.put("media", value)
    assert cache.get("media") is value
    assert cache.resident_bytes == value.nbytes
