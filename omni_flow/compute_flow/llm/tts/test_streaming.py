from __future__ import annotations

import torch

from omni_flow.compute_flow.llm.tts.segmentation import split_tts_text
from omni_flow.compute_flow.llm.tts.streaming import CodecFrameChunker


def _codes(start: int, count: int) -> torch.Tensor:
    values = torch.arange(start, start + count)
    return torch.stack((values, values + 100), dim=1)


def test_codec_chunker_uses_one_small_initial_chunk_then_steady_chunks() -> None:
    chunker = CodecFrameChunker(5, 2)

    assert chunker.push(_codes(0, 2)) == []
    first = chunker.push(_codes(2, 1))
    assert first[0].codes[:, 0].tolist() == [0, 1]
    assert not first[0].is_final
    assert chunker.push(_codes(3, 4)) == []
    second = chunker.push(_codes(7, 1))
    assert second[0].codes[:, 0].tolist() == [2, 3, 4, 5, 6]
    assert not second[0].is_final
    final = chunker.push(final=True)
    assert final[0].codes[:, 0].tolist() == [7]
    assert final[0].is_final


def test_codec_chunker_marks_an_exact_last_chunk_final() -> None:
    chunker = CodecFrameChunker(3)
    assert chunker.push(_codes(0, 3)) == []
    final = chunker.push(final=True)
    assert len(final) == 1
    assert final[0].codes.shape == (3, 2)
    assert final[0].is_final


def test_long_text_segmentation_preserves_punctuation_and_hard_caps() -> None:
    assert split_tts_text("第一句。第二句！", granularity="sentence") == [
        "第一句。",
        "第二句！",
    ]
    assert split_tts_text("one clause, two clauses; final.", granularity="clause") == [
        "one clause,",
        "two clauses;",
        "final.",
    ]
    parts = split_tts_text("abcdefghij", max_segment_chars=4)
    assert parts == ["abcd", "efgh", "ij"]
