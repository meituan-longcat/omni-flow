from __future__ import annotations

import pytest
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


@pytest.mark.parametrize("total", [1, 8, 9, 24, 25, 26, 50, 53, 274])
@pytest.mark.parametrize("incoming", [1, 4, 31, 300])
def test_aligned_chunker_preserves_frames_and_decoder_boundaries(total, incoming):
    codes = _codes(0, total)
    chunker = CodecFrameChunker(25, 8, align_initial_chunk_to_grid=True)
    chunks = []
    for start in range(0, total, incoming):
        chunks.extend(chunker.push(codes[start : start + incoming]))
    chunks.extend(chunker.push(final=True))

    torch.testing.assert_close(torch.cat([chunk.codes for chunk in chunks]), codes)
    assert chunks[-1].is_final
    assert sum(chunk.is_final for chunk in chunks) == 1
    assert len(chunks[0].codes) == min(8, total)
    end = 0
    for index, chunk in enumerate(chunks):
        end += len(chunk.codes)
        if 0 < index < len(chunks) - 1:
            assert end % 25 == 0
    assert chunker.pending_frames == 0


def test_aligned_chunker_releases_first_chunk_on_ninth_frame():
    chunker = CodecFrameChunker(25, 8, align_initial_chunk_to_grid=True)
    assert chunker.push(_codes(0, 8)) == []
    first = chunker.push(_codes(8, 1))
    assert len(first) == 1
    assert len(first[0].codes) == 8
    assert not first[0].is_final


@pytest.mark.parametrize("total", [1, 8, 9, 25, 50, 53, 274])
def test_delivery_cadence_reduces_first_chunk_wait_without_changing_decoder_input(total):
    def deliver(interval):
        chunker = CodecFrameChunker(25, 8, align_initial_chunk_to_grid=True)
        outputs, first_at, consumed = [], None, 0
        for end in sorted(set([*range(1, total + 1, interval), total])):
            chunks = chunker.push(_codes(consumed, end - consumed), final=end == total)
            if chunks and first_at is None:
                first_at = end
            outputs.extend((chunk.codes.tolist(), chunk.is_final) for chunk in chunks)
            consumed = end
        return outputs, first_at

    before, before_first = deliver(24)
    after, after_first = deliver(5)
    assert after == before
    assert after_first == min(total, 11)
    assert before_first == min(total, 25)


@pytest.mark.parametrize("initial", [0, 25, 30])
def test_alignment_preserves_full_size_first_chunks(initial):
    chunker = CodecFrameChunker(25, initial, align_initial_chunk_to_grid=True)
    chunks = chunker.push(_codes(0, 53), final=True)
    assert [len(chunk.codes) for chunk in chunks] == [25, 25, 3]
    assert [chunk.is_final for chunk in chunks] == [False, False, True]


def test_alignment_finishes_with_input_and_handles_empty_completion():
    chunker = CodecFrameChunker(25, 8, align_initial_chunk_to_grid=True)
    assert chunker.push(final=True) == []
    chunks = chunker.push(_codes(0, 25), final=True)
    assert [len(chunk.codes) for chunk in chunks] == [8, 17]
    assert [chunk.is_final for chunk in chunks] == [False, True]
    assert chunker.pending_frames == 0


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


def test_aligned_notification_cadence_avoids_periodic_long_audio_gap():
    def releases(interval):
        chunker = CodecFrameChunker(25, 8, align_initial_chunk_to_grid=True)
        result, consumed = [], 0
        for end in range(1, 326, interval):
            result.extend(end for _ in chunker.push(_codes(consumed, end - consumed)))
            consumed = end
        return result

    unaligned = releases(8)
    aligned = releases(5)
    assert max(b - a for a, b in zip(unaligned, unaligned[1:])) == 32
    assert max(b - a for a, b in zip(aligned, aligned[1:])) == 25
