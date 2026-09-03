from __future__ import annotations

import struct

import pytest

from omni_flow.compute_flow.audio_metadata import (
    WavMetadataError,
    wav_duration_seconds,
)


def _wav(*, format_tag: int, frames: int = 8, channels: int = 1) -> bytes:
    sample_rate = 8
    sample_width = 4 if format_tag == 3 else 2
    block_align = channels * sample_width
    data = bytes(frames * block_align)
    fmt = struct.pack(
        "<HHIIHH",
        format_tag,
        channels,
        sample_rate,
        sample_rate * block_align,
        block_align,
        sample_width * 8,
    )
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body) + 4) + b"WAVE" + body


@pytest.mark.parametrize("format_tag", [1, 3])
def test_wav_duration_supports_pcm_and_ieee_float(tmp_path, format_tag):
    path = tmp_path / "audio.wav"
    path.write_bytes(_wav(format_tag=format_tag))
    assert wav_duration_seconds(path) == pytest.approx(1.0)


def test_wav_duration_rejects_unsupported_or_truncated_content(tmp_path):
    unsupported = tmp_path / "unsupported.wav"
    unsupported.write_bytes(_wav(format_tag=6))
    with pytest.raises(WavMetadataError, match="unsupported WAV format"):
        wav_duration_seconds(unsupported)

    truncated = tmp_path / "truncated.wav"
    truncated.write_bytes(_wav(format_tag=1)[:-1])
    with pytest.raises(WavMetadataError, match="truncated"):
        wav_duration_seconds(truncated)


def test_wav_duration_scans_sparse_sample_payload_without_read_bytes(
    tmp_path, monkeypatch
):
    path = tmp_path / "large.wav"
    payload_size = 64 * 1024 * 1024
    fmt = struct.pack("<HHIIHH", 1, 1, 16_000, 32_000, 2, 16)
    riff_size = 4 + 8 + len(fmt) + 8 + payload_size
    with path.open("wb") as stream:
        stream.write(b"RIFF" + struct.pack("<I", riff_size) + b"WAVE")
        stream.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        stream.write(b"data" + struct.pack("<I", payload_size))
        stream.seek(payload_size - 1, 1)
        stream.write(b"\0")

    monkeypatch.setattr(
        type(path),
        "read_bytes",
        lambda _self: (_ for _ in ()).throw(AssertionError("must not read samples")),
    )
    assert wav_duration_seconds(path) == pytest.approx(payload_size / 32_000)


@pytest.mark.parametrize(
    ("field_offset", "value", "message"),
    [
        (28, 1, "byte rate"),
        (32, 1, "sample alignment"),
    ],
)
def test_wav_duration_rejects_inconsistent_rate_and_alignment(
    tmp_path, field_offset, value, message
):
    path = tmp_path / "invalid.wav"
    payload = bytearray(_wav(format_tag=1))
    struct.pack_into("<I" if field_offset == 28 else "<H", payload, field_offset, value)
    path.write_bytes(payload)
    with pytest.raises(WavMetadataError, match=message):
        wav_duration_seconds(path)


def test_wav_duration_rejects_partial_chunk_header_inside_riff(tmp_path):
    path = tmp_path / "trailing-fragment.wav"
    payload = bytearray(_wav(format_tag=1))
    payload.extend(b"x")
    struct.pack_into("<I", payload, 4, len(payload) - 8)
    path.write_bytes(payload)

    with pytest.raises(WavMetadataError, match="truncated chunk header"):
        wav_duration_seconds(path)
