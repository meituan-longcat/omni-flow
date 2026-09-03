"""Dependency-free audio container metadata used by clients and roles."""

from __future__ import annotations

import math
from pathlib import Path
import struct


class WavMetadataError(ValueError):
    """Raised when a file is not a supported PCM/IEEE-float RIFF WAV."""


def wav_duration_seconds(path: str | Path) -> float:
    """Return WAV duration without relying on :mod:`wave`'s PCM-only decoder.

    Python's standard ``wave`` module rejects WAVE_FORMAT_IEEE_FLOAT on some
    supported Python versions.  Parse RIFF metadata without decoding samples;
    PCM, IEEE float and their WAVE_FORMAT_EXTENSIBLE representations are
    accepted and malformed/truncated containers fail closed.
    """

    source = Path(path).expanduser().resolve(strict=True)
    format_fields: tuple[int, int, int, int, int, int] | None = None
    data_bytes = 0
    file_size = source.stat().st_size
    with source.open("rb") as stream:
        header = stream.read(12)
        if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
            raise WavMetadataError(f"not a RIFF WAVE file: {source}")
        riff_end = 8 + struct.unpack_from("<I", header, 4)[0]
        if riff_end < 12 or riff_end > file_size:
            raise WavMetadataError(f"truncated RIFF content in {source}")

        offset = 12
        while offset + 8 <= riff_end:
            stream.seek(offset)
            chunk_header = stream.read(8)
            if len(chunk_header) != 8:
                raise WavMetadataError(f"truncated chunk header in {source}")
            chunk_id = chunk_header[:4]
            chunk_size = struct.unpack_from("<I", chunk_header, 4)[0]
            start = offset + 8
            end = start + chunk_size
            padded_end = end + (chunk_size & 1)
            if end > riff_end or padded_end > riff_end or padded_end > file_size:
                raise WavMetadataError(f"truncated {chunk_id!r} chunk in {source}")
            if chunk_id == b"fmt ":
                if chunk_size < 16:
                    raise WavMetadataError(f"short fmt chunk in {source}")
                stream.seek(start)
                fmt = stream.read(min(chunk_size, 40))
                if len(fmt) < 16:
                    raise WavMetadataError(f"truncated fmt chunk in {source}")
                format_fields = struct.unpack_from("<HHIIHH", fmt)
                if format_fields[0] == 0xFFFE:
                    if chunk_size < 40 or len(fmt) < 40:
                        raise WavMetadataError(
                            f"short WAVE_FORMAT_EXTENSIBLE fmt chunk in {source}"
                        )
                    subformat_tag = struct.unpack_from("<H", fmt, 24)[0]
                    format_fields = (subformat_tag, *format_fields[1:])
            elif chunk_id == b"data":
                # Do not read sample payloads.  The RIFF bounds check above
                # proves that the declared extent exists in the file.
                data_bytes += chunk_size
            offset = padded_end
        if offset != riff_end:
            raise WavMetadataError(f"truncated chunk header in {source}")

    if format_fields is None or data_bytes <= 0:
        raise WavMetadataError(f"WAV is missing fmt/data content: {source}")
    format_tag, channels, sample_rate, byte_rate, block_align, bits = format_fields
    if format_tag not in {1, 3}:
        raise WavMetadataError(f"unsupported WAV format tag {format_tag} in {source}")
    if min(channels, sample_rate, byte_rate, block_align) <= 0:
        raise WavMetadataError(f"invalid WAV rate/alignment metadata: {source}")
    if bits <= 0 or bits % 8 or block_align != channels * (bits // 8):
        raise WavMetadataError(f"invalid WAV sample alignment metadata: {source}")
    if byte_rate != sample_rate * block_align:
        raise WavMetadataError(f"invalid WAV byte rate metadata: {source}")
    if data_bytes % block_align:
        raise WavMetadataError(f"WAV data is not frame-aligned: {source}")

    duration = data_bytes / byte_rate
    if not math.isfinite(duration) or duration <= 0:
        raise WavMetadataError(f"invalid WAV duration: {source}")
    return duration


__all__ = ["WavMetadataError", "wav_duration_seconds"]
