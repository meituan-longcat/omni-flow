import struct
from pathlib import Path

import pytest

from omni_flow.ci.benchmark.fleurs_en_zh import benchmark as fleurs


def _fake_wav(tag: str) -> bytes:
    pcm = tag.encode()
    if len(pcm) % 2:
        pcm += b"\x00"
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, 16000, 32000, 2, 16,
        b"data", len(pcm),
    )
    return header + pcm


@pytest.mark.parametrize('offset,limit', [(0, 16), (45, 12), (95, None), (100, 1), (0, 0)])
def test_only_requested_slice_loads_audio_without_changing_samples(monkeypatch, offset, limit):
    def rows(path):
        locale = path.parent.name
        return [{'filename': f'{locale}-{i}.wav', 'speaker_id': str(i % 11),
                 'normalized_text': f'sentence {i}', 'gender': 'x'} for i in range(65)]
    reads = []
    def audio(path, names):
        reads.append((path, set(names)))
        return {name: _fake_wav(name) for name in names}
    monkeypatch.setattr(fleurs, '_rows', rows)
    monkeypatch.setattr(fleurs, '_audio_members', audio)
    full = list(fleurs.iter_samples(Path('/fixture'), fleurs.DEFAULT_SPLIT, 0, None))
    assert len(full) == 100
    reads.clear()
    actual = list(fleurs.iter_samples(Path('/fixture'), fleurs.DEFAULT_SPLIT, offset, limit))
    stop = None if limit is None else offset + limit
    assert actual == full[offset:stop]
    assert sum(len(names) for _, names in reads) == len(actual)
    assert all(names for _, names in reads)


def test_empty_audio_selection_does_not_open_archive(monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('unneeded archive opened')
    monkeypatch.setattr(fleurs.tarfile, 'open', forbidden)
    assert fleurs._audio_members(Path('/unused'), set()) == {}
