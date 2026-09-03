from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from omni_flow.examples.personaplex.full_duplex_bench import (
    CATEGORIES,
    Sample,
    score_sample,
    select_samples,
    speech_segments,
    summarize,
)


def write_wav(path: Path, *, seconds: float = 2.0, speech_from: float | None = None) -> None:
    sample_rate = 24_000
    pcm = np.zeros(round(seconds * sample_rate), dtype=np.float32)
    if speech_from is not None:
        start = round(speech_from * sample_rate)
        timeline = np.arange(pcm.size - start, dtype=np.float32) / sample_rate
        pcm[start:] = 0.2 * np.sin(2 * np.pi * 220 * timeline)
    encoded = np.clip(pcm * 32767, -32768, 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as destination:
        destination.setnchannels(1)
        destination.setsampwidth(2)
        destination.setframerate(sample_rate)
        destination.writeframes(encoded.tobytes())


def test_selection_is_category_balanced_and_naturally_sorted(tmp_path: Path) -> None:
    for category in CATEGORIES:
        for sample_id in ("10", "2", "1"):
            write_wav(tmp_path / "v1.0" / category / sample_id / "input.wav")

    selected = select_samples(tmp_path, 7)

    assert [sample.category for sample in selected[:5]] == list(CATEGORIES)
    assert [sample.sample_id for sample in selected[:5]] == ["1"] * 5
    assert [sample.sample_id for sample in selected[5:]] == ["2", "2"]


def test_energy_vad_and_event_latency_are_deterministic(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "turn_taking.json").write_text(
        json.dumps([{"timestamp": [0.8, 1.0]}]), encoding="utf-8"
    )
    output = tmp_path / "output.wav"
    write_wav(output, seconds=2.0, speech_from=1.2)
    sample = Sample(0, "candor_turn_taking", "1", source)

    segments, duration = speech_segments(output)
    result = score_sample(sample, output)

    assert duration == 2.0
    assert len(segments) == 1
    assert 1.18 <= segments[0][0] <= 1.22
    assert result["post_event_turn_over"] == 1.0
    assert 0.18 <= result["response_latency_s"] <= 0.22


def test_summary_keeps_five_task_components(tmp_path: Path) -> None:
    records = []
    for sequence, category in enumerate(CATEGORIES):
        record = {
            "sequence": sequence,
            "category": category,
            "passed": True,
            "turn_over": 0.0,
            "backchannel_frequency_hz": 0.0,
        }
        if category in {"candor_turn_taking", "synthetic_user_interruption"}:
            record["post_event_turn_over"] = 1.0
            record["response_latency_s"] = 0.25
        records.append(record)

    report = summarize(records, elapsed_s=5.0)

    assert report["fdb_v1_audio_timing_score"] == 1.0
    assert report["transport_success_rate"] == 1.0
    assert report["request_throughput_rps"] == 1.0
    assert set(report["category_metrics"]) == set(CATEGORIES)
