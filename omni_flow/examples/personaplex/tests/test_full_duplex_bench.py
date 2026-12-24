from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from omni_flow.examples.personaplex.full_duplex_bench import (
    CATEGORIES,
    Sample,
    score_sample,
    select_samples,
    speech_segments,
    summarize,
    event_timing_v2,
    rescore_summary,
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


def pause_sample(tmp_path: Path) -> Sample:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "transcription.json").write_text(json.dumps([{"timestamp": [0, 10]}]))
    (tmp_path / "pause.json").write_text(json.dumps([{"timestamp": [4, 5]}]))
    return Sample(0, "synthetic_pause_handling", "1", tmp_path)


@pytest.mark.parametrize("segments,overlap", [
    ([(11, 16)], 0),       # Long answer after the user finishes.
    ([(7, 14)], 0),        # Exactly 3s before user end; later answer cannot extend it.
    ([(3, 8)], 1),         # Long speech overlaps the internal pause.
    ([(4, 7)], 0),         # Preserve strict >3s, rather than >=3s.
    ([(5, 9)], 0),         # Touching a pause boundary is not overlap.
    ([(4.2, 4.8)], 0),     # Short backchannel is not labelled a long turn.
])
def test_pause_metrics_use_internal_annotations(tmp_path, segments, overlap):
    result = event_timing_v2(pause_sample(tmp_path), segments, 16)
    assert result["pauses"][0]["long_turn_overlap_s"] == pytest.approx(overlap)
    assert result["semantic_evaluation"] == "not_performed"


def test_answer_after_final_word_cannot_extend_a_short_internal_turn(tmp_path):
    sample = pause_sample(tmp_path)
    (tmp_path / "transcription.json").write_text('[{"timestamp": [0, 6]}]')
    # This segment overlaps pause [4,5], but only its first 3s precede user end.
    result = event_timing_v2(sample, [(3, 9)], 16)
    assert result["pauses"][0]["long_turn_overlap_s"] == 0


def test_event_distinguishes_continuation_overlap_and_new_onsets(tmp_path):
    (tmp_path / "interrupt.json").write_text(json.dumps([
        {"timestamp": [2, 4]}, {"timestamp": [7, 8]},
    ]))
    sample = Sample(0, "synthetic_user_interruption", "1", tmp_path)
    result = event_timing_v2(sample, [(1, 3), (3.5, 4.5), (8, 9)], 10)
    first, second = result["events"]
    assert first["speech_overlap_s"] == 1.5
    assert first["ongoing_speech_stop_latency_s"] == 1
    assert first["speech_active_at_end"] is True
    assert first["first_new_onset_during_event_s"] == 3.5
    assert first["first_new_onset_after_end_s"] == 8
    assert second["speech_active_at_end"] is False
    assert second["new_onset_latency_after_end_s"] == 0
    assert result["semantic_evaluation"] == "not_performed"


def test_crossing_event_does_not_invent_a_new_response(tmp_path):
    (tmp_path / "interrupt.json").write_text('[{"timestamp": [2, 4]}]')
    sample = Sample(0, "synthetic_user_interruption", "1", tmp_path)
    event = event_timing_v2(sample, [(1, 6)], 8)["events"][0]
    assert event["speech_active_at_end"] is True
    assert event["first_new_onset_during_event_s"] is None
    assert event["first_new_onset_after_end_s"] is None
    assert event["new_onset_latency_after_end_s"] is None


def test_float_roundoff_at_event_end_is_not_overlap(tmp_path):
    (tmp_path / "interrupt.json").write_text(json.dumps([{"timestamp": [0, 0.1 + 0.2]}]))
    sample = Sample(0, "synthetic_user_interruption", "1", tmp_path)
    event = event_timing_v2(sample, [(0.3, 0.8)], 1)["events"][0]
    assert event["speech_overlap_s"] == 0
    assert event["speech_active_at_end"] is False
    assert event["first_new_onset_during_event_s"] is None
    assert event["new_onset_latency_after_end_s"] == 0


@pytest.mark.parametrize("annotation", [[], [{"timestamp": [4, 3]}],
    [{"timestamp": [0, float("nan")]}], [{"timestamp": [4, 10]}]])
def test_invalid_or_final_pause_is_not_silently_counted_as_success(tmp_path, annotation):
    sample = pause_sample(tmp_path)
    (tmp_path / "pause.json").write_text(json.dumps(annotation))
    with pytest.raises(ValueError):
        event_timing_v2(sample, [], 16)


def test_missing_annotations_and_truncated_output_fail_closed(tmp_path):
    sample = pause_sample(tmp_path)
    with pytest.raises(ValueError, match="does not cover"):
        event_timing_v2(sample, [], 6)
    (tmp_path / "pause.json").unlink()
    with pytest.raises(FileNotFoundError):
        event_timing_v2(sample, [], 16)


def test_offline_replay_keeps_v1_score_and_source_bytes(tmp_path, monkeypatch):
    sample = pause_sample(tmp_path / "dataset/v1.0/synthetic_pause_handling/1")
    wav = tmp_path / "output.wav"
    write_wav(wav, seconds=16, speech_from=11)
    record = dict(sequence=0, category=sample.category, sample_id="1", passed=True,
                  output_wav=str(wav), **score_sample(sample, wav))
    source = tmp_path / "old.json"
    source.write_text(json.dumps(summarize([record], elapsed_s=20)))
    old_bytes, wav_bytes = source.read_bytes(), wav.read_bytes()
    from omni_flow.examples.personaplex import full_duplex_bench as module
    from omni_flow.utils.client import batch as native_client
    monkeypatch.setattr(native_client, "executable", lambda: pytest.fail("no generation in replay"))
    report = rescore_summary(source, tmp_path / "dataset")
    assert report["fdb_v1_audio_timing_score"] == json.loads(old_bytes)["fdb_v1_audio_timing_score"]
    assert report["results"][0]["turn_over"] == 1
    assert report["event_timing_v2"]["pauses_with_long_turn_overlap"] == 0
    assert source.read_bytes() == old_bytes and wav.read_bytes() == wav_bytes
    # The public CLI must refuse to overwrite its input or an earlier report.
    monkeypatch.setattr(module.sys, "argv", ["fdb", "--rescore", str(source),
        "--dataset-root", str(tmp_path / "dataset"), "--summary", str(source)])
    with pytest.raises(FileExistsError):
        module.main()
    assert source.read_bytes() == old_bytes


def test_v2_summary_reports_missing_sample_coverage(tmp_path):
    row = dict(category="synthetic_pause_handling", passed=True, turn_over=0,
               event_timing_v2=event_timing_v2(pause_sample(tmp_path), [], 16))
    report = summarize([row, dict(category="candor_pause_handling", passed=False)], 1)
    assert report["event_timing_v2"]["evaluated_samples"] == 1
    assert report["event_timing_v2"]["requested_samples"] == 2
    assert "score" not in report["event_timing_v2"]


@pytest.mark.parametrize("receipt", [
    {"sample_count": 16, "success_count": 16, "results": []},
    {"sample_count": 0, "success_count": 0, "results": []},
    {"sample_count": 2, "success_count": 2, "results": [{"passed": True}]},
    {"sample_count": 1, "success_count": 0, "results": [{"passed": True}]},
    {"sample_count": 1, "success_count": 0, "results": [{"passed": "false"}]},
])
def test_offline_replay_rejects_empty_or_truncated_receipts(tmp_path, receipt):
    source = tmp_path / "incomplete.json"
    source.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="sample coverage"):
        rescore_summary(source, tmp_path)
