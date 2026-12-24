"""Qwen-specific realtime playback and rollback contracts."""

from __future__ import annotations

import json

import pytest

from omni_flow.examples.qwen3_omni.realtime_playback import QwenPlaybackLedger


def _ledger() -> QwenPlaybackLedger:
    ledger = QwenPlaybackLedger(base_step=100)
    ledger.record_thinker([11, 12, 13, 14, 15], [121, 122, 123, 124, 125])
    return ledger


def test_thinker_batch_steps_preserve_user_prompt_boundary():
    ledger = _ledger()

    assert ledger.user_step == 120
    assert ledger.candidate_step == 125
    assert ledger.rollback_step == 117


def test_played_codec_chunk_rolls_back_to_safe_thinker_token():
    ledger = _ledger()
    checkpoint = ledger.record_audio(
        0,
        pcm_samples=2400,
        sample_rate=24000,
        decoder_metadata=json.dumps(
            [{"alignment_kind": "qwen_talker_text_feedback_v1", "text_token_end": 5}]
        ),
        alignment_lag_tokens=2,
    )

    assert checkpoint["text_token_end"] == 3
    assert checkpoint["thinker_step"] == 123
    assert ledger.acknowledge(0, 2400) == 123
    assert ledger.rollback_step == 123


def test_playback_ack_cannot_select_an_unpublished_cache_step():
    ledger = _ledger()
    ledger.record_audio(
        0,
        pcm_samples=2400,
        sample_rate=24000,
        decoder_metadata={"text_token_end": 4},
        alignment_lag_tokens=1,
    )

    with pytest.raises(ValueError, match="unknown audio chunk"):
        ledger.acknowledge(7, 2400)
    with pytest.raises(ValueError, match="outside generated audio"):
        ledger.acknowledge(0, 2401)


def test_scalar_final_step_does_not_duplicate_streamed_tokens():
    ledger = _ledger()
    ledger.record_thinker(None, 126)

    assert ledger.candidate_step == 126
    assert ledger.thinker_token_steps == [121, 122, 123, 124, 125]


def test_cancelled_generation_is_not_still_playing():
    ledger = _ledger()
    ledger.record_audio(
        0,
        pcm_samples=2400,
        sample_rate=24000,
        decoder_metadata={"text_token_end": 4},
        alignment_lag_tokens=1,
    )

    assert ledger.still_playing

    ledger.cancelled = True

    assert not ledger.still_playing


def test_rollback_token_tracks_acknowledged_prefix_not_latest_generated_eos():
    ledger = QwenPlaybackLedger(base_step=100, base_token_id=151645)
    assert ledger.token_at_step(ledger.rollback_step) == 151645
    ledger.record_thinker([11, 12, 151645], [121, 122, 123])
    assert ledger.rollback_step == 117  # remove the unheard assistant prefix
    assert ledger.token_at_step(ledger.rollback_step) is None
    ledger.record_audio(0, pcm_samples=2400, sample_rate=24000,
                        decoder_metadata={'text_token_end': 2}, alignment_lag_tokens=0)
    ledger.acknowledge(0, 2400)
    assert ledger.rollback_step == 122
    assert ledger.token_at_step(ledger.rollback_step) == 12
    assert ledger.token_at_step(ledger.candidate_step) == 151645
    ledger.record_thinker([12, 151645], [122, 123])
    assert ledger.thinker_token_ids == [11, 12, 151645]


def test_rejected_ack_preserves_native_checkpoint_and_sample_counters():
    ledger = _ledger()
    ledger.record_audio(0, pcm_samples=2400, sample_rate=24000,
                        decoder_metadata='', alignment_lag_tokens=0)
    assert ledger.acknowledge(0, 1200) == ledger.user_message_step
    before = (ledger.played_samples, ledger.played_audio_seq, ledger.rollback_step)
    with pytest.raises(ValueError):
        ledger.acknowledge(0, 2401)
    assert (ledger.played_samples, ledger.played_audio_seq, ledger.rollback_step) == before
    sibling = QwenPlaybackLedger(base_step=100)
    assert sibling.generated_samples == 0 and sibling.played_samples == 0
    with pytest.raises(ValueError, match='unknown audio chunk'):
        sibling.acknowledge(0, 0)
