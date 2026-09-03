"""MiniCPM-specific realtime playback and rollback contracts."""

from omni_flow.examples.minicpmo_4_5.realtime_playback import (
    MiniCPMPlaybackLedger,
)


def test_unplayed_audio_rolls_thinker_to_user_and_talker_to_base():
    state = MiniCPMPlaybackLedger("g", 100, 200)
    state.record_thinker([7, 8], [131, 132])
    state.record_audio(playback_step=3, thinker_step=132, talker_step=225)

    assert state.rollback_thinker_step == 130
    assert state.rollback_talker_step == 200


def test_played_audio_selects_model_authored_dual_checkpoint():
    state = MiniCPMPlaybackLedger("g", 100, 200)
    state.record_thinker([7, 8], [131, 132])
    state.record_audio(playback_step=3, thinker_step=131, talker_step=225)
    state.record_audio(playback_step=4, thinker_step=132, talker_step=250)
    state.acknowledge(playback_step=3, thinker_step=131, talker_step=225)

    assert state.rollback_thinker_step == 131
    assert state.rollback_talker_step == 225
    assert state.final_thinker_step == 132
    assert state.final_talker_step == 250
