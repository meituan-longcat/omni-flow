from __future__ import annotations

import base64
import asyncio
import json

import pytest

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.sdk.role import RoleImpl
from omni_flow.examples.minicpmo_4_5.entry import MiniCPMO45Entry
from omni_flow.examples.minicpmo_4_5.realtime_playback import MiniCPMPlaybackLedger


def _entry() -> MiniCPMO45Entry:
    entry = object.__new__(MiniCPMO45Entry)
    return entry


def test_realtime_system_message_matches_official_audio_assistant_prompt(tmp_path):
    reference = tmp_path / "voice.wav"
    reference.write_bytes(b"RIFF-official-reference")
    message = asyncio.run(MiniCPMO45Entry._official_system_message(
        {
            "system_prompt": {
                "prefix": "模仿输入音频中的声音特征。",
                "reference_audio": str(reference),
                "suffix": "你是由面壁智能开发的人工智能助手：面壁小钢炮。",
            }
        }
    ))

    assert message["role"] == "system"
    assert message["content"][0]["text"] == "模仿输入音频中的声音特征。"
    assert message["content"][1]["audio_url"]["url"].startswith(
        "data:audio/wav;base64,"
    )
    assert "面壁小钢炮" in message["content"][2]["text"]


def test_session_playback_step_maps_to_independent_model_steps():
    entry = _entry()
    first = entry.record_playback_checkpoint(
        "session",
        thinker_step=100,
        talker_step=250,
        generation_id="g1",
        decoder_sequence_no=0,
    )
    second = entry.record_playback_checkpoint(
        "session",
        thinker_step=100,
        talker_step=275,
        generation_id="g1",
        decoder_sequence_no=1,
    )

    assert first.playback_step == 0
    assert second.playback_step == 1
    assert entry.resolve_played_step("session", 0) == first
    assert entry.resolve_played_step("session", 1) == second


def test_new_minicpm_response_resets_talker_history():
    # MiniCPM's official duplex path resets tts_past_key_values between
    # spoken turns. Thinker history remains independent and multi-turn.
    first = MiniCPMPlaybackLedger("g1", 100, 0)
    first.record_audio(playback_step=1, thinker_step=120, talker_step=250)
    first.acknowledge(playback_step=1, thinker_step=120, talker_step=250)

    second = MiniCPMPlaybackLedger("g2", first.rollback_thinker_step, 0)
    assert second.base_thinker_step == 120
    assert second.base_talker_step == 0
    assert second.rollback_talker_step == 0


def test_playback_ack_rejects_unknown_and_stale_steps():
    entry = _entry()
    entry.record_playback_checkpoint(
        "session",
        thinker_step=10,
        talker_step=20,
        generation_id="g",
        decoder_sequence_no=0,
    )
    entry.record_playback_checkpoint(
        "session",
        thinker_step=10,
        talker_step=30,
        generation_id="g",
        decoder_sequence_no=1,
    )
    entry.resolve_played_step("session", 1)

    with pytest.raises(ValueError, match="unknown played_step"):
        entry.resolve_played_step("session", 99)
    with pytest.raises(ValueError, match="unknown played_step|stale played_step"):
        entry.resolve_played_step("session", 0)


def test_start_graph_call_resolves_one_client_step_to_two_role_steps(monkeypatch):
    entry = _entry()
    checkpoint = entry.record_playback_checkpoint(
        "session",
        thinker_step=123,
        talker_step=456,
        generation_id="g",
        decoder_sequence_no=3,
    )
    observed = {}

    async def fake_start(self, name, session_id, input_params, **kwargs):
        observed.update(
            name=name,
            session_id=session_id,
            input_params=input_params,
            kwargs=kwargs,
        )
        return "handle"

    monkeypatch.setattr(RoleImpl, "start_graph_call", fake_start)
    request = {
        "messages": [{"role": "user", "content": "next"}],
        "played_step": checkpoint.playback_step,
    }

    import asyncio

    result = asyncio.run(
        entry.start_graph_call(
            "send_request",
            "session",
            {"input_request": json.dumps(request)},
        )
    )

    assert result == "handle"
    resolved = observed["input_params"]["input_request"]
    assert "played_step" not in resolved
    assert resolved["step"] == 123
    assert resolved["talker_step"] == 456


def test_http_wait_payload_streams_compact_pcm_and_keeps_checkpoint():
    entry = _entry()
    payload = entry.graph_http_wait_payload({
        "audio_parts": [-1.0, 0.0, 1.0],
        "sample_rate": 24000,
        "playback_step": 7,
        "thinker_step": 80,
        "talker_step": 120,
    })

    assert "audio_parts" not in payload
    assert payload["playback_step"] == 7
    assert payload["thinker_step"] == 80
    assert payload["talker_step"] == 120
    audio = payload["audio"]
    assert audio["format"] == "pcm_s16le"
    assert audio["sample_rate"] == 24000
    assert len(base64.b64decode(audio["data"])) == 6


@pytest.mark.parametrize("nested", [False, True])
def test_consumed_graph_call_resolves_playback_and_preserves_native_options(monkeypatch, nested):
    import asyncio
    entry = _entry()
    checkpoint = entry.record_playback_checkpoint(
        "session", thinker_step=123, talker_step=456,
        generation_id="g", decoder_sequence_no=3,
    )
    request = {"messages": [{"role": "user", "content": "next"}]}
    inputs = {"input_request": request}
    (request if nested else inputs)["played_step"] = checkpoint.playback_step
    original = json.loads(json.dumps(inputs))
    callback, cancel, transport = object(), object(), object()
    observed = {}

    async def consume(self, name, session_id, input_params, on_result, **kwargs):
        observed.update(inputs=input_params, callback=on_result, options=kwargs)
        return "consumed"

    monkeypatch.setattr(RoleImpl, "graph_call_with_cancel", consume)
    result = asyncio.run(entry.graph_call_with_cancel(
        "send_request", "session", inputs, callback,
        timeout=30, on_cancel=cancel, transport=transport,
    ))
    assert result == "consumed"
    assert inputs == original
    assert observed["inputs"]["input_request"]["step"] == 123
    assert observed["inputs"]["input_request"]["talker_step"] == 456
    assert "played_step" not in observed["inputs"]
    assert "played_step" not in observed["inputs"]["input_request"]
    assert observed["callback"] is callback
    assert observed["options"] == dict(timeout=30, on_cancel=cancel, transport=transport)


def test_consumed_graph_call_rejects_conflicting_playback_before_native_start(monkeypatch):
    import asyncio
    entry = _entry()

    async def unexpected(*args, **kwargs):
        pytest.fail("invalid playback must not start a graph")

    monkeypatch.setattr(RoleImpl, "graph_call_with_cancel", unexpected)
    with pytest.raises(ValueError, match="conflicting played_step"):
        asyncio.run(entry.graph_call_with_cancel(
            "send_request", "session",
            {"played_step": 1, "input_request": {"played_step": 2}}, object(),
        ))


def test_reference_audio_uses_native_async_file_io(tmp_path, monkeypatch):
    from pathlib import Path
    reference = tmp_path / "reference.wav"
    reference.write_bytes(b"RIFF-native-reference")
    def forbidden(*args, **kwargs):
        raise AssertionError("reference audio must not use Python file IO")
    monkeypatch.setattr(Path, "read_bytes", forbidden)
    message = asyncio.run(MiniCPMO45Entry._official_system_message({
        "system_prompt": {"reference_audio": str(reference)}}))
    uri = message["content"][1]["audio_url"]["url"]
    assert base64.b64decode(uri.split(",", 1)[1]) == b"RIFF-native-reference"


def test_reference_audio_missing_file_fails_and_no_reference_uses_default_voice(tmp_path):
    with pytest.raises(FileNotFoundError, match="reference audio"):
        asyncio.run(MiniCPMO45Entry._official_system_message({
            "system_prompt": {"reference_audio": str(tmp_path / "missing.wav")}}))
    assert asyncio.run(MiniCPMO45Entry._official_system_message({})) is None
    message = asyncio.run(MiniCPMO45Entry._official_system_message({
        "system_prompt": {"suffix": "custom"}}))
    assert message == {"role": "system", "content": "Use the <reserved_53> voice.custom"}
