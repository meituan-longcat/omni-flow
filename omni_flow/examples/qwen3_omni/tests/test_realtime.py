from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.realtime.vad import (
    SERVER_VAD_PROFILE_OPTIONS,
    SileroVad,
    TenVad,
    VadEvent,
    resolve_server_vad_options,
)
from omni_flow.compute_flow.realtime.prefill import (
    RealtimePrefillGate,
    RealtimePrefillPolicy,
)
from omni_flow.compute_flow.realtime.video import (
    VideoFrameSampler,
    create_video_sampler_provider,
    decode_base64_jpeg,
    register_video_sampler_provider,
)
from omni_flow.examples.qwen3_omni.entry import Qwen3OmniEntry


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[2]


class _FakeSilero:
    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)
        self.reset_count = 0

    def __call__(self, samples, sample_rate):
        assert tuple(samples.shape) == (512,)
        assert sample_rate == 16000
        return np.asarray([next(self.probabilities)], dtype=np.float32)[0]

    def reset_states(self):
        self.reset_count += 1


def test_silero_segments_arbitrary_pcm_packets_with_preroll():
    model = _FakeSilero([0.9, 0.1])
    vad = SileroVad(
        {
            "threshold": 0.5,
            "negative_threshold": 0.35,
            "min_speech_ms": 32,
            "min_silence_ms": 32,
            "pre_roll_ms": 32,
            "max_segment_ms": 1000,
        },
        model=model,
    )
    frame = np.full(512, 1000, dtype="<i2").tobytes()
    assert vad.push(frame[:300]) == []
    started = vad.push(frame[300:])
    assert [event.kind for event in started] == ["speech_started"]
    stopped = vad.push(bytes(len(frame)))
    assert [event.kind for event in stopped] == ["speech_stopped"]
    assert stopped[0].audio == frame + bytes(len(frame))


def test_video_sampler_rate_limits_and_uniformly_bounds_turn():
    sampler = VideoFrameSampler(
        {
            "sample_fps": 2,
            "max_buffered_frames": 10,
            "max_frames_per_turn": 2,
            "pre_roll_ms": 0,
        }
    )
    assert sampler.push(b"not-a-jpeg-0", 0)
    assert not sampler.push(b"not-a-jpeg-too-soon", 100)
    assert sampler.push(b"not-a-jpeg-1", 500)
    assert sampler.push(b"not-a-jpeg-2", 1000)
    assert sampler.take_for_turn(0, 1000) == [b"not-a-jpeg-0", b"not-a-jpeg-2"]


def test_video_sampler_provider_registry_is_extensible():
    provider = "qwen-test-video-provider"
    register_video_sampler_provider(
        provider, lambda options: VideoFrameSampler(options), overwrite=True
    )
    sampler = create_video_sampler_provider(
        provider, {"sample_fps": 1, "max_buffered_frames": 2}
    )
    assert isinstance(sampler, VideoFrameSampler)


def test_realtime_jpeg_transport_validation_is_shared():
    encoded = __import__("base64").b64encode(b"\xff\xd8payload\xff\xd9").decode()
    assert decode_base64_jpeg(encoded) == b"\xff\xd8payload\xff\xd9"
    with pytest.raises(ValueError, match="must be JPEG"):
        decode_base64_jpeg(__import__("base64").b64encode(b"not-jpeg").decode())


def _model_with_realtime(realtime):
    return [{
        "id": "demo",
        "capabilities": {
            "input_modalities": ["audio"],
            "output_modalities": ["audio"],
        },
        "realtime": {"video": {"enabled": False}, **realtime},
    }]


@pytest.mark.parametrize(
    "realtime",
    [
        {
            "enabled": True,
            "transport": {"mode": "segmented_http"},
            "vad": {
                "enabled": True,
                "location": "browser",
                "provider": "browser_rms_vad",
            },
        },
        {
            "enabled": True,
            "transport": {"mode": "websocket_turns", "endpoint": "/realtime"},
            "vad": {"enabled": True, "location": "server"},
        },
        {
            "enabled": True,
            "transport": {"mode": "full_duplex", "endpoint": "/realtime"},
            "vad": {"enabled": False, "location": "none"},
        },
    ],
)
def test_realtime_transport_vad_matrix_accepts_supported_profiles(realtime):
    EntryImpl._validate_webui_models(_model_with_realtime(realtime), Path("demo.yaml"))


@pytest.mark.parametrize(
    ("mode", "location", "enabled"),
    [
        ("segmented_http", "server", True),
        ("websocket_turns", "browser", True),
        ("websocket_turns", "server", False),
    ],
)
def test_realtime_transport_vad_matrix_rejects_mismatched_profiles(
    mode, location, enabled
):
    realtime = {
        "enabled": True,
        "transport": {"mode": mode, "endpoint": "/realtime"},
        "vad": {
            "enabled": enabled,
            "location": location,
            **({"provider": "test"} if location == "browser" else {}),
        },
    }
    with pytest.raises(ValueError, match="requires enabled"):
        EntryImpl._validate_webui_models(
            _model_with_realtime(realtime), Path("demo.yaml")
        )


@pytest.mark.parametrize(
    "realtime",
    [
        {
            "enabled": True,
            "instructions": "private prompt",
            "vad": {"enabled": False},
        },
        {
            "enabled": True,
            "transport": {"mode": "websocket_turns", "endpoint": "/realtime"},
            "vad": {"enabled": True, "location": "server", "provider": "silero"},
        },
        {
            "enabled": True,
            "transport": {"mode": "full_duplex", "endpoint": "/realtime"},
            "vad": {"enabled": False, "location": "none"},
            "video": {"enabled": True, "strategy": "sampled_frames"},
        },
    ],
)
def test_webui_catalog_rejects_entry_only_realtime_policy(realtime):
    with pytest.raises(ValueError, match="Entry-only fields"):
        EntryImpl._validate_webui_models(
            _model_with_realtime(realtime), Path("demo.yaml")
        )


def test_qwen_realtime_contract_uses_denoised_server_vad_and_extensible_policy():
    webui_config = yaml.safe_load((ROOT / "webui/model.yaml").read_text())
    public = webui_config["models"][0]["realtime"]
    runtime = yaml.safe_load((ROOT / "config.yaml").read_text())["entry"]["realtime"]
    assert public["transport"]["mode"] == "websocket_turns"
    assert public["vad"]["location"] == "server"
    assert public["vad"]["interrupt_on_speech"] is True
    assert public["vad"]["client_barge_in"]["enabled"] is True
    assert public["vad"]["client_barge_in"] == {
        "enabled": True,
        "confirmation": "server_vad",
        "energy_threshold": 0.05,
        "echo_energy_ratio": 0.7,
        "min_speech_ms": 256,
        "mobile": {
            "energy_threshold": 0.065,
            "echo_energy_ratio": 0.85,
            "min_speech_ms": 320,
        },
    }
    assert public["audio_processing"]["denoise"]["mobile"] == {
        "input_gain": 1.4,
        "high_pass_hz": 100,
        "min_noise_floor": 0.006,
        "max_noise_floor": 0.018,
        "noise_floor_ratio": 1.8,
        "playback_echo_ratio": 0.3,
        "playback_echo_max_threshold": 0.04,
        "playback_min_energy": 0.008,
        "playback_release_ms": 600,
        "attenuation": 0.65,
    }
    assert public["audio_processing"]["denoise"]["input_gain"] == 1.1
    assert public["audio_processing"]["denoise"]["noise_floor_ratio"] == 2.0
    assert public["audio_processing"]["denoise"]["playback_echo_ratio"] == 0.25
    assert (
        public["audio_processing"]["denoise"]["playback_echo_max_threshold"]
        == 0.035
    )
    assert public["audio_processing"]["denoise"]["attenuation"] == 0.5
    assert "provider" not in public["vad"]
    assert "provider" not in public["video"]
    assert "instructions" not in public
    assert "prefill" not in public
    assert "talker_sampling_params" not in public
    assert "playback_alignment_lag_tokens" not in public
    assert "playback_codec_chunk_frames" not in public
    assert runtime["vad"]["provider"] == "auto"
    assert SERVER_VAD_PROFILE_OPTIONS["noise_resistant"] == {
        "threshold": 0.62,
        "negative_threshold": 0.42,
        "min_speech_ms": 192,
        "min_silence_ms": 1120,
    }
    mobile_options, mobile_profile = resolve_server_vad_options(
        runtime["vad"], client_profile="mobile", requested_profile="auto"
    )
    assert mobile_profile == "noise_resistant"
    assert mobile_options["threshold"] == 0.75
    assert mobile_options["negative_threshold"] == 0.55
    assert mobile_options["min_speech_ms"] == 256
    assert mobile_options["min_silence_ms"] == 1280
    desktop_options, desktop_profile = resolve_server_vad_options(
        runtime["vad"], client_profile="desktop", requested_profile="auto"
    )
    assert desktop_profile == "standard"
    assert desktop_options["threshold"] == 0.65
    assert desktop_options["negative_threshold"] == 0.45
    assert desktop_options["min_speech_ms"] == 192
    assert desktop_options["min_silence_ms"] == 960
    assert runtime["video"]["provider"] == "sampled_frames"
    assert runtime["playback_codec_chunk_frames"] == 5
    assert runtime["playback_alignment_lag_tokens"] == 2
    assert "You must answer users' audio or text questions" in runtime["instructions"]
    assert "do not directly describe the video content" in runtime["instructions"]

    entry_instance = object.__new__(Qwen3OmniEntry)
    entry_instance.webui_config = webui_config
    entry_instance.config = {"realtime": runtime}
    merged = entry_instance._realtime_config(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    )
    assert merged["transport"] == public["transport"]
    assert merged["vad"]["location"] == "server"
    assert merged["vad"]["provider"] == "auto"
    assert merged["video"]["sample_fps"] == 1.0
    assert merged["video"]["max_frames_per_turn"] == 8

    entry = (ROOT / "entry.py").read_text()
    assert '"GET", "/v1/realtime"' in entry
    assert 'create_vad_provider(' in entry
    assert 'create_video_sampler_provider(' in entry
    assert 'request.query.get("client_profile")' in entry
    assert 'request.query.get("vad_profile")' in entry
    assert "barge_in_candidate_generation_id=" in entry
    assert '"unconfirmed_playback_overlap"' in entry
    assert "cancel_active=False" in entry
    assert "OrderedRealtimeGraphQueue(" in entry
    assert 'await turns.drain()' in entry
    assert 'send("input_audio_buffer.drained")' in entry
    assert '"input_audio_buffer.speech_stopped"' in entry
    assert "audio=base64.b64encode(" in entry
    assert 'name=f"qwen-realtime-commit-drain:{session_id}"' in entry
    assert "processing playback.ack/response.cancel" in entry
    assert '"codec_chunk_frames": playback_codec_chunk_frames' in entry

    webui = (REPO / "omni_flow/deploy/webui/static/app.js").read_text()
    browser_vad = (
        REPO / "omni_flow/deploy/webui/static/realtime_vad.js"
    ).read_text()
    assert '"segmented_http"' in (
        REPO / "omni_flow/compute_flow/entry/entry.py"
    ).read_text()
    assert '"websocket_turns"' in webui
    assert '"full_duplex"' in webui
    assert "browserVadProviders" in browser_vad
    assert "class RealtimeBargeInGate" in browser_vad
    assert "registerBrowserVadProvider" in browser_vad
    assert 'from "./realtime_vad.js"' in webui
    assert 'type === "input_audio_buffer.drained"' in webui
    assert "this.bargeInGate.update" in webui
    assert "const armedGeneration = this.interruptOnSpeech" in webui
    assert "this.bargeInGate.confirm(this.bargeInCandidateGenerationId)" in webui
    assert "(this.pendingPlayback.get(this.activeGenerationId) || 0) > 0" not in webui
    assert 'this.requestCancellation(interrupted, "client_barge_in")' in webui
    assert "this.bargeInCandidateGenerationId" in webui
    assert "barge_in_candidate_generation_id" in webui


class _ScriptedBargeInVad:
    provider_name = "scripted"
    sample_rate_hz = 16000
    frame_samples = 512

    def push(self, audio):
        if audio == b"first-turn":
            return [
                VadEvent("speech_started", 0.99),
                VadEvent("speech_stopped", 0.01, audio),
            ]
        if audio == b"barge-in-start":
            return [VadEvent("speech_started", 0.99)]
        if audio == b"barge-in-stop":
            return [VadEvent("speech_stopped", 0.01, b"second-turn")]
        return []

    def current_audio(self):
        return b"second-turn"

    def flush(self):
        return []

    def reset(self):
        return None


class _EmptyVideoSampler:
    def push(self, _jpeg, _timestamp_ms):
        return False

    def take_for_turn(self, _start_ms, _end_ms):
        return []

    def reset(self):
        return None


async def _receive_until(ws, event_type, *, timeout=2.0):
    observed = []
    while True:
        message = await asyncio.wait_for(ws.receive_json(), timeout=timeout)
        observed.append(message)
        if message.get("type") == event_type:
            return message, observed


@pytest.mark.parametrize("first_generation_finishes", [False, True])
def test_qwen_realtime_barge_in_cancels_and_generates_from_new_speech(
    monkeypatch, first_generation_finishes
):
    """Exercise VAD -> cancel -> rollback -> next response over a real WS.

    The finished variant is the important playback-tail case: graph ownership
    has already been released, but unacknowledged PCM is still playing in the
    browser and therefore remains interruptible.
    """

    async def scenario():
        import omni_flow.examples.qwen3_omni.entry as entry_module

        monkeypatch.setattr(
            entry_module,
            "create_vad_provider",
            lambda *_args, **_kwargs: _ScriptedBargeInVad(),
        )
        monkeypatch.setattr(
            entry_module,
            "create_video_sampler_provider",
            lambda *_args, **_kwargs: _EmptyVideoSampler(),
        )

        entry = object.__new__(Qwen3OmniEntry)
        entry._realtime_sessions = entry_module.RealtimeSessionRegistry()
        entry._realtime_committed_steps = {}
        entry.webui_config = {
            "models": [
                {
                    "id": "demo",
                    "realtime": {
                        "enabled": True,
                        "transport": {"mode": "websocket_turns"},
                        "vad": {
                            "enabled": True,
                            "location": "server",
                            "interrupt_on_speech": True,
                        },
                        "video": {"enabled": False},
                    },
                }
            ]
        }
        entry.config = {
            "realtime": {
                "vad": {"provider": "scripted"},
                "video": {"provider": "empty"},
                "prefill": {"enabled": False},
            }
        }
        entry.resolved_graph_result_payload = lambda result: (result.values, None)
        entry.graph_http_output_text = lambda _values: ""
        entry.audio_pcm16_bytes = lambda value: bytes(value)

        release_first = asyncio.Event()
        first_graph_done = asyncio.Event()
        graph_calls = 0
        distributed_cancels = []

        async def graph_call_with_cancel(
            _operation,
            _session_id,
            _payload,
            *,
            on_result,
            **_kwargs,
        ):
            nonlocal graph_calls
            graph_calls += 1
            if graph_calls == 1:
                await on_result(
                    SimpleNamespace(
                        success=True,
                        error=None,
                        is_system_finish=first_generation_finishes,
                        values={
                            "output_tokens": [11, 12],
                            "step": [1, 2],
                            "audio_parts": b"\x01\x00" * 320,
                            "sample_rate": 24000,
                            "decoder_metadata": {"text_token_end": 2},
                        },
                    )
                )
                if not first_generation_finishes:
                    await release_first.wait()
                first_graph_done.set()
                return
            await on_result(
                SimpleNamespace(
                    success=True,
                    error=None,
                    is_system_finish=True,
                    values={"output_tokens": [21], "step": [3]},
                )
            )

        async def cancel_graph_call(_session_id, gc_id, **_kwargs):
            distributed_cancels.append(str(gc_id))
            release_first.set()
            await asyncio.wait_for(first_graph_done.wait(), timeout=2.0)

        entry.graph_call_with_cancel = graph_call_with_cancel
        entry.cancel_graph_call = cancel_graph_call

        app = web.Application()
        app.router.add_get("/v1/realtime", entry._realtime)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            ws = await client.ws_connect("/v1/realtime?model=demo&session_id=barge-in-test")
            session, _ = await _receive_until(ws, "session.created")
            assert session["transport"] == "websocket_turns"

            async def append(value):
                await ws.send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "format": "pcm_s16le",
                        "sample_rate": 16000,
                        "audio": base64.b64encode(value).decode("ascii"),
                    }
                )

            await append(b"first-turn")
            audio_delta, _ = await _receive_until(ws, "response.audio.delta")
            generation_one = audio_delta["generation_id"]
            if first_generation_finishes:
                done, _ = await _receive_until(ws, "response.done")
                assert done["generation_id"] == generation_one
                await asyncio.wait_for(first_graph_done.wait(), timeout=2.0)

            # Deliberately do not ACK the first PCM chunk. It is still queued
            # for physical playback even when the graph has already finished.
            await append(b"barge-in-start")
            started, _ = await _receive_until(ws, "input_audio_buffer.speech_started")
            assert started["barge_in_candidate_generation_id"] == generation_one
            await ws.send_json(
                {"type": "response.cancel", "generation_id": generation_one}
            )
            cancelled, _ = await _receive_until(ws, "response.cancelled")
            assert cancelled["generation_id"] == generation_one
            assert cancelled["generated_samples"] == 320
            assert cancelled["played_samples"] == 0

            await append(b"barge-in-stop")
            stopped, _ = await _receive_until(ws, "input_audio_buffer.speech_stopped")
            assert stopped.get("discarded_reason") is None
            assert base64.b64decode(stopped["audio"]) == b"second-turn"
            created, _ = await _receive_until(ws, "response.created")
            assert created["generation_id"] != generation_one
            done, _ = await _receive_until(ws, "response.done")
            assert done["generation_id"] == created["generation_id"]
            assert graph_calls == 2
            assert bool(distributed_cancels) is (not first_generation_finishes)
            await ws.close()
        finally:
            await client.close()

    asyncio.run(scenario())


def test_realtime_barge_in_gate_preserves_voice_before_server_nomination():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser barge-in gate test")
    gate_module = REPO / "omni_flow/deploy/webui/static/realtime_vad.js"
    script = r"""
      import { readFile } from "node:fs/promises";
      import process from "node:process";
      const source = await readFile(process.argv[1], "utf8");
      const encoded = Buffer.from(source).toString("base64");
      const { RealtimeBargeInGate } = await import(`data:text/javascript;base64,${encoded}`);
      const triggered = [];
      const gate = new RealtimeBargeInGate(
        { energy_threshold: 0.04, min_speech_ms: 200, echo_energy_ratio: 0.5 },
        (generationId) => triggered.push(generationId),
      );
      if (gate.update(0.1, 120, "generation-1", 0.02, false)) process.exit(10);
      if (gate.update(0.1, 80, "generation-1", 0.02, false)) process.exit(11);
      if (triggered.length !== 0) process.exit(12);
      if (!gate.confirm("generation-1")) process.exit(13);
      if (triggered.join(",") !== "generation-1") process.exit(14);
      if (gate.update(0.1, 200, "generation-1", 0.02, true)) process.exit(15);
    """
    subprocess.run(
        [node, "--input-type=module", "-e", script, str(gate_module)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_qwen_residual_echo_gate_is_capped_and_soft():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser denoiser test")
    module = REPO / "omni_flow/deploy/webui/static/realtime_audio.js"
    script = r"""
      import { readFile } from "node:fs/promises";
      import process from "node:process";
      const source = await readFile(process.argv[1], "utf8");
      const encoded = Buffer.from(source).toString("base64");
      const { RealtimeAudioDenoiser } = await import(`data:text/javascript;base64,${encoded}`);
      const denoiser = new RealtimeAudioDenoiser({
        enabled: true,
        high_pass_hz: 100,
        min_noise_floor: 0.008,
        max_noise_floor: 0.025,
        noise_floor_ratio: 1.8,
        playback_echo_ratio: 0.2,
        playback_echo_max_threshold: 0.03,
        playback_min_energy: 0.01,
        attenuation: 0.5,
        input_gain: 1.4,
      }, 16000);
      const tone = (amplitude) => Float32Array.from(
        { length: 2048 },
        (_, index) => amplitude * Math.sin(2 * Math.PI * 1000 * index / 16000),
      );
      const residual = denoiser.process(tone(0.02), 1.0);
      if (!residual.gated || residual.gain !== 0.5) process.exit(20);
      const speech = denoiser.process(tone(0.1), 1.0);
      if (speech.gated || speech.gain !== 1) process.exit(21);
      if (speech.energy < 0.09) process.exit(22);
    """
    subprocess.run(
        [node, "--input-type=module", "-e", script, str(module)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_silero_rejects_invalid_threshold_order():
    with pytest.raises(ValueError, match="thresholds"):
        SileroVad(
            {"threshold": 0.4, "negative_threshold": 0.6},
            model=_FakeSilero([]),
        )


class _FakeTenVad:
    def __init__(self, probabilities):
        self.probabilities = iter(probabilities)

    def process(self, samples):
        assert samples.dtype == np.dtype("<i2")
        assert tuple(samples.shape) == (256,)
        probability = next(self.probabilities)
        return probability, int(probability >= 0.5)


def test_ten_vad_reuses_provider_neutral_segmentation_state_machine():
    vad = TenVad(
        {
            "threshold": 0.5,
            "negative_threshold": 0.35,
            "min_speech_ms": 16,
            "min_silence_ms": 16,
            "pre_roll_ms": 16,
            "max_segment_ms": 1000,
        },
        model=_FakeTenVad([0.9, 0.1]),
    )
    frame = np.full(256, 1000, dtype="<i2").tobytes()
    assert [event.kind for event in vad.push(frame)] == ["speech_started"]
    stopped = vad.push(bytes(len(frame)))
    assert [event.kind for event in stopped] == ["speech_stopped"]
    assert stopped[0].audio == frame + bytes(len(frame))


def test_vad_exposes_non_destructive_active_audio_for_realtime_prefill():
    model = _FakeSilero([0.9, 0.9, 0.1])
    vad = SileroVad(
        {
            "threshold": 0.5,
            "negative_threshold": 0.35,
            "min_speech_ms": 32,
            "min_silence_ms": 32,
            "pre_roll_ms": 32,
            "max_segment_ms": 1000,
        },
        model=model,
    )
    frame = np.full(512, 1000, dtype="<i2").tobytes()
    assert [event.kind for event in vad.push(frame)] == ["speech_started"]
    assert vad.current_audio() == frame
    assert vad.push(frame) == []
    assert vad.current_audio() == frame + frame
    assert [event.kind for event in vad.push(bytes(len(frame)))] == ["speech_stopped"]
    assert vad.current_audio() == b""


def test_realtime_prefill_gate_has_configurable_period_audio_and_image_conditions():
    gate = RealtimePrefillGate(
        RealtimePrefillPolicy.from_config(
            {
                "enabled": True,
                "interval_ms": 1000,
                "min_audio_ms": 800,
                "min_audio_growth_ms": 500,
                "min_video_frames": 2,
                "min_video_growth_frames": 1,
                "max_prefills_per_turn": 2,
            }
        )
    )
    gate.begin_turn(100)
    assert not gate.should_schedule(now_ms=1099, audio_ms=1000, video_frames=2)
    assert not gate.should_schedule(now_ms=1100, audio_ms=1000, video_frames=1)
    assert gate.should_schedule(now_ms=1100, audio_ms=1000, video_frames=2)
    gate.mark_scheduled(now_ms=1100, audio_ms=1000, video_frames=2)
    assert not gate.should_schedule(now_ms=2100, audio_ms=1400, video_frames=3)
    assert gate.should_schedule(now_ms=2100, audio_ms=1500, video_frames=3)
    gate.mark_scheduled(now_ms=2100, audio_ms=1500, video_frames=3)
    assert not gate.should_schedule(now_ms=3100, audio_ms=2500, video_frames=4)


def test_qwen_webui_realtime_splits_generations_and_acknowledges_playback():
    webui = (REPO / "omni_flow/deploy/webui/static/app.js").read_text()
    assert "createNativeRealtimeTurns({ segmented" in webui
    assert 'type === "response.created"' in webui
    assert 'type === "response.cancelled"' in webui
    assert 'type: "playback.ack"' in webui
    assert "this.player.stop()" in webui
    assert "this.playerGenerationId === generationId" in webui
    assert "generationId !== this.activeGenerationId" in webui
    assert "previousDuplex.stop({ graceful: false })" in webui
    assert 'hasOwnProperty.call(state.parameterValues, "persona")' in webui
    assert "this.config.instructions" not in webui
    assert "realtimeTransitionQueue" in webui
    assert 'websocket.addEventListener("close", resolve' in webui
    assert '"scaleX(-1)"' in webui

    entry = (ROOT / "entry.py").read_text()
    assert 'elif kind == "playback.ack"' in entry
    assert '"input_audio_buffer.prefill_started"' in entry
    assert '"step": int(base_step)' in entry
    assert 'barge_in["confirmed"] = True' in entry
    assert "claim_after_detach(" in entry
    assert 'if not result.success:' in entry
    assert 'runtime["instructions"] = str(config.get("instructions") or "")' in entry
    assert 'result.error or "Qwen3-Omni graph call failed"' in entry
    assert '"realtime_cancel"' in entry
    assert "error in self.REALTIME_CANCEL_REASONS" in entry
    assert "cancelled_events_sent" in entry
    assert "await send_generation_cancelled(requested_generation_id)" in entry

    cancel_prefill = entry.split(
        "async def cancel_prefill", 1
    )[1].split("async def run_prefill", 1)[0]
    assert "task.cancel(reason)" in cancel_prefill
    assert "cancel_graph_call(" not in cancel_prefill

    run_prefill = entry.split(
        "async def run_prefill", 1
    )[1].split("def maybe_schedule_prefill", 1)[0]
    assert '{"input_request": normalized}' in run_prefill
    assert "json.dumps(normalized" not in run_prefill
