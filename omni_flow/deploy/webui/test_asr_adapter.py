from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from omni_flow.deploy.webui.catalog.entry_backend import EntryCatalogBackend
from omni_flow.deploy.webui.catalog.types import (
    CatalogIssue,
    ModelDefinition,
    ServiceDefinition,
)
from omni_flow.deploy.webui.server import (
    SessionOwnershipError,
    _asr_output_text,
    _bind_session_service,
    _build_asr_request,
    _is_asr_service,
    _realtime_proxy_target,
    app,
)
from omni_flow.examples.tools.asr_request_concurrent import transcript_from_chunks


def _audio_payload() -> dict:
    return {
        "model": "qwen3-asr-chat",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "audio_url",
                "audio_url": {"url": "file:///tmp/sample.wav"},
            }],
        }],
        "metadata": {"session_id": "session-1"},
        "language": "zh",
        "task": "transcribe",
        "timeout": 60,
        "sampling_params": {"temperature": 0.01, "max_new_tokens": 128},
        "input_extra_infos": {"source": "webui"},
    }


def test_build_asr_request_wraps_openai_audio_message() -> None:
    request = _build_asr_request(_audio_payload())

    assert request["name"] == "send_request"
    assert request["meta"] == {"session_id": "session-1"}
    assert request["timeout"] == 60
    input_request = request["input_params"]["input_request"]
    assert input_request["messages"][0]["content"][0]["audio_url"]["url"].endswith(
        "sample.wav"
    )
    assert input_request["language"] == "zh"
    assert input_request["task"] == "transcribe"
    assert input_request["sampling_params"]["max_new_tokens"] == 128
    assert input_request["input_extra_infos"] == {"source": "webui"}


def test_build_asr_request_requires_audio() -> None:
    with pytest.raises(ValueError, match="audio_url"):
        _build_asr_request({
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
        })


def test_asr_finish_only_emits_unseen_suffix() -> None:
    assert _asr_output_text(
        {"kind": "wait", "data": {"output_text": "hello"}}, ""
    ) == "hello"
    assert _asr_output_text(
        {"kind": "finish", "data": {"full_output_text": "hello world"}}, "hello"
    ) == " world"
    assert _asr_output_text(
        {"kind": "finish", "data": {"full_output_text": "hello"}}, "hello"
    ) == ""


def test_concurrent_client_prefers_finish_full_text_without_duplication() -> None:
    chunks = [
        {"kind": "wait", "data": {"output_text": "hello"}},
        {"kind": "wait", "data": {"output_text": " world"}},
        {"kind": "finish", "data": {"full_output_text": "hello world"}},
    ]
    assert transcript_from_chunks(chunks) == "hello world"


def test_asr_entry_api_selects_ndjson_adapter() -> None:
    service = ServiceDefinition(
        service_id="asr-local",
        base_url="http://127.0.0.1:8181",
        source="http://127.0.0.1:8181/webui/config",
        extra={"_entry_managed": True, "_entry_api": "asr_ndjson"},
    )
    assert _is_asr_service(service)


def test_openai_audio_transcription_routes_multipart_to_asr_entry(monkeypatch) -> None:
    model = ModelDefinition(
        model_id="qwen3-asr-chat",
        family="qwen3-asr",
        source="http://127.0.0.1:8181/webui/config",
        service_id="qwen3-asr-local",
        extra={"aliases": ["Qwen3-ASR"]},
    )
    service = ServiceDefinition(
        service_id="qwen3-asr-local",
        base_url="http://127.0.0.1:8181",
        source=model.source,
        extra={"_entry_managed": True, "_entry_api": "asr_ndjson"},
    )

    class Backend:
        async def resolve_model_route(self, model_id):
            assert model_id == "Qwen3-ASR"
            return model, service, {}, None

    captured = {}

    async def fake_request(target_url, payload, model_id):
        captured.update(
            target_url=target_url, payload=payload, model_id=model_id
        )
        return 200, {
            "choices": [{"message": {"content": "测试转写"}}]
        }

    from omni_flow.deploy.webui import server

    monkeypatch.setattr(server, "catalog_backend", Backend())
    monkeypatch.setattr(server, "_request_asr_completion", fake_request)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        data={
            "model": "Qwen3-ASR",
            "language": "zh",
        },
        files={"file": ("sample.wav", b"RIFF-audio", "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "测试转写"}
    assert captured["target_url"] == "http://127.0.0.1:8181/request"
    assert captured["model_id"] == "qwen3-asr-chat"
    payload = captured["payload"]
    assert payload["language"] == "zh"
    assert payload["stream"] is False
    assert payload["input_extra_infos"] == {}
    assert payload["messages"][0]["content"][0]["audio_url"]["url"].startswith(
        "data:audio/wav;base64,"
    )


def test_openai_audio_transcription_rejects_empty_upload(monkeypatch) -> None:
    model = ModelDefinition(
        model_id="qwen3-asr-chat",
        family="qwen3-asr",
        source="fixture",
        service_id="qwen3-asr-local",
    )
    service = ServiceDefinition(
        service_id="qwen3-asr-local",
        base_url="http://127.0.0.1:8181",
        source="fixture",
        extra={"_entry_managed": True, "_entry_api": "asr_ndjson"},
    )

    class Backend:
        async def resolve_model_route(self, _model_id):
            return model, service, {}, None

    from omni_flow.deploy.webui import server

    monkeypatch.setattr(server, "catalog_backend", Backend())
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        data={"model": "Qwen3-ASR", "language": "en"},
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_audio"


def test_openai_audio_transcription_requires_explicit_language(monkeypatch) -> None:
    from omni_flow.deploy.webui import server

    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        data={"model": "Qwen3-ASR"},
        files={"file": ("sample.wav", b"RIFF-audio", "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "missing_language"


def test_openai_audio_transcription_rejects_unsupported_prompt() -> None:
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        data={
            "model": "Qwen3-ASR",
            "language": "zh",
            "prompt": "transcribe exactly",
        },
        files={"file": ("sample.wav", b"RIFF-audio", "audio/wav")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_prompt"
    assert response.json()["error"]["param"] == "prompt"


def test_openai_audio_transcription_bounds_upload_reads(monkeypatch) -> None:
    from omni_flow.deploy.webui import server

    model = ModelDefinition(
        model_id="qwen3-asr-chat",
        family="qwen3-asr",
        source="fixture",
        service_id="qwen3-asr-local",
    )
    service = ServiceDefinition(
        service_id="qwen3-asr-local",
        base_url="http://127.0.0.1:8181",
        source="fixture",
        extra={"_entry_managed": True, "_entry_api": "asr_ndjson"},
    )

    class Backend:
        async def resolve_model_route(self, _model_id):
            return model, service, {}, None

    monkeypatch.setattr(server, "catalog_backend", Backend())
    monkeypatch.setattr(server, "MAX_ASR_UPLOAD_BYTES", 8)
    response = TestClient(app).post(
        "/v1/audio/transcriptions",
        data={"model": "Qwen3-ASR", "language": "en"},
        files={"file": ("large.wav", b"123456789", "audio/wav")},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "audio_file_too_large"


def test_entry_connection_route_accepts_get_post_and_put() -> None:
    methods = set()
    for route in app.routes:
        if getattr(route, "path", None) == "/api/entry":
            methods.update(getattr(route, "methods", set()))
    assert {"GET", "POST", "PUT"}.issubset(methods)


def test_gradio_fallback_is_opt_in() -> None:
    assert not any(getattr(route, "path", None) == "/gradio" for route in app.routes)


def test_realtime_websocket_uses_catalog_owned_same_origin_proxy(monkeypatch) -> None:
    model = ModelDefinition(
        model_id="demo-realtime",
        family="demo",
        source="http://127.0.0.1:18184/webui/config",
        service_id="demo-service",
        extra={
            "realtime": {
                "enabled": True,
                "transport": {
                    "mode": "websocket_turns",
                    "endpoint": "/v1/realtime",
                },
            }
        },
    )
    service = ServiceDefinition(
        service_id="demo-service",
        base_url="http://127.0.0.1:18184",
        source=model.source,
    )

    class Backend:
        async def resolve_model_route(self, model_id):
            assert model_id == model.model_id
            return model, service, {}, None

    from omni_flow.deploy.webui import server

    monkeypatch.setattr(server, "catalog_backend", Backend())
    target = asyncio.run(
        _realtime_proxy_target(
            model.model_id,
            {
                "model": "client-value-is-replaced",
                "session_id": "session one",
                "generation_id": "generation/one",
                "client_profile": "mobile",
                "vad_profile": "noise_resistant",
                "backend_url": "http://attacker.invalid",
            },
        )
    )
    assert target == (
        "http://127.0.0.1:18184/v1/realtime?"
        "session_id=session+one&generation_id=generation%2Fone&"
        "client_profile=mobile&vad_profile=noise_resistant&model=demo-realtime"
    )
    websocket_routes = {
        getattr(route, "path", None) for route in app.routes
        if route.__class__.__name__ == "APIWebSocketRoute"
    }
    assert "/api/realtime" in websocket_routes


def test_session_binding_rejects_cross_client_reuse():
    from omni_flow.deploy.webui import server

    async def scenario():
        server._SESSION_SERVICE_BINDINGS.clear()
        await _bind_session_service("session-1", "model", "service", "client-a-123456")
        with pytest.raises(SessionOwnershipError, match="another WebUI client"):
            await _bind_session_service(
                "session-1", "model", "service", "client-b-123456"
            )

    asyncio.run(scenario())


def test_browser_uses_persistent_client_scoped_session_ids():
    source = (Path(__file__).parent / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    assert 'const CLIENT_ID_KEY = "omni-flow-browser-client-id"' in source
    assert "sessionId: newSessionId()" in source
    assert 'url.searchParams.set("client_id", state.clientId)' in source
    assert "sessionBelongsToBrowser(conversation.sessionId)" in source


def test_clear_realtime_creates_chat_and_new_chat_rotates_backend_sessions():
    source = (Path(__file__).parent / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    rotate = source.split("function rotateConversationSession", 1)[1].split(
        "function sessionBelongsToBrowser", 1
    )[0]
    assert "conversation.sessionId = newSessionId()" in rotate
    assert "state.sessionId = conversation.sessionId" in rotate

    new_chat = source.split("async function startNewConversation", 1)[1].split(
        "async function deleteConversation", 1
    )[0]
    assert "rotateConversationSession(reusable)" in new_chat
    assert "await pauseRealtimeForSessionBoundary()" in new_chat
    assert "await resumeRealtimeAfterSessionBoundary(restartRealtime)" in new_chat

    session_boundary = source.split(
        "async function pauseRealtimeForSessionBoundary", 1
    )[1].split("async function clearRealtimeTurns", 1)[0]
    assert "await toggleRealtime(false)" in session_boundary
    assert "await toggleRealtime(true)" in session_boundary

    realtime_clear = source.split("async function clearRealtimeTurns", 1)[1].split(
        "function bindEvents", 1
    )[0]
    assert "await pauseRealtimeForSessionBoundary()" in realtime_clear
    assert "const nextConversation = makeConversation()" in realtime_clear
    assert "state.conversations.unshift(nextConversation)" in realtime_clear
    assert "state.activeConversationId = nextConversation.id" in realtime_clear
    assert "state.sessionId = nextConversation.sessionId" in realtime_clear
    assert "persistConversation(previousConversation)" in realtime_clear
    assert "persistConversation(nextConversation)" in realtime_clear
    assert "rotateConversationSession(" not in realtime_clear
    assert "entries.filter(" not in realtime_clear
    assert "await resumeRealtimeAfterSessionBoundary(restartRealtime)" in realtime_clear


def test_server_vad_turn_is_visible_before_generation_is_assigned():
    source = (Path(__file__).parent / "static" / "app.js").read_text(
        encoding="utf-8"
    )
    turns = source.split("function createNativeRealtimeTurns", 1)[1].split(
        "class NativePcmDuplex", 1
    )[0]
    assert "const pendingByTurn = new Map()" in turns
    assert "speechStopped(event, audioBlob = null)" in turns
    assert "pendingByTurn.get(sequence)" in turns
    assert 'archiveAudio(response, "user", audioBlob)' in turns
    assert 'archiveAudio(response, "assistant", audioBlob)' in turns
    assert "renderConversation(conversation)" in turns

    protocol = source.split("class NativePcmDuplex", 1)[1].split(
        "class VadVideoRecorder", 1
    )[0]
    assert 'type === "input_audio_buffer.speech_stopped"' in protocol
    assert "this.handlers.onSpeechStopped?.(event, inputAudioBlob)" in protocol
    assert "pcm16WavBlob(base64ToBytes(event.audio), sampleRate)" in protocol
    assert "const outputAudioBlob" in protocol
    assert "this.player.toWavBlob()" in protocol
    assert "event.fatal === false" in protocol
    assert "this.handlers.onRecoverableError?.(error, event)" in protocol
    assert "this.bargeInCandidateGenerationId" in protocol
    assert "event.barge_in_candidate_generation_id" in protocol
    assert 'this.requestCancellation(interrupted, "client_barge_in")' in protocol
    assert 'config.vad?.client_barge_in?.confirmation || "client_energy"' in protocol
    assert 'this.bargeInConfirmation === "server_vad"' in protocol
    assert '"server_vad_barge_in"' in protocol
    assert "this.cancelNotified.has(interrupted)" in protocol
    assert "this.player.finish()" in protocol
    assert "async setVideoEnabled(enabled)" in protocol
    assert 'type: "input_video_buffer.clear"' in protocol

    video_toggle = source.split("async function toggleRealtimeVideo", 1)[1].split(
        "async function pauseRealtimeForSessionBoundary", 1
    )[0]
    assert "state.realtimeDuplex.setVideoEnabled(enabled)" in video_toggle
    assert "toggleRealtime(false)" not in video_toggle
    assert "toggleRealtime(true)" not in video_toggle


def test_realtime_capture_applies_playback_aware_denoising():
    static_dir = Path(__file__).parent / "static"
    source = (static_dir / "app.js").read_text(encoding="utf-8")
    denoiser = (static_dir / "realtime_audio.js").read_text(encoding="utf-8")
    html = (static_dir / "index.html").read_text(encoding="utf-8")

    assert 'import { RealtimeAudioDenoiser } from "./realtime_audio.js?v=' in source
    assert "autoGainControl: true" in source
    assert "supported.voiceIsolation" in source
    assert "supported.suppressLocalAudioPlayback" in source
    assert "processing.voice_isolation === true" in source
    assert "processing.suppress_local_audio_playback === true" in source
    assert "new RealtimeAudioDenoiser(" in source
    assert "realtimeDeviceProfileOptions(config.audio_processing?.denoise)" in source
    assert "realtimeDeviceProfileOptions(config.vad?.client_barge_in)" in source
    assert "this.denoiser.process(resampled, playbackEnergy)" in source
    assert "function realtimeCameraConstraints(facingMode = state.realtimeCameraFacing)" in source
    assert "aspectRatio" not in source.split("function realtimeCameraConstraints", 1)[1].split("async function openFacingCamera", 1)[0]
    assert "width: { ideal: 1280 }" in source
    assert "height: { ideal: 720 }" in source
    assert "const base = realtimeCameraConstraints(facingMode)" in source
    assert 'state.realtime ? "Stop" : "Start"' in source
    assert '!videoSupported || !state.realtimeVideoRequested' in source
    assert 'setAttribute("aria-label", cameraSwitchLabel)' in source
    assert 'class="realtime-camera-switch hidden"' in html
    assert '<svg viewBox="0 0 24 24" aria-hidden="true">' in html
    assert "export class RealtimeAudioDenoiser" in denoiser
    assert "referenceEnergy * this.playbackEchoRatio" in denoiser
    assert "this.playbackEchoMaxThreshold" in denoiser
    assert "this.playbackReferenceEnergy * release" in denoiser
    assert "this.noiseFloor * this.noiseFloorRatio" in denoiser

    styles = (static_dir / "styles.css").read_text(encoding="utf-8")
    mobile = styles.split("@media(max-width:600px){", 1)[1]
    assert ".realtime-camera-switch{position:absolute;z-index:4;top:10px;right:10px;display:grid;width:42px;height:42px" in styles
    assert 'class="realtime-config-controls"' in html
    assert '<span class="realtime-eyebrow">INPUT</span>' in html
    assert '<span class="realtime-eyebrow">OUTPUT</span>' in html
    assert "LIVE INPUT" not in html
    assert "REALTIME OUTPUT" not in html
    assert 'id="realtime-input-capability">audio</span>' in html
    assert 'id="realtime-output-capability">text</span>' in html
    assert 'textContent = inputModes.join(" + ") || "none"' in source
    assert 'textContent = outputModes.join(" + ") || "none"' in source
    assert ".realtime-controls{width:100%;margin-top:10px;flex-wrap:nowrap;justify-content:space-between" in styles
    assert ".realtime-config-controls{display:flex;min-width:0;flex:1 1 auto" in styles
    assert ".realtime-session-button{min-width:84px;margin-left:auto" in styles
    assert ".realtime-controls .btn{white-space:nowrap}" in styles
    assert ".realtime-config-controls{gap:5px}" in mobile
    assert ".realtime-video-preview{display:block;max-width:100%;max-height:100%;object-fit:contain;object-position:center center;background:#101319}" in mobile
    assert ".realtime-stage{display:grid;grid-template-rows:minmax(0,1fr) auto" in styles
    assert ".realtime-stage .realtime-audio-visual{grid-row:2" in styles
    assert 'els.realtimeStage.classList.toggle("has-video", Boolean(track))' in source
    assert 'class="realtime-video-viewport"' in html
    assert ".realtime-video-viewport{display:none;position:relative;grid-row:1;min-width:0;min-height:0;overflow:hidden;contain:size layout paint}" in styles
    assert ".realtime-stage.has-video .realtime-video-viewport{display:block}" in styles
    assert ".realtime-video-viewport .realtime-video-preview{position:absolute;inset:0;width:100%;height:100%;min-width:0;min-height:0}" in styles
    assert ".realtime-stage .realtime-meter-track{width:auto;min-width:0;flex:1 1 0}" in styles
    assert ".realtime-stage #realtime-level-label{min-width:max-content;flex:0 0 auto;white-space:nowrap}" in styles
    assert ".realtime-audio-visual{display:grid;width:100%;max-width:100%;grid-template-columns:minmax(0,1fr) max-content" in mobile
    assert ".realtime-panel-head{display:grid;width:auto;min-width:0;grid-template-columns:minmax(0,1fr) max-content" in mobile
    assert ".realtime-modality-summary{min-width:0;max-width:100%;gap:4px;flex-wrap:wrap}" in mobile
    assert ".realtime-capability{min-width:0;max-width:100%" in mobile
    assert ".realtime-status{min-width:max-content;justify-self:end" in mobile
    assert ".realtime-layout{display:flex;height:100%;min-height:0;flex-direction:column" in mobile
    assert ".realtime-live-panel{display:grid;min-height:0;flex:1 1 auto;grid-template-rows:auto minmax(0,1fr) auto auto;overflow:hidden}" in mobile
    assert ".realtime-turn-panel{min-height:72px;flex:0 1 clamp(72px,22%,160px);overflow:hidden}" in mobile
    assert ".realtime-stage{width:auto;height:100%;max-width:none;max-height:100%;min-width:0;min-height:0;aspect-ratio:auto;justify-self:stretch;align-self:stretch" in mobile
    assert ".realtime-controls{width:auto;min-width:0;gap:7px" in mobile
    assert "--mobile-viewport-height" in source
    assert "window.visualViewport?.height" in source
    assert 'window.visualViewport?.addEventListener("resize", syncMobileViewportHeight' in source
    assert ":has(.realtime-video-preview:not(.hidden))" not in mobile
    media = (static_dir / "realtime_media.js").read_text(encoding="utf-8")
    assert "portrait_crop" not in media
    assert "portrait_crop: isPhoneLayout()" not in source
    assert "const sourceWidth = video.videoWidth" in media


def test_realtime_video_encoder_preserves_camera_aspect_ratio():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the browser media test")
    module = Path(__file__).parent / "static/realtime_media.js"
    script = r"""
      import { readFile } from "node:fs/promises";
      import process from "node:process";
      const source = await readFile(process.argv[1], "utf8");
      const encoded = Buffer.from(source).toString("base64");
      const { encodeRealtimeVideoFrame } = await import(`data:text/javascript;base64,${encoded}`);
      const calls = [];
      const context = { drawImage: (...args) => calls.push(args) };
      const canvas = {
        width: 0,
        height: 0,
        getContext: () => context,
        toDataURL: () => "data:image/jpeg;base64,frame",
      };
      const video = { videoWidth: 1920, videoHeight: 1080 };
      const result = encodeRealtimeVideoFrame(video, canvas, { max_edge: 960 });
      if (result !== "frame") process.exit(10);
      if (canvas.width !== 960 || canvas.height !== 540) process.exit(11);
      const draw = calls[0];
      if (!draw || draw[1] !== 0 || draw[2] !== 0) process.exit(12);
      if (draw[3] !== 1920 || draw[4] !== 1080) process.exit(13);
    """
    subprocess.run(
        [node, "--input-type=module", "-e", script, str(module)],
        check=True,
        capture_output=True,
        text=True,
    )


def test_realtime_proxy_recovers_one_accidental_query_encoding_layer(
    monkeypatch,
) -> None:
    model = ModelDefinition(
        model_id="vendor/demo-realtime",
        family="demo",
        source="http://127.0.0.1:18184/webui/config",
        service_id="demo-service",
        extra={
            "realtime": {
                "enabled": True,
                "transport": {"endpoint": "/v1/realtime"},
            }
        },
    )
    service = ServiceDefinition(
        service_id="demo-service",
        base_url="http://127.0.0.1:18184",
        source=model.source,
    )
    calls = []

    class Backend:
        async def resolve_model_route(self, model_id):
            calls.append(model_id)
            if model_id == model.model_id:
                return model, service, {}, None
            return None, None, None, CatalogIssue(
                "error",
                "unknown_model",
                f"model '{model_id}' is not in Entry config",
                field="model",
            )

    from omni_flow.deploy.webui import server

    monkeypatch.setattr(server, "catalog_backend", Backend())
    target = asyncio.run(
        _realtime_proxy_target(
            "vendor%2Fdemo-realtime",
            {"session_id": "session", "model": "untrusted-client-model"},
        )
    )

    assert calls == ["vendor%2Fdemo-realtime", "vendor/demo-realtime"]
    assert target.endswith("session_id=session&model=vendor%2Fdemo-realtime")


def test_entry_connection_get_query_updates_backend(monkeypatch) -> None:
    class Backend:
        entry_url = "http://127.0.0.1:8181"

        async def set_entry_url(self, value):
            self.entry_url = value.rstrip("/")
            return self.entry_url

        async def get_catalog(self, force_reload=False):
            return {"models": [{"id": "demo"}], "entry_url": self.entry_url}

    from omni_flow.deploy.webui import server

    backend = Backend()
    monkeypatch.setattr(server, "catalog_backend", backend)
    response = TestClient(app).get(
        "/api/entry", params={"entry_url": "http://127.0.0.1:18181"}
    )
    assert response.status_code == 200
    assert response.json()["entry_url"] == "http://127.0.0.1:18181"
    assert backend.entry_url == "http://127.0.0.1:18181"



def test_realtime_is_a_dedicated_page_not_a_chat_vad_control() -> None:
    webui_dir = Path(__file__).resolve().parent
    html = (webui_dir / "static/index.html").read_text(encoding="utf-8")
    script = (webui_dir / "static/app.js").read_text(encoding="utf-8")
    browser_vad = (webui_dir / "static/realtime_vad.js").read_text(encoding="utf-8")

    assert 'data-tab="realtime"' in html
    assert 'id="model-status-label"' in html
    assert "Loading models..." not in html
    assert 'fetch("api/entry", {' in script
    assert 'JSON.stringify({ entry_url: entryUrl })' in script
    assert 'fetch(`/api/' not in script
    assert 'fetch("/api/' not in script
    assert 'fetch("/v1/' not in script
    assert 'if (!state.models.length)' in script
    assert 'if (state.activeTab === "realtime") await ensureRealtimeSelection();' in script
    assert 'new URL("api/realtime", window.location.href)' in script
    assert 'from "./realtime_vad.js"' in script
    assert "class BrowserRmsVad" in browser_vad
    assert 'cache: "no-store"' in script
    assert 'className = "attachment-card-header"' in script
    assert 'preview.classList.add("composer-media-preview")' in script
    assert 'el.playsInline = true' in script
    assert 'body.className = mediaParts.length ? "body has-media" : "body"' in script
    chat_pane = html.split('id="pane-chat"', 1)[1].split('id="pane-realtime"', 1)[0]
    realtime_pane = html.split('id="pane-realtime"', 1)[1].split('id="pane-timeline"', 1)[0]
    assert 'id="btn-realtime"' not in chat_pane
    for element_id in (
        "btn-realtime", "realtime-video-preview", "realtime-meter-bar",
        "realtime-turns",
    ):
        assert f'id="{element_id}"' in realtime_pane
    assert 'state.activeTab === "realtime"' in script


def test_asr_webui_catalog_declares_chat_and_realtime_modes() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    model_files = [
        repo_root / f"omni_flow/examples/{family}/webui/model.yaml"
        for family in ("llama_moe_asr", "qwen3_asr", "whisper_asr")
    ]
    models = {}
    service_ids = set()
    backend = EntryCatalogBackend(backend_url="http://127.0.0.1:8181")

    for model_file in model_files:
        payload = yaml.safe_load(model_file.read_text(encoding="utf-8"))
        payload["_entry"] = {"api": "asr_ndjson"}
        snapshot, fingerprint = backend._snapshot_from_payload(
            payload, "http://127.0.0.1:8181/webui/config"
        )
        assert fingerprint
        service_ids.update(snapshot.services)
        models.update({model.model_id: model for model in snapshot.models})
        assert all(_is_asr_service(service) for service in snapshot.services.values())

    assert sorted(models) == [
        "llama-moe-asr-chat",
        "llama-moe-asr-realtime",
        "qwen3-asr-chat",
        "qwen3-asr-realtime",
        "whisper-asr-chat",
        "whisper-asr-realtime",
    ]
    for family in ("llama-moe-asr", "qwen3-asr", "whisper-asr"):
        assert models[f"{family}-chat"].extra["realtime"]["enabled"] is False
        realtime = models[f"{family}-realtime"].extra["realtime"]
        assert realtime["enabled"] is True
        assert realtime["vad"]["enabled"] is True
        assert realtime["vad"]["strategy"] == "browser_rms_vad"
        assert realtime["video"]["enabled"] is False
    assert service_ids == {
        "llama-moe-asr-local",
        "qwen3-asr-local",
        "whisper-asr-local",
    }
