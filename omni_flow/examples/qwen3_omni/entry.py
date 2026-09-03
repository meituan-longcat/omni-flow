"""OpenAI-compatible text + audio entry for Qwen3-Omni."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import time
import uuid
from typing import Any, Dict

from aiohttp import WSMsgType, web

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.compute_flow.realtime import (
    OrderedRealtimeGraphQueue,
    RealtimeJsonWriter,
    RealtimePrefillGate,
    RealtimePrefillPolicy,
    RealtimeSessionRegistry,
    RealtimeWork,
    create_vad_provider,
    create_video_sampler_provider,
    decode_base64_jpeg,
    resolve_server_vad_options,
    resolve_realtime_session_id,
)
from omni_flow.examples.qwen3_omni.role_impl.request import normalize_chat_request
from omni_flow.examples.qwen3_omni.realtime_playback import QwenPlaybackLedger
from omni_flow.utils.http_server import HttpServer


class Qwen3OmniEntry(EntryImpl):
    MODEL_IDS = (
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        "qwen3-omni",
    )
    WEBUI_API = "openai_chat_audio"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    DEFAULT_SAMPLE_RATE = 24000
    # These are successful control-plane terminals.  They must roll playback
    # and KV history back through response.cancelled, but must never be exposed
    # as inference failures to the native duplex client.
    REALTIME_CANCEL_REASONS = frozenset(
        {
            "realtime_cancel",
            "realtime_barge_in",
            "realtime_reset",
            "realtime_socket_closed",
            "user_cancel",
            "user_interrupt",
        }
    )

    def __init__(self, graph_path, config: Dict, **kwargs) -> None:
        self._realtime_sessions = RealtimeSessionRegistry()
        self._realtime_committed_steps: dict[str, int] = {}
        super().__init__(
            graph_path=graph_path,
            config=config,
            auto_start_outer_http=False,
            **kwargs,
        )
        host, port = self.resolve_entry_bind("0.0.0.0", 8184)
        self.outer_http_server = HttpServer(host=host, port=port)
        self.mount_webui_http(self.outer_http_server)
        self.outer_http_server.register_route(
            "POST", "/v1/chat/completions", self._chat_completions
        )
        self.outer_http_server.register_route(
            "GET", "/v1/realtime", self._realtime
        )
        self.outer_http_server.register_route("POST", "/request", self._handle_http_request)
        self.mount_timeline_http(self.outer_http_server)
        self.mount_function_trace_http(self.outer_http_server)
        self.outer_http_server.start()

    @staticmethod
    def _completion_chunk(
        request_id: str,
        model: str,
        *,
        delta: dict[str, Any],
        finish_reason: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": request_id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                }
            ],
        }

    async def _chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
            normalized = normalize_chat_request(body)
        except Exception as exc:
            return web.json_response(
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
                status=400,
            )
        model = str(body.get("model") or self.MODEL_IDS[0])
        request_id = f"chatcmpl-{uuid.uuid4().hex}"
        metadata = body.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        session_id = str(
            body.get("session_id")
            or metadata.get("session_id")
            or request_id
        )
        stream = bool(normalized.get("stream", False))
        response: web.StreamResponse | None = None
        if stream:
            response = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream",
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                },
            )
            await response.prepare(request)

        text_parts: list[str] = []
        pcm_parts: list[bytes] = []
        sample_rate = self.DEFAULT_SAMPLE_RATE
        terminal_sent = False

        async def emit(payload: dict[str, Any]) -> bool:
            if response is None:
                return True
            try:
                await response.write(
                    b"data: "
                    + json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    + b"\n\n"
                )
                return True
            except (ConnectionError, ConnectionResetError, RuntimeError):
                return False

        async def on_result(result) -> bool:
            nonlocal sample_rate, terminal_sent
            values, _finish = self.resolved_graph_result_payload(result)
            text = self.graph_http_output_text(values)
            if text:
                text_parts.append(text)
                if not await emit(
                    self._completion_chunk(
                        request_id, model, delta={"content": text}
                    )
                ):
                    return False
            if values.get("audio_parts") is not None:
                sample_rate = int(values.get("sample_rate", sample_rate))
                pcm = self.audio_pcm16_bytes(values["audio_parts"])
                pcm_parts.append(pcm)
                if not await emit(
                    self._completion_chunk(
                        request_id,
                        model,
                        delta={
                            "audio": {
                                "data": base64.b64encode(pcm).decode("ascii"),
                                "mime_type": "audio/pcm",
                                "format": "pcm_s16le",
                                "sample_rate": sample_rate,
                                "channels": 1,
                                "bit_depth": 16,
                            }
                        },
                    )
                ):
                    return False
            if result.is_system_finish and not terminal_sent:
                terminal_sent = True
                return await emit(
                    self._completion_chunk(
                        request_id,
                        model,
                        delta={},
                        finish_reason="stop",
                    )
                )
            return True

        try:
            await self.graph_call_with_cancel(
                "chat",
                session_id,
                {"input_request": normalized},
                on_result=on_result,
                meta={"session_id": session_id},
                timeout=body.get("timeout", 600),
                transport=request.transport,
            )
        except Exception as exc:
            if response is None:
                return web.json_response(
                    {"error": {"message": str(exc), "type": "server_error"}},
                    status=500,
                )
            await emit({"error": {"message": str(exc), "type": "server_error"}})

        if response is not None:
            try:
                await response.write(b"data: [DONE]\n\n")
                await response.write_eof()
            except (ConnectionError, ConnectionResetError, RuntimeError):
                pass
            return response

        audio = None
        if pcm_parts:
            wav = self.audio_wav_bytes(b"".join(pcm_parts), sample_rate)
            audio = {
                "data": base64.b64encode(wav).decode("ascii"),
                "mime_type": "audio/wav",
                "format": "wav",
                "sample_rate": sample_rate,
                "channels": 1,
                "bit_depth": 16,
            }
        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if audio is not None:
            message["audio"] = audio
        return web.json_response(
            {
                "id": request_id,
                "object": "chat.completion",
                "model": model,
                "choices": [
                    {"index": 0, "message": message, "finish_reason": "stop"}
                ],
            }
        )

    def _realtime_config(self, model_id: str | None) -> dict[str, Any]:
        models = list(getattr(self, "webui_config", {}).get("models") or [])
        selected = next(
            (row for row in models if str(row.get("id")) == str(model_id)),
            models[0] if models else None,
        )
        public_config = dict((selected or {}).get("realtime") or {})
        if not public_config.get("enabled"):
            raise ValueError("Qwen3-Omni realtime is not enabled")
        runtime_config = self.config.get("realtime") or {}
        if not isinstance(runtime_config, dict):
            raise TypeError("entry.realtime must be a mapping")

        # webui/model.yaml owns only the browser-visible wire/capture contract.
        # Entry policy is merged from config.yaml and never published through
        # /webui/config. Nested VAD/video policy augments their public shape.
        realtime = dict(public_config)
        for key, value in runtime_config.items():
            if key in {"vad", "video"}:
                if not isinstance(value, dict):
                    raise TypeError(f"entry.realtime.{key} must be a mapping")
                realtime[key] = {**dict(realtime.get(key) or {}), **value}
            else:
                realtime[key] = value

        transport = public_config.get("transport") or {}
        if isinstance(transport, str):
            transport = {"mode": transport}
        mode = str(transport.get("mode") or "").lower()
        if mode != "websocket_turns":
            raise ValueError(f"Qwen3-Omni entry cannot serve realtime mode {mode!r}")
        realtime["transport"] = dict(transport)
        return realtime

    @staticmethod
    def _decode_realtime_bytes(value: Any, *, field: str) -> bytes:
        if not isinstance(value, str):
            raise ValueError(f"{field} must be base64")
        try:
            return base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"{field} is not valid base64") from exc

    async def _realtime(self, request: web.Request) -> web.WebSocketResponse:
        """Continuous capture with pluggable server VAD and sampled video.

        This transport segments turns only.  The graph remains an ordinary
        session-scoped Qwen3-Omni chat graph, so every committed utterance is
        eligible for page-aligned reuse in the Thinker and Talker's independent
        cache namespaces under the same external session ID. Native
        frame-clocked full duplex remains a separate transport mode.
        """

        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=24 * 1024 * 1024)
        await ws.prepare(request)
        session_id = resolve_realtime_session_id(request.query.get("session_id"))
        attachment = await self._realtime_sessions.claim_after_detach(
            session_id,
            timeout_s=3.0,
        )
        if attachment is None:
            await ws.send_json(
                {
                    "type": "error",
                    "session_id": session_id,
                    "message": "realtime session is already attached",
                    "fatal": True,
                }
            )
            await ws.close()
            return ws
        model_id = str(request.query.get("model") or self.MODEL_IDS[0])
        active: dict[str, str | None] = {"gc_id": None, "generation_id": None}
        runtime: dict[str, Any] = {"voice": "Ethan", "instructions": ""}
        writer = RealtimeJsonWriter(ws, session_id)
        send = writer.send

        try:
            config = self._realtime_config(model_id)
            transport = dict(config["transport"])
            runtime["voice"] = str(transport.get("voice") or "Ethan")
            runtime["instructions"] = str(config.get("instructions") or "")
            vad_config = dict(config.get("vad") or {})
            if str(vad_config.get("location") or "server") != "server":
                raise ValueError("this WebSocket endpoint requires server-side VAD")
            client_profile = str(request.query.get("client_profile") or "desktop").lower()
            requested_vad_profile = str(request.query.get("vad_profile") or "auto")
            provider_options, vad_profile = resolve_server_vad_options(
                vad_config,
                client_profile=client_profile,
                requested_profile=requested_vad_profile,
            )
            vad = create_vad_provider(
                str(vad_config.get("provider") or vad_config.get("strategy") or "silero"),
                provider_options,
            )
            video_config = dict(config.get("video") or {})
            video_sampler = create_video_sampler_provider(
                str(video_config.get("provider") or "sampled_frames"),
                video_config,
            )
            interrupt_on_speech = bool(vad_config.get("interrupt_on_speech", True))
            prefill_gate = RealtimePrefillGate(
                RealtimePrefillPolicy.from_config(config.get("prefill"))
            )
            playback_alignment_lag_tokens = max(
                0, int(config.get("playback_alignment_lag_tokens", 2))
            )
            playback_codec_chunk_frames = max(
                1, int(config.get("playback_codec_chunk_frames", 5))
            )
            thinker_sampling = dict(config.get("sampling_params") or {})
            talker_sampling = dict(config.get("talker_sampling_params") or {})
        except Exception as exc:
            await send("error", message=str(exc), fatal=True)
            await writer.close()
            await ws.close()
            attachment.release()
            return ws

        speech_started_ms = 0
        speech_active = False
        history = {
            "committed_step": int(self._realtime_committed_steps.get(session_id, 0))
        }
        playback: dict[str, QwenPlaybackLedger] = {}
        cancelled_events_sent: set[str] = set()
        latest_generation_id: str | None = None
        # A VAD transition alone cannot prove that playback-overlapping audio
        # is an intended interruption: pauses can split one user utterance,
        # and device noise or loopback can also start a second segment. The
        # browser confirms a real barge-in with response.cancel after its
        # playback-reference-aware energy gate passes.
        barge_in: dict[str, Any] = {
            "candidate_generation_id": None,
            "confirmed": False,
        }
        prefill: dict[str, Any] = {"task": None, "gc_id": None, "sequence": 0}

        def set_committed_step(step: int) -> None:
            normalized_step = max(0, int(step))
            history["committed_step"] = normalized_step
            self._realtime_committed_steps[session_id] = normalized_step

        def rollback_unplayed_generation(generation_id: str | None) -> bool:
            if not generation_id:
                return False
            state = playback.get(str(generation_id))
            if state is None:
                return False
            if not state.still_playing:
                return False
            state.cancelled = True
            set_committed_step(state.rollback_step)
            return True

        async def send_generation_cancelled(generation_id: str | None) -> bool:
            """Publish one idempotent cancellation acknowledgement."""

            if not generation_id:
                return False
            normalized_id = str(generation_id)
            state = playback.get(normalized_id)
            if state is None:
                return False
            state.cancelled = True
            set_committed_step(state.rollback_step)
            if normalized_id in cancelled_events_sent:
                return False
            cancelled_events_sent.add(normalized_id)
            await send(
                "response.cancelled",
                generation_id=normalized_id,
                played_samples=state.played_samples,
                generated_samples=state.generated_samples,
                rollback_step=state.rollback_step,
            )
            return True

        def build_graph_request(
            audio: bytes,
            images: list[bytes],
            *,
            base_step: int,
            prefill_only: bool,
        ) -> dict[str, Any]:
            wav = self.audio_wav_bytes(audio, vad.sample_rate_hz)
            content: list[dict[str, Any]] = [
                {
                    "type": "audio_url",
                    "audio_url": {
                        "url": "data:audio/wav;base64,"
                        + base64.b64encode(wav).decode("ascii")
                    },
                }
            ]
            content.extend(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(image).decode("ascii")
                    },
                }
                for image in images
            )
            messages: list[dict[str, Any]] = []
            if runtime["instructions"]:
                messages.append(
                    {"role": "system", "content": str(runtime["instructions"])}
                )
            messages.append({"role": "user", "content": content})
            sampling = dict(thinker_sampling)
            sampling["max_new_tokens"] = (
                0 if prefill_only else int(sampling.get("max_new_tokens", 2048))
            )
            extra: dict[str, Any] = {
                "realtime": True,
                "realtime_prefill": bool(prefill_only),
                "codec_chunk_frames": playback_codec_chunk_frames,
            }
            if talker_sampling:
                extra["talker_sampling_params"] = dict(talker_sampling)
            return normalize_chat_request(
                {
                    "model": model_id,
                    "messages": messages,
                    "modalities": ["text"] if prefill_only else ["text", "audio"],
                    "voice": runtime["voice"],
                    "stream": True,
                    "step": int(base_step),
                    "sampling_params": sampling,
                    "input_extra_infos": extra,
                }
            )

        async def cancel_prefill(reason: str) -> None:
            task = prefill.get("task")
            if isinstance(task, asyncio.Task):
                # This task owns graph_call_with_cancel(), so cancelling it is
                # the shortest safe path to the graph owner's local fence and
                # terminal drain.  Issuing a second distributed wait=True
                # cancellation while that same result consumer is unwinding
                # can create an asyncio wait cycle in a remote role.
                if not task.done():
                    task.cancel(reason)
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            prefill["task"] = None
            prefill["gc_id"] = None

        async def run_prefill(
            audio: bytes,
            images: list[bytes],
            base_step: int,
            sequence: int,
        ) -> None:
            gc_id = uuid.uuid4().hex
            prefill["gc_id"] = gc_id
            started = time.monotonic()
            try:
                await send(
                    "input_audio_buffer.prefill_started",
                    prefill_sequence=sequence,
                    audio_ms=round(len(audio) / 2 * 1000 / vad.sample_rate_hz),
                    video_frames=len(images),
                )
                normalized = build_graph_request(
                    audio, images, base_step=base_step, prefill_only=True
                )

                async def discard_result(_result) -> bool:
                    return True

                await self.graph_call_with_cancel(
                    "chat",
                    session_id,
                    {"input_request": normalized},
                    on_result=discard_result,
                    meta={"session_id": session_id, "realtime_prefill": True},
                    timeout=600,
                    gc_id=gc_id,
                    transport=ws,
                )
                await send(
                    "input_audio_buffer.prefill_done",
                    prefill_sequence=sequence,
                    elapsed_ms=round((time.monotonic() - started) * 1000),
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await send(
                    "input_audio_buffer.prefill_failed",
                    prefill_sequence=sequence,
                    message=str(exc),
                )
            finally:
                if prefill.get("gc_id") == gc_id:
                    prefill["gc_id"] = None

        def maybe_schedule_prefill(now_ms: int) -> None:
            if active.get("gc_id"):
                return
            if (
                barge_in.get("candidate_generation_id")
                and not barge_in.get("confirmed")
            ):
                # Do not spend encoder/Thinker work on an unconfirmed playback
                # overlap. A confirmed interruption can still prefill audio
                # accumulated by the authoritative server VAD.
                return
            task = prefill.get("task")
            if isinstance(task, asyncio.Task) and not task.done():
                return
            current_audio = getattr(vad, "current_audio", lambda: b"")()
            if not current_audio:
                return
            images = video_sampler.take_for_turn(speech_started_ms, now_ms)
            audio_ms = round(len(current_audio) / 2 * 1000 / vad.sample_rate_hz)
            if not prefill_gate.should_schedule(
                now_ms=now_ms,
                audio_ms=audio_ms,
                video_frames=len(images),
            ):
                return
            prefill_gate.mark_scheduled(
                now_ms=now_ms,
                audio_ms=audio_ms,
                video_frames=len(images),
            )
            prefill["sequence"] = int(prefill["sequence"]) + 1
            prefill["task"] = asyncio.create_task(
                run_prefill(
                    current_audio,
                    images,
                    int(history["committed_step"]),
                    int(prefill["sequence"]),
                ),
                name=f"qwen-realtime-prefill:{session_id}",
            )

        async def run_turn(
            audio: bytes, images: list[bytes], turn_no: int, work: RealtimeWork
        ) -> None:
            generation_id = f"realtime-{turn_no}-{uuid.uuid4().hex}"
            gc_id = uuid.uuid4().hex
            active["gc_id"] = gc_id
            active["generation_id"] = generation_id
            base_step = int(history["committed_step"])
            normalized = build_graph_request(
                audio, images, base_step=base_step, prefill_only=False
            )
            playback[generation_id] = QwenPlaybackLedger(base_step=base_step)
            while len(playback) > 32:
                oldest_generation = next(iter(playback))
                if oldest_generation == generation_id:
                    break
                playback.pop(oldest_generation, None)
                cancelled_events_sent.discard(oldest_generation)
            nonlocal latest_generation_id
            latest_generation_id = generation_id
            await send(
                "response.created",
                generation_id=generation_id,
                turn=turn_no,
                video_frames=len(images),
            )
            outcome: dict[str, Any] = {"error": None}
            audio_seq = 0

            async def on_result(result) -> bool:
                nonlocal audio_seq
                if work.epoch != turns.epoch:
                    return False
                state = playback[generation_id]
                # A graph failure is not a user interruption. Returning False
                # here would invoke on_cancel(), roll the playback ledger
                # back, and make the WebUI label the failed turn Interrupted.
                # Retire the failed result normally and surface its real error
                # once graph_call_with_cancel has finished consuming it.
                if not result.success:
                    error = str(result.error or "Qwen3-Omni graph call failed")
                    if error in self.REALTIME_CANCEL_REASONS:
                        await on_cancel()
                    else:
                        outcome["error"] = error
                    result.release()
                    return True
                values, _finish = self.resolved_graph_result_payload(result)
                if state.cancelled:
                    return False
                if (
                    values.get("step") is not None
                    or values.get("output_tokens") is not None
                ):
                    state.record_thinker(
                        values.get("output_tokens"), values.get("step")
                    )
                text = self.graph_http_output_text(values)
                if text:
                    await send(
                        "response.text.delta",
                        generation_id=generation_id,
                        text=text,
                    )
                if values.get("audio_parts") is not None:
                    rate = int(values.get("sample_rate", self.DEFAULT_SAMPLE_RATE))
                    pcm = self.audio_pcm16_bytes(values["audio_parts"])
                    checkpoint = state.record_audio(
                        audio_seq,
                        pcm_samples=len(pcm) // 2,
                        sample_rate=rate,
                        decoder_metadata=values.get("decoder_metadata"),
                        alignment_lag_tokens=playback_alignment_lag_tokens,
                    )
                    await send(
                        "response.audio.delta",
                        generation_id=generation_id,
                        format="pcm_s16le",
                        sample_rate=rate,
                        audio_seq=audio_seq,
                        pcm_end_sample=state.generated_samples,
                        audio_end_ms=round(
                            state.generated_samples * 1000 / rate
                        ),
                        **checkpoint,
                        audio=base64.b64encode(pcm).decode("ascii"),
                    )
                    audio_seq += 1
                if result.is_system_finish and not state.done:
                    state.done = True
                    if state.candidate_step is not None:
                        set_committed_step(state.candidate_step)
                    await send("response.done", generation_id=generation_id)
                return True

            async def on_cancel() -> None:
                await send_generation_cancelled(generation_id)

            try:
                await self.graph_call_with_cancel(
                    "chat",
                    session_id,
                    {"input_request": normalized},
                    on_result=on_result,
                    meta={"session_id": session_id},
                    timeout=600,
                    gc_id=gc_id,
                    transport=ws,
                    on_cancel=on_cancel,
                )
                if outcome["error"]:
                    await send(
                        "error",
                        generation_id=generation_id,
                        message=str(outcome["error"]),
                        fatal=False,
                    )
            except Exception as exc:
                outcome["error"] = str(exc)
                await send(
                    "error",
                    generation_id=generation_id,
                    message=str(exc),
                    fatal=False,
                )
            finally:
                if active.get("gc_id") == gc_id:
                    active["gc_id"] = None
                    active["generation_id"] = None

        async def run_work(work: RealtimeWork) -> None:
            audio, images, turn_no = work.payload
            await run_turn(audio, images, turn_no, work)

        async def work_error(work: RealtimeWork, exc: BaseException) -> None:
            await send(
                "error",
                turn=int(work.payload[2]),
                message=str(exc),
                fatal=False,
            )

        turns = OrderedRealtimeGraphQueue(
            session_id, run_work, max_pending=8, on_error=work_error
        )
        turns.start()
        drain_notifications: set[asyncio.Task[None]] = set()

        def drain_notification_done(task: asyncio.Task[None]) -> None:
            drain_notifications.discard(task)
            if not task.cancelled():
                task.exception()

        def notify_when_drained() -> None:
            async def notify() -> None:
                await turns.drain()
                await send("input_audio_buffer.drained")

            task = asyncio.create_task(
                notify(), name=f"qwen-realtime-commit-drain:{session_id}"
            )
            drain_notifications.add(task)
            task.add_done_callback(drain_notification_done)

        await send(
            "session.created",
            generation_id=str(request.query.get("generation_id") or session_id),
            transport="websocket_turns",
            vad={
                "location": "server",
                "client_profile": client_profile,
                "profile": vad_profile,
                "provider": str(
                    getattr(
                        vad,
                        "provider_name",
                        vad_config.get("provider") or "silero",
                    )
                ),
            },
            input_format="pcm_s16le",
            output_format="pcm_s16le",
            sample_rate=vad.sample_rate_hz,
            frame_samples=vad.frame_samples,
            prefill={
                "enabled": prefill_gate.policy.enabled,
                "interval_ms": prefill_gate.policy.interval_ms,
                "min_audio_ms": prefill_gate.policy.min_audio_ms,
                "min_audio_growth_ms": prefill_gate.policy.min_audio_growth_ms,
                "min_video_frames": prefill_gate.policy.min_video_frames,
                "min_video_growth_frames": prefill_gate.policy.min_video_growth_frames,
                "max_prefills_per_turn": prefill_gate.policy.max_prefills_per_turn,
            },
            playback={
                "codec_chunk_frames": playback_codec_chunk_frames,
                "alignment_lag_tokens": playback_alignment_lag_tokens,
            },
        )
        turn_no = 0
        try:
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    if message.type in {WSMsgType.CLOSE, WSMsgType.CLOSED, WSMsgType.ERROR}:
                        break
                    continue
                try:
                    event = json.loads(message.data)
                    kind = str(event.get("type") or "")
                    if kind == "session.update":
                        if event.get("voice") is not None:
                            runtime["voice"] = str(event["voice"])
                        if (
                            config.get("allow_instruction_override", False)
                            and event.get("instructions") is not None
                        ):
                            runtime["instructions"] = str(event["instructions"])
                        # The fixed system prompt is Entry policy, not browser
                        # state. Confirm mutable fields without disclosing it.
                        await send("session.updated", voice=runtime["voice"])
                    elif kind == "input_audio_buffer.append":
                        if str(event.get("format") or "pcm_s16le") != "pcm_s16le":
                            raise ValueError("server VAD input format must be pcm_s16le")
                        if int(event.get("sample_rate", vad.sample_rate_hz)) != vad.sample_rate_hz:
                            raise ValueError(f"server VAD input sample_rate must be {vad.sample_rate_hz}")
                        raw = self._decode_realtime_bytes(event.get("audio"), field="audio")
                        transitions = vad.push(raw)
                        for transition in transitions:
                            now_ms = int(time.monotonic() * 1000)
                            if transition.kind == "speech_started":
                                speech_started_ms = now_ms
                                speech_active = True
                                candidate_generation_id = None
                                immediate_interrupt_generation_id = None
                                if interrupt_on_speech:
                                    possible_generation_id = (
                                        active.get("generation_id")
                                        or latest_generation_id
                                    )
                                    possible_state = playback.get(
                                        str(possible_generation_id or "")
                                    )
                                    if (
                                        possible_state is not None
                                        and possible_state.still_playing
                                    ):
                                        # Before any assistant PCM exists,
                                        # resumed speech cannot be playback
                                        # overlap and should interrupt at once.
                                        # Once audio has started, require the
                                        # browser confirmation gate.
                                        if possible_state.generated_samples > 0:
                                            candidate_generation_id = str(
                                                possible_generation_id
                                            )
                                        else:
                                            immediate_interrupt_generation_id = str(
                                                possible_generation_id
                                            )
                                barge_in["candidate_generation_id"] = (
                                    candidate_generation_id
                                )
                                barge_in["confirmed"] = False
                                if candidate_generation_id is None:
                                    prefill_gate.begin_turn(now_ms)
                                await send(
                                    "input_audio_buffer.speech_started",
                                    probability=transition.probability,
                                    # This is deliberately not an interruption
                                    # acknowledgement. The client must confirm
                                    # it before either playback or graph state
                                    # is cancelled.
                                    barge_in_candidate_generation_id=(
                                        candidate_generation_id
                                    ),
                                    interrupted_generation_id=(
                                        immediate_interrupt_generation_id
                                    ),
                                )
                                if immediate_interrupt_generation_id:
                                    interrupted = rollback_unplayed_generation(
                                        immediate_interrupt_generation_id
                                    )
                                    gc_id = active.get("gc_id")
                                    if gc_id:
                                        await self.cancel_graph_call(
                                            session_id,
                                            str(gc_id),
                                            wait=True,
                                            reason="realtime_barge_in",
                                        )
                                    if interrupted:
                                        await send_generation_cancelled(
                                            immediate_interrupt_generation_id
                                        )
                                        await turns.reset(
                                            reset_sequence=False,
                                            cancel_active=False,
                                        )
                            elif transition.kind == "speech_stopped" and transition.audio:
                                speech_active = False
                                prefill_gate.end_turn()
                                await cancel_prefill("realtime_prefill_commit")
                                discard_echo = bool(
                                    barge_in.get("candidate_generation_id")
                                    and not barge_in.get("confirmed")
                                )
                                if discard_echo:
                                    await send(
                                        "input_audio_buffer.speech_stopped",
                                        probability=transition.probability,
                                        discarded_reason="unconfirmed_playback_overlap",
                                    )
                                else:
                                    turn_no += 1
                                    images = video_sampler.take_for_turn(
                                        speech_started_ms, now_ms
                                    )
                                    await send(
                                        "input_audio_buffer.speech_stopped",
                                        turn=turn_no,
                                        probability=transition.probability,
                                        video_frames=len(images),
                                        format="pcm_s16le",
                                        sample_rate=vad.sample_rate_hz,
                                        audio=base64.b64encode(
                                            transition.audio
                                        ).decode("ascii"),
                                    )
                                    await turns.submit(
                                        (transition.audio, images, turn_no)
                                    )
                                barge_in["candidate_generation_id"] = None
                                barge_in["confirmed"] = False
                        if speech_active:
                            maybe_schedule_prefill(int(time.monotonic() * 1000))
                    elif kind == "input_video_frame.append":
                        if not video_config.get("enabled"):
                            continue
                        jpeg = decode_base64_jpeg(event.get("image"))
                        # Audio/VAD windows use the server monotonic clock. A
                        # browser performance.now() value has a different
                        # origin and must not be compared with that timeline.
                        timestamp_ms = int(time.monotonic() * 1000)
                        video_sampler.push(jpeg, timestamp_ms)
                        if speech_active:
                            maybe_schedule_prefill(timestamp_ms)
                    elif kind == "input_video_buffer.clear":
                        video_sampler.reset()
                        await send("input_video_buffer.cleared")
                    elif kind == "input_audio_buffer.commit":
                        for transition in vad.flush():
                            if transition.kind == "speech_stopped" and transition.audio:
                                now_ms = int(time.monotonic() * 1000)
                                speech_active = False
                                prefill_gate.end_turn()
                                await cancel_prefill("realtime_prefill_commit")
                                discard_echo = bool(
                                    barge_in.get("candidate_generation_id")
                                    and not barge_in.get("confirmed")
                                )
                                if discard_echo:
                                    await send(
                                        "input_audio_buffer.speech_stopped",
                                        probability=transition.probability,
                                        discarded_reason=(
                                            "unconfirmed_playback_overlap"
                                        ),
                                    )
                                else:
                                    turn_no += 1
                                    images = video_sampler.take_for_turn(
                                        speech_started_ms, now_ms
                                    )
                                    await send(
                                        "input_audio_buffer.speech_stopped",
                                        turn=turn_no,
                                        probability=transition.probability,
                                        video_frames=len(images),
                                        format="pcm_s16le",
                                        sample_rate=vad.sample_rate_hz,
                                        audio=base64.b64encode(
                                            transition.audio
                                        ).decode("ascii"),
                                    )
                                    await turns.submit(
                                        (transition.audio, images, turn_no)
                                    )
                                barge_in["candidate_generation_id"] = None
                                barge_in["confirmed"] = False
                        await send("input_audio_buffer.committed", queued_turns=turns.pending)
                        # A commit acknowledges that no more input is pending;
                        # it does not mean the queued graph call has completed.
                        # Draining inline would stop this receive loop from
                        # processing playback.ack/response.cancel while the
                        # model is speaking. Notify asynchronously instead.
                        notify_when_drained()
                    elif kind == "playback.ack":
                        generation_id = str(event.get("generation_id") or "")
                        state = playback.get(generation_id)
                        if state is None:
                            raise ValueError("playback.ack references an unknown generation")
                        audio_seq = int(event.get("audio_seq", -1))
                        played_samples = int(event.get("played_samples", -1))
                        thinker_step = state.acknowledge(audio_seq, played_samples)
                        await send(
                            "playback.acknowledged",
                            generation_id=generation_id,
                            audio_seq=audio_seq,
                            played_samples=state.played_samples,
                            generated_samples=state.generated_samples,
                            thinker_step=thinker_step,
                        )
                    elif kind == "response.cancel":
                        requested_generation_id = str(
                            event.get("generation_id")
                            or active.get("generation_id")
                            or latest_generation_id
                            or ""
                        )
                        if (
                            speech_active
                            and requested_generation_id
                            == barge_in.get("candidate_generation_id")
                        ):
                            barge_in["confirmed"] = True
                            prefill_gate.begin_turn(int(time.monotonic() * 1000))
                        interrupted = rollback_unplayed_generation(
                            requested_generation_id
                        )
                        is_active_generation = (
                            requested_generation_id
                            and requested_generation_id
                            == active.get("generation_id")
                        )
                        gc_id = active.get("gc_id") if is_active_generation else None
                        if gc_id is not None:
                            await self.cancel_graph_call(
                                session_id, str(gc_id), wait=True, reason="realtime_cancel"
                            )
                        if interrupted:
                            await send_generation_cancelled(requested_generation_id)
                            await turns.reset(
                                reset_sequence=False,
                                cancel_active=False,
                            )
                    elif kind == "session.reset":
                        await cancel_prefill("realtime_prefill_reset")
                        gc_id = active.get("gc_id")
                        if gc_id:
                            await self.cancel_graph_call(
                                session_id, str(gc_id), wait=True, reason="realtime_reset"
                            )
                        vad.reset()
                        video_sampler.reset()
                        speech_active = False
                        prefill_gate.end_turn()
                        set_committed_step(0)
                        playback.clear()
                        latest_generation_id = None
                        barge_in["candidate_generation_id"] = None
                        barge_in["confirmed"] = False
                        await turns.reset(reset_sequence=True)
                        await send("session.reset")
                    else:
                        raise ValueError(f"unsupported realtime event {kind!r}")
                except Exception as exc:
                    await send("error", message=str(exc), fatal=False)
        finally:
            for task in tuple(drain_notifications):
                task.cancel()
            if drain_notifications:
                await asyncio.gather(
                    *tuple(drain_notifications), return_exceptions=True
                )
            with contextlib.suppress(Exception):
                await cancel_prefill("realtime_prefill_socket_closed")
            rollback_unplayed_generation(
                active.get("generation_id") or latest_generation_id
            )
            gc_id = active.get("gc_id")
            if gc_id:
                try:
                    await self.cancel_graph_call(
                        session_id, str(gc_id), wait=False, reason="realtime_socket_closed"
                    )
                except Exception:
                    pass
            await turns.close()
            await writer.close()
            attachment.release()
            if not ws.closed:
                await ws.close()
        return ws


__all__ = ["Qwen3OmniEntry"]
