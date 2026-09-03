"""MiniCPM-o 4.5 graph HTTP entry with session playback checkpoints."""

from __future__ import annotations

import base64
import asyncio
import contextlib
import json
from collections import OrderedDict
from pathlib import Path
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping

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
    decode_base64_pcm,
    resolve_server_vad_options,
    resolve_realtime_session_id,
)
from omni_flow.examples.minicpmo_4_5.realtime_playback import (
    MiniCPMPlaybackLedger,
)


@dataclass(frozen=True)
class PlaybackCheckpoint:
    playback_step: int
    thinker_step: int
    talker_step: int
    generation_id: str
    decoder_sequence_no: int


@dataclass
class _SessionPlaybackState:
    next_playback_step: int = 0
    latest_played_step: int = -1
    latest_generated: PlaybackCheckpoint | None = None
    checkpoints: dict[int, PlaybackCheckpoint] = field(default_factory=dict)


def _mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise TypeError(f"{field_name} must be an object")
    return dict(value)


def _checkpoint_metadata(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    rows = value if isinstance(value, list) else [value]
    for row in reversed(rows):
        if isinstance(row, Mapping) and {
            "thinker_step",
            "talker_step",
        }.issubset(row):
            return dict(row)
    return None


class MiniCPMO45Entry(EntryImpl):
    MODEL_IDS = ("MiniCPM-o-4_5", "openbmb/MiniCPM-o-4_5")
    WEBUI_API = "graph_ndjson"
    SERVER_REGISTER_QUERY_INTERVAL = 0.1
    REALTIME_INPUT_SAMPLE_RATE = 16000
    REALTIME_UNIT_SAMPLES = 16000

    def mount_webui_http(self, http_server, *, mount_models: bool = True) -> None:
        super().mount_webui_http(http_server, mount_models=mount_models)
        http_server.register_route("GET", "/v1/realtime", self._handle_realtime)

    def finish_request(self, meta, input_params):
        """Collapse mutually exclusive text/audio completion paths."""
        del meta
        values = self.memory_manager.get_real_tensor(input_params)
        if not any(bool(value) for value in values.values()):
            return
        yield self.memory_manager.wrap_output_for_return({"request_finish": True})

    def __init__(self, *args, **kwargs) -> None:
        self._playback_lock = threading.RLock()
        self._playback_states: dict[str, _SessionPlaybackState] = {}
        self._realtime_sessions = RealtimeSessionRegistry()
        # Keep only a bounded marker for sessions whose official system turn
        # has already been committed.  WebUI clients create a new id on Clear,
        # so an unbounded set would retain dead browser sessions forever.
        self._realtime_initialized_sessions: OrderedDict[str, None] = OrderedDict()
        self._realtime_committed_steps: OrderedDict[str, int] = OrderedDict()
        self._realtime_committed_talker_steps: OrderedDict[str, int] = OrderedDict()
        super().__init__(*args, **kwargs)

    def _set_realtime_committed_step(self, session_id: str, step: int) -> None:
        self._realtime_committed_steps[str(session_id)] = max(0, int(step))
        self._realtime_committed_steps.move_to_end(str(session_id))
        while len(self._realtime_committed_steps) > 4096:
            self._realtime_committed_steps.popitem(last=False)

    def _set_realtime_committed_talker_step(
        self, session_id: str, step: int
    ) -> None:
        self._realtime_committed_talker_steps[str(session_id)] = max(
            0, int(step)
        )
        self._realtime_committed_talker_steps.move_to_end(str(session_id))
        while len(self._realtime_committed_talker_steps) > 4096:
            self._realtime_committed_talker_steps.popitem(last=False)

    def _state(self, session_id: str) -> _SessionPlaybackState:
        with self._playback_lock:
            return self._playback_states.setdefault(
                str(session_id), _SessionPlaybackState()
            )

    def resolve_played_step(
        self, session_id: str, played_step: int
    ) -> PlaybackCheckpoint:
        played_step = int(played_step)
        with self._playback_lock:
            state = self._playback_states.get(str(session_id))
            if state is None or played_step not in state.checkpoints:
                raise ValueError(
                    f"unknown played_step={played_step} for session={session_id}"
                )
            if played_step < state.latest_played_step:
                raise ValueError(
                    f"stale played_step={played_step}; latest acknowledged "
                    f"step is {state.latest_played_step}"
                )
            checkpoint = state.checkpoints[played_step]
            state.latest_played_step = played_step
            # The selected boundary and every newer generated boundary remain
            # available. Older acknowledgements can no longer be valid.
            for key in tuple(state.checkpoints):
                if key < played_step:
                    state.checkpoints.pop(key, None)
            return checkpoint

    def record_playback_checkpoint(
        self,
        session_id: str,
        *,
        thinker_step: int,
        talker_step: int,
        generation_id: str,
        decoder_sequence_no: int,
    ) -> PlaybackCheckpoint:
        with self._playback_lock:
            state = self._state(session_id)
            playback_step = state.next_playback_step
            state.next_playback_step += 1
            checkpoint = PlaybackCheckpoint(
                playback_step=playback_step,
                thinker_step=int(thinker_step),
                talker_step=int(talker_step),
                generation_id=str(generation_id),
                decoder_sequence_no=int(decoder_sequence_no),
            )
            state.checkpoints[playback_step] = checkpoint
            state.latest_generated = checkpoint
            return checkpoint

    def reset_playback_state(self, session_id: str) -> None:
        with self._playback_lock:
            self._playback_states.pop(str(session_id), None)

    @staticmethod
    def _audio_url(pcm16: bytes, sample_rate: int) -> str:
        wav = MiniCPMO45Entry.audio_wav_bytes(pcm16, sample_rate)
        return "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")

    @staticmethod
    def _reference_audio_url(path: str) -> str:
        payload = Path(path).read_bytes()
        return "data:audio/wav;base64," + base64.b64encode(payload).decode("ascii")

    @classmethod
    def _official_system_message(
        cls, realtime_config: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Build OpenBMB's official Chinese audio-assistant system turn."""

        prompt = dict(realtime_config.get("system_prompt") or {})
        if not prompt:
            return None
        prefix = str(
            prompt.get("prefix") or "模仿输入音频中的声音特征。"
        )
        suffix = str(
            prompt.get("suffix")
            or "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。"
            "请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。"
        )
        reference = str(prompt.get("reference_audio") or "").strip()
        if not reference:
            return {
                "role": "system",
                "content": "Use the <reserved_53> voice." + suffix,
            }
        return {
            "role": "system",
            "content": [
                {"type": "text", "text": prefix},
                {
                    "type": "audio_url",
                    "audio_url": {"url": cls._reference_audio_url(reference)},
                },
                {"type": "text", "text": suffix},
            ],
        }

    async def _handle_realtime(self, request: web.Request) -> web.WebSocketResponse:
        """Segment one utterance with server VAD, then run one chat graph.

        MiniCPM-o's split Thinker/Talker graph implements the official
        half-duplex conversation path. One-second capture blocks may prefill an
        utterance, but they must not independently generate assistant turns.
        """

        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=24 * 1024 * 1024)
        await ws.prepare(request)
        session_id = resolve_realtime_session_id(request.query.get("session_id"))
        attachment = await self._realtime_sessions.claim_after_detach(
            session_id, timeout_s=3.0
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
        writer = RealtimeJsonWriter(ws, session_id)
        send = writer.send
        realtime_config = self.config.get("realtime") or {}
        if not isinstance(realtime_config, Mapping):
            raise TypeError("entry.realtime must be a mapping")
        runtime: dict[str, Any] = {
            "instructions": str(realtime_config.get("instructions") or ""),
            # Keep one immutable voice anchor across generations. Thinker KV
            # remains multi-turn; Talker/Token2Wav are re-created per spoken
            # response from this same reference, matching official MiniCPM.
            "reference_audio": str(
                dict(realtime_config.get("system_prompt") or {}).get(
                    "reference_audio"
                )
                or ""
            ),
        }
        active: dict[str, str | None] = {"gc_id": None, "generation_id": None}
        vad_config = dict(realtime_config.get("vad") or {})
        client_profile = str(request.query.get("client_profile") or "desktop").lower()
        requested_vad_profile = str(request.query.get("vad_profile") or "auto")
        provider_options, vad_profile = resolve_server_vad_options(
            vad_config,
            client_profile=client_profile,
            requested_profile=requested_vad_profile,
        )
        vad = create_vad_provider(
            str(vad_config.get("provider") or "silero"), provider_options
        )
        video_config = dict(realtime_config.get("video") or {})
        sampling_params = dict(realtime_config.get("sampling_params") or {})
        video_sampler = create_video_sampler_provider(
            str(
                video_config.get("provider")
                or video_config.get("strategy")
                or "sampled_frames"
            ),
            video_config,
        )
        prefill_gate = RealtimePrefillGate(
            RealtimePrefillPolicy.from_config(realtime_config.get("prefill"))
        )

        speech_started_ms = 0
        speech_active = False
        turn_no = 0
        history = {
            "committed_step": int(
                self._realtime_committed_steps.get(session_id, 0)
            ),
            "committed_talker_step": int(
                self._realtime_committed_talker_steps.get(session_id, 0)
            ),
        }
        prefill: dict[str, Any] = {"task": None, "gc_id": None, "sequence": 0}
        playback: OrderedDict[str, MiniCPMPlaybackLedger] = OrderedDict()
        cancelled_events_sent: set[str] = set()
        latest_generation_id: str | None = None
        control_lock = asyncio.Lock()
        # Server VAD proposes playback-overlapping speech; the browser's
        # playback-reference-aware RMS gate confirms a real barge-in. This
        # keeps echo/noise from stopping audio locally while allowing an
        # accepted interruption to roll both autoregressive histories back.
        barge_in: dict[str, Any] = {
            "candidate_generation_id": None,
            "confirmed": False,
        }

        def set_committed_step(step: int) -> None:
            history["committed_step"] = max(0, int(step))
            self._set_realtime_committed_step(
                session_id, history["committed_step"]
            )

        def set_committed_talker_step(step: int) -> None:
            history["committed_talker_step"] = max(0, int(step))
            self._set_realtime_committed_talker_step(
                session_id, history["committed_talker_step"]
            )

        def mark_realtime_initialized() -> None:
            self._realtime_initialized_sessions[session_id] = None
            self._realtime_initialized_sessions.move_to_end(session_id)
            while len(self._realtime_initialized_sessions) > 4096:
                self._realtime_initialized_sessions.popitem(last=False)

        def rollback_generation(generation_id: str | None) -> MiniCPMPlaybackLedger | None:
            if not generation_id:
                return None
            state = playback.get(str(generation_id))
            if state is None:
                return None
            state.cancelled = True
            set_committed_step(state.rollback_thinker_step)
            set_committed_talker_step(state.rollback_talker_step)
            return state

        def generation_still_playing(generation_id: str | None) -> bool:
            if not generation_id:
                return False
            state = playback.get(str(generation_id))
            if state is None or state.cancelled:
                return False
            return bool(
                not state.done
                or state.played_playback_step < state.latest_playback_step
            )

        async def send_generation_cancelled(
            generation_id: str | None,
        ) -> bool:
            state = rollback_generation(generation_id)
            if state is None or state.generation_id in cancelled_events_sent:
                return False
            cancelled_events_sent.add(state.generation_id)
            await send(
                "response.cancelled",
                generation_id=state.generation_id,
                playback_step=state.played_playback_step,
                thinker_step=state.rollback_thinker_step,
                talker_step=state.rollback_talker_step,
            )
            return True

        def build_graph_request(
            audio: bytes,
            images: list[bytes],
            *,
            include_system: bool,
            base_step: int,
            prefill_only: bool,
        ) -> dict[str, Any]:
            messages: list[dict[str, Any]] = []
            if include_system:
                system_message = self._official_system_message(realtime_config)
                if system_message is not None:
                    messages.append(system_message)
                elif runtime["instructions"]:
                    messages.append(
                        {"role": "system", "content": runtime["instructions"]}
                    )
            # MiniCPM-o's official OMNI unit feeds vision before audio.  Keep
            # that modality order even though the browser transports both
            # streams independently.
            content: list[dict[str, Any]] = list(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64,"
                        + base64.b64encode(image).decode("ascii")
                    },
                }
                for image in images
            )
            content.append(
                {
                    "type": "audio_url",
                    "audio_url": {"url": self._audio_url(audio, vad.sample_rate_hz)},
                }
            )
            messages.append({"role": "user", "content": content})
            request_sampling = dict(sampling_params)
            request_sampling["max_new_tokens"] = (
                0
                if prefill_only
                else int(request_sampling.get("max_new_tokens", 512))
            )
            return {
                "model": model_id,
                "messages": messages,
                "modalities": ["text"] if prefill_only else ["text", "audio"],
                "stream": True,
                # Every speculative prefill is a cumulative snapshot of the
                # current utterance. Rewind to the last committed assistant
                # boundary before replacing that snapshot, exactly like
                # MiniCPM-o streaming_prefill(session_id=...).
                "step": int(base_step),
                # MiniCPM-o resets tts_past_key_values at every end-of-turn.
                # The Thinker remains multi-turn, but a new spoken response
                # must not continue an interrupted/finished Talker sentence.
                "talker_step": 0,
                "sampling_params": request_sampling,
                "input_extra_infos": {
                    "realtime": True,
                    "realtime_prefill": bool(prefill_only),
                    "history_continuation": not include_system,
                    "video_frames": len(images),
                    "reference_audio": runtime["reference_audio"],
                },
            }

        async def run_turn(
            audio: bytes, images: list[bytes], number: int, work: RealtimeWork
        ) -> None:
            generation_id = f"minicpmo-{number}-{uuid.uuid4().hex}"
            gc_id = uuid.uuid4().hex
            active["gc_id"] = gc_id
            active["generation_id"] = generation_id
            include_system = session_id not in self._realtime_initialized_sessions
            base_step = int(history["committed_step"])
            state = MiniCPMPlaybackLedger(
                generation_id,
                base_step,
                0,
            )
            playback[generation_id] = state
            playback.move_to_end(generation_id)
            while len(playback) > 32:
                old_generation_id, _old = playback.popitem(last=False)
                cancelled_events_sent.discard(old_generation_id)
            nonlocal latest_generation_id
            latest_generation_id = generation_id
            graph_request = build_graph_request(
                audio,
                images,
                include_system=include_system,
                base_step=base_step,
                prefill_only=False,
            )
            graph_request["input_extra_infos"]["generation_id"] = generation_id
            await send(
                "response.created",
                generation_id=generation_id,
                turn=number,
                video_frames=len(images),
            )

            async def on_result(result) -> bool:
                if work.epoch != turns.epoch:
                    return False
                if not result.success:
                    error = str(result.error or "MiniCPM graph call failed")
                    if error in {
                        "realtime_cancel",
                        "realtime_barge_in",
                        "realtime_reset",
                        "realtime_socket_closed",
                    }:
                        # Cancellation is a successful control-plane terminal.
                        # The response.cancel handler owns rollback and the
                        # public acknowledgement, so consume this graph result
                        # without routing it through the error callback.
                        result.release()
                        return True
                values, finish = self.resolved_graph_result_payload(result)
                if state.cancelled:
                    return False
                if values.get("step") is not None:
                    state.record_thinker(
                        values.get("output_tokens"), values.get("step")
                    )
                    if state.user_step is not None:
                        mark_realtime_initialized()
                text = self.graph_http_output_text(values)
                if text:
                    await send(
                        "response.text.delta",
                        generation_id=generation_id,
                        text=text,
                    )
                if values.get("audio_parts") is not None:
                    state.record_audio(
                        playback_step=int(values["playback_step"]),
                        thinker_step=int(values["thinker_step"]),
                        talker_step=int(values["talker_step"]),
                    )
                    pcm = self.audio_pcm16_bytes(values["audio_parts"])
                    await send(
                        "response.audio.delta",
                        generation_id=generation_id,
                        format="pcm_s16le",
                        sample_rate=int(values.get("sample_rate", 24000)),
                        audio=base64.b64encode(pcm).decode("ascii"),
                        playback_step=values.get("playback_step"),
                        thinker_step=values.get("thinker_step"),
                        talker_step=values.get("talker_step"),
                    )
                if finish:
                    state.done = True
                    set_committed_step(state.final_thinker_step)
                    set_committed_talker_step(state.final_talker_step)
                    mark_realtime_initialized()
                    await send(
                        "response.done",
                        generation_id=generation_id,
                    )
                return True

            try:
                await self.graph_call_with_cancel(
                    "send_request",
                    session_id,
                    {"input_request": graph_request},
                    on_result=on_result,
                    meta={"session_id": session_id, "realtime_epoch": work.epoch},
                    timeout=600,
                    gc_id=gc_id,
                    cancel_pre_call=False,
                    transport=ws,
                )
            finally:
                if active.get("gc_id") == gc_id:
                    active["gc_id"] = None
                    active["generation_id"] = None

        async def cancel_prefill(reason: str) -> None:
            task = prefill.get("task")
            if isinstance(task, asyncio.Task):
                if not task.done():
                    task.cancel(reason)
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            prefill["task"] = None
            prefill["gc_id"] = None

        async def settle_prefill() -> None:
            """Drain an accepted prefix before admitting its final turn.

            Normal VAD commit is not cancellation. The prefix owns reusable
            Thinker KV, so let it publish instead of cancelling its caller in
            the middle of remote activation teardown. Explicit reset and
            socket-close continue to use ``cancel_prefill`` above.
            """

            task = prefill.get("task")
            if not isinstance(task, asyncio.Task):
                return
            try:
                await task
            except asyncio.CancelledError:
                # A concurrent reset/close owns this cancellation.
                pass
            finally:
                if prefill.get("task") is task:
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
                    audio_ms=round(
                        len(audio) / 2 * 1000 / vad.sample_rate_hz
                    ),
                    video_frames=len(images),
                )
                graph_request = build_graph_request(
                    audio,
                    images,
                    include_system=(
                        session_id not in self._realtime_initialized_sessions
                    ),
                    base_step=base_step,
                    prefill_only=True,
                )

                async def discard_result(_result) -> bool:
                    return True

                await self.graph_call_with_cancel(
                    "send_request",
                    session_id,
                    {"input_request": graph_request},
                    on_result=discard_result,
                    meta={"session_id": session_id, "realtime_prefill": True},
                    timeout=600,
                    gc_id=gc_id,
                    cancel_pre_call=False,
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
            task = prefill.get("task")
            if isinstance(task, asyncio.Task) and not task.done():
                return
            current_audio = vad.current_audio()
            if not current_audio:
                return
            images = video_sampler.take_for_turn(speech_started_ms, now_ms)
            audio_ms = round(
                len(current_audio) / 2 * 1000 / vad.sample_rate_hz
            )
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
                name=f"minicpmo-realtime-prefill:{session_id}",
            )

        async def run_work(work: RealtimeWork) -> None:
            audio, images, number = work.payload
            await run_turn(audio, images, number, work)

        async def work_error(work: RealtimeWork, exc: BaseException) -> None:
            await send(
                "error",
                epoch=work.epoch,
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
                # A response.cancel handler owns this lock while it waits for
                # distributed graph cleanup and publishes response.cancelled.
                # Therefore drained can never overtake the rollback ACK.
                async with control_lock:
                    await send("input_audio_buffer.drained")

            task = asyncio.create_task(
                notify(), name=f"minicpmo-realtime-drain:{session_id}"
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
                "provider": str(getattr(vad, "provider_name", "silero")),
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
                "min_video_growth_frames": (
                    prefill_gate.policy.min_video_growth_frames
                ),
                "max_prefills_per_turn": (
                    prefill_gate.policy.max_prefills_per_turn
                ),
            },
        )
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
                        if (
                            realtime_config.get("allow_instruction_override", False)
                            and event.get("instructions") is not None
                        ):
                            runtime["instructions"] = str(event["instructions"])
                        await send("session.updated")
                    elif kind == "input_audio_buffer.append":
                        fmt = str(event.get("format") or "pcm_s16le")
                        if fmt != "pcm_s16le":
                            raise ValueError("MiniCPM realtime input must be pcm_s16le")
                        rate = int(event.get("sample_rate", vad.sample_rate_hz))
                        if rate != vad.sample_rate_hz:
                            raise ValueError(
                                f"MiniCPM realtime input sample_rate must be {vad.sample_rate_hz}"
                            )
                        raw = decode_base64_pcm(event.get("audio"), fmt=fmt)
                        for transition in vad.push(raw):
                            now_ms = int(time.monotonic() * 1000)
                            if transition.kind == "speech_started":
                                speech_started_ms = now_ms
                                speech_active = True
                                candidate_generation_id = None
                                immediate_interrupt_generation_id = None
                                possible_generation_id = (
                                    active.get("generation_id")
                                    or latest_generation_id
                                )
                                if generation_still_playing(
                                    possible_generation_id
                                ):
                                    possible_state = playback.get(
                                        str(possible_generation_id)
                                    )
                                    if (
                                        possible_state is not None
                                        and possible_state.latest_playback_step >= 0
                                    ):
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
                                    barge_in_candidate_generation_id=(
                                        candidate_generation_id
                                    ),
                                    interrupted_generation_id=(
                                        immediate_interrupt_generation_id
                                    ),
                                )
                                if immediate_interrupt_generation_id:
                                    async with control_lock:
                                        await cancel_prefill(
                                            "realtime_barge_in"
                                        )
                                        rollback_generation(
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
                                        await turns.reset(
                                            reset_sequence=False,
                                            cancel_active=False,
                                        )
                                        await send_generation_cancelled(
                                            immediate_interrupt_generation_id
                                        )
                            elif (
                                transition.kind == "speech_stopped"
                                and transition.audio
                            ):
                                speech_active = False
                                prefill_gate.end_turn()
                                await settle_prefill()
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
                        if speech_active:
                            maybe_schedule_prefill(
                                int(time.monotonic() * 1000)
                            )
                    elif kind == "input_video_frame.append":
                        if not video_config.get("enabled"):
                            continue
                        if str(event.get("format") or "jpeg") != "jpeg":
                            raise ValueError("MiniCPM realtime video must be JPEG")
                        video_sampler.push(
                            decode_base64_jpeg(event.get("image")),
                            int(time.monotonic() * 1000),
                        )
                        if speech_active:
                            maybe_schedule_prefill(
                                int(time.monotonic() * 1000)
                            )
                    elif kind == "input_video_buffer.clear":
                        video_sampler.reset()
                        await send("input_video_buffer.cleared")
                    elif kind == "input_audio_buffer.commit":
                        for transition in vad.flush():
                            if transition.kind == "speech_stopped" and transition.audio:
                                now_ms = int(time.monotonic() * 1000)
                                speech_active = False
                                prefill_gate.end_turn()
                                await settle_prefill()
                                discard_echo = bool(
                                    barge_in.get("candidate_generation_id")
                                    and not barge_in.get("confirmed")
                                )
                                if not discard_echo:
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
                        await send(
                            "input_audio_buffer.committed",
                            queued_turns=turns.pending,
                        )
                        notify_when_drained()
                    elif kind == "playback.ack":
                        played_step = event.get("playback_step")
                        if played_step is None:
                            raise ValueError("playback.ack requires playback_step")
                        checkpoint = self.resolve_played_step(session_id, int(played_step))
                        requested_generation_id = str(
                            event.get("generation_id")
                            or checkpoint.generation_id
                        )
                        if requested_generation_id != checkpoint.generation_id:
                            raise ValueError(
                                "playback.ack generation does not own playback_step"
                            )
                        state = playback.get(requested_generation_id)
                        if state is None:
                            raise ValueError(
                                "playback.ack references an unknown generation"
                            )
                        state.acknowledge(
                            playback_step=checkpoint.playback_step,
                            thinker_step=checkpoint.thinker_step,
                            talker_step=checkpoint.talker_step,
                        )
                        await send(
                            "playback.acknowledged",
                            playback_step=checkpoint.playback_step,
                            thinker_step=checkpoint.thinker_step,
                            talker_step=checkpoint.talker_step,
                            generation_id=checkpoint.generation_id,
                        )
                    elif kind == "response.cancel":
                        async with control_lock:
                            await cancel_prefill("realtime_prefill_cancel")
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
                                prefill_gate.begin_turn(
                                    int(time.monotonic() * 1000)
                                )
                            rollback_generation(requested_generation_id)
                            is_active_generation = (
                                requested_generation_id
                                and requested_generation_id
                                == active.get("generation_id")
                            )
                            gc_id = (
                                active.get("gc_id")
                                if is_active_generation
                                else None
                            )
                            if gc_id:
                                await self.cancel_graph_call(
                                    session_id,
                                    str(gc_id),
                                    wait=True,
                                    reason="realtime_cancel",
                                )
                            await turns.reset(
                                reset_sequence=False,
                                cancel_active=False,
                            )
                            await send_generation_cancelled(
                                requested_generation_id
                            )
                    elif kind == "session.reset":
                        async with control_lock:
                            await cancel_prefill("realtime_prefill_reset")
                            gc_id = active.get("gc_id")
                            if gc_id:
                                await self.cancel_graph_call(
                                    session_id,
                                    str(gc_id),
                                    wait=True,
                                    reason="realtime_reset",
                                )
                            vad.reset()
                            video_sampler.reset()
                            speech_active = False
                            prefill_gate.end_turn()
                            self.reset_playback_state(session_id)
                            self._realtime_initialized_sessions.pop(session_id, None)
                            self._realtime_committed_steps.pop(session_id, None)
                            self._realtime_committed_talker_steps.pop(
                                session_id, None
                            )
                            history["committed_step"] = 0
                            history["committed_talker_step"] = 0
                            playback.clear()
                            cancelled_events_sent.clear()
                            latest_generation_id = None
                            barge_in["candidate_generation_id"] = None
                            barge_in["confirmed"] = False
                            epoch = await turns.reset(reset_sequence=True)
                            await send("session.reset", epoch=epoch)
                    elif kind == "session.close":
                        break
                    else:
                        raise ValueError(f"unsupported realtime event {kind!r}")
                except Exception as exc:
                    await send("error", message=str(exc), fatal=False)
        finally:
            with contextlib.suppress(Exception):
                await cancel_prefill("realtime_prefill_socket_closed")
            rollback_generation(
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
            for task in tuple(drain_notifications):
                task.cancel()
            if drain_notifications:
                await asyncio.gather(
                    *tuple(drain_notifications), return_exceptions=True
                )
            await turns.close()
            await writer.close()
            attachment.release()
            if not ws.closed:
                await ws.close()
        return ws

    async def start_graph_call(
        self,
        name: str,
        session_id: str,
        input_params: Mapping[str, Any],
        **kwargs,
    ):
        prepared = dict(input_params)
        if name == "send_request" and "input_request" in prepared:
            request = _mapping(
                prepared["input_request"], field_name="input_request"
            )
            outer_played_step = prepared.pop("played_step", None)
            request_played_step = request.pop("played_step", None)
            if outer_played_step is not None and request_played_step is not None:
                if int(outer_played_step) != int(request_played_step):
                    raise ValueError("conflicting played_step values")
            played_step = (
                request_played_step
                if request_played_step is not None
                else outer_played_step
            )
            if played_step is not None:
                checkpoint = self.resolve_played_step(session_id, int(played_step))
                request["step"] = checkpoint.thinker_step
                request["talker_step"] = checkpoint.talker_step
            prepared["input_request"] = request
        return await super().start_graph_call(
            name, session_id, prepared, **kwargs
        )

    def graph_http_wait_payload(self, wait_outputs: Mapping[str, Any]) -> Any:
        """Serialize speech as compact PCM instead of a float JSON array."""

        if wait_outputs.get("audio_parts") is None:
            return super().graph_http_wait_payload(wait_outputs)
        payload = super().graph_http_wait_payload(
            {
                key: value
                for key, value in wait_outputs.items()
                if key != "audio_parts"
            }
        )
        pcm = self.audio_pcm16_bytes(wait_outputs["audio_parts"])
        payload["audio"] = {
            "data": base64.b64encode(pcm).decode("ascii"),
            "mime_type": "audio/pcm",
            "format": "pcm_s16le",
            "sample_rate": int(wait_outputs.get("sample_rate", 24000)),
            "channels": 1,
            "bit_depth": 16,
        }
        return payload

    def resolved_graph_result_payload(self, result):
        wait_outputs, finish_flags = super().resolved_graph_result_payload(result)
        if not wait_outputs or "audio_parts" not in wait_outputs:
            return wait_outputs, finish_flags
        metadata = _checkpoint_metadata(wait_outputs.get("decoder_metadata"))
        if metadata is None:
            raise RuntimeError(
                "MiniCPM audio output is missing Thinker/Talker checkpoint metadata"
            )
        checkpoint = self.record_playback_checkpoint(
            result.session_id,
            thinker_step=int(metadata["thinker_step"]),
            talker_step=int(metadata["talker_step"]),
            generation_id=str(metadata.get("generation_id") or result.gc_id),
            decoder_sequence_no=int(wait_outputs.get("decoded_sequence_no", 0)),
        )
        wait_outputs.update(
            {
                "playback_step": checkpoint.playback_step,
                "thinker_step": checkpoint.thinker_step,
                "talker_step": checkpoint.talker_step,
            }
        )
        return wait_outputs, finish_flags


__all__ = ["MiniCPMO45Entry", "PlaybackCheckpoint"]
