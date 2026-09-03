"""Session-ordered graph entry plus a lightweight realtime WebSocket API."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from collections import defaultdict
from typing import Any

import numpy as np
from aiohttp import WSMsgType, web

from omni_flow.compute_flow.realtime import (
    OrderedRealtimeGraphQueue,
    PcmFrameBuffer,
    RealtimeJsonWriter,
    RealtimeSessionRegistry,
    RealtimeWork,
    decode_base64_pcm,
    resolve_realtime_session_id,
)
from omni_flow.compute_flow.entry import EntryImpl

from .role_impl.protocol import FRAME_SAMPLES, SAMPLE_RATE


class PersonaPlexEntry(EntryImpl):
    """Keep input capture and output playback concurrent, with ordered frames."""

    WEBUI_API = "realtime_only"
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._duplex_session_locks: defaultdict[str, asyncio.Lock] = defaultdict(
            asyncio.Lock
        )
        self._realtime_sessions = RealtimeSessionRegistry()
        super().__init__(*args, **kwargs)

    def mount_webui_http(self, http_server: Any, *, mount_models: bool = True) -> None:
        super().mount_webui_http(http_server, mount_models=mount_models)
        http_server.register_route("GET", "/v1/realtime", self._handle_realtime)

    async def graph_call_with_cancel(
        self, *args: Any, cancel_pre_call: bool = False, **kwargs: Any
    ) -> None:
        session_id = str(
            kwargs.get("session_id")
            if kwargs.get("session_id") is not None
            else (args[1] if len(args) > 1 else "")
        )
        if not session_id:
            raise ValueError("PersonaPlex graph call requires session_id")
        # Covers automatic SYSTEM_FINISH, so frame N+1 cannot overtake any
        # state commit belonging to frame N.
        async with self._duplex_session_locks[session_id]:
            await super().graph_call_with_cancel(
                *args, cancel_pre_call=cancel_pre_call, **kwargs
            )

    @staticmethod
    def _decode_pcm(value: Any) -> bytes:
        return decode_base64_pcm(value, fmt="pcm_f32le")

    def _forget_realtime_session(self, session_id: str) -> None:
        """Drop Entry-local synchronization state after the socket detaches."""

        self._duplex_session_locks.pop(session_id, None)

    async def _handle_realtime(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=16 * 1024 * 1024)
        await ws.prepare(request)
        session_id = resolve_realtime_session_id(request.query.get("session_id"))
        attachment = self._realtime_sessions.claim(session_id)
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
        generation_id = str(request.query.get("generation_id") or session_id)
        pcm_buffer = PcmFrameBuffer(
            format="pcm_f32le",
            sample_rate_hz=SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES,
            max_buffered_frames=16,
        )
        silence_frame = "pcm_f32le;base64," + base64.b64encode(
            bytes(FRAME_SAMPLES * 4)
        ).decode("ascii")
        runtime = {
            "persona": "You are a helpful, natural spoken-dialogue assistant.",
            "voice": "NATF2.pt",
        }
        state: dict[str, Any] = {
            "sequence_no": 0,
            "opened": False,
            "reset_pending": False,
            "cancel_pending": False,
            "active_gc": None,
            "conditioning_frozen": False,
        }

        writer = RealtimeJsonWriter(ws, session_id)
        send = writer.send

        async def run_frame(item: dict[str, Any], work: RealtimeWork) -> None:
            sequence_no = int(state["sequence_no"])
            operation = str(item["operation"])
            if state["reset_pending"]:
                operation = "reset"
                sequence_no = 0
            elif not state["opened"]:
                operation = "open"
                sequence_no = 0
            gc_id = uuid.uuid4().hex
            state["active_gc"] = gc_id
            outcome: dict[str, Any] = {"error": None, "cancelled": False}
            body = {
                "sequence_no": sequence_no,
                "operation": operation,
                "prefill": operation in {"open", "reset"},
                "audio": item["audio"],
                "persona": runtime["persona"],
                "voice": runtime["voice"],
                "generation_id": generation_id,
                "session_final": operation == "flush",
            }

            async def on_result(result) -> bool:
                if work.epoch != frames.epoch:
                    return False
                if not result.success:
                    outcome["error"] = result.error or "duplex graph call failed"
                    result.release()
                    return False
                values, _ = self.resolved_graph_result_payload(result)
                if values.get("output_text") or values.get("output_tokens"):
                    await send(
                        "response.text.delta",
                        sequence_no=int(values.get("text_sequence_no", sequence_no)),
                        text=str(values.get("output_text") or ""),
                        token_ids=[int(x) for x in values.get("output_tokens", [])],
                        metadata=values.get("model_metadata"),
                    )
                if values.get("audio_parts") is not None:
                    pcm = np.asarray(values["audio_parts"], dtype="<f4").reshape(-1)
                    await send(
                        "response.audio.delta",
                        sequence_no=int(values.get("decoded_sequence_no", 0)),
                        format="pcm_f32le",
                        sample_rate=int(values.get("sample_rate", SAMPLE_RATE)),
                        audio=base64.b64encode(pcm.tobytes()).decode("ascii"),
                        metadata=values.get("decoder_metadata"),
                    )
                result.release()
                return True

            async def on_cancel() -> None:
                outcome["cancelled"] = True

            try:
                await self.graph_call_with_cancel(
                    "duplex_step",
                    session_id,
                    {"input_request": body},
                    on_result=on_result,
                    cancel_pre_call=False,
                    gc_id=gc_id,
                    transport=ws,
                    on_cancel=on_cancel,
                )
            finally:
                # reset() cancels the queue's active task.  Always retire the
                # matching graph-call id even when that cancellation interrupts
                # graph_call_with_cancel before its normal return path.
                if state.get("active_gc") == gc_id:
                    state["active_gc"] = None
            # The distributed graph-call wrapper may consume task cancellation
            # while it drains endpoint terminal acknowledgements.  Epoch is the
            # authoritative local fence: an old runner must not clear
            # reset_pending/opened after response.cancel has already admitted a
            # new epoch.
            if work.epoch != frames.epoch:
                return
            if outcome["error"]:
                raise RuntimeError(str(outcome["error"]))
            if outcome["cancelled"]:
                raise RuntimeError("duplex graph call was cancelled")
            state["opened"] = operation != "flush"
            state["reset_pending"] = operation == "flush"
            state["conditioning_frozen"] = state["opened"]
            state["sequence_no"] = sequence_no + 1
            await send("response.frame.done", sequence_no=sequence_no, operation=operation)

        async def run_work(work: RealtimeWork) -> None:
            await run_frame(dict(work.payload), work)

        async def work_error(_work: RealtimeWork, exc: BaseException) -> None:
            state["reset_pending"] = True
            # An explicit response.cancel/session.reset first fences the
            # distributed graph call and then resets this local queue.  The
            # graph terminal can therefore reach ``run_frame`` as a normal
            # failure (typically ``realtime_cancel``) before ``frames.reset``
            # cancels its task.  It is an expected control-plane terminal, not
            # a user-visible inference error; the command handler emits the
            # corresponding response.cancelled/session.reset event.
            if state["cancel_pending"] or _work.epoch != frames.epoch:
                return
            await send("error", message=str(exc), reset_required=True)

        frames = OrderedRealtimeGraphQueue(
            session_id, run_work, max_pending=16, on_error=work_error
        )
        frames.start()
        await send(
            "session.created",
            generation_id=generation_id,
            input_format="pcm_f32le",
            output_format="pcm_f32le",
            sample_rate=SAMPLE_RATE,
            frame_samples=FRAME_SAMPLES,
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
                        if state["conditioning_frozen"]:
                            raise ValueError("voice/persona is frozen until session.reset")
                        if event.get("persona") is not None:
                            runtime["persona"] = str(event["persona"])
                        if event.get("voice") is not None:
                            runtime["voice"] = str(event["voice"])
                        await send("session.updated", **runtime)
                    elif kind == "input_audio_buffer.append":
                        if int(event.get("sample_rate", SAMPLE_RATE)) != SAMPLE_RATE:
                            raise ValueError("PersonaPlex input sample_rate must be 24000")
                        for frame in pcm_buffer.append(self._decode_pcm(event.get("audio"))):
                            # Keep the 80 ms frame compact across Entry -> graph.
                            # Expanding 1,920 samples into Python floats makes
                            # the JSON payload several times larger and creates
                            # thousands of short-lived objects on every tick.
                            await frames.submit(
                                {
                                    "operation": "frame",
                                    "audio": "pcm_f32le;base64,"
                                    + base64.b64encode(frame.data).decode("ascii"),
                                }
                            )
                    elif kind == "input_audio_buffer.commit":
                        for frame in pcm_buffer.flush(pad=True):
                            await frames.submit(
                                {
                                    "operation": "frame",
                                    "audio": "pcm_f32le;base64,"
                                    + base64.b64encode(frame.data).decode("ascii"),
                                }
                            )
                        await frames.submit(
                            {"operation": "flush", "audio": silence_frame}
                        )
                    elif kind == "response.cancel":
                        state["cancel_pending"] = True
                        try:
                            gc_id = state.get("active_gc")
                            if gc_id:
                                await self.cancel_graph_call(
                                    session_id, str(gc_id), wait=False, reason="realtime_cancel"
                                )
                            # cancel_graph_call(wait=False) has already fanned
                            # out the cancellation fence and received endpoint
                            # ACKs.  The ordered queue is the local completion
                            # boundary; waiting for distributed drain here can
                            # deadlock with a graph result callback completing
                            # concurrently on this WebSocket.
                            pcm_buffer.reset(reset_sequence=False)
                            await frames.reset(reset_sequence=False)
                            state["reset_pending"] = True
                        finally:
                            state["cancel_pending"] = False
                        await send("response.cancelled", reset_required=True)
                    elif kind == "session.reset":
                        state["cancel_pending"] = True
                        try:
                            gc_id = state.get("active_gc")
                            if gc_id:
                                await self.cancel_graph_call(
                                    session_id, str(gc_id), wait=False, reason="session_reset"
                                )
                            pcm_buffer.reset()
                            await frames.reset(reset_sequence=True)
                            state.update(
                                sequence_no=0,
                                opened=False,
                                reset_pending=True,
                                conditioning_frozen=False,
                            )
                        finally:
                            state["cancel_pending"] = False
                        await send("session.reset")
                    else:
                        raise ValueError(f"unsupported realtime event {kind!r}")
                except Exception as exc:
                    await send("error", message=str(exc), reset_required=bool(state["reset_pending"]))
        finally:
            gc_id = state.get("active_gc")
            if gc_id:
                try:
                    await self.cancel_graph_call(
                        session_id, str(gc_id), wait=False, reason="websocket_closed"
                    )
                except Exception:
                    pass
            await frames.close()
            await writer.close()
            if attachment.release():
                self._forget_realtime_session(session_id)
            if not ws.closed:
                await ws.close()
        return ws


__all__ = ["PersonaPlexEntry"]
