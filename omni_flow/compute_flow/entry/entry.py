"""EntryImpl —— entry 角色专用基类（派生自 RoleImpl）。

从 RoleImpl 抽出 entry 才用到的能力，收敛 entry 样板：

1. **构造封装**：统一 ``super().__init__(name="entry", ...)`` + ``start()`` +
   创建对外 ``outer_http_server``（HttpServer）+ 注册 ``/request`` 路由到子类的
   ``_handle_http_request`` + ``mount_timeline_http`` + 启动。业务 entry 只需
   继承并实现 ``_handle_http_request``。

2. **timeline 采集侧 / 对外公开**（从 RoleImpl 搬入）：``collect_timeline`` /
   ``profile_cluster`` / ``mount_timeline_http``——entry 向全集群 broadcast 拉快照、
   对外挂 timeline HTTP。
   注意边界：timeline **提供侧**（``_handle_timeline_dump`` / ``_handle_timeline_ctrl``
   zmq handler）与**采集**（``record`` / ``on_inbound_arrive``）仍在 RoleImpl——
   每个 worker 都必须能提供自己的 timeline，collect 才拉得到。

3. **token 拆包**：sglang decode 现在按 forward **批合并**发送（一帧含 output_len 个
   token：``output_tokens`` / ``step`` 为 list，``output_text`` 为整批增分单 str）。
   ``_split_merged_tokens`` 把合并帧拆回逐 token dict 列表，``wrap_on_result_split``
   包装业务回调使其仍**逐 token** 收到（语义与合并前一致）。
"""

from __future__ import annotations

import asyncio
import base64
import io
import inspect
import json
import logging
import os
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import yaml
from aiohttp import web

from omni_flow.compute_flow.entry.stream_protocol import (
    TimedTokenAccumulator,
    output_token_delta_count,
)
from omni_flow.compute_flow.entry.terminal import GraphHttpTerminalPolicy
from omni_flow.compute_flow.llm.tts.segmentation import split_tts_text
from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.roles.models import GraphCallResult
from omni_flow.control_flow.roles.role import RoleImpl
from omni_flow.control_flow.timeline import collector
from omni_flow.utils.http_server import HttpServer

logger = logging.getLogger(__name__)

_WEBUI_FORBIDDEN_REALTIME_FIELDS = frozenset(
    {
        "instructions",
        "allow_instruction_override",
        "prefill",
        "sampling_params",
    }
)
_WEBUI_FORBIDDEN_VIDEO_POLICY_FIELDS = frozenset(
    {
        "provider",
        "strategy",
        "max_buffered_frames",
        "max_frames_per_turn",
        "pre_roll_ms",
        "similarity_threshold",
    }
)
_WEBUI_FORBIDDEN_SERVER_VAD_FIELDS = frozenset(
    {
        "provider",
        "strategy",
        "options",
        "threshold",
        "negative_threshold",
        "min_speech_ms",
        "min_silence_ms",
        "pre_roll_ms",
        "max_segment_ms",
        "onnx",
    }
)


class EntryImpl(RoleImpl):
    """entry 角色基类。业务 entry ``class Entry(EntryImpl)`` 派生，实现
    ``_handle_http_request``（或不用内置 http，自行组织）。"""

    WEBUI_CONFIG_PATH: Optional[str] = None
    WEBUI_API: str = "openai_chat"
    GRAPH_HTTP_TEXT_OUTPUT_KEY: str = "output_text"
    GRAPH_HTTP_INTERRUPT_NAME: str = "interrupt_or_abort"
    GRAPH_HTTP_CANCEL_REASONS = frozenset({"user_interrupt", "user_cancel"})
    GRAPH_HTTP_TERMINAL_POLICIES: Mapping[str, GraphHttpTerminalPolicy] = {}
    SERVER_REGISTER_QUERY_INTERVAL: Optional[float] = None

    def __init__(
        self,
        graph_path: str,
        config: Optional[Dict[str, Any]] = None,
        *,
        outer_http_host: str = "127.0.0.1",
        outer_http_port: int = 8181,
        auto_start_outer_http: bool = True,
        mount_timeline: bool = True,
        outer_http_server: Any = None,
        **kwargs,
    ):
        """构造 entry。

        - ``name`` 默认是 "entry"；复用本类的前端可显式传入图中的角色名。
        - ``auto_start_outer_http``：True 时自动建 outer_http_server、注册 /request
          → self._handle_http_request、可选 mount timeline、启动。子类只需实现
          ``_handle_http_request``。若子类想自己完全掌控 http，可传 False 后自建。
        - ``mount_timeline``：是否把 timeline HTTP 挂到 outer_http_server。
        """
        self._function_trace_capture_lock = threading.Lock()
        self._function_trace_capture_id = ""
        if self.SERVER_REGISTER_QUERY_INTERVAL is not None:
            kwargs.setdefault(
                "server_register_query_interval",
                self.SERVER_REGISTER_QUERY_INTERVAL,
            )
        # Entry is a facade, not necessarily the graph role named ``entry``.
        # Script-backed frontends (for example the Triton Python backend) reuse
        # Entry's HTTP handling while registering under their own graph role.
        name = kwargs.pop("name", "entry")
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self.webui_config = self._load_webui_config()
        # 与旧业务 entry 一致：构造即 start（拉起框架 http / 服务发现 / runtime）。
        self.start()

        self.outer_http_server = outer_http_server
        if auto_start_outer_http:
            self.start_outer_http(
                outer_http_host=outer_http_host,
                outer_http_port=outer_http_port,
                mount_timeline=mount_timeline,
            )

    def start_outer_http(
        self,
        *,
        outer_http_host: str = "127.0.0.1",
        outer_http_port: int = 8181,
        mount_timeline: bool = True,
        mount_models: bool = True,
        extra_routes: Sequence[Tuple[str, str, Callable[..., Any]]] = (),
    ) -> None:
        """Start the shared Entry HTTP surface after subclass initialization.

        Model-specific entries can delay listening until local preprocessors
        are ready and add protocol adapters without duplicating the common
        request, WebUI, timeline, profile, and trace route setup.
        """
        bind_host, bind_port = self.resolve_entry_bind(
            default_host=outer_http_host,
            default_port=outer_http_port,
        )
        if self.outer_http_server is None:
            self.outer_http_server = HttpServer(host=bind_host, port=bind_port)
        self.outer_http_server.register_route(
            "POST", "/request", self._handle_http_request
        )
        self.mount_webui_http(self.outer_http_server, mount_models=mount_models)
        for method, path, handler in extra_routes:
            self.outer_http_server.register_route(method, path, handler)
        if mount_timeline:
            self.mount_timeline_http(self.outer_http_server)
            self.mount_engine_profile_http(self.outer_http_server)
        self.mount_function_trace_http(self.outer_http_server)
        self.outer_http_server.start()
        logger.info(
            "[EntryImpl] outer http listening on %s:%s "
            "(override with OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    def stop(self) -> None:
        if self.outer_http_server is not None and hasattr(
            self.outer_http_server, "stop"
        ):
            self.outer_http_server.stop()
        super().stop()

    def mount_webui_http(self, http_server: Any, *, mount_models: bool = True) -> None:
        http_server.register_route(
            "GET",
            "/webui/config",
            self._handle_webui_config_request,
        )
        if mount_models:
            http_server.register_route(
                "GET",
                "/v1/models",
                self._handle_models_request,
            )

    def _webui_config_path(self) -> Path:
        configured = self.WEBUI_CONFIG_PATH or os.environ.get(
            "OMNI_FLOW_WEBUI_CONFIG", ""
        )
        if configured:
            return Path(configured).expanduser().resolve()
        return (
            Path(inspect.getfile(type(self))).resolve().parent / "webui" / "model.yaml"
        )

    def _load_webui_config(self) -> Dict[str, Any]:
        path = self._webui_config_path()
        if not path.is_file():
            logger.info("[EntryImpl] no WebUI config at %s", path)
            return {}
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"failed to load WebUI config {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"WebUI config root must be a mapping: {path}")
        models = payload.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(
                f"WebUI config must define a non-empty models list: {path}"
            )
        self._validate_webui_models(models, path)
        logger.info("[EntryImpl] loaded WebUI config from %s", path)
        return payload

    @staticmethod
    def _validate_webui_models(models: List[Any], path: Path) -> None:
        for index, model in enumerate(models):
            if not isinstance(model, dict):
                raise ValueError(f"models[{index}] must be a mapping: {path}")
            capabilities = model.get("capabilities")
            if not isinstance(capabilities, dict):
                raise ValueError(f"models[{index}].capabilities is required: {path}")
            for field in ("input_modalities", "output_modalities"):
                values = capabilities.get(field)
                if not isinstance(values, list) or not values:
                    raise ValueError(
                        f"models[{index}].capabilities.{field} must be a non-empty list: {path}"
                    )
            realtime = model.get("realtime")
            if not isinstance(realtime, dict) or not isinstance(
                realtime.get("enabled"), bool
            ):
                raise ValueError(
                    f"models[{index}].realtime.enabled must be boolean: {path}"
                )
            private_fields = sorted(
                _WEBUI_FORBIDDEN_REALTIME_FIELDS.intersection(realtime)
            )
            if private_fields:
                raise ValueError(
                    f"models[{index}].realtime contains Entry-only fields "
                    f"{private_fields}: {path}"
                )
            for field in ("vad", "video"):
                node = realtime.get(field)
                if not isinstance(node, dict) or not isinstance(
                    node.get("enabled"), bool
                ):
                    raise ValueError(
                        f"models[{index}].realtime.{field}.enabled must be boolean: {path}"
                    )
            vad = realtime["vad"]
            video = realtime["video"]
            private_video_fields = sorted(
                _WEBUI_FORBIDDEN_VIDEO_POLICY_FIELDS.intersection(video)
            )
            if private_video_fields:
                raise ValueError(
                    f"models[{index}].realtime.video contains Entry-only fields "
                    f"{private_video_fields}: {path}"
                )
            vad_location = str(vad.get("location") or "browser").strip().lower()
            if vad_location == "server":
                private_vad_fields = sorted(
                    _WEBUI_FORBIDDEN_SERVER_VAD_FIELDS.intersection(vad)
                )
                if private_vad_fields:
                    raise ValueError(
                        f"models[{index}].realtime.vad contains Entry-only fields "
                        f"{private_vad_fields}: {path}"
                    )
            if (
                realtime["enabled"]
                and vad["enabled"]
                and vad_location == "browser"
                and not str(vad.get("provider") or vad.get("strategy") or "").strip()
            ):
                raise ValueError(
                    f"models[{index}].realtime.vad.provider or strategy is required: {path}"
                )
            if realtime["enabled"]:
                transport = realtime.get("transport")
                mode = (
                    str(transport.get("mode") or "").strip()
                    if isinstance(transport, dict)
                    else str(transport or "").strip()
                )
                if not mode:
                    # Browser-segmented VAD is the backwards-compatible
                    # implicit transport used by existing ASR examples.
                    mode = "segmented_http" if vad.get("enabled") else ""
                supported = {
                    "segmented_http",
                    "websocket_turns",
                    "full_duplex",
                    # Legacy spelling retained for PersonaPlex configs.
                    "websocket_pcm_f32le",
                }
                if mode not in supported:
                    raise ValueError(
                        f"models[{index}].realtime.transport mode {mode!r} is unsupported: {path}"
                    )
                location = vad_location
                if location not in {"browser", "server", "none"}:
                    raise ValueError(
                        f"models[{index}].realtime.vad.location must be browser, server, or none: {path}"
                    )
                if location == "none" and vad["enabled"]:
                    raise ValueError(
                        f"models[{index}].realtime.vad cannot be enabled when location is none: {path}"
                    )
                if mode == "segmented_http" and (
                    not vad["enabled"] or location != "browser"
                ):
                    raise ValueError(
                        f"models[{index}].realtime segmented_http requires enabled browser VAD: {path}"
                    )
                if mode == "websocket_turns" and (
                    not vad["enabled"] or location != "server"
                ):
                    raise ValueError(
                        f"models[{index}].realtime websocket_turns requires enabled server VAD: {path}"
                    )
                if mode in {"websocket_turns", "full_duplex", "websocket_pcm_f32le"}:
                    endpoint = (
                        transport.get("endpoint")
                        if isinstance(transport, dict)
                        else realtime.get("endpoint")
                    )
                    if not str(endpoint or "").strip():
                        raise ValueError(
                            f"models[{index}].realtime transport endpoint is required for {mode}: {path}"
                        )

    async def _handle_webui_config_request(self, _web_req):
        if not self.webui_config:
            return web.json_response(
                {"error": "WebUI config is not available"}, status=404
            )
        payload = dict(self.webui_config)
        payload["_entry"] = {"api": self.WEBUI_API}
        return web.json_response(payload)

    async def _handle_models_request(self, _web_req):
        rows = []
        configured_models = getattr(self, "webui_config", {}).get("models", [])
        if not configured_models:
            configured_models = [
                {"id": model_id} for model_id in getattr(self, "MODEL_IDS", ())
            ]
        for model in configured_models:
            if isinstance(model, dict) and str(model.get("id") or "").strip():
                rows.append(
                    {"id": str(model["id"]), "object": "model", "owned_by": "omni-flow"}
                )
        return web.json_response({"object": "list", "data": rows})

    # ────────── 子类需实现 ────────────────────────────────────────────

    @staticmethod
    def graph_result_payload(
        result: GraphCallResult,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Validate the framework result envelope before resolving values."""
        if not result.success:
            raise RuntimeError(result.error or "graph call failed")
        wait_outputs = result.wait_outputs_or or {}
        finish_flags = result.finish_flags_or or {}
        if not isinstance(wait_outputs, dict):
            raise TypeError(
                "GraphCallResult.wait_outputs_or must be a dict, got "
                f"{type(wait_outputs).__name__}"
            )
        if not isinstance(finish_flags, dict):
            raise TypeError(
                "GraphCallResult.finish_flags_or must be a dict, got "
                f"{type(finish_flags).__name__}"
            )
        return wait_outputs, finish_flags

    def resolved_graph_result_payload(
        self,
        result: GraphCallResult,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        wait_outputs, finish_flags = self.graph_result_payload(result)
        return (
            self.memory_manager.get_real_tensor(wait_outputs),
            self.memory_manager.get_real_tensor(finish_flags),
        )

    @staticmethod
    def audio_pcm16_bytes(parts: Any) -> bytes:
        """Convert one or more normalized PCM tensors/arrays to s16le bytes."""
        chunks = parts if isinstance(parts, (list, tuple)) else [parts]
        output = []
        for chunk in chunks:
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().float().cpu().numpy()
            samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
            output.append(
                (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            )
        return b"".join(output)

    @staticmethod
    def audio_wav_bytes(pcm: bytes, sample_rate: int) -> bytes:
        """Wrap mono s16le PCM in a WAV container."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(sample_rate)
            writer.writeframes(pcm)
        return buffer.getvalue()

    async def graph_audio_response(
        self,
        web_request: web.Request,
        *,
        graph_name: str,
        session_id: str,
        graph_calls: Sequence[Tuple[Mapping[str, Any], Mapping[str, Any]]],
        default_sample_rate: int,
        stream: bool,
        stream_format: str = "audio",
        audio_output_key: str = "audio_parts",
        sample_rate_key: str = "sample_rate",
        sequence_key: str = "decoded_sequence_no",
        finished_key: str = "decoder_finish",
        json_record_extra: Optional[Callable[[int, int], Mapping[str, Any]]] = None,
    ) -> web.StreamResponse:
        """Serve graph-produced PCM as WAV, raw PCM, or base64 NDJSON.

        This adapter is modality-independent: TTS, speech-to-speech, and a
        multimodal graph can all provide ordered PCM frames through the same
        output keys. ``graph_calls`` may contain one generation or sequential
        sub-generations such as long-text segments.
        """
        if default_sample_rate <= 0:
            raise ValueError("default_sample_rate must be > 0")
        if stream_format not in {"audio", "json"}:
            raise ValueError("stream_format must be audio or json")
        if not graph_calls:
            raise ValueError("graph_calls cannot be empty")

        pcm_parts: List[bytes] = []
        observed_sample_rate: Optional[int] = None
        response: Optional[web.StreamResponse] = None
        if stream:
            headers = (
                {"Content-Type": "application/x-ndjson"}
                if stream_format == "json"
                else {
                    "Content-Type": "audio/pcm",
                    "X-Sample-Rate": str(default_sample_rate),
                    "X-Channels": "1",
                    "X-Bit-Depth": "16",
                }
            )
            response = web.StreamResponse(status=200, headers=headers)
            await response.prepare(web_request)

        async def on_result(ret: GraphCallResult, *, call_index: int) -> bool:
            nonlocal observed_sample_rate
            values, _ = self.resolved_graph_result_payload(ret)
            if not values or audio_output_key not in values:
                return True
            sample_rate = int(
                values.get(
                    sample_rate_key,
                    observed_sample_rate or default_sample_rate,
                )
            )
            if sample_rate <= 0:
                raise RuntimeError("audio graph returned an invalid sample rate")
            if observed_sample_rate is not None and sample_rate != observed_sample_rate:
                raise RuntimeError("audio sample rate changed within one response")
            if (
                stream
                and stream_format == "audio"
                and sample_rate != default_sample_rate
            ):
                raise RuntimeError(
                    "audio sample rate differs from the streaming response header"
                )
            observed_sample_rate = sample_rate
            pcm = self.audio_pcm16_bytes(values[audio_output_key])
            if not stream:
                pcm_parts.append(pcm)
                return True

            assert response is not None
            try:
                if stream_format == "audio":
                    if pcm:
                        await response.write(pcm)
                else:
                    record: Dict[str, Any] = {
                        "audio": base64.b64encode(pcm).decode("ascii"),
                        "sample_rate": sample_rate,
                        "sequence_no": int(values.get(sequence_key, 0)),
                        "finished": bool(values.get(finished_key, False)),
                        "call_index": call_index,
                        "call_count": len(graph_calls),
                    }
                    if json_record_extra is not None:
                        record.update(json_record_extra(call_index, len(graph_calls)))
                    await response.write(
                        json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
                    )
                return True
            except (ConnectionResetError, ConnectionError, RuntimeError):
                return False

        try:
            for call_index, (input_params, meta) in enumerate(graph_calls):

                async def call_result(ret, index=call_index) -> bool:
                    return await on_result(ret, call_index=index)

                await self.graph_call_with_cancel(
                    graph_name,
                    session_id,
                    dict(input_params),
                    on_result=call_result,
                    meta=dict(meta),
                    transport=web_request.transport,
                )
        finally:
            if response is not None:
                try:
                    await response.write_eof()
                except (ConnectionResetError, ConnectionError, RuntimeError):
                    pass

        if response is not None:
            return response
        sample_rate = observed_sample_rate or default_sample_rate
        return web.Response(
            body=self.audio_wav_bytes(b"".join(pcm_parts), sample_rate),
            content_type="audio/wav",
        )

    @staticmethod
    def _parse_graph_http_body(raw_body: bytes) -> Dict[str, Any]:
        request_data = json.loads(raw_body)
        if not isinstance(request_data, dict):
            raise ValueError("request body must be a JSON object")
        return request_data

    def graph_http_output_text(self, wait_outputs: Mapping[str, Any]) -> str:
        """Hook: return the text delta carried by one wait frame."""
        value = wait_outputs.get(self.GRAPH_HTTP_TEXT_OUTPUT_KEY)
        if value is None:
            return ""
        if isinstance(value, (list, tuple)):
            return "".join(str(item) for item in value)
        return str(value)

    @staticmethod
    def graph_http_output_token_count(wait_payload: Any) -> int:
        """Count generated token ids in one serialized WAIT payload.

        Decode may batch several generated ids into one callback.  Counting
        callbacks therefore under-reports output tokens and corrupts TPOT.
        """

        return output_token_delta_count(wait_payload)

    def graph_http_wait_payload(self, wait_outputs: Mapping[str, Any]) -> Any:
        """Hook: build the serializable payload for one graph wait frame."""

        return self.all_to_list(dict(wait_outputs))

    def graph_http_finish_payload(
        self,
        finish_flags: Mapping[str, Any],
        accumulated_output_text: str,
    ) -> Any:
        """Hook: build the serializable finish-frame payload."""
        payload = self.all_to_list(dict(finish_flags))
        if isinstance(payload, dict):
            payload["full_output_text"] = accumulated_output_text
        return payload

    def graph_http_terminal_policy(
        self, graph_name: str
    ) -> Optional[GraphHttpTerminalPolicy]:
        """Return the optional WAIT-to-terminal promotion policy for a graph."""

        policy = self.GRAPH_HTTP_TERMINAL_POLICIES.get(graph_name)
        if policy is not None and not isinstance(policy, GraphHttpTerminalPolicy):
            raise TypeError(
                "GRAPH_HTTP_TERMINAL_POLICIES values must be "
                "GraphHttpTerminalPolicy instances"
            )
        return policy

    @classmethod
    def is_graph_http_cancel_result(cls, result: GraphCallResult) -> bool:
        """Return whether a failed graph envelope is an expected user cancel."""
        return (
            not result.success
            and str(result.error or "") in cls.GRAPH_HTTP_CANCEL_REASONS
        )

    def graph_http_cancel_session_ids(self, session_id: str) -> Tuple[str, ...]:
        """Map one client session to the graph sessions that it owns."""
        return (session_id,)

    async def graph_http_control_response(
        self, name: str, session_id: Optional[str]
    ) -> Optional[web.Response]:
        """Handle shared WebUI control calls before example graph dispatch."""
        if name != self.GRAPH_HTTP_INTERRUPT_NAME:
            return None
        if not session_id:
            return web.json_response(
                {"ok": False, "error": "interrupt requires meta.session_id"},
                status=400,
            )
        try:
            cancelled: List[str] = []
            target_sessions = tuple(
                dict.fromkeys(self.graph_http_cancel_session_ids(str(session_id)))
            )
            for target_session in target_sessions:
                cancelled.extend(
                    await self.cancel_session(
                        target_session, wait=False, reason="user_interrupt"
                    )
                )
        except Exception as exc:
            logger.exception("[entry.http] failed to cancel session=%s", session_id)
            return web.json_response({"ok": False, "error": str(exc)}, status=500)
        logger.info(
            "[entry.http] interrupt session=%s target_sessions=%s "
            "active_graph_calls=%s",
            session_id,
            target_sessions,
            cancelled,
        )
        return web.json_response(
            {"ok": True, "session_id": str(session_id), "cancelled": cancelled}
        )

    @staticmethod
    async def _write_graph_http_chunk(
        stream_resp: web.StreamResponse,
        chunk: Mapping[str, Any],
    ) -> bool:
        try:
            await stream_resp.write(
                json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n"
            )
            return True
        except (ConnectionResetError, ConnectionError, RuntimeError):
            return False

    async def _handle_http_request(self, web_req):
        """Default graph-call HTTP adapter returning streaming NDJSON.

        Examples may customize the hook methods above or override this method
        completely for another external protocol.
        """
        try:
            raw_body = await web_req.read()
            request_data = await asyncio.to_thread(
                self._parse_graph_http_body, raw_body
            )
            name = str(request_data.get("name") or "").strip()
            if not name:
                raise ValueError("request field 'name' is required")
            meta = request_data.get("meta") or {}
            if not isinstance(meta, dict):
                raise ValueError("request field 'meta' must be an object")
            self.consume_function_trace_capture(meta)
            session_id = meta.get("session_id")
            user_meta = request_data.get("user_meta") or {}
            if not isinstance(user_meta, dict):
                raise ValueError("request field 'user_meta' must be an object")
            client_timeout: Optional[float] = request_data.get("timeout")
            raw_input_params = request_data.get("input_params") or {}
            if not isinstance(raw_input_params, dict):
                raise ValueError("request field 'input_params' must be an object")
            input_params = dict(raw_input_params)
        except Exception as exc:
            logger.warning("[entry.http] invalid request: %s", exc)
            return web.json_response({"error": str(exc)}, status=400)

        # The shared WebUI aborts its streaming HTTP request first, then sends
        # this compatibility control call to fan cancellation out to every
        # role still working for the old session.  It is a control operation,
        # not a graph declared by an individual example.
        control_response = await self.graph_http_control_response(name, session_id)
        if control_response is not None:
            return control_response

        stream_resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "application/x-ndjson",
                "Cache-Control": "no-cache, no-transform",
                # Honoured by nginx and harmless for direct aiohttp clients.
                # Without it, a correctly streamed graph can still appear as
                # one buffered response when Entry sits behind a proxy.
                "X-Accel-Buffering": "no",
            },
        )
        await stream_resp.prepare(web_req)

        req_start_ts = time.monotonic()
        profile_enabled = os.environ.get("SGLANG_NPU_PROFILE") == "1"
        profile_start = time.monotonic() if profile_enabled else 0.0
        accumulated_output_text: List[str] = []
        first_output_ts: Optional[float] = None
        token_timing = TimedTokenAccumulator()
        terminal_sent = False
        terminal_policy = self.graph_http_terminal_policy(name)
        retained_terminal_payload: Optional[Dict[str, Any]] = None

        async def on_result(ret: GraphCallResult) -> bool:
            nonlocal first_output_ts, retained_terminal_payload, terminal_sent
            if terminal_sent:
                logger.error(
                    "[entry.http] ignored graph result after terminal "
                    "session=%s gc_id=%s",
                    session_id,
                    ret.gc_id,
                )
                return False
            if self.is_graph_http_cancel_result(ret):
                # Explicit cancellation is a normal terminal state.  The
                # browser has usually closed the stream already, but emitting
                # a final cancellation frame also keeps direct clients sane.
                logger.info(
                    "[entry.http] graph cancelled session=%s gc_id=%s reason=%s",
                    session_id,
                    ret.gc_id,
                    ret.error,
                )
                terminal_sent = True
                await self._write_graph_http_chunk(
                    stream_resp, {"kind": "error", "data": "cancelled"}
                )
                return True
            try:
                wait_outputs, finish_flags = self.resolved_graph_result_payload(ret)
            except Exception as exc:
                logger.exception(
                    "[entry.http] failed to resolve graph result session=%s gc_id=%s",
                    session_id,
                    ret.gc_id,
                )
                terminal_sent = True
                await self._write_graph_http_chunk(
                    stream_resp, {"kind": "error", "data": str(exc)}
                )
                return False

            now = time.monotonic()
            if wait_outputs:
                output_text = self.graph_http_output_text(wait_outputs)
                if output_text:
                    accumulated_output_text.append(output_text)
                wait_payload = self.graph_http_wait_payload(wait_outputs)
                batch_token_count = self.graph_http_output_token_count(wait_payload)
                if (output_text or batch_token_count) and first_output_ts is None:
                    first_output_ts = now
                    ttft_ms = (first_output_ts - req_start_ts) * 1000
                    logger.info(
                        "[perf] TTFT=%.1fms session=%s",
                        ttft_ms,
                        session_id,
                    )
                    if profile_enabled:
                        logger.info(
                            "[NPU-PROF-TTFT] session=%s phase=first_token "
                            "t=%.1fms ttft=%.1fms abs_t=%.6f",
                            session_id,
                            (time.monotonic() - profile_start) * 1000,
                            ttft_ms,
                            time.time(),
                        )
                if batch_token_count:
                    token_timing.record(batch_token_count, now)
                if terminal_policy is not None:
                    candidate = terminal_policy.select(wait_payload)
                    if candidate is not None:
                        # State belongs to this HTTP invocation's closure.
                        # Concurrent requests on one Entry instance cannot
                        # observe or replace each other's candidate.
                        retained_terminal_payload = candidate
                if not await self._write_graph_http_chunk(
                    stream_resp,
                    {
                        "kind": "wait",
                        "data": wait_payload,
                    },
                ):
                    return False

            if finish_flags:
                elapsed_ms = (now - req_start_ts) * 1000
                ttft_ms = (
                    (first_output_ts - req_start_ts) * 1000
                    if first_output_ts
                    else elapsed_ms
                )
                tpot_ms = token_timing.tpot_ms
                logger.info(
                    "[perf] finish session=%s total=%.1fms TTFT=%.1fms "
                    "TPOT=%s tokens=%s",
                    session_id,
                    elapsed_ms,
                    ttft_ms,
                    (
                        f"{tpot_ms:.1f}ms/tok"
                        if tpot_ms is not None else "n/a"
                    ),
                    token_timing.total,
                )
                if terminal_policy is not None and SYSTEM_FINISH in finish_flags:
                    try:
                        finish_data = terminal_policy.require_selected(
                            name, retained_terminal_payload
                        )
                    except Exception as exc:
                        # ``Role.graph_call_with_cancel`` treats callback
                        # exceptions as a cancellation and invokes
                        # ``on_cancel``.  Report the concrete terminal-policy
                        # failure here so that the cancellation callback cannot
                        # replace it with the generic "cancelled" message.
                        logger.exception(
                            "[entry.http] invalid terminal payload "
                            "session=%s graph=%s gc_id=%s",
                            session_id,
                            name,
                            ret.gc_id,
                        )
                        terminal_sent = True
                        await self._write_graph_http_chunk(
                            stream_resp, {"kind": "error", "data": str(exc)}
                        )
                        return False
                else:
                    finish_data = self.graph_http_finish_payload(
                        finish_flags, "".join(accumulated_output_text)
                    )
                terminal_sent = True
                return await self._write_graph_http_chunk(
                    stream_resp, {"kind": "finish", "data": finish_data}
                )
            return True

        async def on_cancel():
            nonlocal terminal_sent
            if not terminal_sent:
                terminal_sent = True
                await self._write_graph_http_chunk(
                    stream_resp, {"kind": "error", "data": "cancelled"}
                )

        try:
            if profile_enabled:
                logger.info(
                    "[NPU-PROF-TTFT] session=%s phase=pre_graph_call "
                    "t=%.1fms abs_t=%.6f",
                    session_id,
                    (time.monotonic() - profile_start) * 1000,
                    time.time(),
                )
            await self.graph_call_with_cancel(
                name,
                session_id,
                input_params,
                on_result=on_result,
                meta=meta,
                user_meta=user_meta,
                timeout=client_timeout,
                transport=web_req.transport,
                on_cancel=on_cancel,
            )
        except Exception as exc:
            logger.exception("[entry.http] graph call failed")
            if not terminal_sent:
                terminal_sent = True
                await self._write_graph_http_chunk(
                    stream_resp, {"kind": "error", "data": str(exc)}
                )
        finally:
            logger.info(
                "[perf] request done session=%s total=%.1fms",
                session_id,
                (time.monotonic() - req_start_ts) * 1000,
            )
            try:
                await stream_resp.write_eof()
            except (ConnectionResetError, ConnectionError, RuntimeError):
                pass
        return stream_resp

    @staticmethod
    def resolve_entry_bind(
        default_host: str = "127.0.0.1", default_port: int = 8181
    ) -> Tuple[str, int]:
        """Resolve entry http bind host/port with env overrides.

        - ``OMNI_FLOW_ENTRY_HOST`` overrides ``default_host`` when non-empty.
        - ``OMNI_FLOW_ENTRY_PORT`` overrides ``default_port`` when it is a valid int in (1, 65535).
        """
        host = (os.environ.get("OMNI_FLOW_ENTRY_HOST") or "").strip() or default_host
        port = default_port
        raw_port = (os.environ.get("OMNI_FLOW_ENTRY_PORT") or "").strip()
        if raw_port:
            try:
                parsed = int(raw_port)
                if 1 <= parsed <= 65535:
                    port = parsed
                else:
                    logger.warning(
                        "[EntryImpl] ignore invalid OMNI_FLOW_ENTRY_PORT=%s (out of range)",
                        raw_port,
                    )
            except ValueError:
                logger.warning(
                    "[EntryImpl] ignore invalid OMNI_FLOW_ENTRY_PORT=%s (not integer)",
                    raw_port,
                )
        return host, port

    # ────────── timeline 采集侧 / 对外公开（从 RoleImpl 搬入）──────────

    async def collect_timeline(
        self,
        *,
        session: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> "Any":
        """broadcast 拉全角色快照 → GlobalReport（§7.2）。output_path 非空则导出。

        entry 专属：向服务发现里的全部角色 zmq handler 广播 dump 请求并汇总。
        （worker 侧的 ``_handle_timeline_dump`` 提供各自快照，仍在 RoleImpl。）
        """
        return await collector.collect(
            self.http_server,
            self.server_register,
            session=session,
            output_path=output_path,
        )

    async def profile_cluster(
        self,
        run_workload: "Any" = None,
        *,
        session: Optional[str] = None,
        output_path: Optional[str] = None,
    ) -> "Any":
        """zmq 广播 start → 跑 run_workload → 广播 stop 收结果（§7.5）。entry 专属。"""
        return await collector.profile_cluster(
            self.http_server,
            self.server_register,
            run_workload,
            session=session,
            output_path=output_path,
        )

    def mount_timeline_http(
        self, http_server: Any, *, prefix: str = "/timeline"
    ) -> None:
        """一行接入对外 timeline HTTP（§7.5.4）：在给定 aiohttp HttpServer 上挂
        GET {prefix}（拿快照）+ POST {prefix}/profile（跑一段 profile 收结果）。"""
        collector.mount_http(self, http_server, prefix=prefix)

    async def collect_request_timeline_summaries(self) -> Dict[str, Any]:
        """Return summaries for request traces retained by each role."""
        return await collector.collect_request_trace_summaries(
            self.http_server,
            self.server_register,
        )

    async def collect_request_timelines(self) -> Dict[str, Any]:
        """Return timeline reports grouped by request trace."""
        return await collector.collect_request_traces(
            self.http_server,
            self.server_register,
        )

    async def collect_request_timeline(self, trace_id: str) -> Dict[str, Any]:
        """Return raw timeline spans for one request trace."""
        return await collector.collect_request_trace(
            self.http_server,
            self.server_register,
            trace_id=trace_id,
        )

    def mount_engine_profile_http(self, http_server: Any) -> None:
        """Expose backend profiler controls through the Entry HTTP server."""
        from aiohttp import web

        async def _forward(web_req: Any, path: str):
            try:
                body = await web_req.json()
            except Exception:
                body = {}
            if not isinstance(body, dict):
                return web.json_response(
                    {"success": False, "error": "JSON body must be an object"},
                    status=400,
                )
            results = await collector.forward_sglang_route(
                self.http_server, self.server_register, path, body,
            )
            role_results = {
                role: response
                for role, response in results
                if isinstance(response, dict)
            }
            successful_roles = [
                role for role, response in role_results.items()
                if response.get("success", True) and not response.get("error")
            ]
            if not successful_roles:
                return web.json_response(
                    {
                        "success": False,
                        "error": f"no backend accepted {path}",
                        "results": role_results,
                    },
                    status=502,
                )
            return web.json_response({
                "success": True,
                "status": "started" if path == "/start_profile" else "stopped",
                "roles": successful_roles,
                "results": role_results,
            })

        async def _start(web_req: Any):
            return await _forward(web_req, "/start_profile")

        async def _stop(web_req: Any):
            return await _forward(web_req, "/stop_profile")

        http_server.register_route("POST", "/start_profile", _start)
        http_server.register_route("POST", "/stop_profile", _stop)

    def mount_function_trace_http(
        self,
        http_server: Any,
        *,
        prefix: str = "/function-trace",
    ) -> None:
        """Mount one-shot function-trace controls on the entry HTTP server."""

        async def control(request: Any) -> Any:
            try:
                body = await request.json()
            except Exception:
                body = {}
            action = str((body or {}).get("action") or "arm").strip().lower()
            with self._function_trace_capture_lock:
                if action in {"cancel", "off", "clear"}:
                    self._function_trace_capture_id = ""
                elif action == "arm":
                    self._function_trace_capture_id = (
                        f"webui-{int(time.time() * 1000)}-{uuid.uuid4().hex[:8]}"
                    )
                else:
                    return web.json_response(
                        {"success": False, "error": f"unsupported action: {action}"},
                        status=400,
                    )
                trace_id = self._function_trace_capture_id
            return web.json_response(
                {
                    "success": True,
                    "armed": bool(trace_id),
                    "trace_id": trace_id,
                }
            )

        async def status(_request: Any) -> Any:
            with self._function_trace_capture_lock:
                trace_id = self._function_trace_capture_id
            return web.json_response(
                {
                    "success": True,
                    "armed": bool(trace_id),
                    "trace_id": trace_id,
                }
            )

        http_server.register_route("POST", prefix + "/capture", control)
        http_server.register_route("GET", prefix + "/capture", status)

    def consume_function_trace_capture(self, meta: Dict[str, Any]) -> str:
        """Atomically bind an armed trace ID to the next direct request."""
        if meta.get("function_trace_id"):
            return str(meta["function_trace_id"])
        with self._function_trace_capture_lock:
            trace_id = self._function_trace_capture_id
            self._function_trace_capture_id = ""
        if trace_id:
            meta["function_trace_id"] = trace_id
            logger.info("[function-trace] capture consumed trace_id=%s", trace_id)
        return trace_id

    # ────────── token 拆包（批合并帧 → 逐 token）──────────────────────

    @staticmethod
    def _split_text_by_chars(text: str, n: int) -> List[str]:
        """把整批增分文本按**字符**平均切分成 n 段（分给 n 个 token）。

        中文安全：Python ``str`` 的索引/切片以 Unicode 码点为单位，一个汉字是
        一个码点，``text[a:b]`` 不会切断多字节字符（不同于按 bytes 切）。故直接
        按字符数平均分即可。

        平均策略：长度 L 分 n 段，前 ``L % n`` 段各 ``L//n + 1`` 字符，其余段
        ``L//n`` 字符（余数摊到前面，段数恒等于 n）。L < n 时前 L 段各 1 字符、
        其余段为空。n<=0 或空串时返回 n 个空串。
        """
        if n <= 0:
            return []
        L = len(text)
        if L == 0:
            return [""] * n
        base, rem = divmod(L, n)
        segs: List[str] = []
        pos = 0
        for i in range(n):
            take = base + (1 if i < rem else 0)
            segs.append(text[pos : pos + take])
            pos += take
        return segs

    @staticmethod
    def _split_merged_tokens(wait_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """把 sglang 批合并帧拆回逐 token 的 dict 列表。

        合并帧约定（sglang_backend decode 批合并）：
          - ``output_tokens``: List[int]，本 forward 的全部 token id（顺序即生成序）。
          - ``step``: List[int]，与 output_tokens 等长的逐 token step。
          - ``output_text``: 单 str，整批增分文本。拆包时按**字符平均切分**到各
            token（中文安全，见 ``_split_text_by_chars``）。
          - 其余字段（max_new_tokens/prefix_len/extend_len/finish/full_output_tokens/
            full_output_text 等）是**整批一次性**语义，只挂到**最后一个** token
            （批末帧），其余 token 不带——对齐合并前"末帧才带 finish/full_*"。

        返回逐 token dict 列表；每个 dict 形如
        ``{"output_text": str, "output_tokens": [单int], "step": 单int, ...}``，
        与合并前业务 on_result 收到的单 token 帧结构一致。

        兼容：若 output_tokens 不是 list（未合并 / 老格式），原样包成单元素返回。
        """
        toks = wait_data.get("output_tokens")
        steps = wait_data.get("step")
        # 非合并帧（output_tokens 非 list 或缺失）：原样返回单帧，保证向后兼容。
        if not isinstance(toks, list):
            return [dict(wait_data)]

        n = len(toks)
        if n == 0:
            return []

        # 整批一致 / 末帧字段：除 output_text/output_tokens/step 外的所有 key。
        _per_token_keys = {"output_text", "output_tokens", "step"}
        batch_tail_fields = {
            k: v for k, v in wait_data.items() if k not in _per_token_keys
        }
        _text = wait_data.get("output_text", "")
        _text_segs = EntryImpl._split_text_by_chars(
            _text if isinstance(_text, str) else str(_text), n
        )
        # step 缺失或长度不匹配时用索引兜底（保证逐 token 有 step）。
        if not isinstance(steps, list) or len(steps) != n:
            steps = list(range(n))

        out: List[Dict[str, Any]] = []
        for i in range(n):
            frame: Dict[str, Any] = {
                "output_text": _text_segs[i],
                "output_tokens": [toks[i]],
                "step": steps[i],
            }
            if i == n - 1:
                # 末 token 承接整批一致 / finish / full_* 字段。
                frame.update(batch_tail_fields)
            out.append(frame)
        return out

    def wrap_on_result_split(
        self,
        callback: Callable[[GraphCallResult], "Any"],
    ) -> Callable[[GraphCallResult], "Any"]:
        """把业务 per-token 回调包装成"接收合并帧 → 拆包 → 逐 token 回调"。

        用法：``await self.graph_call_with_cancel(..., on_result=self.wrap_on_result_split(biz_on_result))``。
        biz_on_result 仍逐 token 收到（与合并前一致）；返回 False 立即停止拆包并
        向上传递（触发 cancel）。finish 帧（finish_flags_or 非空）不拆，直接透传。
        """
        mm = self.memory_manager

        async def _wrapped(ret: GraphCallResult) -> bool:
            # finish/error 帧：不含逐 token wait 数据。解码 finish_flags_or 后透传
            # 业务回调（使业务无需再 get_real_tensor，与 wait 帧一致拿到普通值）。
            wait_or = getattr(ret, "wait_outputs_or", None)
            if not wait_or:
                if ret.finish_flags_or:
                    ret.finish_flags_or = mm.get_real_tensor(ret.finish_flags_or)
                r = callback(ret)
                if inspect.isawaitable(r):
                    r = await r
                return r is not False
            # wait 帧：解码 → 拆包 → 逐 token 回调
            wait_real = mm.get_real_tensor(wait_or)
            frames = self._split_merged_tokens(wait_real)
            for f in frames:
                sub = GraphCallResult(
                    success=ret.success,
                    session_id=ret.session_id,
                    gc_id=ret.gc_id,
                    wait_outputs_or=f,
                    finish_flags_or={},
                    error=ret.error,
                    resource_free_fn=None,
                )
                r = callback(sub)
                if inspect.isawaitable(r):
                    r = await r
                if r is False:
                    return False
            return True

        return _wrapped


class TtsEntry(EntryImpl):
    """OpenAI-compatible TTS protocol adapter on the common entry lifecycle."""

    WEBUI_API = "tts_audio"
    DEFAULT_SAMPLE_RATE = 24000
    ALLOW_UNCONDITIONED_TEXT_SPLIT = True

    @staticmethod
    def _has_voice_conditioning(body: Dict) -> bool:
        return bool(body.get("references") or body.get("ref_audio"))

    def split_request_text(self, body: Dict, text: object) -> List[str]:
        granularity = str(body.get("split_granularity", "none"))
        max_segment_chars = int(body.get("max_segment_chars", 0) or 0)
        if (
            not self.ALLOW_UNCONDITIONED_TEXT_SPLIT
            and not self._has_voice_conditioning(body)
        ):
            if granularity.strip().lower() != "none" or max_segment_chars > 0:
                logger.info(
                    "%s ignored unconditioned text segmentation "
                    "(granularity=%s, max_segment_chars=%d)",
                    type(self).__name__,
                    granularity,
                    max_segment_chars,
                )
            granularity = "none"
            max_segment_chars = 0
        return split_tts_text(
            text,
            granularity=granularity,
            max_segment_chars=max_segment_chars,
        )

    def __init__(self, graph_path, config: Dict, **kwargs) -> None:
        super().__init__(
            graph_path=graph_path,
            config=config,
            auto_start_outer_http=False,
            **kwargs,
        )
        default_host = os.environ.get("OMNI_FLOW_TTS_HTTP_HOST", "0.0.0.0")
        default_port = int(os.environ.get("OMNI_FLOW_TTS_HTTP_PORT", "8182"))
        host, port = self.resolve_entry_bind(default_host, default_port)
        self.outer_http_server = HttpServer(host=host, port=port)
        self.outer_http_server.register_route("POST", "/v1/audio/speech", self._speech)
        self.mount_webui_http(self.outer_http_server)
        self.mount_timeline_http(self.outer_http_server)
        self.outer_http_server.start()

    async def _speech(self, web_request: web.Request) -> web.StreamResponse:
        body = await web_request.json()
        if not isinstance(body, dict):
            raise web.HTTPBadRequest(text="TTS request must be a JSON object")
        is_stream = body.get("stream", False)
        if not isinstance(is_stream, bool):
            raise web.HTTPBadRequest(text="stream must be a boolean")
        response_format = str(body.get("response_format", "wav")).strip().lower()
        if is_stream and response_format != "pcm":
            raise web.HTTPBadRequest(text="stream=true requires response_format='pcm'")
        stream_format = str(body.get("stream_format", "audio")).strip().lower()
        stream_format = {
            "raw": "audio",
            "pcm": "audio",
            "ndjson": "json",
        }.get(stream_format, stream_format)
        if stream_format not in {"audio", "json"}:
            raise web.HTTPBadRequest(text="stream_format must be audio or json")
        session_id = str(body.pop("session_id", uuid.uuid4().hex))
        text = body.get("input", body.get("text"))
        try:
            segments = self.split_request_text(body, text)
        except (TypeError, ValueError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        graph_calls = []
        for segment_index, segment in enumerate(segments):
            segment_body = dict(body)
            segment_body["input"] = segment
            segment_body.pop("text", None)
            graph_calls.append(
                (
                    {"tts_request": segment_body},
                    {"generation_id": f"{session_id}:{segment_index}"},
                )
            )

        return await self.graph_audio_response(
            web_request,
            graph_name="speech",
            session_id=session_id,
            graph_calls=graph_calls,
            default_sample_rate=self.DEFAULT_SAMPLE_RATE,
            stream=is_stream,
            stream_format=stream_format,
            json_record_extra=lambda index, count: {
                "segment_index": index,
                "segment_count": count,
            },
        )


__all__ = ["EntryImpl", "TtsEntry"]
