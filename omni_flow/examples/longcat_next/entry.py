"""LongCat Next HTTP Entry with native and OpenAI-compatible APIs.

The native ``POST /request`` endpoint keeps the internal NDJSON protocol. The
``GET /v1/models`` and ``POST /v1/chat/completions`` endpoints expose model
modes and translate text/image/audio results to OpenAI multimodal responses for
the shared Omni-Flow WebUI.

流式协议
--------
- wait 帧：{"kind": "wait", "data": {output_text, output_tokens, multi_tokens, step}}
- finish 帧：{"kind": "finish", "data": {__system_finish__, full_output_text}}  # full_output_text 由 entry 累积 output_text 拼接
- cancel 帧：{"kind": "error", "data": "cancelled"}

多 LLM 实例兼容（graph_multi_llm.py）
-----------------------------------
graph_multi_llm.py 按 gen_image / gen_audio 路由 generate 到 llm_text / llm_img /
llm_aud 三个实例之一。llm_text 保留原字段名 ``output_text``；llm_img / llm_aud
通过 output_name_map 加 ``_i`` / ``_a`` 后缀（同 module scope 不能用三次相同
变量名解包）。entry 端按 (output_text, output_text_i, output_text_a) 顺序取首个
非空——同一请求只激活其中一个实例。单实例图（graph.py）只产 output_text，
fallback 自动命中第一个 key。
"""

import base64
import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from aiohttp import web

from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.control_flow.protocol import SYSTEM_FINISH
from omni_flow.control_flow.roles.role import GraphCallResult
from omni_flow.utils import logging
from omni_flow.utils.http_server import HttpServer
from omni_flow.utils.openai_shim import (
    OpenAIStreamResponse,
    build_models_response,
    log_openai_request,
    openai_error as _openai_error,
)

logger = logging.getLogger(__name__)


_VOICE_CLONE_SYSTEM_PROMPT = (
    "Replicate the voice in the audio clip to formulate an answer."
)
_AUDIO_CONTENT_TYPES = {"audio", "audio_url", "input_audio"}


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "longcat-next-chat": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "dialog", "task_label": "Dialog",
        "mode": "chat", "mode_label": "Chat",
        "input_modalities": ["text", "image", "audio"],
        "output_modalities": ["text"],
        "sampling_params": {"max_new_tokens": 32, "temperature": 0.0},
        "multimodal_sampling_params": {
            "max_new_tokens": 128, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
        },
    },
    "longcat-next-image": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "image_generation", "task_label": "Image Generation",
        "mode": "image", "mode_label": "Generate image",
        "input_modalities": ["text"],
        "output_modalities": ["image"],
        "sampling_params": {
            "max_new_tokens": 324, "temperature": 0.0, "top_p": 1.0, "top_k": 1,
        },
        "input_extra_infos": {
            "gen_image": True, "token_w": 18, "token_h": 18, "cfg_scale": 1.8,
            "multi_sampling_params": {
                "temperature": 0.5, "top_p": 0.75, "top_k": 1024,
                "repetition_penalty": 1.0,
            },
        },
        "generation_suffix": "<longcat_img_start>",
    },
    "longcat-next-speech": {
        "family": "longcat-next", "family_label": "LongCat Next",
        "task": "speech_generation", "task_label": "Speech Generation",
        "mode": "speech", "mode_label": "Generate speech",
        "input_modalities": ["text", "audio"],
        "output_modalities": ["audio"],
        "sampling_params": {
            "max_new_tokens": 512, "temperature": 0.2, "top_p": 0.85,
            "top_k": 20, "repetition_penalty": 1.1,
        },
        "input_extra_infos": {
            "gen_audio": True, "delay": 0,
            "multi_sampling_params": {
                "temperature": 0.5, "top_p": 0.85, "top_k": 5,
                "repetition_penalty": 1.3,
            },
        },
        "generation_suffix": "<longcat_audiogen_start>",
        "reference_audio_system_prompt": _VOICE_CLONE_SYSTEM_PROMPT,
    },
}


def _file_content_part(path_value: str) -> Optional[Dict[str, Any]]:
    if path_value.startswith("file://"):
        path_value = path_value[7:]
    path = Path(path_value)
    if not path.is_file():
        logger.warning("generated media file does not exist: %s", path)
        return None
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    url = f"data:{mime};base64,{encoded}"
    if mime.startswith("image/"):
        return {"type": "image_url", "image_url": {"url": url}}
    if mime.startswith("audio/"):
        return {"type": "audio_url", "audio_url": {"url": url}}
    return None


class Entry(EntryImpl):
    def __init__(self, graph_path, config: Dict, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )
        bind_host, bind_port = self.resolve_entry_bind(default_host="127.0.0.1", default_port=8181)
        self.outer_http_server = HttpServer(host=bind_host, port=bind_port)
        self._instance_id = uuid.uuid4().hex
        self.outer_http_server.register_route("POST", "/request", self._handle_http_request)
        self.mount_webui_http(self.outer_http_server, mount_models=False)
        self.outer_http_server.register_route("POST", "/v1/chat/completions", self._handle_openai_chat)
        self.outer_http_server.register_route("GET", "/v1/models", self._handle_openai_models)
        self.mount_timeline_http(self.outer_http_server)
        self.mount_engine_profile_http(self.outer_http_server)
        self.mount_function_trace_http(self.outer_http_server)
        self.outer_http_server.start()
        logger.info(
            "[entry-longcat] http listening on %s:%s "
            "(OpenAI: /v1/models, /v1/chat/completions; health: /health; "
            "override via OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    async def _handle_openai_models(self, _web_req):
        return build_models_response(_OPENAI_MODELS, self._instance_id)

    @staticmethod
    def _prepare_reference_audio_messages(
        messages: List[Dict[str, Any]], system_prompt: str
    ) -> None:
        """Move speech-generation reference audio into the required system message.

        LongCat speech generation treats attached audio as a voice reference rather
        than user content.  Requests without audio are intentionally left untouched.
        """
        reference_audio: List[Dict[str, Any]] = []
        audio_already_in_system = any(
            message.get("role") == "system"
            and isinstance(message.get("content"), list)
            and any(
                isinstance(part, dict)
                and str(part.get("type") or "") in _AUDIO_CONTENT_TYPES
                for part in message["content"]
            )
            for message in messages
        )

        if not audio_already_in_system:
            for message in messages:
                content = message.get("content")
                if message.get("role") == "system" or not isinstance(content, list):
                    continue
                kept_parts: List[Any] = []
                for part in content:
                    is_audio = (
                        isinstance(part, dict)
                        and str(part.get("type") or "") in _AUDIO_CONTENT_TYPES
                    )
                    if is_audio:
                        reference_audio.append(part)
                    else:
                        kept_parts.append(part)
                message["content"] = kept_parts

        if reference_audio:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": system_prompt},
                        *reference_audio,
                    ],
                },
            )

        # Keep text-only speech generation in the simplest OpenAI chat shape:
        # [{"role": "user", "content": "text to synthesize"}].
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if (
                isinstance(content, list)
                and len(content) == 1
                and isinstance(content[0], dict)
                and content[0].get("type") == "text"
            ):
                message["content"] = str(content[0].get("text") or "")

    @staticmethod
    def _normalize_single_text_messages(messages: List[Dict[str, Any]]) -> None:
        """Match request scripts by representing a lone text chunk as a string."""
        for message in messages:
            content = message.get("content")
            if (
                isinstance(content, list)
                and len(content) == 1
                and isinstance(content[0], dict)
                and content[0].get("type") == "text"
            ):
                message["content"] = str(content[0].get("text") or "")

    @staticmethod
    def _has_media_input(messages: List[Dict[str, Any]]) -> bool:
        return any(
            isinstance(message.get("content"), list)
            and any(
                isinstance(part, dict)
                and str(part.get("type") or "")
                in {"image", "image_url", "audio", "audio_url", "input_audio"}
                for part in message["content"]
            )
            for message in messages
        )

    @staticmethod
    def _deep_update(target: Dict[str, Any], values: Dict[str, Any]) -> None:
        for key, value in values.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                Entry._deep_update(target[key], value)
            else:
                target[key] = value

    @staticmethod
    def _append_generation_suffix(messages: List[Dict[str, Any]], suffix: str) -> None:
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str):
                if not content.endswith(suffix):
                    message["content"] = content + suffix
                return
            if isinstance(content, list):
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = str(part.get("text") or "")
                        if not text.endswith(suffix):
                            part["text"] = text + suffix
                        return
                content.append({"type": "text", "text": suffix})
                return

    async def _handle_openai_chat(self, web_req):
        try:
            payload = await web_req.json()
        except Exception as exc:
            return _openai_error(f"invalid JSON body: {exc}")
        log_openai_request(logger, payload, endpoint="/v1/chat/completions")
        model_id = str(payload.get("model") or "")
        model = _OPENAI_MODELS.get(model_id)
        if model is None:
            return _openai_error(
                f"unknown model {model_id!r}; available models: {', '.join(_OPENAI_MODELS)}"
            )
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return _openai_error("messages must be a non-empty array")
        messages = json.loads(json.dumps(messages, ensure_ascii=False))
        has_media_input = self._has_media_input(messages)
        reference_audio_system_prompt = model.get("reference_audio_system_prompt")
        if reference_audio_system_prompt:
            self._prepare_reference_audio_messages(
                messages, str(reference_audio_system_prompt)
            )
        if model_id == "longcat-next-image":
            self._normalize_single_text_messages(messages)
            if any(not isinstance(message.get("content"), str) for message in messages):
                return _openai_error(
                    "longcat-next-image requires text-only messages; each content must "
                    "be a string or a single text part"
                )
        suffix = model.get("generation_suffix")
        if suffix:
            self._append_generation_suffix(messages, str(suffix))

        sampling_defaults = model.get("sampling_params") or {}
        if model_id == "longcat-next-chat" and has_media_input:
            sampling_defaults = model.get("multimodal_sampling_params") or sampling_defaults
        sampling_params = dict(sampling_defaults)
        supplied_sampling = payload.get("sampling_params") or {}
        if not isinstance(supplied_sampling, dict):
            return _openai_error("sampling_params must be an object")
        is_multimodal_chat = model_id == "longcat-next-chat" and has_media_input
        if not is_multimodal_chat:
            sampling_params.update(supplied_sampling)
        use_openai_sampling_fields = not is_multimodal_chat
        if use_openai_sampling_fields:
            for source, target in (
                ("max_tokens", "max_new_tokens"),
                ("max_completion_tokens", "max_new_tokens"),
                ("temperature", "temperature"),
                ("top_p", "top_p"),
                ("top_k", "top_k"),
                ("repetition_penalty", "repetition_penalty"),
            ):
                if payload.get(source) is not None:
                    sampling_params[target] = payload[source]
        sampling_params.setdefault("max_new_tokens", 512)
        sampling_params.setdefault("temperature", 0.7)

        extra_body = payload.get("extra_body") or {}
        if not isinstance(extra_body, dict):
            return _openai_error("extra_body must be an object")
        input_extra_infos = dict(model.get("input_extra_infos") or {})
        requested_extra = payload.get("input_extra_infos", extra_body.get("input_extra_infos")) or {}
        if not isinstance(requested_extra, dict):
            return _openai_error("input_extra_infos must be an object")
        self._deep_update(input_extra_infos, requested_extra)

        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            return _openai_error("metadata must be an object")
        session_id = str(
            payload.get("session_id")
            or metadata.get("session_id")
            or f"chatcmpl-{uuid.uuid4().hex}"
        )
        input_request: Dict[str, Any] = {
            "messages": messages,
            "sampling_params": sampling_params,
        }
        if input_extra_infos:
            input_request["input_extra_infos"] = input_extra_infos
        logger.info(
            "[longcat-internal-request] model=%s messages=%d",
            model_id,
            len(messages),
        )
        envelope_meta = {"session_id": session_id}
        function_trace_id = str(metadata.get("function_trace_id") or "").strip()
        if function_trace_id:
            envelope_meta["function_trace_id"] = function_trace_id
        envelope = {
            "name": "send_request",
            "meta": envelope_meta,
            "input_params": {"input_request": input_request},
            "timeout": payload.get("timeout", 600),
            "_openai": {
                "model": model_id,
                "stream": bool(payload.get("stream", False)),
                "request_id": f"chatcmpl-{uuid.uuid4().hex}",
            },
        }
        return await self._handle_http_request(web_req, request_data=envelope)

    async def _handle_http_request(self, web_req, request_data=None):
        try:
            is_native_request = request_data is None
            request_data = request_data if request_data is not None else await web_req.json()
            if is_native_request:
                log_openai_request(logger, request_data, endpoint="/request")
            name = request_data.get("name")
            meta = request_data.get("meta") or {}
            if not isinstance(meta, dict):
                raise ValueError("meta must be an object")
            self.consume_function_trace_capture(meta)
            session_id = meta.get("session_id")
            user_meta = request_data.get("user_meta", {})
            client_timeout: Optional[float] = request_data.get("timeout", None)

            input_params = dict(request_data.get("input_params", {}))

            openai = request_data.get("_openai")
            if openai:
                stream_resp = OpenAIStreamResponse(
                    request_id=str(openai["request_id"]),
                    model=str(openai["model"]),
                    stream=bool(openai["stream"]),
                    output_text_keys=("output_text", "output_text_i", "output_text_a"),
                    media_fields=("image_file", "audio_file"),
                    media_loader=_file_content_part,
                )
            else:
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/x-ndjson"},
                )
            await stream_resp.prepare(web_req)

            req_start_ts = time.monotonic()
            # 累积每帧 output_text 片段，finish 时拼接为 full_output_text
            accumulated_output_text: List[str] = []
            token_timestamps: List[float] = []  # 每个 token 到达时间，用于 TPOT 统计
            retained_finish_data: Dict[str, Any] = {}
            terminal_sent = False

            async def on_result(ret: GraphCallResult) -> bool:
                nonlocal terminal_sent
                if terminal_sent:
                    return False
                if not ret.success:
                    terminal_sent = True
                    await stream_resp.write(
                        json.dumps(
                            {"kind": "error", "data": str(ret.error or "graph call failed")},
                            ensure_ascii=False,
                        ).encode("utf-8")
                        + b"\n"
                    )
                    return False
                wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
                finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
                if wait_outputs_or:
                    logger.info(f"wait_outputs_or:{wait_outputs_or}")
                if finish_flags_or:
                    logger.info(f"finish_flags_or:{finish_flags_or}")

                now = time.monotonic()

                if wait_outputs_or:
                    token_timestamps.append(now)
                    # 累积 output_text 片段
                    # multi_llm 路由：llm_text 保留原名 output_text；
                    # llm_img / llm_aud 走 output_text_i / output_text_a。
                    # 同一请求只激活其中一个实例，按顺序取首个非空。
                    output_text = None
                    if isinstance(wait_outputs_or, dict):
                        for _k in ("output_text", "output_text_i", "output_text_a"):
                            _v = wait_outputs_or.get(_k)
                            if _v:
                                output_text = _v
                                break
                    if output_text:
                        accumulated_output_text.append(str(output_text))
                    chunk = {"kind": "wait", "data": self.all_to_list(wait_outputs_or)}
                    await stream_resp.write(
                        json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n"
                    )

                if finish_flags_or:
                    finish_data = self.all_to_list(finish_flags_or)
                    if not isinstance(finish_data, dict):
                        finish_data = {}
                    if SYSTEM_FINISH not in finish_data:
                        # Decoder completion is a business event, not the public
                        # stream terminal.  Keep its media payload until the
                        # framework emits the one authoritative SYSTEM_FINISH.
                        retained_finish_data.update(finish_data)
                        return True
                    elapsed_ms = (now - req_start_ts) * 1000
                    # TPOT（Time Per Output Token）：首 token 之后相邻 token 的平均间隔
                    n_tokens = len(token_timestamps)
                    if n_tokens >= 2:
                        tpot_ms = (token_timestamps[-1] - token_timestamps[0]) / (n_tokens - 1) * 1000
                    else:
                        tpot_ms = 0.0
                    logger.info(
                        f"[perf] finish session={session_id} "
                        f"total={elapsed_ms:.1f}ms "
                        f"TPOT={tpot_ms:.1f}ms/tok tokens={n_tokens}"
                    )
                    retained_finish_data["full_output_text"] = "".join(
                        accumulated_output_text
                    )
                    terminal_sent = True
                    chunk = {"kind": "finish", "data": retained_finish_data}
                    await stream_resp.write(
                        json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n"
                    )
                    return False
                return True

            async def on_cancel():
                nonlocal terminal_sent
                if terminal_sent:
                    return
                terminal_sent = True
                # 向客户端发送取消通知（写入失败则静默忽略）
                try:
                    await stream_resp.write(
                        json.dumps({"kind": "error", "data": "cancelled"},
                                   ensure_ascii=False).encode("utf-8") + b"\n"
                    )
                except Exception:
                    pass

            await self.graph_call_with_cancel(
                name, session_id, input_params,
                on_result=on_result,
                meta=meta,
                user_meta=user_meta,
                timeout=client_timeout,
                transport=web_req.transport,
                on_cancel=on_cancel,
            )
            if not terminal_sent:
                terminal_sent = True
                await stream_resp.write(
                    json.dumps(
                        {
                            "kind": "error",
                            "data": "graph completed without SYSTEM_FINISH",
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    + b"\n"
                )

            total_ms = (time.monotonic() - req_start_ts) * 1000
            logger.info(f"[perf] request done session={session_id} total={total_ms:.1f}ms")

            try:
                await stream_resp.write_eof()
            except Exception:
                pass
            return stream_resp

        except Exception as e:
            logger.error(f"_handle_http_request error: {e}", exc_info=True)
            return web.json_response({"error": str(e)}, status=400)
