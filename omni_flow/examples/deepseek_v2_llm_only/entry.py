import json
import time
import uuid
from typing import Any, Dict, List, Optional

from aiohttp import web

from omni_flow.compute_flow.entry import EntryImpl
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


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "deepseek-v2-llm-only-chat": {
        "family": "deepseek-v2",
        "family_label": "DeepSeek V2",
        "task": "dialog",
        "task_label": "Dialog",
        "mode": "llm_only",
        "mode_label": "LLM Only",
        "output_modalities": ["text"],
        "input_modalities": ["text"],
        "sampling_params": {
            "max_new_tokens": 512,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": True,
        },
        "raw_text": True,
    }
}


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "")
            if item_type in {"text", "input_text", "output_text"}:
                parts.append(str(item.get("text") or ""))
            elif item_type == "image_url":
                parts.append("[image]")
            elif item_type == "audio_url":
                parts.append("[audio]")
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _normalize_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    normalized: List[Dict[str, str]] = []
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "user").strip() or "user"
        if role not in {"system", "user", "assistant", "tool"}:
            role = "user"
        content = _message_content_to_text(item.get("content"))
        normalized.append({"role": role, "content": content})
    return normalized


class Entry(EntryImpl):
    def __init__(self, graph_path, config: Dict, **kwargs):
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )
        self._instance_id = uuid.uuid4().hex
        bind_host, bind_port = self.resolve_entry_bind(default_host="127.0.0.1", default_port=8181)
        self.outer_http_server = HttpServer(host=bind_host, port=bind_port)
        self.outer_http_server.register_route("POST", "/request", self._handle_http_request)
        self.mount_webui_http(self.outer_http_server, mount_models=False)
        self.outer_http_server.register_route("GET", "/v1/models", self._handle_openai_models)
        self.outer_http_server.register_route("POST", "/v1/chat/completions", self._handle_openai_chat)
        self.mount_timeline_http(self.outer_http_server)
        self.mount_engine_profile_http(self.outer_http_server)
        self.mount_function_trace_http(self.outer_http_server)
        self.outer_http_server.start()
        logger.info(
            "[entry-deepseek] http listening on %s:%s "
            "(OpenAI: /v1/models, /v1/chat/completions; health: /health; "
            "override via OMNI_FLOW_ENTRY_HOST/OMNI_FLOW_ENTRY_PORT)",
            bind_host,
            bind_port,
        )

    async def _handle_openai_models(self, _web_req):
        return build_models_response(_OPENAI_MODELS, self._instance_id)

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
        normalized_messages = _normalize_messages(messages)
        if not normalized_messages:
            return _openai_error("messages must include at least one valid message")

        extra_body = payload.get("extra_body") or {}
        if not isinstance(extra_body, dict):
            return _openai_error("extra_body must be an object")

        supplied_sampling = payload.get("sampling_params", extra_body.get("sampling_params")) or {}
        if not isinstance(supplied_sampling, dict):
            return _openai_error("sampling_params must be an object")
        sampling_params = dict(model.get("sampling_params") or {})
        sampling_params.update(supplied_sampling)

        for source, target in (
            ("max_tokens", "max_new_tokens"),
            ("max_completion_tokens", "max_new_tokens"),
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
        ):
            value = payload.get(source)
            if value is None:
                value = extra_body.get(source)
            if value is not None:
                sampling_params[target] = value

        sampling_params.setdefault("max_new_tokens", 512)
        sampling_params.setdefault("temperature", 0.0)
        sampling_params.setdefault("top_k", 1)
        sampling_params.setdefault("ignore_eos", True)

        metadata = payload.get("metadata") or extra_body.get("metadata") or {}
        if not isinstance(metadata, dict):
            return _openai_error("metadata must be an object")

        session_id = str(
            payload.get("session_id")
            or extra_body.get("session_id")
            or metadata.get("session_id")
            or f"chatcmpl-{uuid.uuid4().hex}"
        )

        input_request: Dict[str, Any] = {
            "messages": normalized_messages,
            "raw_text": bool(payload.get("raw_text", extra_body.get("raw_text", model.get("raw_text", False)))),
            "sampling_params": sampling_params,
        }

        envelope_meta: Dict[str, Any] = {"session_id": session_id}
        function_trace_id = str(metadata.get("function_trace_id") or "").strip()
        if function_trace_id:
            envelope_meta["function_trace_id"] = function_trace_id

        envelope = {
            "name": "send_request",
            "meta": envelope_meta,
            "input_params": {"input_request": input_request},
            "timeout": payload.get("timeout", extra_body.get("timeout", 600)),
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
                )
            else:
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/x-ndjson"},
                )
            await stream_resp.prepare(web_req)

            req_start_ts = time.time()
            accumulated_output_text: List[str] = []
            first_token_ts: Optional[float] = None
            token_timestamps: List[float] = []

            async def on_result(ret: GraphCallResult) -> bool:
                nonlocal first_token_ts
                wait_outputs_or = ret.wait_outputs_or
                finish_flags_or = ret.finish_flags_or

                now = time.time()
                if wait_outputs_or:
                    if first_token_ts is None:
                        first_token_ts = now
                        ttft_ms = (first_token_ts - req_start_ts) * 1000
                        logger.info("[perf] TTFT=%.1fms session=%s", ttft_ms, session_id)
                    token_timestamps.append(now)

                    output_text = wait_outputs_or.get("output_text")
                    if output_text is not None:
                        if isinstance(output_text, list):
                            accumulated_output_text.append("".join(str(item) for item in output_text))
                        else:
                            accumulated_output_text.append(str(output_text))

                    chunk = {"kind": "wait", "data": self.all_to_list(wait_outputs_or)}
                    try:
                        await stream_resp.write(json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n")
                    except (ConnectionResetError, ConnectionError) as exc:
                        logger.info(
                            "[stream] client disconnected mid-stream session=%s: %s",
                            session_id,
                            type(exc).__name__,
                        )
                        return False

                if finish_flags_or:
                    elapsed_ms = (now - req_start_ts) * 1000
                    ttft_ms = (first_token_ts - req_start_ts) * 1000 if first_token_ts else elapsed_ms
                    n_tokens = len(token_timestamps)
                    if n_tokens >= 2:
                        tpot_ms = (token_timestamps[-1] - token_timestamps[0]) / (n_tokens - 1) * 1000
                    else:
                        tpot_ms = 0.0
                    logger.info(
                        "[perf] finish session=%s total=%.1fms TTFT=%.1fms TPOT=%.1fms/tok tokens=%s",
                        session_id,
                        elapsed_ms,
                        ttft_ms,
                        tpot_ms,
                        n_tokens,
                    )

                    finish_data = self.all_to_list(finish_flags_or)
                    if isinstance(finish_data, dict):
                        finish_data["full_output_text"] = "".join(accumulated_output_text)
                    chunk = {"kind": "finish", "data": finish_data}
                    try:
                        await stream_resp.write(json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n")
                    except (ConnectionResetError, ConnectionError) as exc:
                        logger.info(
                            "[stream] client disconnected before finish session=%s: %s",
                            session_id,
                            type(exc).__name__,
                        )
                        return False
                return True

            async def on_cancel():
                try:
                    await stream_resp.write(
                        json.dumps({"kind": "error", "data": "cancelled"}, ensure_ascii=False).encode("utf-8")
                        + b"\n"
                    )
                except Exception:
                    pass

            await self.graph_call_with_cancel(
                name,
                session_id,
                input_params,
                on_result=self.wrap_on_result_split(on_result),
                meta=meta,
                user_meta=user_meta,
                timeout=client_timeout,
                transport=web_req.transport,
                on_cancel=on_cancel,
            )

            total_ms = (time.time() - req_start_ts) * 1000
            logger.info("[perf] request done session=%s total=%.1fms", session_id, total_ms)

            try:
                await stream_resp.write_eof()
            except Exception:
                pass
            return stream_resp

        except Exception as exc:
            logger.error("_handle_http_request error: %s", exc, exc_info=True)
            return web.json_response({"error": str(exc)}, status=400)
