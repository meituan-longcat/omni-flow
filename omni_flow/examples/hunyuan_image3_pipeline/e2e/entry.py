# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 e2e Entry：多轮对话 + 多轮生成统一入口。

HTTP 协议（OpenAI 兼容 + task 字段）::

    {
      "name": "send_request",
      "meta": {"session_id": "<SID>"},
      "input_params": {
        "task": "understand" | "generate" | "auto_split",  # 默认 auto_split
        "messages": [...],                             # OpenAI 多模态格式
        "sampling_params": {...},                      # 文本采样：max_new_tokens / temperature
        # generate / auto_split 时可附加：
        #   diffusion_params: {height / width / num_inference_steps /
        #                      guidance_scale / seed / cfg_distilled}
        #   bot_task / system_prompt / use_system_prompt / infer_align_image_size
      }
    }

行为概览
--------
- ``task=understand`` / ``task=generate``：Entry 原样转发 messages 与请求参数，
  Hunyuan LLM preprocess 负责模板、图片元数据和模型输入构造
- ``task=auto_split``：两步派发，对齐 HF generate_image 两阶段结构。先
  ``_graph_call(name="auto_llm", session=<sid>-llm)`` 跑 LLM AR
  think→recaption→ratio token（命中 ratio token 时 abort，entry 收
  ``output_tokens``）；随后把 tokens 交给 ``auto_dit`` 图，由 LLM preprocess
  解析 ratio/CoT 并准备 diffusion 输入。两个阶段使用不同 session_id。

多轮历史
--------
进程内 ``_session_history: dict[session_id, list[message]]`` 累计，
每轮：
  1. append 本轮 user message 到历史
  2. 用合并后的 messages 调 graph_call
  3. 拿到 assistant 输出后 append 到历史；若是图，把 PNG 路径作为
     ``image_url`` 加进 assistant content（下一轮 entry 重新 base64 编码）

跨轮 prefill：sglang RadixAttention 在同 session_id 下自动复用前缀。
"""
from __future__ import annotations

import asyncio
import base64
import json
import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aiohttp import web

from omni_flow.control_flow.roles.role import GraphCallResult
from omni_flow.compute_flow.entry import EntryImpl
from omni_flow.utils import logging
from omni_flow.utils.openai_shim import (
    OpenAIStreamResponse,
    build_models_response,
    log_openai_request,
    openai_error as _openai_error,
)

logger = logging.getLogger(__name__)


_END_THINK_TOKEN_ID = 128024
_ANSWER_TOKEN_ID = 128025
_END_ANSWER_TOKEN_ID = 128026


def _canonical_hunyuan_answer(
    output_tokens: List[int], fallback_text: str, tokenizer: Any,
) -> Tuple[List[int], str]:
    """Return only the public ``<answer>`` span from Hunyuan chat output.

    Hunyuan emits ``<think> ... </think> [<answer>] ... </answer>``.  The
    streaming graph also returns decoded text chunks that may straddle
    ``</think>`` (one observed callback contained both the final reasoning
    token and the first answer token), so string slicing is not reliable.
    Slice by token protocol and decode the answer once at terminal time.  Old
    checkpoints without these markers retain the original text unchanged.
    """

    tokens = [int(token) for token in output_tokens]
    start: Optional[int] = None
    if _ANSWER_TOKEN_ID in tokens:
        start = tokens.index(_ANSWER_TOKEN_ID) + 1
    elif _END_THINK_TOKEN_ID in tokens:
        start = tokens.index(_END_THINK_TOKEN_ID) + 1
    if start is None:
        return tokens, fallback_text
    try:
        end = tokens.index(_END_ANSWER_TOKEN_ID, start)
    except ValueError:
        end = len(tokens)
    answer_tokens = tokens[start:end]
    if not answer_tokens or tokenizer is None:
        return tokens, fallback_text
    try:
        answer = str(
            tokenizer.decode(answer_tokens, skip_special_tokens=True)
        ).strip()
    except Exception:
        return tokens, fallback_text
    if not answer:
        return tokens, fallback_text
    return answer_tokens, answer


class _ClientDisconnected(Exception):
    """Internal control-flow signal used after a response stream closes."""


class _GraphStreamFailed(RuntimeError):
    """Graph failure already emitted to a prepared response stream."""


async def _write_stream_chunk(stream_resp: web.StreamResponse, data: bytes, *, context: str) -> bool:
    """Write one response frame, returning False when the client has disconnected."""
    try:
        await stream_resp.write(data)
        return True
    except (ConnectionResetError, BrokenPipeError) as exc:
        # A browser abort, refresh, or network disconnect is an expected stream
        # termination signal.  Let the graph callback return False so upstream
        # work is cancelled without emitting an ERROR traceback for every frame.
        logger.info("[entry-hyi3-e2e] client disconnected while streaming %s: %s", context, exc)
        return False


_OPENAI_MODELS: Dict[str, Dict[str, Any]] = {
    "hunyuan-image3-understand": {
        "task": "understanding",
        "task_label": "Understanding",
        "dispatch_task": "understand",
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "understand",
        "mode_label": "Understand",
        "sampling_params": {"max_new_tokens": 512, "temperature": 0.0},
    },
    "hunyuan-image3-generate": {
        "task": "generation",
        "task_label": "Generation",
        "dispatch_task": "generate",
        "bot_task": "image",
        "input_modalities": ["text", "image"],
        "output_modalities": ["image"],
        "sampling_params": {"max_new_tokens": 1},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "generate",
        "mode_label": "Generate",
    },
    "hunyuan-image3-auto": {
        "task": "automatic",
        "task_label": "Automatic",
        "dispatch_task": "auto_split",
        "bot_task": "think_recaption",
        "need_ratio": True,
        "input_modalities": ["text", "image"],
        "output_modalities": ["text", "image"],
        "sampling_params": {"max_new_tokens": 2048, "temperature": 0.0},
        "diffusion_params": {
            "height": 1024, "width": 1024, "num_inference_steps": 50,
            "guidance_scale": 2.5, "seed": 42, "cfg_distilled": False,
        },
        "family": "hunyuan-image3",
        "family_label": "Hunyuan Image 3",
        "mode": "auto",
        "mode_label": "Auto",
    },
}


def _is_hunyuan_ratio_token_id(token: int) -> bool:
    """Recognize the released checkpoint's two ratio-token vocabulary slices."""

    value = int(token)
    return 128044 <= value <= 128076 or 130103 <= value <= 130106


def _png_to_image_url(png_path: str) -> Optional[Dict[str, Any]]:
    """Read a PNG file and emit an OpenAI image_url chunk (base64 data URL)
    so the next round can re-feed it through vision Role.
    """
    try:
        p = Path(png_path)
        if not p.is_file():
            return None
        mime, _ = mimetypes.guess_type(str(p))
        if not mime:
            mime = "image/png"
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"},
        }
    except Exception as e:
        logger.warning("[entry-hyi3-e2e] _png_to_image_url(%s) failed: %s", png_path, e)
        return None


class Entry(EntryImpl):
    def graph_http_cancel_session_ids(self, session_id: str) -> Tuple[str, ...]:
        # auto_split runs its AR and diffusion phases under derived session
        # IDs so their incompatible KV prefixes cannot be reused.  A WebUI
        # interrupt only knows the outer conversation ID and must cancel all
        # three possible owners.
        return (session_id, f"{session_id}-llm", f"{session_id}-dit")

    def __init__(self, graph_path, config: Dict, **kwargs):
        # Finish the lightweight session/protocol state before accepting
        # external traffic. Model assets are owned by downstream roles.
        super().__init__(
            graph_path=graph_path,
            config=config,
            server_register_query_interval=0.1,
            auto_start_outer_http=False,
            **kwargs,
        )

        # session_id → cumulative OpenAI-style message list. Append-only;
        # cleared on session_clear (out of scope first cut).
        self._session_history: Dict[str, List[Dict[str, Any]]] = {}
        self._session_lock = asyncio.Lock()
        # Changes on every Entry process start. Clients use this to discard
        # browser-side conversations whose server-side context no longer exists.
        self._instance_id = uuid.uuid4().hex

        self.start_outer_http(
            mount_models=False,
            extra_routes=(
                ("POST", "/v1/chat/completions", self._handle_openai_chat),
                ("GET", "/v1/models", self._handle_openai_models),
            ),
        )

    # ── session helpers ──────────────────────────────────────────────

    async def _get_history(self, session_id: str) -> List[Dict[str, Any]]:
        async with self._session_lock:
            return list(self._session_history.get(session_id, []))

    async def _append_history(self, session_id: str, message: Dict[str, Any]) -> None:
        async with self._session_lock:
            self._session_history.setdefault(session_id, []).append(message)

    # ── HTTP handler ─────────────────────────────────────────────────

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

        extra = payload.get("extra_body") or {}
        if not isinstance(extra, dict):
            return _openai_error("extra_body must be an object")
        sampling_params = dict(model.get("sampling_params") or {})
        requested_sampling_params = payload.get(
            "sampling_params", extra.get("sampling_params")
        ) or {}
        if not isinstance(requested_sampling_params, dict):
            return _openai_error("sampling_params must be an object")
        sampling_params.update(requested_sampling_params)
        for source, target in (("max_tokens", "max_new_tokens"),
                               ("max_completion_tokens", "max_new_tokens"),
                               ("temperature", "temperature"),
                               ("top_p", "top_p"), ("stop", "stop")):
            value = payload.get(source, extra.get(source))
            if value is not None:
                sampling_params[target] = value
        metadata = payload.get("metadata") or {}
        if not isinstance(metadata, dict):
            return _openai_error("metadata must be an object")
        diffusion_params = dict(model.get("diffusion_params") or {})
        requested_diffusion_params = payload.get(
            "diffusion_params", extra.get("diffusion_params")
        ) or {}
        if not isinstance(requested_diffusion_params, dict):
            return _openai_error("diffusion_params must be an object")
        diffusion_params.update(requested_diffusion_params)
        session_id = str(
            payload.get("session_id")
            or metadata.get("session_id")
            or f"chatcmpl-{uuid.uuid4().hex}"
        )
        input_params: Dict[str, Any] = {
            "task": str(model.get("dispatch_task") or model["task"]),
            "messages": messages,
            "sampling_params": sampling_params,
            "diffusion_params": diffusion_params,
        }
        for key in ("bot_task", "use_system_prompt", "system_prompt", "infer_align_image_size", "need_ratio"):
            value = payload.get(key, extra.get(key, model.get(key)))
            if value is not None:
                input_params[key] = value
        logger.info(
            "[hunyuan-internal-request] model=%s task=%s messages=%d",
            model_id,
            input_params["task"],
            len(messages),
        )
        envelope_meta = {"session_id": session_id}
        function_trace_id = str(metadata.get("function_trace_id") or "").strip()
        if function_trace_id:
            envelope_meta["function_trace_id"] = function_trace_id
        envelope = {
            "name": "send_request",
            "meta": envelope_meta,
            "input_params": input_params,
            "timeout": payload.get("timeout", extra.get("timeout", 600)),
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
            meta = request_data.get("meta", {}) or {}
            if not isinstance(meta, dict):
                raise ValueError("meta must be an object")
            self.consume_function_trace_capture(meta)
            session_id = meta.get("session_id") or f"e2e-{int(time.time())}"
            control_response = await self.graph_http_control_response(
                str(request_data.get("name") or ""), session_id
            )
            if control_response is not None:
                return control_response
            user_meta = request_data.get("user_meta", {}) or {}
            client_timeout: Optional[float] = request_data.get("timeout", None)

            ipr = request_data.get("input_params", {}) or {}
            task: str = str(ipr.get("task") or "auto_split").lower()
            if task not in ("understand", "generate", "auto_split"):
                return web.json_response(
                    {"error": f"unknown task {task!r}, expected understand|generate|auto_split"},
                    status=400,
                )

            new_messages = ipr.get("messages") or []
            history = await self._get_history(session_id)
            full_messages = history + list(new_messages)

            openai = request_data.get("_openai")
            if openai:
                model_id = str(openai["model"])
                stream_resp = OpenAIStreamResponse(
                    request_id=str(openai["request_id"]),
                    model=model_id,
                    stream=bool(openai["stream"]),
                    text_frame_kinds=("wait", "finish"),
                    media_fields=("image_path",),
                    media_frame_kinds=("wait", "finish"),
                    media_loader=_png_to_image_url,
                    reasoning_tags=model_id == "hunyuan-image3-auto",
                    emit_ack=True,
                )
            else:
                stream_resp = web.StreamResponse(
                    status=200,
                    headers={"Content-Type": "application/x-ndjson"},
                )
            await stream_resp.prepare(web_req)
            t0 = time.time()

            await stream_resp.write(
                json.dumps({"kind": "ack", "data": {"task": task, "session_id": session_id}},
                           ensure_ascii=False).encode("utf-8") + b"\n"
            )

            # Entry only selects the graph and streams its protocol frames.
            # Hunyuan request interpretation lives in the LLM preprocess.
            if task == "understand":
                output_tokens, output_text = await self._dispatch_understand(
                    name="understand",
                    session_id=session_id,
                    full_messages=full_messages,
                    sampling_params=dict(ipr.get("sampling_params") or {}),
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                )
                # 仅在 graph_call 成功后提交本轮历史，避免失败请求污染 session，
                # 导致客户端重试时同一条 user message 被重复拼入上下文。
                for message in new_messages:
                    await self._append_history(session_id, message)
                if output_text:
                    await self._append_history(session_id, {
                        "role": "assistant",
                        "content": [{"type": "text", "text": output_text}],
                    })

            elif task == "auto_split":
                # auto_split: 两步派发，对齐 HF generate_image 的两阶段结构。
                #   1) graph_call(name="auto_llm", session=<sid>-llm)：LLM AR
                #      think→recaption→ratio token。命中 ratio token 时 abort，
                #      Entry 收集 output_tokens。
                #   2) graph_call(name="auto_dit", session=<sid>-dit)：将 AR
                #      tokens 交给 LLM preprocess 解析 ratio/CoT，再进入 diffusion。
                # 两阶段用**不同** session_id：AR 阶段的 recaption KV 与 diffusion
                # 重 prefill 的 recaption KV 不等价，禁止跨阶段复用。
                output_text, image_path = await self._dispatch_auto_split(
                    session_id=session_id,
                    full_messages=full_messages,
                    sampling_params=dict(ipr.get("sampling_params") or {}),
                    diffusion_params=dict(ipr.get("diffusion_params") or {}),
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                    bot_task=str(ipr.get("bot_task") or "think_recaption"),
                    need_ratio=bool(ipr.get("need_ratio", True)),
                    system_prompt=ipr.get("system_prompt") or None,
                    use_system_prompt=ipr.get("use_system_prompt"),
                    infer_align_image_size=ipr.get("infer_align_image_size"),
                )
                for message in new_messages:
                    await self._append_history(session_id, message)
                if image_path:
                    chunk = _png_to_image_url(image_path)
                    assistant_msg = {
                        "role": "assistant",
                        "content": ([chunk] if chunk else []) + [
                            {"type": "text", "text": f"[generated image @ {image_path}]"}
                        ],
                    }
                    await self._append_history(session_id, assistant_msg)
                elif output_text:
                    await self._append_history(session_id, {
                        "role": "assistant",
                        "content": [{"type": "text", "text": output_text}],
                    })

            else:  # task == "generate"
                # generate: name="generate" graph_call。graph_generate.py
                # 是 entry 直发独立图，``name="generate"`` 本身就是它的
                # 唯一激活路径，graph 内部不再需要 to_diffusion_from_entry
                # 信号字段。仅走 parse_request → vision/vae_encoder.encode
                # → get_embedding → diffusion → vae.decode。
                image_path = await self._dispatch_generate(
                    ipr=ipr,
                    session_id=session_id,
                    meta=meta,
                    user_meta=user_meta,
                    client_timeout=client_timeout,
                    web_req=web_req,
                    stream_resp=stream_resp,
                    full_messages=full_messages,
                )
                if image_path:
                    # Only commit the turn after the graph actually produced an image.
                    # A graph that becomes idle before DiT/decoder output must remain
                    # retryable and must not duplicate the user's prompt in history.
                    for message in new_messages:
                        await self._append_history(session_id, message)
                    chunk = _png_to_image_url(image_path)
                    assistant_msg = {
                        "role": "assistant",
                        "content": ([chunk] if chunk else []) + [
                            {"type": "text", "text": f"[generated image @ {image_path}]"}
                        ],
                    }
                    await self._append_history(session_id, assistant_msg)
                else:
                    raise RuntimeError("generate graph completed without an image output")

            elapsed_ms = (time.time() - t0) * 1000
            logger.info("[entry-hyi3-e2e] done session=%s task=%s total=%.1fms",
                        session_id, task, elapsed_ms)
            try:
                await stream_resp.write_eof()
            except Exception:
                pass
            return stream_resp

        except (ConnectionResetError, BrokenPipeError, _ClientDisconnected) as exc:
            logger.info("[entry-hyi3-e2e] request stream closed: %s", exc)
            stream_resp = locals().get("stream_resp")
            if stream_resp is not None and stream_resp.prepared:
                return stream_resp
            return web.Response(status=499)
        except _GraphStreamFailed as exc:
            # The dispatcher has already emitted the one public ERROR frame.
            # Close the prepared stream without appending a duplicate ERROR or
            # committing the failed turn to session history.
            logger.error("[entry-hyi3-e2e] graph request failed: %s", exc)
            stream_resp = locals().get("stream_resp")
            if stream_resp is not None and stream_resp.prepared:
                try:
                    await stream_resp.write_eof()
                except Exception:
                    pass
                return stream_resp
            return web.json_response({"error": str(exc)}, status=500)
        except Exception as e:
            logger.error(f"[entry-hyi3-e2e] _handle_http_request error: {e}", exc_info=True)
            # 若流式响应已经 prepare，HTTP 头已发出，不能再返回一个新的 JSON
            # Response；否则 aiohttp 会在原异常之上再抛 response 状态错误。
            stream_resp = locals().get("stream_resp")
            if stream_resp is not None and stream_resp.prepared:
                try:
                    await stream_resp.write(
                        json.dumps(
                            {"kind": "error", "data": str(e)}, ensure_ascii=False,
                        ).encode("utf-8") + b"\n"
                    )
                    await stream_resp.write_eof()
                except Exception:
                    pass
                return stream_resp
            return web.json_response({"error": str(e)}, status=500)

    # ── dispatchers ──────────────────────────────────────────────────

    async def _dispatch_understand(
        self,
        *,
        name: str,
        session_id: str,
        full_messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
    ) -> Tuple[List[int], str]:
        """Returns (output_tokens, output_text)."""
        sampling_params.setdefault("max_new_tokens", 512)
        input_params = {"input_request": {
            "messages": full_messages,
            "sampling_params": sampling_params,
            "_hunyuan_flow": {"task": "understand"},
        }}

        accumulated_text: List[str] = []
        last_tokens: List[int] = []
        terminal_tokens: Optional[List[int]] = None
        terminal_text: Optional[str] = None
        client_disconnected = False
        graph_failure: Optional[str] = None

        async def on_result(ret: GraphCallResult) -> bool:
            nonlocal client_disconnected, graph_failure, terminal_tokens, terminal_text
            if graph_failure is not None:
                # A graph callback may still deliver its synthetic system
                # finish after cancellation.  ERROR is already the public
                # terminal frame, so suppress every later callback.
                return False
            if self.is_graph_http_cancel_result(ret):
                client_disconnected = True
                return True
            # ERROR envelopes intentionally carry neither wait_outputs_or nor
            # finish_flags_or.  Checking only those two payloads silently
            # turned a failed graph into an apparently successful, empty
            # SYSTEM_FINISH response (notably on the t2t/ti2t paths).
            if not ret.success:
                graph_failure = ret.error or "graph execution failed"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(
                        {
                            "kind": "error",
                            "task": name,
                            "data": graph_failure,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8") + b"\n",
                    context=name,
                ):
                    client_disconnected = True
                    return False
                return False
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            if wait_outputs_or:
                ot = wait_outputs_or.get("output_text")
                if ot is not None:
                    text_chunk = (
                        "".join(str(t) for t in ot) if isinstance(ot, list) else str(ot)
                    )
                    accumulated_text.append(text_chunk)
                otok = wait_outputs_or.get("output_tokens")
                if otok is not None:
                    if isinstance(otok, list):
                        for t in otok:
                            try:
                                last_tokens.append(int(t))
                            except Exception:
                                pass
                    else:
                        try:
                            last_tokens.append(int(otok))
                        except Exception:
                            pass
                chunk = {"kind": "wait", "task": name, "data": self.all_to_list(wait_outputs_or)}
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n",
                    context=name,
                ):
                    client_disconnected = True
                    return False
            if finish_flags_or:
                if ret.is_system_finish:
                    raw_text = "".join(accumulated_text)
                    tokenizer = getattr(
                        getattr(self, "_prompt_encoder", None), "_tokenizer", None,
                    )
                    terminal_tokens, terminal_text = _canonical_hunyuan_answer(
                        last_tokens, raw_text, tokenizer,
                    )
                    finish_data = {
                        "full_output_text": terminal_text,
                        "full_output_tokens": terminal_tokens,
                    }
                else:
                    finish_data = self.all_to_list(finish_flags_or)
                chunk = {"kind": "finish", "task": name, "data": finish_data}
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n",
                    context=name,
                ):
                    client_disconnected = True
                    return False
            return True

        async def on_cancel():
            nonlocal client_disconnected, graph_failure
            if graph_failure is not None:
                # on_result(False) asks the graph layer to cancel remaining
                # work.  That internal cancellation must not append a second
                # public ``cancelled`` error after the original graph error.
                return
            client_disconnected = True
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": name, "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            name, session_id, input_params,
            on_result=on_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel,
        )

        if client_disconnected:
            raise _ClientDisconnected(f"client disconnected during {name}")
        if graph_failure is not None:
            raise _GraphStreamFailed(graph_failure)
        return (
            terminal_tokens if terminal_tokens is not None else last_tokens,
            terminal_text if terminal_text is not None else "".join(accumulated_text),
        )

    async def _dispatch_auto_split(
        self,
        *,
        session_id: str,
        full_messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        diffusion_params: Dict[str, Any],
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
        bot_task: str,
        need_ratio: bool,
        system_prompt: Optional[str] = None,
        use_system_prompt: Optional[str] = None,
        infer_align_image_size: Optional[bool] = None,
    ) -> Tuple[str, Optional[str]]:
        """auto_split：两步派发，对齐 HF generate_image 的两阶段结构。

        Phase 1 — graph_call(name="auto_llm", session=<sid>-llm)：LLM AR
        think→recaption→ratio token。entry 收 output_text/output_tokens +
        to_diffusion(=ratio token id)。

        Phase 2 — graph_call(name="auto_dit", session=<sid>-dit)：Entry 转发
        第一阶段 tokens，下游解析 ratio/CoT 并构造 diffusion 输入。

        两阶段用**不同** session_id（<sid>-llm / <sid>-dit），禁止跨阶段 KV 复用。
        返回 (cot_text_or_output_text, image_path)。
        """
        # ── Phase 1: LLM / CoT (auto_llm) ────────────────────────────────
        llm_flow: Dict[str, Any] = {
            "task": "auto_llm",
            "bot_task": bot_task,
            "need_ratio": need_ratio,
            "system_prompt": system_prompt,
            "use_system_prompt": use_system_prompt,
        }
        if infer_align_image_size is not None:
            llm_flow["infer_align_image_size"] = bool(infer_align_image_size)
        llm_input_request = {
            "messages": full_messages,
            "sampling_params": sampling_params,
            "diffusion_params": diffusion_params,
            "_hunyuan_flow": llm_flow,
        }
        llm_session = f"{session_id}-llm"
        llm_params = {"input_request": llm_input_request}

        accumulated_text: List[str] = []
        cot_tokens: List[int] = []
        llm_client_disconnected = False
        llm_system_finished = False
        llm_graph_failure: Optional[str] = None

        async def on_llm_result(ret: GraphCallResult) -> bool:
            nonlocal llm_client_disconnected, llm_system_finished, llm_graph_failure
            if llm_graph_failure is not None:
                return False
            if self.is_graph_http_cancel_result(ret):
                llm_client_disconnected = True
                return True
            if not ret.success:
                llm_graph_failure = ret.error or "auto_llm graph execution failed"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(
                        {
                            "kind": "error",
                            "task": "auto_split",
                            "phase": "llm",
                            "data": llm_graph_failure,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8") + b"\n",
                    context="auto_split/llm",
                ):
                    llm_client_disconnected = True
                return False
            # SYSTEM_FINISH closes the graph-call phase, but it must not close
            # the public auto_split stream yet: a ratio token starts the DiT
            # phase below.  Remember the boundary and emit the one public
            # terminal frame only after we know whether this is a text-only
            # result or a two-phase image result.
            if ret.is_system_finish:
                llm_system_finished = True
                return True
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            if not payload or not isinstance(payload, dict):
                return True
            chunk_data: Dict[str, Any] = {}
            ot = payload.get("output_text")
            if ot is not None:
                text_chunk = ("".join(str(t) for t in ot) if isinstance(ot, list) else str(ot))
                if text_chunk:
                    accumulated_text.append(text_chunk)
                    chunk_data["output_text"] = text_chunk
                    # directive: 逐帧 AR 文本调试日志——ti2i / t2i_distill 的 cot
                    # 阶段每个 token 都会触发一次，量很大会拖慢整体速度，默认降级
                    # 为 debug（不打印）；需要核对 output_text 是否逐帧拼全时，
                    # 临时把日志级别调到 DEBUG 即可看到。
                    logger.debug(
                        "[entry-hyi3-e2e] auto_llm recv text chunk session=%s "
                        "step=%s chunk=%r accum_chars=%d",
                        llm_session, payload.get("step"), text_chunk,
                        sum(len(t) for t in accumulated_text),
                    )
            otok = payload.get("output_tokens")
            if otok is not None:
                if isinstance(otok, list):
                    for t in otok:
                        try:
                            cot_tokens.append(int(t))
                        except Exception:
                            pass
                else:
                    try:
                        cot_tokens.append(int(otok))
                    except Exception:
                        pass
            # ratio token 不从帧字段读取：graph_auto_llm.py 的 wait_outputs 不含
            # to_diffusion（它只在 trigger 命中帧出现一次，放进 per-frame AND 的
            # wait-join 会破坏流式输出）。SGLang 可能把 ratio token 和随后已采样的
            # 普通 token 合并进同一个回调批次，因此不能假定 cot_tokens[-1] 就是
            # ratio token；下方会用官方 tokenizer 的 ratio 表反向解析。
            if chunk_data and wait_outputs_or:
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps({"kind": "wait", "task": "auto_split", "phase": "llm",
                                "data": chunk_data}, ensure_ascii=False).encode("utf-8") + b"\n",
                    context="auto_split/llm",
                ):
                    llm_client_disconnected = True
                    return False
            return True

        async def on_cancel_llm():
            nonlocal llm_client_disconnected, llm_graph_failure
            if llm_graph_failure is not None:
                return
            llm_client_disconnected = True
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "auto_split", "phase": "llm",
                                "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "auto_llm", llm_session, llm_params,
            on_result=on_llm_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel_llm,
        )

        if llm_client_disconnected:
            raise _ClientDisconnected("client disconnected during auto_split/llm")
        if llm_graph_failure is not None:
            raise _GraphStreamFailed(llm_graph_failure)
        if not llm_system_finished:
            raise RuntimeError("auto_llm graph ended without SYSTEM_FINISH")

        # SGLang may deliver ordinary sampled tokens after the ratio token in
        # the same callback batch. Detect the released checkpoint's two ratio
        # vocabulary slices here only to decide whether phase two exists;
        # interpretation and CoT decoding remain in the downstream LLM role.
        ratio_token = next(
            (token for token in reversed(cot_tokens)
             if _is_hunyuan_ratio_token_id(token)),
            None,
        )
        if ratio_token is None:
            # 纯理解（无 ratio token）：没有生图，返回文本。
            logger.info(
                "[entry-hyi3-e2e] auto_split: no ratio token from auto_llm "
                "(session=%s); returning text-only", llm_session,
            )
            output_text = "".join(accumulated_text)
            if not await _write_stream_chunk(
                stream_resp,
                json.dumps(
                    {
                        "kind": "finish",
                        "task": "auto_split",
                        "phase": "llm",
                        "data": {
                            # Wait frames already streamed output_text.  The
                            # canonical aggregate key avoids replaying the
                            # whole answer through OpenAIStreamResponse.
                            "full_output_text": output_text,
                            "full_output_tokens": cot_tokens,
                        },
                    },
                    ensure_ascii=False,
                ).encode("utf-8") + b"\n",
                context="auto_split/llm-finish",
            ):
                raise _ClientDisconnected(
                    "client disconnected during auto_split/llm finish"
                )
            return output_text, None

        logger.info(
            "[entry-hyi3-e2e] auto_split: ratio_token=%s; "
            "delegating ratio/CoT preparation to auto_dit",
            ratio_token,
        )

        # ── Phase 2: diffusion (auto_dit) ────────────────────────────────
        dit_flow: Dict[str, Any] = {
            "task": "auto_dit",
            "bot_task": bot_task,
            "cot_tokens": cot_tokens,
            "system_prompt": system_prompt,
            "use_system_prompt": use_system_prompt,
        }
        if infer_align_image_size is not None:
            dit_flow["infer_align_image_size"] = bool(infer_align_image_size)
        dit_input_request = {
            "messages": full_messages,
            "sampling_params": sampling_params,
            "diffusion_params": diffusion_params,
            "_hunyuan_flow": dit_flow,
        }
        dit_session = f"{session_id}-dit"
        dit_params = {"input_request": dit_input_request}

        image_path: Optional[str] = None
        dit_client_disconnected = False
        dit_system_finished = False
        dit_terminal_emitted = False
        dit_terminal_data: Dict[str, Any] = {}
        dit_graph_failure: Optional[str] = None

        async def on_dit_result(ret: GraphCallResult) -> bool:
            nonlocal image_path, dit_client_disconnected, dit_system_finished
            nonlocal dit_terminal_emitted, dit_graph_failure
            if dit_terminal_emitted:
                return False
            if dit_graph_failure is not None:
                return False
            if self.is_graph_http_cancel_result(ret):
                dit_client_disconnected = True
                return True
            if not ret.success:
                dit_graph_failure = ret.error or "auto_dit graph execution failed"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(
                        {
                            "kind": "error",
                            "task": "auto_split",
                            "phase": "dit",
                            "data": dit_graph_failure,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8") + b"\n",
                    context="auto_split/dit",
                ):
                    dit_client_disconnected = True
                return False
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            chunk_data: Dict[str, Any] = {}
            if payload and isinstance(payload, dict):
                summary_str = payload.get("latents_summary")
                if summary_str:
                    try:
                        chunk_data["latents_summary"] = json.loads(summary_str)
                    except Exception:
                        chunk_data["latents_summary"] = str(summary_str)
                ip_ = payload.get("image_b64")
                if ip_:
                    image_path = str(ip_)
                    chunk_data["image_path"] = image_path
                dit_terminal_data.update(chunk_data)
            if chunk_data and wait_outputs_or:
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps({"kind": "wait", "task": "auto_split", "phase": "dit",
                                "data": chunk_data}, ensure_ascii=False).encode("utf-8") + b"\n",
                    context="auto_split/dit",
                ):
                    dit_client_disconnected = True
                    return False
            if ret.is_system_finish:
                dit_system_finished = True
                # The image normally arrives in the preceding WAIT frame;
                # SYSTEM_FINISH intentionally carries only the framework
                # marker.  Re-attach the accumulated business result to the
                # one public terminal frame.  If no image was produced, do
                # not fabricate a successful finish; the caller fails closed
                # after graph_call_with_cancel returns.
                if image_path is not None and not dit_terminal_emitted:
                    if not await _write_stream_chunk(
                        stream_resp,
                        json.dumps(
                            {
                                "kind": "finish",
                                "task": "auto_split",
                                "phase": "dit",
                                "data": dit_terminal_data,
                            },
                            ensure_ascii=False,
                        ).encode("utf-8") + b"\n",
                        context="auto_split/dit-finish",
                    ):
                        dit_client_disconnected = True
                        return False
                    dit_terminal_emitted = True
            return True

        async def on_cancel_dit():
            nonlocal dit_client_disconnected, dit_graph_failure
            if dit_graph_failure is not None or dit_terminal_emitted:
                return
            dit_client_disconnected = True
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "auto_split", "phase": "dit",
                                "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "auto_dit", dit_session, dit_params,
            on_result=on_dit_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel_dit,
        )
        if dit_client_disconnected:
            raise _ClientDisconnected("client disconnected during auto_split/dit")
        if dit_graph_failure is not None:
            raise _GraphStreamFailed(dit_graph_failure)
        if not dit_system_finished:
            raise RuntimeError("auto_dit graph ended without SYSTEM_FINISH")
        if image_path is None:
            raise RuntimeError("auto_dit graph completed without an image output")
        if not dit_terminal_emitted:
            raise RuntimeError("auto_dit graph completed without a terminal finish frame")
        return "".join(accumulated_text), image_path

    async def _dispatch_generate(
        self,
        *,
        ipr: Dict[str, Any],
        session_id: str,
        meta: Dict,
        user_meta: Dict,
        client_timeout: Optional[float],
        web_req,
        stream_resp,
        full_messages: Optional[List[Dict[str, Any]]] = None,
    ) -> Optional[str]:
        """Forward a generation request; model preparation is downstream."""
        input_params = {"input_request": {
            "messages": full_messages or [],
            "sampling_params": dict(ipr.get("sampling_params") or {}),
            "diffusion_params": dict(ipr.get("diffusion_params") or {}),
            "_hunyuan_flow": {
                "task": "generate",
                "bot_task": str(ipr.get("bot_task") or "image"),
                "system_prompt": ipr.get("system_prompt"),
                "use_system_prompt": ipr.get("use_system_prompt"),
                "infer_align_image_size": bool(
                    ipr.get("infer_align_image_size", False)
                ),
            },
        }}

        image_path: Optional[str] = None
        client_disconnected = False
        system_finished = False
        terminal_emitted = False
        terminal_data: Dict[str, Any] = {}
        graph_failure: Optional[str] = None

        async def on_result(ret: GraphCallResult) -> bool:
            nonlocal image_path, client_disconnected, system_finished, terminal_emitted
            nonlocal graph_failure
            if terminal_emitted:
                return False
            if graph_failure is not None:
                return False
            if self.is_graph_http_cancel_result(ret):
                client_disconnected = True
                return True
            if not ret.success:
                graph_failure = ret.error or "generate graph execution failed"
                if not await _write_stream_chunk(
                    stream_resp,
                    json.dumps(
                        {
                            "kind": "error",
                            "task": "generate",
                            "data": graph_failure,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8") + b"\n",
                    context="generate",
                ):
                    client_disconnected = True
                return False
            wait_outputs_or = self.memory_manager.get_real_tensor(ret.wait_outputs_or)
            finish_flags_or = self.memory_manager.get_real_tensor(ret.finish_flags_or)
            payload = wait_outputs_or or finish_flags_or
            if payload and isinstance(payload, dict):
                chunk_data: Dict[str, Any] = {}
                summary_str = payload.get("latents_summary")
                if summary_str:
                    try:
                        chunk_data["latents_summary"] = json.loads(summary_str)
                    except Exception:
                        chunk_data["latents_summary"] = str(summary_str)
                ip = payload.get("image_b64")
                if ip:
                    image_path = str(ip)
                    chunk_data["image_path"] = image_path
                terminal_data.update(chunk_data)
                if chunk_data and wait_outputs_or:
                    if not await _write_stream_chunk(
                        stream_resp,
                        json.dumps({"kind": "wait", "task": "generate", "data": chunk_data},
                                   ensure_ascii=False).encode("utf-8") + b"\n",
                        context="generate",
                    ):
                        client_disconnected = True
                        return False
            if ret.is_system_finish:
                system_finished = True
                if image_path is not None and not terminal_emitted:
                    if not await _write_stream_chunk(
                        stream_resp,
                        json.dumps(
                            {
                                "kind": "finish",
                                "task": "generate",
                                "data": terminal_data,
                            },
                            ensure_ascii=False,
                        ).encode("utf-8") + b"\n",
                        context="generate-finish",
                    ):
                        client_disconnected = True
                        return False
                    terminal_emitted = True
            return True

        async def on_cancel():
            nonlocal client_disconnected, graph_failure
            if graph_failure is not None or terminal_emitted:
                return
            client_disconnected = True
            try:
                await stream_resp.write(
                    json.dumps({"kind": "error", "task": "generate", "data": "cancelled"}).encode("utf-8") + b"\n"
                )
            except Exception:
                pass

        await self.graph_call_with_cancel(
            "generate", session_id, input_params,
            on_result=on_result,
            meta=meta, user_meta=user_meta,
            timeout=client_timeout,
            transport=web_req.transport,
            on_cancel=on_cancel,
        )
        if client_disconnected:
            raise _ClientDisconnected("client disconnected during generate")
        if graph_failure is not None:
            raise _GraphStreamFailed(graph_failure)
        if not system_finished:
            raise RuntimeError("generate graph ended without SYSTEM_FINISH")
        if image_path is None:
            raise RuntimeError("generate graph completed without an image output")
        if not terminal_emitted:
            raise RuntimeError("generate graph completed without a terminal finish frame")
        return image_path
