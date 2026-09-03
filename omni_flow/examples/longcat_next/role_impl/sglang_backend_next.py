# =============================================================================
# sglang_backend_next.py — SglangBackendNext（longcat_next 专用子类）
# =============================================================================
#
# SglangBackendNext 继承 SglangBackend，覆写多模态（longcat_next）场景下特有的
# 行为，全部通过 PreprocessMixin / SglangBackend 暴露的 hook 实现：
#
#   1. _MODALITY_TOKEN_KEYS（类属性）
#      在 image / audio 的属性查找列表中追加 "<longcat_img_pad>" /
#      "<longcat_audio_pad>" 字面 token 名。
#
#   2. _resolve_token_id_by_name（hook 覆写）
#      基类 _resolve_modality_token_ids 在 tokenizer 属性 / model_config 均未
#      命中时调用本 hook，用 tokenizer.convert_tokens_to_ids 把字面 token 名
#      （"<longcat_img_pad>" 等）解析成 id。
#
#   3. parse_request（方法覆写）+ _last_frame_gate
#      在 parse_request **最后一帧** yield dict 中注入多 LLM 实例路由 gate（三选一）：
#      按 input_extra_infos 的 gen_image / gen_audio 三选一只 yield
#      llm_text_gate / llm_img_gate / llm_aud_gate 之一，未 yield 的两个
#      gate 字段不存在 → graph_multi_llm.py 里对应 generate 节点的 inputs_or
#      永不激活，把整条 generate 路由到唯一 LLM 实例。
#      gate 必须与 max_new_tokens / sampling_params / input_extra_infos 同帧出
#      （framework "同帧全量命中" 约束）。
#
#   4. _messages_to_prompt_ids（方法覆写）
#      apply_chat_template 之后、切 run 之前，在 prompt_ids 末尾的
#      <longcat_img_start> token 前插入
#        <longcat_img_token_size>W H</longcat_img_token_size>
#      对应的 token ids（W/H 从 input_extra_infos 读取）。
#      条件：gen_image=True 且末尾有 <longcat_img_start> token。
#      支持 chat_tmp.jinja 替换 ckpt 内置模板（_OVERRIDE_CHAT_TEMPLATE=True）。
#
#   5. generate（方法覆写）
#      从 input_extra_infos 提取多模态控制字段（gen_image / gen_audio / token_w），
#      cfg fanout sibling 请求，在 finish 帧附加 mm_infos / image_tokens /
#      audio_tokens 供 decoder 消费。
# =============================================================================

import asyncio
import copy
import json
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from omni_flow.compute_flow.llm.sglang_backend import (
    SglangBackend,
    _GenerateLease,
    _SglangTerminalUnconfirmed,
)
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.control_flow.support.async_iterator import close_async_iterator
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    PersistedHistorySchema,
)
from omni_flow.data_flow.global_params_memory_pool.capacity_admission import (
    PageAdmissionDemand,
)
from omni_flow.data_flow.global_params_memory_pool.page_allocation import (
    PageAllocationIntent,
)
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)

# chat_tmp.jinja 与本文件同属 longcat_next 目录（role_impl 的上一级）
_CHAT_TEMPLATE_PATH = Path(__file__).parent.parent / "chat_tmp.jinja"


@dataclass(frozen=True)
class _CfgSiblingOutcome:
    """Result of joining a sibling's real SGLang ownership boundary."""

    scheduler_safe: bool
    error: Optional[BaseException] = None


@dataclass
class _CfgSiblingHandle:
    """Resources and lifecycle signal owned by one CFG sibling request."""

    gc_id: str
    session_id: str
    abort_requested: asyncio.Event
    task: asyncio.Task


class SglangBackendNext(SglangBackend):
    """LongcatNext 专用推理后端。

    继承 SglangBackend，全部通过 hook 覆写 longcat_next 多模态场景的特化逻辑：
      - _MODALITY_TOKEN_KEYS：支持 ``<longcat_img_pad>`` / ``<longcat_audio_pad>`` token 名查找
      - _resolve_token_id_by_name：字面 token 名 → id（convert_tokens_to_ids）
      - _messages_to_prompt_ids：gen_image=True 时在 prompt_ids 末尾
        ``<longcat_img_start>`` token 前插入 size token ids；支持 chat_tmp.jinja 覆盖
      - parse_request + _last_frame_gate：在 last 帧按 gen_image / gen_audio
        三选一注入 ``llm_text_gate`` / ``llm_img_gate`` / ``llm_aud_gate``，
        把整条 generate 路由到唯一 LLM 实例（graph_multi_llm.py）
      - generate：cfg fanout + 在 finish 帧附加 mm_infos / image_tokens / audio_tokens
    """

    # ── modality placeholder token id 解析（覆写 PreprocessMixin 类属性）────
    # 在 image / audio 的属性名列表中增加 longcat_next tokenizer 专有的 token 名，
    # 使 _resolve_modality_token_ids 能通过 convert_tokens_to_ids 查到对应 id。
    _MODALITY_TOKEN_KEYS = {
        "image": ("image_token_id", "im_token_id", "image_token_index", "<longcat_img_pad>"),
        "video": ("video_token_id", "video_token_index"),
        "audio": ("audio_token_id", "audio_token_index", "<longcat_audio_pad>"),
    }

    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        """覆写 PreprocessMixin 兜底 hook：把字面 token 名解析成 id。

        基类 ``_resolve_modality_token_ids`` 在 tokenizer 属性 / model_config
        均未命中时调用本 hook，使 ``"<longcat_img_pad>"`` / ``"<longcat_audio_pad>"``
        等字面 token 名能通过 ``convert_tokens_to_ids`` 解析出对应 id。
        """
        if tokenizer is None:
            return None
        return tokenizer.convert_tokens_to_ids(attr)

    # ── chat_template 替换（懒加载，模块级路径常量）─────────────────────────
    # 若 _OVERRIDE_CHAT_TEMPLATE 为 None，则不替换，直接使用 ckpt 内置模板。
    # 设为 True（默认）时，在首次调用 _messages_to_prompt_ids 时从
    # _CHAT_TEMPLATE_PATH 读取 jinja 内容并缓存到 _chat_template_str。
    _OVERRIDE_CHAT_TEMPLATE: bool = True
    _chat_template_str: Optional[str] = None

    def _load_chat_template(self) -> Optional[str]:
        """懒加载 chat_tmp.jinja 内容；读取失败则 warn 并返回 None（退回 ckpt 模板）。"""
        if not self._OVERRIDE_CHAT_TEMPLATE:
            return None
        if self.__class__._chat_template_str is not None:
            return self.__class__._chat_template_str
        try:
            tmpl = _CHAT_TEMPLATE_PATH.read_text(encoding="utf-8")
            self.__class__._chat_template_str = tmpl
            logger.info(
                f"[SglangBackendNext] loaded chat_template from {_CHAT_TEMPLATE_PATH} "
                f"({len(tmpl)} chars); will override ckpt chat_template."
            )
            return tmpl
        except Exception as _e:
            logger.warning(
                f"[SglangBackendNext] failed to load {_CHAT_TEMPLATE_PATH}: {_e}; "
                "falling back to ckpt chat_template."
            )
            return None

    def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """覆写：
        1. 若 _OVERRIDE_CHAT_TEMPLATE=True，用 chat_tmp.jinja 替换 ckpt 内置模板，
           通过 apply_chat_template 的 chat_template= 参数传入（不修改 tokenizer 对象）。
        2. gen_image=True 且 token_w/token_h 均有值时，在 prompt_ids 最后一个
           token（即 <longcat_img_start>）前插入
           ``<longcat_img_token_size>W H</longcat_img_token_size>`` 的 token ids，
           并同步增长 max_new_tokens。
        """
        # ── 步骤 1：chat_template 替换 ────────────────────────────────────────
        override_tmpl = self._load_chat_template() if not raw_text else None
        if override_tmpl is not None and tokenizer is not None:
            # 直接调用 apply_chat_template，不走 super() 的同名逻辑，
            # 避免重复 apply；raw_text 分支保持不变，仍由 super() 处理。
            try:
                _ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=False,
                    chat_template=override_tmpl,
                )
            except Exception as _e:
                logger.error(
                    f"[preprocess] apply_chat_template (override) failed: {_e}; "
                    f"messages={messages!r}"
                )
                raise
            ids: List[int] = list(_ids)
        else:
            ids = super()._messages_to_prompt_ids(
                messages, tokenizer, raw_text=raw_text, request=request
            )

        if tokenizer is None or request is None or raw_text or not ids:
            return ids

        extra = request.get("input_extra_infos") or {}
        if isinstance(extra, str):
            try:
                import json as _json
                extra = _json.loads(extra)
            except Exception:
                extra = {}

        token_w = extra.get("token_w")
        token_h = extra.get("token_h")
        if not extra.get("gen_image", False) or not token_w or not token_h:
            return ids

        size_str = f"<longcat_img_token_size>{int(token_w)} {int(token_h)}</longcat_img_token_size>"
        size_ids: List[int] = tokenizer.encode(size_str, add_special_tokens=False)
        ids = ids[:-1] + size_ids + ids[-1:]

        sp = request.get("sampling_params")
        if isinstance(sp, dict) and "max_new_tokens" in sp:
            sp["max_new_tokens"] = int(sp["max_new_tokens"]) + int(token_w)

        logger.info(
            f"[_messages_to_prompt_ids] injected {size_str!r} before last token; "
            f"new_prompt_ids_len={len(ids)} max_new_tokens_delta=+{token_w}"
        )
        return ids

    def _last_frame_gate(self, req_obj: Dict[str, Any]) -> Dict[str, Any]:
        """计算本请求该 yield 的路由 gate（三选一）。

        按 ``input_extra_infos`` 的 ``gen_image`` / ``gen_audio`` 互斥三选一只
        yield 唯一一个 gate 字段：

          - 生图请求（``gen_image=True``）            → ``llm_img_gate``
          - 生音频请求（``gen_audio=True``）          → ``llm_aud_gate``
          - 其余（纯文本 / 含 image / audio 理解）    → ``llm_text_gate``

        gate 字段的值用 ``True`` 占位——framework 看的是字段"是否产出"，不看值。
        gate 注入位置见 ``parse_request`` 覆写。
        """
        raw = req_obj.get("input_extra_infos")
        extra = raw or {}
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except Exception:
                extra = {}
        gen_image = bool(extra.get("gen_image", False))
        gen_audio = bool(extra.get("gen_audio", False))
        if gen_image:
            gate_key = "llm_img_gate"
        elif gen_audio:
            gate_key = "llm_aud_gate"
        else:
            gate_key = "llm_text_gate"
        logger.info(
            f"[_last_frame_gate] raw_type={type(raw).__name__} "
            f"raw_value={raw!r} parsed_extra={extra!r} "
            f"gen_image={gen_image} gen_audio={gen_audio} -> {gate_key}"
        )
        return {gate_key: True}

    def parse_request(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """覆写：在 last 帧 yield dict 中注入多 LLM 路由 gate。

        gate 必须与 ``max_new_tokens / sampling_params / input_extra_infos`` 同帧出
        （framework "同帧全量命中" 约束；基类把后三者放在 last 帧）。
        """
        # input_request 可能形态：dict / str / List[AllocationInfo]（看上游路径）。
        # 前两种已是真值；List[AllocationInfo] 需经 get_real_tensor 取出。
        request = input_params.get("input_request")
        if not isinstance(request, (dict, str)):
            request = self.memory_manager.get_real_tensor(input_params).get("input_request")
        req_obj = request if isinstance(request, dict) else json.loads(request)
        gate_wrap = self.memory_manager.wrap_output_for_return(self._last_frame_gate(req_obj))

        # peek-ahead：last 帧暂存，注入 gate 后再 yield。
        prev = None
        for frame in super().parse_request(meta, input_params):
            if prev is not None:
                yield prev
            prev = frame
        if prev is None:
            return
        prev.update(gate_wrap)
        yield prev

    def join_input(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """Join prompt data and emit the multi-LLM route gate atomically.

        A gate emitted directly by ``parse_request`` and prompt controls emitted
        by the ABC join belong to different graph occurrences.  Re-derive the
        same mutually exclusive gate here so every selected ``generate`` input
        comes from one joined event.  Single-LLM graphs simply ignore it.
        """
        real_inputs = self.memory_manager.get_real_tensor(input_params)
        groups = real_inputs if isinstance(real_inputs, list) else [real_inputs]
        raw_extra = None
        for group in groups:
            if isinstance(group, dict) and "input_extra_infos" in group:
                raw_extra = group["input_extra_infos"]
                break
        if isinstance(raw_extra, (list, tuple)):
            raw_extra = raw_extra[0] if raw_extra else None
        gate = self.memory_manager.wrap_output_for_return(
            self._last_frame_gate({"input_extra_infos": raw_extra})
        )
        for frame in super().join_input(meta, input_params):
            frame.update(gate)
            yield frame

    # <longcat_assistant> token id。cfg sibling 的输入 = primary prompt_ids
    # 中该 token 之后(不含)的所有 id —— 对应 cfg 语义里的 uncond 部分
    # (size + start,不含文本)。
    _LONGCAT_ASSISTANT_TOKEN_ID = 48

    # sibling 等待兜底超时,防止异常下泄漏。
    _CFG_SIBLING_TIMEOUT_S = 60.0
    _CFG_LEASE_STATE_KEY = "longcat_cfg_sibling"

    def _copy_generated_tokens_to_output_pool(
        self,
        tensor: torch.Tensor,
        *,
        param_name: str,
        rid: str,
        session_id: str,
    ) -> torch.Tensor:
        """Keep generated modality tokens in transport-managed memory.

        ``torch.cat`` allocates ordinary framework memory. Returning that
        tensor makes ``wrap_output_for_return`` serialize every token inline
        and bypasses the registered transfer path. Copy the compact result
        into an output allocation whose lifetime is owned by this request.
        """
        contiguous = tensor.detach().contiguous()
        shared = self.memory_manager.create_output(
            param_name,
            req_id=rid,
            session_id=session_id,
            shape=tuple(contiguous.shape),
            dtype=contiguous.dtype,
            # MemoryManager RPC payloads are msgpack encoded. A torch.device
            # object is not serializable when the client has no ordinal-remap
            # table, whereas the canonical string is supported in both modes.
            device=str(contiguous.device),
        )
        shared.copy_(contiguous.to(device=shared.device))
        return shared

    async def _run_cfg_sibling_lifecycle(
        self,
        *,
        sibling_rid: str,
        sibling_sampling: Dict[str, Any],
        sibling_extra: Dict[str, Any],
        dp_room: int,
        abort_requested: asyncio.Event,
    ) -> _CfgSiblingOutcome:
        """Consume one sibling until SGLang's scheduler ownership is settled."""
        pump_task: Optional[asyncio.Task] = None
        abort_waiter: Optional[asyncio.Task] = None
        request_started = asyncio.Event()
        request_state: Any = None
        lifecycle_error: Optional[BaseException] = None

        try:
            async_gen = await self.engine.async_generate(
                input_ids=[0, 0],
                sampling_params=sibling_sampling,
                input_extra_infos=sibling_extra,
                stream=True,
                rid=sibling_rid,
                data_parallel_rank=dp_room,
            )
            output_queue: asyncio.Queue = asyncio.Queue()
            consumer_advance = asyncio.Event()
            drain_mode = asyncio.Event()
            # Sibling output is intentionally discarded.  Starting in drain
            # mode also avoids building an unbounded queue while primary runs.
            drain_mode.set()
            pump_task = asyncio.create_task(
                self._pump_engine_stream(
                    async_gen, output_queue, request_started,
                    consumer_advance, drain_mode,
                ),
                name=f"sglang-cfg-sibling-pump:{sibling_rid}",
            )
            await request_started.wait()
            request_state = self._get_tokenizer_request_state(sibling_rid)

            abort_waiter = asyncio.create_task(abort_requested.wait())
            await asyncio.wait(
                {pump_task, abort_waiter},
                return_when=asyncio.FIRST_COMPLETED,
            )
        except BaseException as exc:
            # If a cancellation/error interrupted the lifecycle owner, retain
            # the pump and settle it through the common terminal barrier below.
            lifecycle_error = exc
            abort_requested.set()
        finally:
            if abort_waiter is not None and not abort_waiter.done():
                abort_waiter.cancel()
                await asyncio.gather(abort_waiter, return_exceptions=True)

        if pump_task is None:
            # Engine.async_generate returns before TokenizerManager starts its
            # generator.  Failure before pump creation therefore has no remote
            # scheduler owner.
            return _CfgSiblingOutcome(True, lifecycle_error)

        try:
            deferred_cancel = (
                await self._drain_engine_request_cancellation_resilient(
                    sibling_rid,
                    pump_task,
                    request_started,
                    send_abort=abort_requested.is_set(),
                    request_state=request_state,
                )
            )
        except _SglangTerminalUnconfirmed as exc:
            return _CfgSiblingOutcome(False, exc)
        except BaseException as exc:
            # The common helper emits non-_SglangTerminalUnconfirmed errors only
            # after natural iterator exhaustion or proven pre-dispatch failure.
            return _CfgSiblingOutcome(True, lifecycle_error or exc)

        return _CfgSiblingOutcome(
            True, lifecycle_error or deferred_cancel,
        )

    def _release_cfg_sibling_resources(
        self, sibling_rid: str, sibling_session_id: str,
    ) -> None:
        """Release both sibling MM owners, attempting both on partial failure."""
        release_error: Optional[BaseException] = None
        try:
            self.memory_manager.release_tmp_cache(
                sibling_rid, sibling_session_id,
            )
        except BaseException as exc:
            release_error = exc
            logger.exception(
                "[cfg_fanout] release_tmp_cache failed: rid=%s session=%s",
                sibling_rid, sibling_session_id,
            )
        try:
            self.memory_manager.release_global_cache(sibling_session_id)
        except BaseException as exc:
            release_error = release_error or exc
            logger.exception(
                "[cfg_fanout] release_global_cache failed: rid=%s session=%s",
                sibling_rid, sibling_session_id,
            )
        if release_error is not None:
            raise release_error

    async def _rollback_cfg_sibling_resources(
        self,
        sibling_rid: str,
        sibling_session_id: str,
        lease: _GenerateLease,
    ) -> None:
        """Cancellation-resilient rollback before any engine dispatch."""
        cleanup_task = asyncio.create_task(
            self._run_kv_operation(
                "mutation",
                self._release_cfg_sibling_resources,
                sibling_rid,
                sibling_session_id,
            ),
            name=f"sglang-cfg-prepare-rollback:{sibling_rid}",
        )
        deferred_cancel = await self._join_task_cancellation_resilient(
            cleanup_task,
        )
        try:
            cleanup_task.result()
        except BaseException as exc:
            cleanup_error = RuntimeError(
                f"CFG sibling rollback failed: rid={sibling_rid} "
                f"session={sibling_session_id}: {exc}"
            )
            self._poison_generate_lease(lease, cleanup_error)
            raise cleanup_error from exc
        if deferred_cancel is not None:
            raise deferred_cancel

    async def _finalize_cfg_sibling(
        self,
        handle: _CfgSiblingHandle,
        *,
        primary_finished_normally: bool,
        lease: _GenerateLease,
    ) -> None:
        """Abort if needed, join terminal ownership, then release sibling MM."""
        deferred_cancel: Optional[asyncio.CancelledError] = None
        if primary_finished_normally and not handle.task.done():
            try:
                done, _ = await asyncio.wait(
                    {handle.task}, timeout=self._CFG_SIBLING_TIMEOUT_S,
                )
            except asyncio.CancelledError as exc:
                # Cancellation changes a graceful wait into an abort, but may
                # not let the owner return before the sibling task is joined.
                deferred_cancel = exc
                done = set()
            if not done:
                if deferred_cancel is None:
                    logger.warning(
                        "[cfg_fanout] sibling timeout after %ss; aborting rid=%s",
                        self._CFG_SIBLING_TIMEOUT_S, handle.gc_id,
                    )
                handle.abort_requested.set()
        elif not primary_finished_normally:
            handle.abort_requested.set()

        join_cancel = await self._join_task_cancellation_resilient(handle.task)
        deferred_cancel = deferred_cancel or join_cancel
        try:
            outcome = handle.task.result()
        except BaseException as exc:
            # The lifecycle task is written to return an explicit outcome for
            # every owned-stream error.  An escaping exception has no terminal
            # proof, so quarantine rather than reclaim its memory.
            terminal_error = _SglangTerminalUnconfirmed(
                f"CFG sibling lifecycle escaped before terminal proof: "
                f"rid={handle.gc_id}: {exc}"
            )
            self._poison_generate_lease(lease, terminal_error)
            logger.critical(
                "[cfg_fanout] sibling terminal unconfirmed; resources retained: "
                "rid=%s session=%s",
                handle.gc_id, handle.session_id, exc_info=True,
            )
            raise terminal_error from exc

        if not outcome.scheduler_safe:
            terminal_error = outcome.error
            if not isinstance(terminal_error, _SglangTerminalUnconfirmed):
                terminal_error = _SglangTerminalUnconfirmed(
                    f"CFG sibling terminal unconfirmed: rid={handle.gc_id}: "
                    f"{terminal_error}"
                )
            self._poison_generate_lease(lease, terminal_error)
            logger.critical(
                "[cfg_fanout] sibling terminal unconfirmed; resources retained: "
                "rid=%s session=%s error=%s",
                handle.gc_id, handle.session_id, terminal_error,
            )
            raise terminal_error

        try:
            await self._run_kv_operation(
                "mutation",
                self._release_cfg_sibling_resources,
                handle.gc_id,
                handle.session_id,
            )
        except asyncio.CancelledError as exc:
            # _run_kv_operation raises cancellation only after its worker has
            # returned, so both release calls have already been attempted.
            if exc.__cause__ is not None:
                self._poison_generate_lease(lease, exc.__cause__)
            deferred_cancel = deferred_cancel or exc
        except BaseException as exc:
            self._poison_generate_lease(lease, exc)
            raise
        if deferred_cancel is not None:
            if outcome.error is not None:
                raise deferred_cancel from outcome.error
            raise deferred_cancel
        if outcome.error is not None:
            logger.warning(
                "[cfg_fanout] sibling stopped with an error after terminal "
                "confirmation: primary_rid=%s sibling_rid=%s error=%s",
                lease.rid, handle.gc_id, outcome.error,
            )
            raise outcome.error

    def _build_cfg_sibling_resource_plan(
        self,
        *,
        primary_prompt_ids: List[int],
        primary_max_new_tokens: int,
        sampling_params: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Build the sibling footprint and history rows without MM mutation."""

        primary_prompt_ids = [int(value) for value in primary_prompt_ids]
        try:
            asst_pos = (
                len(primary_prompt_ids)
                - 1
                - primary_prompt_ids[::-1].index(
                    self._LONGCAT_ASSISTANT_TOKEN_ID
                )
            )
        except ValueError as exc:
            raise ValueError(
                "CFG sibling primary input has no longcat assistant token"
            ) from exc
        sibling_input_ids = primary_prompt_ids[asst_pos + 1:]
        sibling_prefill_len = len(sibling_input_ids)
        if sibling_prefill_len <= 0:
            raise ValueError("CFG sibling input after assistant token is empty")

        history_schema = getattr(self, "_history_schema", None)
        if not isinstance(history_schema, PersistedHistorySchema):
            raise RuntimeError(
                "CFG sibling requires an initialized persisted history schema"
            )
        ids_field = history_schema.field(self.history_input_ids_key)
        sibling_ids_tensor = torch.tensor(
            sibling_input_ids, dtype=ids_field.dtype,
        )
        update_dict: Dict[str, torch.Tensor] = {
            self.history_input_ids_key: sibling_ids_tensor,
        }

        # This sibling prompt is a freshly reconstructed text-only suffix, so
        # its canonical history hashes are the token IDs themselves (the same
        # rule used by PreprocessMixin._write_one_page for text rows).  The
        # shared schema then validates these authored rows and fills every
        # remaining persisted axis without admitting server-only outputs.
        # In particular, history_input_embs is only a zero storage placeholder:
        # joined model prefill independently computes the suffix's real OE from
        # these IDs.  It must not be consumed as the semantic CFG embedding.
        if self.history_input_hash_ids_key in history_schema.names:
            hash_field = history_schema.field(
                self.history_input_hash_ids_key
            )
            update_dict[self.history_input_hash_ids_key] = torch.tensor(
                [int(token_id) & 0x7FFFFFFF for token_id in sibling_input_ids],
                dtype=hash_field.dtype,
            )
        update_dict = self._complete_history_tensors(
            update_dict, sibling_prefill_len,
        )

        page_size = int(self.server_args.page_size)
        total_slots = math.ceil(
            (sibling_prefill_len + int(primary_max_new_tokens)) / page_size
        )
        return {
            "input_ids": sibling_input_ids,
            "prefill_len": sibling_prefill_len,
            "max_new_tokens": int(primary_max_new_tokens),
            "history_update": update_dict,
            "total_slots": total_slots,
            "sampling_params": dict(sampling_params),
        }

    def _prepare_cfg_sibling_resources(
        self,
        sibling_rid: str,
        sibling_session_id: str,
        prepared: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Materialize a preflighted sibling plan on the mutation worker lane.

        The caller may enter this mutation helper only after the aggregate
        primary+CFG footprint has been reserved on its generate lease.
        """
        if not isinstance(prepared, dict):
            raise RuntimeError("CFG sibling mutation requires a prepared plan")
        prepared = dict(prepared)

        sibling_input_ids = list(prepared["input_ids"])
        sibling_prefill_len = int(prepared["prefill_len"])
        primary_max_new_tokens = int(prepared["max_new_tokens"])
        update_dict = dict(prepared["history_update"])
        self.memory_manager.append_to_global_parameters(
            "history_info",
            session_id=sibling_session_id,
            req_id=sibling_rid,
            update_tensor_dict=update_dict,
            start_idx=0,
        )

        total_slots = int(prepared["total_slots"])
        assignment = self.memory_manager.allocate_page_intent(
            "kv_cache",
            PageAllocationIntent(private_pages=total_slots),
            req_id=sibling_rid,
            session_id=sibling_session_id,
            # The aggregate primary+CFG admission lease owns this capacity,
            # but a preceding request may still be completing its physical
            # release. Preserve the backend's bounded blocking contract while
            # keeping the typed slot split intact.
            blocking=True,
        )

        output_tensors = None
        if self.output_keys:
            local_output_tensors = self._create_output_tensors(
                sibling_rid,
                sibling_session_id,
                max(primary_max_new_tokens, 0),
            )
            output_tensors = self.memory_manager.wrap_output_for_return(
                local_output_tensors,
            )

        return {
            "input_ids": sibling_input_ids,
            "prefill_len": sibling_prefill_len,
            "max_new_tokens": primary_max_new_tokens,
            "slots": list(assignment.private_slots),
            "output_tensors": output_tensors,
            "sampling_params": dict(prepared["sampling_params"]),
        }

    async def _additional_kv_page_admission_demand(
        self,
        *,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
        input_extra_infos: Dict[str, Any],
        plan,
        lease: _GenerateLease,
    ) -> PageAdmissionDemand:
        """Stage CFG rows and return their private footprint without MM writes."""

        del meta, input_params
        lease.adapter_state.pop(self._CFG_LEASE_STATE_KEY, None)
        if not (
            bool(input_extra_infos.get("gen_image", False))
            and input_extra_infos.get("cfg_scale") is not None
        ):
            return PageAdmissionDemand((), 0)

        # In the history path, _resolve_hash_plan populated engine_input_ids
        # from its strict ``history_info[0:prefill_len]`` snapshot and rejected
        # any disagreeing direct fast-path IDs.  Reusing that authoritative
        # value preserves multi-round/join semantics while avoiding a second
        # mutable-session snapshot between capacity planning and allocation.
        prepared = self._build_cfg_sibling_resource_plan(
            primary_prompt_ids=list(plan.engine_input_ids),
            primary_max_new_tokens=int(plan.max_new_tokens or 0),
            sampling_params=sampling_params,
        )
        lease.adapter_state[self._CFG_LEASE_STATE_KEY] = {
            "prepared": prepared,
            "handle": None,
        }
        # The sibling has no reusable content page chain: every requested KV
        # page is private and simultaneously live with the primary footprint.
        return PageAdmissionDemand((), int(prepared["total_slots"]))

    async def _after_kv_capacity_reserved(
        self,
        *,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        sampling_params: Dict[str, Any],
        input_extra_infos: Dict[str, Any],
        plan,
        lease: _GenerateLease,
    ) -> None:
        """Allocate and dispatch CFG only after the combined lease is held."""

        del sampling_params, plan
        state = lease.adapter_state.get(self._CFG_LEASE_STATE_KEY)
        if state is None:
            return
        handle = await self._spawn_cfg_sibling_request(
            meta, input_params, input_extra_infos, lease,
        )
        state["handle"] = handle

    async def _spawn_cfg_sibling_request(
        self,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        primary_extra: Dict[str, Any],
        lease: _GenerateLease,
    ) -> _CfgSiblingHandle:
        """额外生成一个sibling sglang 请求，用于 cfg生图。
        请求对共享 group_name=<primary_rid> / group_size=2，
        scheduler的 _group_first_iterator 会将它们分派到同一个prefill batch中。
        sibling的 input_ids 等于primary在 <longcat_assistant> 标记之后的 prompt_ids。
        sibling的输出将被丢弃，由业务层保证同时eos。

        返回的 handle 持有原始 iterator 的完整生命周期。准备失败会先回滚
        sibling 资源再向上抛出；不能让 primary 降级成非 CFG 生图，因为 LongCat
        的图像采样器要求 cond/uncond 成对调度，单路 dispatch 会击穿 scheduler。
        MM 资源只能在 handle 证明 scheduler terminal 后释放。
        """
        primary_rid = meta.gc_id
        session_id = meta.session_id
        group_name = primary_rid
        cfg_state = lease.adapter_state.get(self._CFG_LEASE_STATE_KEY) or {}
        prepared = cfg_state.get("prepared")
        capacity_lease = lease.capacity_lease
        if (
            not isinstance(prepared, dict)
            or capacity_lease is None
            or not capacity_lease.active
        ):
            raise RuntimeError(
                "CFG sibling allocation requires a preflighted aggregate "
                "primary+sibling capacity reservation"
            )
        sibling_session_id = f"{session_id}__cfg1_{uuid.uuid4().hex[:6]}"
        sibling_rid = f"{primary_rid}__cfg1_{uuid.uuid4().hex[:6]}"

        try:
            prepared = await self._run_kv_operation(
                "mutation",
                self._prepare_cfg_sibling_resources,
                sibling_rid,
                sibling_session_id,
                prepared,
            )
        except BaseException as exc:
            logger.warning(
                "[cfg_fanout] prepare sibling failed (primary_rid=%s): %s; "
                "abort primary before scheduler dispatch",
                primary_rid, exc, exc_info=True,
            )
            try:
                await self._rollback_cfg_sibling_resources(
                    sibling_rid, sibling_session_id, lease,
                )
            except BaseException as rollback_error:
                raise rollback_error from exc
            raise

        sibling_input_ids = prepared["input_ids"]
        sibling_prefill_len = prepared["prefill_len"]
        primary_max_new_tokens = prepared["max_new_tokens"]
        sibling_slots = prepared["slots"]
        sibling_sampling = prepared["sampling_params"]
        sibling_output_tensors = prepared["output_tensors"]

        sibling_task: Optional[asyncio.Task] = None
        abort_requested: Optional[asyncio.Event] = None
        try:
            # 为primary增加分组信息
            primary_extra["group_name"] = group_name
            primary_extra["group_size"] = 2
            primary_extra["group_role"] = "cond"
            patched = self.memory_manager.wrap_output_for_return(
                {"input_extra_infos": json.dumps(primary_extra)}
            )
            input_params["input_extra_infos"] = patched["input_extra_infos"]

            sibling_extra = copy.deepcopy(primary_extra)
            sibling_extra["omni_flow"] = {
                "session_id": sibling_session_id,
                "prefix_len": 0,
                "extend_len": sibling_prefill_len,
                "prefill_len": sibling_prefill_len,
                "max_new_tokens": primary_max_new_tokens,
                "slots": sibling_slots,
                "page_ids": [],
                "req_time": time.time(),
            }
            if sibling_output_tensors is not None:
                sibling_extra["omni_flow"][
                    "output_tensors"
                ] = sibling_output_tensors
            sibling_extra["group_role"] = "uncond"

            logger.info(
                "[cfg_fanout] primary_rid=%s sibling_rid=%s group_size=2 "
                "sibling_input=%s cfg_scale=%s",
                primary_rid, sibling_rid, sibling_input_ids,
                primary_extra.get("cfg_scale"),
            )

            # Pulling the returned iterator is what dispatches the request.  The
            # lifecycle task owns it through natural terminal exhaustion.
            abort_requested = asyncio.Event()
            sibling_task = asyncio.create_task(
                self._run_cfg_sibling_lifecycle(
                    sibling_rid=sibling_rid,
                    sibling_sampling=sibling_sampling,
                    sibling_extra=sibling_extra,
                    dp_room=meta.dp_room,
                    abort_requested=abort_requested,
                ),
                name=f"sglang-cfg-sibling:{sibling_rid}",
            )
            return _CfgSiblingHandle(
                gc_id=sibling_rid,
                session_id=sibling_session_id,
                abort_requested=abort_requested,
                task=sibling_task,
            )
        except BaseException as exc:
            logger.exception(
                "[cfg_fanout] sibling construction failed: rid=%s session=%s",
                sibling_rid, sibling_session_id,
            )
            try:
                if sibling_task is None:
                    await self._rollback_cfg_sibling_resources(
                        sibling_rid, sibling_session_id, lease,
                    )
                else:
                    assert abort_requested is not None
                    handle = _CfgSiblingHandle(
                        gc_id=sibling_rid,
                        session_id=sibling_session_id,
                        abort_requested=abort_requested,
                        task=sibling_task,
                    )
                    await self._finalize_cfg_sibling(
                        handle,
                        primary_finished_normally=False,
                        lease=lease,
                    )
            except BaseException as cleanup_error:
                raise cleanup_error from exc
            raise

    async def _generate_admitted(
        self,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        lease: _GenerateLease,
    ):
        """Run CFG fanout under the common aggregate capacity reservation."""
        primary_iterator = super()._generate_admitted(
            meta, input_params, lease,
        )
        primary_finished_normally = False
        try:
            async for item in primary_iterator:
                yield item
            primary_finished_normally = True
        finally:
            cfg_state = lease.adapter_state.get(self._CFG_LEASE_STATE_KEY) or {}
            sibling: Optional[_CfgSiblingHandle] = cfg_state.get("handle")
            if sibling is not None and not primary_finished_normally:
                # Abort both CFG group members concurrently.  Waiting for the
                # primary close first can deadlock if its group teardown still
                # depends on the sibling leaving the scheduler.
                sibling.abort_requested.set()
            try:
                await close_async_iterator(primary_iterator)
            finally:
                if sibling is not None:
                    try:
                        await self._finalize_cfg_sibling(
                            sibling,
                            primary_finished_normally=primary_finished_normally,
                            lease=lease,
                        )
                    finally:
                        lease.adapter_state.pop(
                            self._CFG_LEASE_STATE_KEY, None,
                        )
                else:
                    lease.adapter_state.pop(
                        self._CFG_LEASE_STATE_KEY, None,
                    )

    async def generate(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """覆写 generate：缓存 mm_infos，在 finish 帧附加 mm_infos 和全量 all_multi_tokens 字段
        供 decoder 消费。

        策略：
          1. 从 input_extra_infos 解析 gen_image / gen_audio / token_w。
          2. 委托基类完整 generate 流程，逐帧转发；同时在内部累积每帧 token 中的
             multi_tokens，普通 token 帧原样 yield（不附加额外字段）。
          3. 遇到 finish 帧时，将 mm_infos（JSON str）与累积好的全量
             all_multi_tokens 一并附加到 finish 帧 yield。

        decoder（image_decoder / audio_decoder）的 or-group [finish, step] 直接
        从 finish 帧读取 mm_infos 和 all_multi_tokens，无需 token 帧逐帧路由到
        decoder 侧累积，避免大量中间帧调度开销。
        """
        session_id = meta.session_id
        rid = meta.gc_id
        logger.info(f"[generate!!] session={session_id} rid={rid}")

        # token 帧原样 yield 并本地累积 multi_tokens;finish 帧附加全量
        # all_multi_tokens + mm_infos 一起 yield,decoder 只订阅 finish 帧。
        _accumulated_multi_tokens: List = []
        _controls_loaded = False
        _gen_image = False
        _gen_audio = False
        _mm_infos_str = ""
        base_iterator = super().generate(meta, input_params)

        try:
            async for item in base_iterator:
                # Loading wrapped request controls is deliberately lazy: the
                # first base item can only arrive after SglangBackend.generate
                # acquired the same-session lease and entered our admitted
                # override above.
                if not _controls_loaded:
                    raw_params = self.memory_manager.get_real_tensor(input_params)
                    extra_raw = raw_params.get("input_extra_infos")
                    if isinstance(extra_raw, str) and extra_raw:
                        input_extra_infos = json.loads(extra_raw)
                    elif isinstance(extra_raw, dict):
                        input_extra_infos = extra_raw
                    else:
                        input_extra_infos = {}
                    _gen_image = bool(input_extra_infos.get("gen_image", False))
                    _gen_audio = bool(input_extra_infos.get("gen_audio", False))
                    token_w = int(input_extra_infos.get("token_w", 18) or 18)
                    token_h = int(input_extra_infos.get("token_h", 18) or 18)
                    _mm_infos_str = json.dumps({
                        "gen_image": _gen_image,
                        "gen_audio": _gen_audio,
                        "token_w": token_w,
                        "token_h": token_h,
                        "refiner_seed": int(
                            input_extra_infos.get("refiner_seed", 42)
                        ),
                        "refiner_steps": int(
                            input_extra_infos.get("refiner_steps", 28)
                        ),
                        "refiner_text_guidance_scale": float(
                            input_extra_infos.get(
                                "refiner_text_guidance_scale", 1.5,
                            )
                        ),
                        "refiner_image_guidance_scale": float(
                            input_extra_infos.get(
                                "refiner_image_guidance_scale", 1.5,
                            )
                        ),
                        "refiner_cfg_range": input_extra_infos.get(
                            "refiner_cfg_range", [0.0, 1.0],
                        ),
                    })
                    _controls_loaded = True
                _unwrapped = self.memory_manager.get_real_tensor(item)
                if "finish" in _unwrapped:
                    # finish 帧：附加 mm_infos、image_tokens、audio_tokens 后 yield。
                    # 根据 gen_image / gen_audio 决定各自携带累积 tensor 还是 None：
                    #   - 对应类型为 True  → cat 全量 tensor 放入对应字段
                    #   - 对应类型为 False → 该字段置 None（decoder 侧按 None 判空跳过）
                    _unwrapped["mm_infos"] = _mm_infos_str
                    _all = torch.cat(_accumulated_multi_tokens, dim=0) if _accumulated_multi_tokens else None
                    _unwrapped["image_tokens"] = (
                        self._copy_generated_tokens_to_output_pool(
                            _all,
                            param_name="image_tokens",
                            rid=rid,
                            session_id=session_id,
                        )
                        if _gen_image and _all is not None else None
                    )
                    _unwrapped["audio_tokens"] = (
                        self._copy_generated_tokens_to_output_pool(
                            _all,
                            param_name="audio_tokens",
                            rid=rid,
                            session_id=session_id,
                        )
                        if _gen_audio and _all is not None else None
                    )
                    logger.info(
                        f"[generate.finish] session={session_id} rid={rid} "
                        f"mm_infos={_mm_infos_str} "
                        f"image_tokens={'None' if _unwrapped['image_tokens'] is None else tuple(_unwrapped['image_tokens'].shape)} "
                        f"audio_tokens={'None' if _unwrapped['audio_tokens'] is None else tuple(_unwrapped['audio_tokens'].shape)}"
                    )
                    yield self.memory_manager.wrap_output_for_return(_unwrapped)
                else:
                    # token 帧：累积 multi_tokens，原样转发
                    _mt = _unwrapped.get("multi_tokens")
                    if _mt is not None:
                        _accumulated_multi_tokens.append(_mt)
                    yield item
        finally:
            await close_async_iterator(base_iterator)
