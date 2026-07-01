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
#   3. _should_emit_recompute_frame（hook 覆写）
#      多模态多段 run 下仅末帧（sampling_params 在场）才发出 recompute frame，
#      避免非末帧 history 未写完时的过早重 prefill。
#
#   4. _aggregate_prefix_extend（hook 覆写）
#      汇总帧 extend_len 改为累积量 (base_offset - match_len) + total_extend，
#      确保多段 run 下 generate 读到完整历史。need_decode / only_prefill 标志
#      由基类汇总帧逻辑统一附加。
#
#   5. parse_request（方法覆写）+ _last_frame_gate
#      在 parse_request **最后一帧** yield dict 中注入多 LLM 实例路由 gate（三选一）：
#      按 input_extra_infos 的 gen_image / gen_audio 三选一只 yield
#      llm_text_gate / llm_img_gate / llm_aud_gate 之一，未 yield 的两个
#      gate 字段不存在 → graph_multi_llm.py 里对应 generate 节点的 inputs_or
#      永不激活，把整条 generate 路由到唯一 LLM 实例。
#      gate 必须与 max_new_tokens / sampling_params / input_extra_infos 同帧出
#      （framework "同帧全量命中" 约束）。
#
#   6. _messages_to_prompt_ids（方法覆写）
#      apply_chat_template 之后、切 run 之前，在 prompt_ids 末尾的
#      <longcat_img_start> token 前插入
#        <longcat_img_token_size>W H</longcat_img_token_size>
#      对应的 token ids（W/H 从 input_extra_infos 读取）。
#      条件：gen_image=True 且末尾有 <longcat_img_start> token。
#      支持 chat_tmp.jinja 替换 ckpt 内置模板（_OVERRIDE_CHAT_TEMPLATE=True）。
#
#   7. generate（方法覆写）
#      从 input_extra_infos 提取多模态控制字段（gen_image / gen_audio / token_w），
#      cfg fanout sibling 请求，在 finish 帧附加 mm_infos / image_tokens /
#      audio_tokens 供 decoder 消费。
# =============================================================================

import asyncio
import copy
import json
import math
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils import logging

logger = logging.getLogger(__name__)

# chat_tmp.jinja 与本文件同属 longcat_next 目录（role_impl 的上一级）
_CHAT_TEMPLATE_PATH = Path(__file__).parent.parent / "chat_tmp.jinja"


class SglangBackendNext(SglangBackend):
    """LongcatNext 专用推理后端。

    继承 SglangBackend，全部通过 hook 覆写 longcat_next 多模态场景的特化逻辑：
      - _MODALITY_TOKEN_KEYS：支持 ``<longcat_img_pad>`` / ``<longcat_audio_pad>`` token 名查找
      - _resolve_token_id_by_name：字面 token 名 → id（convert_tokens_to_ids）
      - _should_emit_recompute_frame：仅末帧（sampling_params 在场）发出 recompute frame
      - _aggregate_prefix_extend：汇总帧 extend_len 改为累积量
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

    def _should_emit_recompute_frame(self, input_params: Dict[str, Any]) -> bool:
        """覆写：多模态多段 run 下，仅末帧（``sampling_params`` 在场）才发出
        recompute frame。

        各段独立触发 prefix_matching invocation。非末帧调用时 history 尚未写完，
        此时的 recompute_len 是基于「部分 history」的过早判断——末帧主帧的完整
        prefill（extend_len=cumulative）已覆盖全部历史，非末帧的 recompute_frame
        多余，且会在到达 generate 时主帧已完成 prefill 后触发额外重复 recompute，
        破坏 decode 状态。``sampling_params`` 只在 parse_request 末帧携带，故据此
        判定 is_last_run。
        """
        is_last_run = input_params.get("sampling_params") is not None
        return super()._should_emit_recompute_frame(input_params) and is_last_run

    def _aggregate_prefix_extend(
        self, *, match_len: int, base_offset: int, total_extend: int,
    ) -> Tuple[int, int]:
        """覆写：汇总帧 extend_len 改为累积量。

        多模态多段 run 下各段分别触发独立 invocation，每次 base_offset 已含前
        几段写入 history 的长度。generate 用 ``prefill_len = prefix_len +
        extend_len`` 决定读多少历史，故 extend_len 必须是
        ``(base_offset - match_len) + total_extend`` —— 未被 KV cache 命中的历史
        前缀 + 本帧新增 token。单段纯文本（base_offset=0, match_len=0）结果不变。
        """
        return match_len, (base_offset - match_len) + total_extend

    def prefix_matching(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """覆写：在基类 prefix_matching 之上，对汇总帧补注 ``need_decode=True``。

        longcat_next 的 graph.py 里 ``max_new_tokens`` 由 parse_request 那路传入
        generate，不经过 prefix_matching 的 input_params——基类汇总帧只在
        ``input_params.get("max_new_tokens")`` 不为 None 时才注入 need_decode，
        导致 generate 的第三路 OR-group 永远凑不齐，请求不进入 generate 直接结束。
        修复：汇总帧（有 extend_len 字段但没有 need_decode/only_prefill）由我们
        无条件补注 need_decode=True，其余帧（recompute 帧等）原样转发。
        recompute frame / only_prefill 等行为已通过
        _should_emit_recompute_frame / _aggregate_prefix_extend hook 由基类处理。
        """
        for frame in super().prefix_matching(meta, input_params):
            unwrapped = self.memory_manager.get_real_tensor(frame)
            # 汇总帧：有 extend_len，且没有 need_decode / only_prefill / recompute_len
            if (
                "extend_len" in unwrapped
                and "need_decode" not in unwrapped
                and "only_prefill" not in unwrapped
                and "recompute_len" not in unwrapped
            ):
                unwrapped["need_decode"] = True
                yield self.memory_manager.wrap_output_for_return(unwrapped)
            else:
                yield frame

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

    # <longcat_assistant> token id。cfg sibling 的输入 = primary prompt_ids
    # 中该 token 之后(不含)的所有 id —— 对应 cfg 语义里的 uncond 部分
    # (size + start,不含文本)。
    _LONGCAT_ASSISTANT_TOKEN_ID = 48

    # sibling 等待兜底超时,防止异常下泄漏。
    _CFG_SIBLING_TIMEOUT_S = 60.0

    async def _spawn_cfg_sibling_request(
        self,
        meta: RequestMeta,
        input_params: Dict[str, Any],
        primary_extra: Dict[str, Any],
    ) -> Tuple[Optional[asyncio.Task], Optional[str], Optional[str]]:
        """额外生成一个sibling sglang 请求，用于 cfg生图。
        请求对共享 group_name=<primary_rid> / group_size=2，
        scheduler的 _group_first_iterator 会将它们分派到同一个prefill batch中。
        sibling的 input_ids 等于primary在 <longcat_assistant> 标记之后的 prompt_ids。
        sibling的输出将被丢弃，由业务层保证同时eos。

        返回 (sibling_task, sibling_rid, sibling_session_id)，三者在失败时均为 None。
        sibling_session_id 供调用方在 finally 中通过 release_global_cache 清理 MM 侧资源。
        """
        primary_rid = meta.rid
        session_id = meta.session_id
        group_name = primary_rid
        sibling_session_id = f"{session_id}__cfg1_{uuid.uuid4().hex[:6]}"
        sibling_rid = f"{primary_rid}__cfg1_{uuid.uuid4().hex[:6]}"

        try:
            raw_params = self.memory_manager.get_real_tensor(input_params)
            prefill_len = (raw_params.get("prefix_len", 0) or 0) + (raw_params.get("extend_len", 0) or 0)
            primary_max_new_tokens = int(raw_params.get("max_new_tokens", 0) or 0)

            # sibling input = primary prompt 中最后一次 <longcat_assistant> 之后的 id 段
            prompt_ids_raw = self.memory_manager.get_global_params(
                "history_info",
                sub_names_list=[[self.history_input_ids_key]],
                session_id=session_id, req_id=primary_rid,
                end_len=prefill_len if prefill_len > 0 else None, tolist=True,
            )
            primary_prompt_ids = [int(x) for x in (prompt_ids_raw or [])]
            asst_pos = len(primary_prompt_ids) - 1 - primary_prompt_ids[::-1].index(
                self._LONGCAT_ASSISTANT_TOKEN_ID
            )
            sibling_input_ids = primary_prompt_ids[asst_pos + 1:]
            sibling_prefill_len = len(sibling_input_ids)
            assert sibling_prefill_len > 0

            

            # 写 sibling history_info: append_to_global_parameters 会遍历 history_info
            # 全部已注册 sub_name (ids/hash_ids/embs/positions),缺一个就 assert。
            # 以 self.input_keys 为准 (即 __init_storage 注册时的口径),非 ids 字段填 0。
            cache_info_map = {n: (dt, dim) for (n, dt, dim) in self.all_cache_info}
            update_dict: Dict[str, torch.Tensor] = {
                self.history_input_ids_key: torch.tensor(sibling_input_ids, dtype=torch.int32),
            }
            for k in self.input_keys:
                if k in update_dict or k not in cache_info_map:
                    continue
                dt, dim = cache_info_map[k]
                shape = (sibling_prefill_len,) if dim == 1 else (sibling_prefill_len, dim)
                update_dict[k] = torch.zeros(shape, dtype=dt)
            self.memory_manager.append_to_global_parameters(
                "history_info",
                session_id=sibling_session_id, req_id=sibling_rid,
                update_tensor_dict=update_dict, start_idx=0,
            )

            # 分配 kv_cache slots:与基类 generate 的 total_slots_len 公式一致。
            total_slots = math.ceil(
                (sibling_prefill_len + primary_max_new_tokens) / self.server_args.page_size
            )
            match_slots, unmatch_slots = self._alloc_gp_pages_or_raise(
                "kv_cache", paged_hash_ids=[], alloc_num=total_slots,
                last_page_need_copy=False,
                req_id=sibling_rid, session_id=sibling_session_id,
            )
            sibling_slots = list(match_slots) + list(unmatch_slots)
        except Exception as _e:
            logger.warning(
                f"[cfg_fanout] prepare sibling failed (primary_rid={primary_rid}): {_e}; "
                f"skip sibling", exc_info=True,
            )
            return None, None, None

        # 为primary增加分组信息
        primary_extra["group_name"] = group_name
        primary_extra["group_size"] = 2
        primary_extra["group_role"] = "cond"
        _patched = self.memory_manager.wrap_output_for_return(
            {"input_extra_infos": json.dumps(primary_extra)}
        )
        input_params["input_extra_infos"] = _patched["input_extra_infos"]
        # 为sibling分配参数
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
        sibling_extra["group_role"] = "uncond"
        sibling_sampling = json.loads(raw_params.get("sampling_params"))

        logger.info(
            f"[cfg_fanout] primary_rid={primary_rid} sibling_rid={sibling_rid} "
            f"group_size=2 sibling_input={sibling_input_ids} "
            f"cfg_scale={primary_extra.get('cfg_scale')}"
        )

        # fire-and-forget。engine.async_generate(stream=True) 返回 async iterator,
        # 必须 async for 才会真把请求推进 tokenizer_manager 的 ZMQ 通道 —— 仅
        # await 拿 generator 不迭代,sibling 不会进 scheduler.waiting_queue,
        # group 永远凑不齐。这里 async for 消费但丢弃所有帧。
        async def _run_sibling():
            try:
                async_gen = await self.engine.async_generate(
                    input_ids=[0, 0],
                    sampling_params=sibling_sampling,
                    input_extra_infos=sibling_extra,
                    stream=True,
                    rid=sibling_rid,
                    data_parallel_rank=meta.dp_room,
                )
                async for _ in async_gen:
                    pass
            except Exception as _e:
                logger.warning(
                    f"[cfg_fanout] sibling run failed "
                    f"(primary_rid={primary_rid} sibling_rid={sibling_rid}): {_e}",
                    exc_info=True,
                )

        sibling_task = asyncio.create_task(_run_sibling())
        return sibling_task, sibling_rid, sibling_session_id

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
        import json as _json

        session_id = meta.session_id
        rid = meta.rid
        logger.info(f"[generate!!] session={session_id} rid={rid}")

        try:
            _raw_params = self.memory_manager.get_real_tensor(input_params)
            _prefix_len = _raw_params.get("prefix_len", 0)
            _extend_len = _raw_params.get("extend_len", 0)
            _prefill_len = (_prefix_len or 0) + (_extend_len or 0)
            _prompt_ids_raw = self.memory_manager.get_global_params(
                "history_info",
                sub_names_list=[[self.history_input_ids_key]],
                session_id=session_id,
                req_id=rid,
                end_len=_prefill_len if _prefill_len > 0 else None,
                tolist=True,
            )
            _prompt_ids = [int(x) for x in _prompt_ids_raw] if _prompt_ids_raw else []
            _tok = self._get_tokenizer()
            if _tok is not None and _prompt_ids:
                _prompt_text = _tok.decode(_prompt_ids, skip_special_tokens=False)
                # 把连续重复的 pad token 折叠成 token*N，避免日志爆炸
                _prompt_text = re.sub(
                    r"(<longcat_(?:img|audio)_pad>)\1+",
                    lambda m: f"{m.group(1)}*{len(m.group(0)) // len(m.group(1))}",
                    _prompt_text,
                )
                logger.info(
                    f"[generate.prompt_text] session={session_id} rid={rid} "
                    f"role={self.name} prefill_len={_prefill_len} "
                    f"prompt={_prompt_text!r}"
                )
            else:
                logger.info(
                    f"[generate.prompt_ids] session={session_id} rid={rid} "
                    f"role={self.name} prefill_len={_prefill_len} "
                    f"ids={_prompt_ids!r}"
                )
        except Exception as _e:
            logger.warning(f"[generate.prompt_text] decode failed: {_e}")
        # ── 从 input_extra_infos 提取多模态控制字段 ──────────────────────
        _raw_params = self.memory_manager.get_real_tensor(input_params)
        _extra_str = _raw_params.get("input_extra_infos")
        if _extra_str and isinstance(_extra_str, str):
            input_extra_infos = _json.loads(_extra_str)
        elif isinstance(_extra_str, dict):
            input_extra_infos = _extra_str
        else:
            input_extra_infos = {}

        _gen_image = bool(input_extra_infos.get("gen_image", False))
        _gen_audio = bool(input_extra_infos.get("gen_audio", False))
        _token_w = int(input_extra_infos.get("token_w", 18) or 18)
        _token_h = int(input_extra_infos.get("token_h", 18) or 18)
        _mm_infos_str = _json.dumps({
            "gen_image": _gen_image,
            "gen_audio": _gen_audio,
            "token_w": _token_w,
            "token_h": _token_h,
        })

        # cfg fanout: cfg_scale + gen_image 时,fork 一条 sibling 请求,与 primary
        # 共享 group_name 让 sglang scheduler 凑成 group_size=2 同批调度。primary
        # 的 input_params 被原地打上 group 标签,super().generate 路径直接复用。
        _sibling_task = None
        _sibling_rid = None
        _sibling_session_id = None
        if _gen_image and input_extra_infos.get("cfg_scale") is not None:
            _sibling_task, _sibling_rid, _sibling_session_id = await self._spawn_cfg_sibling_request(
                meta, input_params, input_extra_infos
            )

        # token 帧原样 yield 并本地累积 multi_tokens;finish 帧附加全量
        # all_multi_tokens + mm_infos 一起 yield,decoder 只订阅 finish 帧。
        _accumulated_multi_tokens: List = []

        try:
            async for item in super().generate(meta, input_params):
                _unwrapped = self.memory_manager.get_real_tensor(item)
                if "finish" in _unwrapped:
                    # finish 帧：附加 mm_infos、image_tokens、audio_tokens 后 yield。
                    # 根据 gen_image / gen_audio 决定各自携带累积 tensor 还是 None：
                    #   - 对应类型为 True  → cat 全量 tensor 放入对应字段
                    #   - 对应类型为 False → 该字段置 None（decoder 侧按 None 判空跳过）
                    _unwrapped["mm_infos"] = _mm_infos_str
                    _all = torch.cat(_accumulated_multi_tokens, dim=0) if _accumulated_multi_tokens else None
                    _unwrapped["image_tokens"] = _all if _gen_image else None
                    _unwrapped["audio_tokens"] = _all if _gen_audio else None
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
            # 兜底：正常情况 sibling 应与 primary 同步 EOS；若卡住则超时 abort。
            # 无论 task 是否已完成，最终都要清理三类 sibling 资源：
            #   1. abort engine 侧请求（释放 scheduler 持有的 kv_cache slot，幂等）；
            #   2. release_tmp_cache：释放 _alloc_gp_pages_or_raise 在 MM 侧登记的
            #      global_params_rid_record compute ref（框架只会为 primary rid 调，
            #      sibling rid 需要手动清理，否则 slot 引用计数永不归零）；
            #   3. release_global_cache：释放 append_to_global_parameters 写入的
            #      sibling history_info 缓冲区。
            try:
                if _sibling_task is not None and _sibling_rid is not None:
                    if not _sibling_task.done():
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(_sibling_task),
                                timeout=self._CFG_SIBLING_TIMEOUT_S,
                            )
                        except asyncio.TimeoutError:
                            logger.warning(
                                f"[cfg_fanout] sibling timeout after "
                                f"{self._CFG_SIBLING_TIMEOUT_S}s, aborting {_sibling_rid}"
                            )
                    self.engine.tokenizer_manager.abort_request(_sibling_rid)
                if _sibling_rid is not None:
                    self.memory_manager.release_tmp_cache(_sibling_rid, _sibling_session_id)
                if _sibling_session_id is not None:
                    self.memory_manager.release_global_cache(_sibling_session_id)
            except Exception as _e:
                logger.warning(f"[cfg_fanout] sibling cleanup raised: {_e}")
