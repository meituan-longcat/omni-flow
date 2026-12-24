"""Compute-side request preparation retained by model hooks and reference tests.

Entry graph execution does not import or dispatch this implementation.
"""
from __future__ import annotations

import json
import time
from omni_flow.compute_flow.entry.preprocess.assets import RequestAssets, _template_content_format, _detect_template_content_format
from typing import Any, Dict, List, Optional, Tuple

from omni_flow.data_flow.client.types import AllocationInfo
from omni_flow.utils import logging
from omni_flow.utils.hashing import hash_to_int

logger = logging.getLogger(__name__)


from omni_flow.utils.native_runtime.calls import async_business_call as async_parse_call


def _process_messages_for_template(messages, tokenizer, tools=None):
    from omni_flow.compute_flow.entry.preprocess.chat_template import process_messages
    return process_messages(messages, _detect_template_content_format(tokenizer, tools))


def _split_prompt_ids_into_runs(
    prompt_ids: List[int],
    image_data: List[Any],
    video_data: List[Any],
    audio_data: List[Any],
    modality_token_ids: Dict[str, set],
    segments_override: Optional[List[Dict[str, Any]]] = None,
) -> List[Tuple[str, int, int, Any]]:
    """把 prompt_ids 按 placeholder token 切成顺序 run。

    Returns
    -------
    List of ``(modality, start, end, payload)`` 元组：
      * ``modality`` ∈ {"text", "image", "video", "audio"}
      * ``[start, end)`` 是该 run 在 prompt_ids 中的半开区间
      * ``payload`` 对 text 为 None，对多模态为对应数据列表中按顺序取出的项

    输入约束 / 切分规则
    ------------------

    1. **prompt_ids 已是完整的 chat-template 渲染产物**（``apply_chat_template``
       with ``add_generation_prompt=True``）：含 BOS / EOS / role 标签
       (``<|user|>`` / ``<|assistant|>`` 等) / generation prompt 尾部的
       assistant 特殊 token / 多模态 placeholder run。

    2. **多模态 payload 已由 Entry 提取**：``image_data`` / ``video_data`` /
       ``audio_data`` 由 ``_process_messages_for_template`` 从 message content
       中提取（image_url 字符串、video_url、audio_url），prompt_ids 里只剩
       占位 token；这里只把 payload 按出现序映射回每个 placeholder run。

    3. **special token 全部归 text run**：BOS / EOS / role 标签 / generation
       prompt / 多模态包裹标记（如 ``<boi>`` / ``<|vision_start|>``）只要
       不在 ``modality_token_ids`` 里就归 text。识别多模态 run **完全靠**
       ``modality_token_ids`` 集合。

    4. **每个 image_data 对应一段连续的 placeholder run**：chat_template 必须
       为单张图渲染出一段连续的 image_token 序列。不连续（image_token
       中间夹了非 image_token）会被切成多段 run，按出现序消费 image_data，
       数量不匹配时 raise（不做兜底）。video / audio 同理。

    5. **modality_token_ids 必须覆盖所有出现在 prompt_ids 里的占位**：未配置
       会让占位 token 被静默归为 text run，与 image_data 数量不匹配时尾部
       raise。配错 tokenizer 属性会 fail-fast，不会静默把 image 当 text。

    任何违反 1–5 的请求都直接 raise，不做静默兜底。
    """
    # ── segment-driven path ────────────────────────────────────────────
    # When the caller already knows the role of each ``<img>``-bearing
    # token span (e.g. HunyuanImage-3 chat-template knows which spans
    # are cond_vae_image vs cond_vit_image vs gen_trailing — they all
    # share the same img_token_id but have distinct semantic roles),
    # bypass token-set classification entirely and walk the prompt
    # gap-by-segment.
    #
    # ``segments_override`` is a list of dicts:
    #   {kind: "cond_vae_image" | "cond_vit_image" | "gen_trailing",
    #    start: int, end: int, payload: any (only for cond_*)}
    # spans must be in ascending order, non-overlapping, and confined
    # to ``[0, len(prompt_ids))``. Gaps between spans (and the head /
    # tail) become text runs. ``gen_trailing`` marks the first token of
    # the generated-image dynamic suffix.  That suffix is intentionally
    # excluded from history/prefill: diffusion injects timestep/image
    # embeddings there and overwrites the same KV positions each denoise
    # step.  ``full_text_ids`` is still emitted from the untouched
    # ``prompt_ids`` for no-prefix consumers.
    if segments_override is not None:
        n = len(prompt_ids)
        runs: List[Tuple[str, int, int, Any]] = []
        cursor = 0
        # Sort + filter to non-empty, in-range segments.
        sorted_segs = [
            s for s in sorted(segments_override, key=lambda d: int(d["start"]))
            if int(s["end"]) > int(s["start"]) and 0 <= int(s["start"]) < n
        ]

        def _emit_text(a: int, b: int) -> None:
            if b > a:
                runs.append(("text", a, min(b, n), None))

        for seg in sorted_segs:
            s, e = int(seg["start"]), min(int(seg["end"]), n)
            if s > cursor:
                _emit_text(cursor, s)
            kind = str(seg["kind"])
            if kind == "gen_trailing":
                # The caller widens this segment to [dynamic_start, n), where
                # dynamic_start is immediately before timestep/guidance/image
                # placeholders.  Stop the prefill run list at that boundary;
                # otherwise LLM would cache the dynamic block once and DiT
                # would append a duplicate block after it, shifting RoPE and
                # reading stale timestep/latent KV.
                cursor = n
                break
            elif kind in ("image", "video", "audio", "cond_vae_image", "cond_vit_image"):
                runs.append((kind, s, e, seg.get("payload")))
            elif kind == "cond_joint_image":
                # One cond image's vae region + vit region (+ the text gap
                # between them) as a SINGLE run, so parse_request emits one
                # frame whose vae/sep/vit sub-pages share one prefill — the
                # ``joint_full`` requirement. The payload carries the url
                # plus the intra-span layout the joint frame/page writer
                # needs; ``[start,end)`` spans the whole joint region.
                runs.append((kind, s, e, {
                    "url": seg.get("payload"),
                    "vae_start": int(seg["vae_start"]),
                    "vae_end": int(seg["vae_end"]),
                    "vit_start": int(seg["vit_start"]),
                    "vit_end": int(seg["vit_end"]),
                    "vae_token_h": int(seg["vae_token_h"]),
                    "vae_token_w": int(seg["vae_token_w"]),
                    "vit_token_h": int(seg["vit_token_h"]),
                    "vit_token_w": int(seg["vit_token_w"]),
                }))
            else:
                raise ValueError(
                    f"_split_prompt_ids_into_runs: unknown segment kind {kind!r}"
                )
            cursor = e
        if cursor < n:
            _emit_text(cursor, n)
        return runs

    image_set = modality_token_ids.get("image", set())
    video_set = modality_token_ids.get("video", set())
    audio_set = modality_token_ids.get("audio", set())

    # Capability-based fast path. Keep the normal validation for unexpected
    # media payloads, and the segment override above for custom model layouts.
    if not (image_set or video_set or audio_set or image_data or video_data or audio_data):
        return [("text", 0, len(prompt_ids), None)] if len(prompt_ids) else []

    def _classify(tok: int) -> str:
        if tok in image_set:
            return "image"
        if tok in video_set:
            return "video"
        if tok in audio_set:
            return "audio"
        return "text"

    runs: List[Tuple[str, int, int, Any]] = []
    n = len(prompt_ids)
    i = 0
    img_idx = vid_idx = aud_idx = 0
    while i < n:
        modality = _classify(prompt_ids[i])
        j = i + 1
        while j < n and _classify(prompt_ids[j]) == modality:
            j += 1
        if modality == "text":
            payload: Any = None
        elif modality == "image":
            if img_idx >= len(image_data):
                raise ValueError(
                    f"image placeholder run at [{i},{j}) but image_data exhausted "
                    f"({img_idx}/{len(image_data)})"
                )
            payload = image_data[img_idx]
            img_idx += 1
        elif modality == "video":
            if vid_idx >= len(video_data):
                raise ValueError(
                    f"video placeholder run at [{i},{j}) but video_data exhausted "
                    f"({vid_idx}/{len(video_data)})"
                )
            payload = video_data[vid_idx]
            vid_idx += 1
        else:  # audio
            if aud_idx >= len(audio_data):
                raise ValueError(
                    f"audio placeholder run at [{i},{j}) but audio_data exhausted "
                    f"({aud_idx}/{len(audio_data)})"
                )
            payload = audio_data[aud_idx]
            aud_idx += 1
        runs.append((modality, i, j, payload))
        i = j

    if img_idx != len(image_data):
        raise ValueError(
            f"image_data has {len(image_data)} items but prompt_ids only contains "
            f"{img_idx} image placeholder run(s)"
        )
    if vid_idx != len(video_data):
        raise ValueError(
            f"video_data has {len(video_data)} items but prompt_ids only contains "
            f"{vid_idx} video placeholder run(s)"
        )
    if aud_idx != len(audio_data):
        raise ValueError(
            f"audio_data has {len(audio_data)} items but prompt_ids only contains "
            f"{aud_idx} audio placeholder run(s)"
        )
    return runs


class RequestParsingMixin(RequestAssets):
    """Pure parsing hooks shared by Entry parsers and legacy backend adapters."""


    def _assemble_run_frame(
        self, *,
        session_id: str, req_id: str, idx: int, is_last: bool,
        modality: str, run_start: int, run_end: int,
        run_token_ids: List[int], payload: Any,
        sampling_params: str,
        input_extra_infos: str,
        max_new_tokens: int,
        request: Dict[str, Any],
        diffusion_params: str = "{}",
    ) -> Dict[str, Any]:
        """Build the per-frame yield dict.

        Default: LLM-style — text/image/video/audio frames carry hash_id,
        text_ids (text 帧) 或 pad_token_id (非文本帧), max_new_tokens,
        ``request_step=-1`` (the canonical step for run frames; the leading
        dedicated ``{request_step}`` frame carries the real value when the
        request explicitly sets one). Frames do **not** carry the absolute
        write offset — ``prefix_matching`` recomputes it as
        ``base_offset + Σ frame_extend`` while it walks the frames.

        非文本帧只透传单个 ``pad_token_id`` 标量（如 128006 = ``<img>``）。run
        本身的 token 长度只是 chat-template 渲染产物的副作用，**真实的非文本段
        长度由对应 encoder 回流的 emb.shape[0] 决定**，所以这里不传 run 长度，
        留给 ``prefix_matching`` 在写 page 时按 emb 长度 broadcast。

        非文本帧 run 内 token id 一致性
        --------------------------------
        要求：``run_token_ids`` 内所有元素必须是**同一个** placeholder token
        id。``_split_prompt_ids_into_runs`` 已经按 modality 集合切了连续 run，
        正常情况下一个 image/video/audio run 内只有一种占位 id（如 1024 个
        ``<img>``）。如果某模型的 placeholder 集合里同时有 ``<image_start>`` /
        ``<image_pad>`` / ``<image_end>`` 这种"不同 id 都归 image"的情况，会
        被分到同一个 run，本函数检测到 ``len(set(run_token_ids)) > 1`` 直接
        raise ——不做"取多数"或"取首个"之类的兜底。需要这种语义的模型应该把
        包裹 token 留在 text run（不放进 modality 集合）。

        ``request`` is the raw request JSON so subclasses can pull
        model-specific fields (height/width/seed/num_inference_steps via
        ``sampling_params`` / ``input_extra_infos`` JSON).
        """
        # 字段策略：每个 modality 只 yield 自己需要的字段，避免 sentinel 值
        # 误激活下游 OR-group（例如 ``llm.get_embedding(inputs=[text_ids])``
        # 不应该被 image 帧错误触发）。模态识别完全靠"哪些字段在场"：
        #   - text 帧：``text_ids``（KV 前缀匹配 key 由 text_ids 自身充当；
        #              不需要 hash_id，相同 prompt 的 text_ids 自然碰撞 page）
        #   - 非文本帧：``hash_id`` + ``pad_token_id`` + 模态 payload
        # request_step 不再随 run frame 透传：仅当请求显式指定有效 step 时
        # 由 parse_request 顶端单独 yield 一帧 {request_step}（见上文 step_frame
        # 路径）。run frame 不带 request_step 字段，避免框架按字段名 demux
        # 到 graph 里 ``[request_step]`` slot 触发 no-op 的 ctrl invocation。
        # Generation controls follow two disjoint schemas consumed by
        # ``generate.inputs_or``. Intermediate runs carry only an explicit
        # prefill marker; the final run alone carries sampling/decode controls.
        # ``input_extra_infos`` is present in both schemas because request-cache
        # metadata is needed by every physical prefill invocation.
        ret: Dict[str, Any] = {"input_extra_infos": input_extra_infos}
        if is_last:
            ret["sampling_params"] = sampling_params
            ret["max_new_tokens"] = max_new_tokens
        else:
            ret["only_prefill"] = True

        if modality == "text":
            ret["text_ids"] = run_token_ids
            run_hash_for_log = "n/a (text uses text_ids as KV key)"
        elif modality in self._COMPOSITE_MODALITIES:
            # Mixed-modality span (e.g. HunyuanImage-3 ``cond_joint_image`` =
            # vae + mid-text + vit in one frame). The generic
            # pad_token_id/hash_id machinery can't express it, so the host
            # assembles the frame fields itself. ``_assemble_composite_frame``
            # mutates ``ret`` in place and returns a value for the log line.
            run_hash_for_log = self._assemble_composite_frame(
                ret=ret, modality=modality, run_start=run_start,
                run_token_ids=run_token_ids, payload=payload,
            )
        else:
            # 非文本 run 内所有 token 都是同一个占位符 id（由
            # ``modality_token_ids`` 集合保证）；取首个当 pad_token_id 标量
            # 透传，run 长度不传——下游 prefix_matching 用 emb.shape[0] 决定。
            if not run_token_ids:
                raise ValueError(
                    f"non-text run modality={modality} produced empty run_token_ids"
                )
            unique_ids = set(int(t) for t in run_token_ids)
            if len(unique_ids) != 1:
                raise ValueError(
                    f"non-text run modality={modality} contains mixed placeholder "
                    f"token ids {unique_ids}; expected a single id"
                )
            # Transport identities change when identical media is staged into
            # another request. Use the same immutable media identity as encoder
            # caches, including per-request preprocessing controls and ordering.
            from omni_flow.compute_flow.encoder.cache import (
                normalize_cache_json_value, UNSUPPORTED_CACHE_VALUE,
            )
            identity = normalize_cache_json_value({
                "version": "modality-content-v1", "modality": modality,
                "pad_token_id": int(run_token_ids[0]), "payload": payload,
                "input_extra_infos": json.loads(input_extra_infos or "{}"),
                "diffusion_params": json.loads(diffusion_params or "{}"),
            })
            material = (str(payload) if identity is UNSUPPORTED_CACHE_VALUE else
                        json.dumps(identity, sort_keys=True, separators=(",", ":")))
            run_hash = hash_to_int(material, "uint64")
            ret["pad_token_id"] = int(run_token_ids[0])
            ret["hash_id"] = run_hash
            # Source coordinates in the untouched chat-template token stream.
            # The encoder may return a different token count; join_input then
            # rebuilds the final sequence and shifts following spans.
            ret["modality_offset"] = int(run_start)
            ret["modality_source_length"] = int(run_end - run_start)
            run_hash_for_log = run_hash
            self._emit_modality_payload_fields(
                ret=ret, modality=modality, payload=payload,
            )
        logger.debug(
            f"[parse_request.frame] session={session_id} rid={req_id} idx={idx} "
            f"is_last={is_last} modality={modality} hash_id={run_hash_for_log} "
            f"prompt_run=[{run_start},{run_end}) len={run_end - run_start} "
            f"max_new_tokens={ret.get('max_new_tokens', 0)}"
        )
        return ret


    def _emit_modality_payload_fields(
        self, *, ret: Dict[str, Any], modality: str, payload: Any,
    ) -> None:
        """把单占位 non-text run 的 payload 写进 frame 的模态专属字段（in place）。

        ``pad_token_id`` / ``hash_id`` 已由调用方写好；本 hook 只负责把 payload
        放进下游 encoder Role 订阅的字段。识别完全靠"哪些字段在场"——每个模态
        只 emit 自己需要的字段。

        默认覆盖通用模态 image / video / audio。模型特有的语义模态（如
        HunyuanImage-3 token-set 拆不出、靠 ``_resolve_runs_segments`` 标注的
        ``cond_vae_image`` / ``cond_vit_image``）由子类 override 本 hook、先处理
        自己的 kind 再 ``super()`` 兜底通用模态。
        """
        if modality == "image":
            # 默认 token-set 驱动的 image：同时 emit 规范 ``image`` 字段（向后
            # 兼容）与显式 ``vit_image`` 别名，让按 vit_image 接 vision.encode 的
            # graph 也能触发本帧。
            ret["image"] = payload
            ret["vit_image"] = payload
        elif modality == "video":
            ret["video"] = payload
        elif modality == "audio":
            ret["audio"] = payload
        else:
            raise ValueError(
                f"_emit_modality_payload_fields: unhandled non-text modality "
                f"{modality!r}; a subclass emitting this modality from "
                "_resolve_runs_segments must override this hook to map it to "
                "an encoder field"
            )


    def _assemble_composite_frame(
        self, *, ret: Dict[str, Any], modality: str, run_start: int,
        run_token_ids: List[int], payload: Any,
    ) -> Any:
        """组装 mixed-modality（composite）run 的 frame 字段（in place），返回
        日志用的 hash 值。

        仅当 ``modality in self._COMPOSITE_MODALITIES`` 时被调用。默认
        ``_COMPOSITE_MODALITIES`` 为空，故基类抛错——只有声明了 composite
        模态的子类（如 HunyuanImage-3 ``cond_joint_image``）需要 override。
        """
        raise NotImplementedError(
            f"_assemble_composite_frame: modality {modality!r} is in "
            "_COMPOSITE_MODALITIES but the host does not implement composite "
            "frame assembly"
        )


    async def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """Convert OpenAI-style messages into a flat list of token ids.

        Default: chat_template-aware behaviour for LLM (apply_chat_template
        or raw concat depending on ``raw_text``). Diffusion subclass
        overrides — it doesn't actually tokenize, but produces a hashable
        synthetic id list whose **content equality** matches "same prompt
        text" so prefix matching works across rounds with the same prompt.
        """
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import run_async
        return await run_async(self._messages_to_prompt_ids_steps(messages, tokenizer, raw_text, request),
                               native(), business_steps=True)

    def _messages_to_prompt_ids_steps(self, messages, tokenizer, raw_text=False, request=None):
        from omni_flow.utils.native_runtime.calls import paired_adapter_call
        if tokenizer is None:
            raise NotImplementedError(
                "_messages_to_prompt_ids: subclass must override when no "
                "tokenizer is available"
            )
        if raw_text:
            text_parts: List[str] = []
            for msg in messages:
                content = msg.get("content")
                if isinstance(content, str):
                    text_parts.append(content)
                elif isinstance(content, list):
                    for chunk in content:
                        if isinstance(chunk, dict) and chunk.get("type") == "text":
                            text_parts.append(chunk.get("text", ""))
            full_text = "".join(text_parts)
            return (yield paired_adapter_call(tokenizer, "encode", full_text))
        template_kwargs = (request or {}).get("chat_template_kwargs", {})
        if not isinstance(template_kwargs, dict):
            raise TypeError("chat_template_kwargs must be an object")
        reserved = {"messages", "conversation", "tokenize", "add_generation_prompt",
                    "return_dict", "return_tensors", "continue_final_message"}
        if reserved.intersection(template_kwargs):
            raise ValueError("chat_template_kwargs cannot override tokenization controls")
        try:
            ids = yield paired_adapter_call(tokenizer, "apply_chat_template",
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                **template_kwargs,
            )
        except Exception as _e:
            logger.error(
                f"[preprocess] apply_chat_template failed: {_e}; messages={messages!r}"
            )
            raise
        return list(ids)


    def _resolve_runs_segments(
        self, req_obj: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        """Hook: return a per-span segment classification to drive
        ``_split_prompt_ids_into_runs`` (each ``{kind, start, end,
        payload}``), or ``None`` for the default token-set-based split.

        Default: ``None``. Models whose chat-template emits same-token-id
        spans with distinct semantics override this.
        """
        return None


    def _frame0_extra_fields(
        self, *, req_obj: Dict[str, Any],
        runs: List[Tuple[str, int, int, Any]],
        session_id: str, req_id: str,
    ) -> Dict[str, Any]:
        """Hook: extra fields to attach to parse_request's frame 0 (beyond
        ``full_text_ids``). Default: ``{}``.

        These ride frame 0 with no extra yield so per-run frame numbering
        (which prefix_matching depends on) is preserved. Subclasses return
        model-specific side channels (e.g. cond image counts, CFG uncond
        ids).
        """
        return {}


    async def _parse_request(
        self, input_params: Dict[str, AllocationInfo]
    ) -> Tuple[
        Optional[int],
        List[int],
        List[Any],
        List[Any],
        List[Any],
        Dict[str, Any],
        Dict[str, Any],
    ]:
        """解析 OpenAI ``messages``，可选走 chat_template 或 raw 模式。

        请求体支持的开关：
          * ``raw_text`` (bool, default False)
              - False (默认)：用 ``tokenizer.apply_chat_template`` 渲染整段对话
                （会注入 BOS、role 标签、generation prompt 等，对话语义完整，
                但首轮请求会带前缀，多轮 append 会出现重复 BOS / role 标签）
              - True：跳过 chat_template，把每条 message 的 ``content`` 文本拼起来
                后调 ``tokenizer.encode(..., add_special_tokens=False)`` 得到
                prompt_ids。完全等价于把客户端给的字符串原样 tokenize，由调用方
                自己负责对话语义和 special token

        Returns
        -------
        step          : 用户请求的 step（可为 None）
        prompt_ids    : 渲染后的完整 token ids
        image_data    : image_url 项按出现顺序的 payload 列表
        video_data    : video_url 项按出现顺序的 payload 列表
        audio_data    : audio_url 项按出现顺序的 payload 列表
        input_params  : 已就地填好 sampling_params / input_extra_infos
        req_obj       : 原始请求 JSON (subclass 可读 model-specific 字段
                        如 height/width/seed)
        """
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import run_async
        return await run_async(self._parse_request_steps(input_params), native(), business_steps=True)

    def _parse_request_steps(self, input_params):
        request = input_params.get("input_request")
        from omni_flow.control_flow import native
        prepared = native().prepare_chat_request(request if isinstance(request, dict) else json.loads(request))
        req_obj = prepared["request"]
        messages = prepared["messages"]
        if messages is None:
            raise ValueError(
                "input_request must contain OpenAI 'messages' (list of role/content dicts)"
            )

        raw_text = bool(req_obj.get("raw_text", False))

        # H2: subclass-controlled normalization of sampling_params.
        # Pure input-derived values (e.g. snapping image H/W to a
        # model's allowed resolution group) are computed here and
        # stamped back onto ``req_obj["sampling_params"]`` so all
        # downstream consumers (chat-template tokenize, diffusion
        # generate_image, decoder.encode) see the same canonicalized
        # values without having to re-derive. Default impl is no-op;
        # ``SglangBackend`` overrides it for HunyuanImage-3 gen_image.
        self._canonicalize_sampling_params(req_obj)

        tokenizer = self._get_tokenizer()
        _t0 = time.monotonic()
        if tokenizer is not None:
            processed_messages, image_data, video_data, audio_data = (
                _process_messages_for_template(messages, tokenizer, (req_obj.get("chat_template_kwargs") or {}).get("tools"))
            )
        else:
            # No tokenizer (diffusion-style backend) — keep messages as-is,
            # let subclass extract whatever it needs from them.
            processed_messages = list(messages)
            image_data = []
            video_data = []
            audio_data = []
        _t1 = time.monotonic()

        from omni_flow.utils.native_runtime.hook_adapters import is_default_hook
        if is_default_hook(self._messages_to_prompt_ids, RequestParsingMixin._messages_to_prompt_ids):
            # Fuse the default CPU phases around the native tokenizer wait.
            prompt_ids = yield from self._messages_to_prompt_ids_steps(
                processed_messages, tokenizer, raw_text=raw_text, request=req_obj)
        else:
            prompt_ids = yield async_parse_call(self._messages_to_prompt_ids,
                processed_messages, tokenizer, raw_text=raw_text, request=req_obj)
        _t2 = time.monotonic()

        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids)

        logger.debug(
            f"[preprocess.parse_timing] raw_text={raw_text} "
            f"process_msgs={(_t1 - _t0) * 1000:.2f}ms "
            f"tokenize={(_t2 - _t1) * 1000:.2f}ms "
            f"prompt_ids_len={len(prompt_ids)}"
        )

        step = req_obj.get("step", None)
        if step is None and "sampling_params" in req_obj:
            step = req_obj["sampling_params"].get("step", None)

        if "sampling_params" in req_obj:
            input_params["sampling_params"] = req_obj["sampling_params"]
        if "input_extra_infos" in req_obj:
            input_params["input_extra_infos"] = req_obj["input_extra_infos"]
        if "diffusion_params" in req_obj:
            input_params["diffusion_params"] = req_obj["diffusion_params"]

        return step, prompt_ids, image_data, video_data, audio_data, input_params, req_obj


    async def _parse_request_item(self, meta, input_params):
        """Pure request parsing.

        Yields, in order:
          1. ``{"request_step": int}`` — only when the request explicitly
             carries a ``step`` value (i.e. ``step != -1`` and
             ``step is not None``). Lets ``prefix_matching`` know the
             rollback target before any history is read.
          2. one frame per modality-run inside the new ``prompt_ids``.
             Common fields per frame: ``request_step=-1``,
             ``sampling_params`` / ``input_extra_infos`` JSON,
             ``max_new_tokens``. Modality-specific fields (mutually
             exclusive — prefix_matching uses field presence to detect
             modality):

               * text frame:  ``text_ids`` (KV keyから text_ids 自身)
               * non-text:    ``hash_id`` (round hash), ``pad_token_id``
                              (single int = the modality's placeholder
                              token id, e.g. 128006 for ``<img>``),
                              and the payload (``image`` / ``video`` /
                              ``audio``)

             Per-frame write offsets are recovered in ``prefix_matching``
             by accumulating each frame's extend length on top of
             ``base_offset``.

        Crucially: this method does **not** read ``history_info``, does
        **not** call ``_match_by_step``, does **not** decide
        ``base_offset``/``prefix_len``/``recompute_len``. All of that is
        ``prefix_matching``'s job.
        """
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import invoke_memory_method, invoke_business
        from omni_flow.utils.native_runtime.callbacks import close_async_iterator
        started = time.monotonic()
        self._timeline.mark("parse_request_inputs_begin")
        if getattr(self, "_native_physical_resources", True):
            inputs = await invoke_memory_method(native(), self.memory_manager, "get_real_tensor", (input_params,))
        else:
            inputs = input_params
        decoded = time.monotonic()
        from omni_flow.utils.native_runtime.calls import business_session_scope
        # Existing synchronous hooks may share thread-local business state.
        # Bind their parse/frame phases to one session, without holding a
        # ContextVar token across async-generator yields or close calls.
        with business_session_scope(native()):
            self._timeline.mark("parse_request_content_begin")
            try:
                from omni_flow.utils.native_runtime.callbacks import is_async_callable
                if not is_async_callable(self._parse_request):
                    raise TypeError("request parsing hooks must be async functions")
                parsed = await self._parse_request(inputs)
            finally:
                self._timeline.mark("parse_request_content_end")
            iterator = await invoke_business(native(), self._emit_parsed_request_frames,
                (meta, parsed, (started, decoded, time.monotonic())), stream=True)
        try:
            async for frame in iterator:
                frame = frame
                yield frame
        finally:
            await close_async_iterator(iterator, native=native())

    def _emit_parsed_request_frames(self, meta, parsed, timings):
        step, prompt_ids, image_data, video_data, audio_data, input_params, req_obj = parsed
        _ts_enter, _ts_after_get_real, _ts_after_parse = timings
        session_id, req_id = meta.session_id, meta.gc_id
        max_new_tokens = input_params.get("max_new_tokens", None)
        if max_new_tokens is None and "sampling_params" in input_params:
            max_new_tokens = input_params["sampling_params"].get("max_new_tokens", None)
        if max_new_tokens is None:
            # LLM requires max_new_tokens; diffusion does not (one-shot per
            # round). Subclasses that don't need it set ``_require_max_new_tokens
            # = False`` so we don't fail-fast.
            if getattr(self, "_require_max_new_tokens", True):
                raise AssertionError(
                    "max_new_tokens required (in sampling_params)"
                )
            max_new_tokens = 0

        logger.debug(
            f"[parse_request.enter] session={session_id} rid={req_id} step={step} "
            f"max_new_tokens={max_new_tokens} prompt_ids_len={len(prompt_ids)} "
            f"image_count={len(image_data)} video_count={len(video_data)} "
            f"audio_count={len(audio_data)}"
        )

        # BOS handling for raw_text mode:
        # tokenizer.encode() adds a BOS token. For the first round this is
        # correct (sequence must start with BOS). For subsequent rounds (append),
        # the BOS is a duplicate and must be stripped. Since parse_request cannot
        # read history to determine base_offset, the stripping is deferred to
        # prefix_matching which knows base_offset > 0 for non-first rounds.

        logger.debug(
            f"[parse_request.timing] session={session_id} rid={req_id} "
            f"get_real_tensor={(_ts_after_get_real - _ts_enter) * 1000:.2f}ms "
            f"parse_request_inner={(_ts_after_parse - _ts_after_get_real) * 1000:.2f}ms"
        )

        sampling_params = json.dumps(input_params.get("sampling_params", {}))
        # Model-specific sequence layout is persisted later through the generic
        # history session metadata hook. Keep this dict purely for sampling and
        # bot_task plumbing.
        input_extra_infos = json.dumps(input_params.get("input_extra_infos", {}))

        # ``diffusion_params`` — diffusion-only scalar bag (height/width/
        # num_inference_steps/guidance_scale/seed/cfg_distilled), kept
        # disjoint from the text ``sampling_params`` so the AR/CoT
        # ``llm.generate`` hop never sees diffusion keys. Empty ("{}") for
        # any example that doesn't set it → guarded out of the frame below.
        diffusion_params = json.dumps(input_params.get("diffusion_params", {}))
        join_mode = bool(meta.config_from_graph.get("join_mode", False))

        # ── 1) 专门的 request_step 帧：仅 legacy 模式单独发出 ────────────
        if not join_mode and step is not None and step != -1:
            step_frame = {"request_step": int(step)}
            logger.info(
                f"[parse_request.step_frame] session={session_id} rid={req_id} "
                f"request_step={step}"
            )
            yield step_frame

        # ── 2) 按 placeholder token 切分新 prompt_ids 为有序 run 列表 ─────
        # messages 中所有 token 都是「新增」的，整体追加在 base_offset 之后
        # （base_offset 由 prefix_matching 解析）。每个 run =
        # (modality, run_start_in_prompt, run_end_in_prompt, payload_or_None)
        modality_token_ids = self._resolve_modality_token_ids()
        # Subclass-supplied segment override: when a model's chat-template
        # produces ``<img>``-bearing spans that share a token id but carry
        # distinct semantics (e.g. cond image vs DiT trailing), the
        # subclass returns a per-span classification here to drive
        # ``_split_prompt_ids_into_runs``. Default: None (token-set split).
        runs_segments = self._resolve_runs_segments(req_obj)
        runs = _split_prompt_ids_into_runs(
            prompt_ids,
            image_data=image_data,
            video_data=video_data,
            audio_data=audio_data,
            modality_token_ids=modality_token_ids,
            segments_override=runs_segments,
        )

        # 不需要按 committed 过滤：messages 全是新 token。但若 prompt_ids 为空
        # （极少见的 messages 仅含空 content）且 max_new_tokens>0，仍需发一帧
        # 触发 decode-only。
        if not runs:
            runs = [("text", 0, 0, None)]

        # 去掉非末尾的空 text run（避免 0-长度 embedding lookup）；末尾保留作为
        # decode-only 触发器。
        runs = [
            r for i, r in enumerate(runs)
            if not (r[0] == "text" and r[2] - r[1] == 0 and i != len(runs) - 1)
        ]

        # 多 run 场景下，每帧由框架（RoleImpl 在 _parse_and_send_one_request
        # 里基于 chunk_idx 自动给出帧序号）打 _omni_flow_frame_idx，业务侧
        # 不需要显式声明。
        #
        # 与 HF baseline 对齐：HunyuanImage-3 的 ``prepare_model_inputs``
        # 直接把 chat-template 渲染出的整段 ``output.tokens``（含 user prompt /
        # gen-image 占位 run / trailing）一次性扔给 DiT；omni-flow 这条链路
        # 把 prompt 按 modality run 拆成多帧 yield 服务于 LLM / 多模态 fanout，
        # 但 diffusion.generate_image 这类整段消费方需要的是**完整 prompt id
        # 序列**。
        #
        # 为了不破坏现有 per-run frame 编号（prefix_matching 依赖）：把完整
        # prompt 作为**第 0 帧的额外字段** ``full_text_ids`` 一起 yield，
        # 后续 run 帧不再带这个字段。下游想要整段的（如
        # ``diffusion.generate_image`` 的 ``inputs_or=[[full_text_ids, ...]]``
        # + ``input_name_map={"full_text_ids": "input_ids"}``）订阅它即可；
        # 不需要的 role（llm.get_embedding 等）字段不在 ``input_keys`` 里就
        # 自动过滤掉，零回归。
        full_prompt_ids = list(prompt_ids)
        modality_count = sum(
            1 for modality, *_ in runs if modality != "text"
        )
        # Model-specific frame-0 side-channel fields (e.g. HunyuanImage-3
        # cond image counts vit_count / vae_count, CFG uncond ids). The
        # default returns ``{}``; subclasses compute their own from the
        # run list + request. These MUST ride frame 0 (no extra yield) to
        # keep the per-run frame numbering that prefix_matching depends on.
        frame0_extra = self._frame0_extra_fields(
            req_obj=req_obj, runs=runs,
            session_id=session_id, req_id=req_id,
        )

        if join_mode:
            modality_runs = [run for run in runs if run[0] != "text"]
            image_count = sum(1 for run in modality_runs if run[0] == "image")
            video_count = sum(1 for run in modality_runs if run[0] == "video")
            audio_count = sum(1 for run in modality_runs if run[0] == "audio")
            for idx, (modality, run_start, run_end, payload) in enumerate(modality_runs):
                frame = self._assemble_run_frame(
                    session_id=session_id, req_id=req_id, idx=idx, is_last=False,
                    modality=modality, run_start=run_start, run_end=run_end,
                    run_token_ids=prompt_ids[run_start:run_end], payload=payload,
                    sampling_params=sampling_params,
                    input_extra_infos=input_extra_infos,
                    diffusion_params=diffusion_params,
                    max_new_tokens=max_new_tokens,
                    request=req_obj,
                )
                # Join-mode modality frames only fan out encoder inputs and
                # source-span metadata. Request controls are emitted once in
                # the final full-token frame.
                for key in (
                    "input_extra_infos", "sampling_params", "max_new_tokens",
                    "only_prefill", "request_step", "diffusion_params",
                ):
                    frame.pop(key, None)
                yield frame

            full_frame = {
                "full_text_ids": full_prompt_ids,
                "modality_count": len(modality_runs),
                # Modality-specific dynamic thresholds let graph fan-in keep
                # image/video grid fields in separate OR groups. Zero is
                # meaningful: the inactive modality must not block the join.
                "image_count": image_count,
                "video_count": video_count,
                "audio_count": audio_count,
                "request_step": int(step) if step is not None else -1,
                "max_new_tokens": int(max_new_tokens),
                "sampling_params": sampling_params,
                "input_extra_infos": input_extra_infos,
            }
            full_frame.update(frame0_extra)
            if diffusion_params and diffusion_params != "{}":
                full_frame["diffusion_params"] = diffusion_params
            yield full_frame
            return

        for idx, (modality, run_start, run_end, payload) in enumerate(runs):
            is_last = idx == len(runs) - 1
            run_token_ids = prompt_ids[run_start:run_end]
            ret = self._assemble_run_frame(
                session_id=session_id, req_id=req_id, idx=idx, is_last=is_last,
                modality=modality, run_start=run_start, run_end=run_end,
                run_token_ids=run_token_ids, payload=payload,
                sampling_params=sampling_params,
                input_extra_infos=input_extra_infos,
                diffusion_params=diffusion_params,
                max_new_tokens=max_new_tokens,
                request=req_obj,
            )
            if idx == 0:
                # 整段 prompt 与第 0 帧一起出去；保持 frame_idx 编号与原来
                # 一致（不新增 yield，不偏移帧序）。
                ret["full_text_ids"] = full_prompt_ids
                # Dynamic activate_by_count threshold for join_input.  Zero is
                # meaningful: pure-text requests do not wait for an encoder.
                ret["modality_count"] = int(modality_count)
                ret.update(frame0_extra)
                # diffusion-only scalar bag (steps/gs/seed/H/W) rides frame 0
                # alongside full_text_ids. diffusion.generate_image activates
                # off the frame-0 embedding path, so the params must be here —
                # last-frame placement raced the abc-merge fire and the model
                # ran with defaults. Guarded by != "{}" so understand / cot-only
                # paths (no diffusion node, diffusion_params=="{}") emit nothing
                # and stay zero-regression. Single-frame emission → never
                # fan-in'd into a list, so downstream json.loads stays valid.
                if diffusion_params and diffusion_params != "{}":
                    ret["diffusion_params"] = diffusion_params
            yield ret


    def _canonicalize_sampling_params(self, request: Dict[str, Any]) -> None:
        """Subclass hook: normalize ``request["sampling_params"]`` in
        place using only input-derived values, before
        ``_messages_to_prompt_ids`` runs and before sampling_params is
        JSON-serialized into the per-frame yield.

        Default: no-op. ``SglangBackend`` (HunyuanImage-3) overrides
        this for ``mode="gen_image"`` requests, snapping H/W to
        ``vae_reso_group`` and stamping ``token_height``/
        ``token_width`` so all downstream Roles see the same
        canonical values without re-deriving.

        This keeps a strict invariant: ``sampling_params`` carries
        pure input-derived values, and is the single source of truth
        for downstream stages — no separate yield channels, no
        instance-side stash. The "input_request" dict given by entry
        is still effectively read-only from the caller's POV
        because parse_request owns the request copy here.
        """
        return None


    async def parse_request(self, meta, input_params):
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import invoke_business
        from omni_flow.utils.native_runtime.callbacks import close_async_iterator
        iterator = await invoke_business(native(), self._parse_request_item, (meta, input_params), stream=True)
        try:
            async for frame in iterator:
                yield frame
        finally:
            await close_async_iterator(iterator, native=native())
