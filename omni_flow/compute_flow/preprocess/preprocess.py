"""SglangBackend 的 ``parse_request`` / ``prefix_matching`` 实现（LLM/diffusion 共用）。

总体流程：``parse_request`` 把 OpenAI ``messages`` 渲染成 ``prompt_ids``，按多模态
占位 token 切成有序 run，逐 run yield 一帧到对应 encoder（text → ``get_embedding``、
image → ``vision.encode``、audio → ``audio.encode`` 等）；framework 按 message 顺序
把各 encoder 产出 fan-in 回 ``prefix_matching``，由后者做历史截断 + KV 前缀匹配
+ 写 ``history_info``。

::

    input_request (OpenAI messages JSON)
            │
            ▼
    ┌─────────────────────────────────────────────────────────────┐
    │ parse_request                                               │
    │  1. 解析 step → 若显式 step (非 -1) 则 yield                  │
    │     {request_step: int} 一帧给 prefix_matching 做历史截断   │
    │  2. apply_chat_template 渲染 messages → prompt_ids          │
    │  3. 按 image/video/audio 占位 token 切 run                  │
    │     —— 所有 special token 归 text run，                      │
    │        只有纯多模态 token 段成单帧                           │
    │  4. 按 message 顺序逐 run yield 一帧。                        │
    │     共享字段(每帧): request_step, sampling_params,           │
    │                    input_extra_infos, max_new_tokens          │
    │     模态字段（互斥；prefix_matching 靠"哪些字段在场"识别）：  │
    │       text  帧: text_ids                                      │
    │       image 帧: hash_id + pad_token_id + image (payload)     │
    │       video 帧: hash_id + pad_token_id + video               │
    │       audio 帧: hash_id + pad_token_id + audio               │
    │     —— text 帧不需要 hash_id：text_ids 自身就是 KV 前缀       │
    │        匹配 key（同 prompt → 同 page）。                      │
    │     —— pad_token_id 是 tokenizer 解析出的单个 placeholder      │
    │        token id（如 128006 = <img>），由 chat-template         │
    │        渲染产生、parse_request 从 run_token_ids[0] 取 1 个标量。│
    └─────────────────────────────────────────────────────────────┘
            │      │      │
            │      │      └────► audio.encode  ─► audio_emb
            │      └────────────► vision.encode ─► image_emb
            │                     decoder.encode ─► vae_latents (cond image)
            ▼
        text_emb (llm.get_embedding)         (帧顺序由 message 顺序决定，
                                              framework 按 frame_idx 聚合)
            ▼ 所有帧 fan-in
    ┌─────────────────────────────────────────────────────────────┐
    │ prefix_matching                                             │
    │  1. 读 request_step 帧 → _match_by_step                     │
    │     → match_len / recompute_len / base_offset               │
    │  2. recompute_len > 0 → yield 一帧 recompute 给 generate     │
    │  3. 按帧顺序写 history_info：                                │
    │       hash_id  : 前缀匹配 key（text 用 text 自身做 key；     │
    │                  非文本用 round_hash ^ pos*magic 散列）      │
    │       input_ids: text 段原 token / 非文本段把 pad_token_id  │
    │                  按 emb.shape[0] broadcast 成等长序列        │
    │       emb     : recompute 时重建 KV 用                       │
    │     非文本帧的 extend_len 由 emb.shape[0] 决定 ——             │
    │     parse_request 阶段并不知道 encoder 出来多长，所以只透传  │
    │     pad_token_id 标量，由 prefix_matching 在 emb 回流后       │
    │     再按 emb 长度 broadcast。                                 │
    │  4. 汇总 yield {prefix_len, extend_len} 给 generate          │
    └─────────────────────────────────────────────────────────────┘

三轴语义对照
------------

==============  ==========================  ==========================  ==============================
字段             text 帧                      非文本帧（image/video/audio）  用途
==============  ==========================  ==========================  ==============================
hash_id          *不传*                       str(payload) 的 hash         KV cache 前缀匹配（仅非文本）
text_ids         prompt_ids 切片              *不传*                       history_input_ids（text 帧）
pad_token_id     *不传*                       单 int（如 128006，<img>）   非文本段 history_input_ids 的填充值
emb              text_emb 切片                image_emb / vae_latents …    重 prefill 时重建 KV
==============  ==========================  ==========================  ==============================

（"*不传*" 表示该模态根本不 yield 这个字段；prefix_matching 端 input_params
里查不到对应 key —— 这就是模态识别的依据。）

请求协议
--------

::

    {
        "messages": [...],         # 仅本次「新增」内容（不回填历史）
        "step": <int|null>,        # 历史前缀截断位置；None / -1 = append 模式
        "sampling_params": {...},
        "input_extra_infos": {...}
    }

语义（**append-only**）：

  * ``messages`` 解析后得到的 ``prompt_ids`` 是「新增」token 流，**整体**追加
    在历史前缀之后。``parse_request`` 不和历史比对，也不去重。
  * ``step`` 由 ``prefix_matching`` 解释：

      - ``None`` 或 ``-1``  ⇒ 历史前缀长度 = ``len(history_info)``（append）
      - ``N>=0``           ⇒ 历史前缀长度 = ``min(N, len(history_info))``（回滚）

  * 设 ``base_offset`` = 历史前缀长度。本次写入 history_info 的起始位置是
    ``base_offset + Σ 已写帧 extend_len``（prefix_matching 内部累加，不需要
    parse_request 显式标位）。
  * 对历史前缀做 KV cache 前缀匹配：

      - 命中 ``match_len`` 个 token → 不需要重 prefill
      - 缺失 ``recompute_len = base_offset - match_len`` → yield 一帧 recompute
        让 generate 重建 KV

  * 调用方负责 ``messages`` 的语义合法性：例如想让对话连贯，就只在 messages
    里塞「下一段要 append 的 raw content」，不要依赖 chat template 给每条
    消息加 BOS/role 前缀（apply_chat_template 仍会渲染，但它产生的 token
    会**整体**追加进 history，出现重复前缀的问题需要调用方自行规避）。

多模态切分（顺序保留）
----------------------

按 ``prompt_ids`` 从左到右扫描，根据 token 是否为 image/video/audio 占位符
切成连续 run，每个 run 按出现顺序发一帧：

  * text run：``text_ids = prompt_ids[run_start:run_end]``
  * image / video / audio run：``pad_token_id = run 内统一的占位 token id``，
    payload 是对应模态的原始数据（image_url / video_url / audio_url）；
    extend_len **不在 parse_request 阶段确定**，由 prefix_matching 拿到
    encoder 回流的 emb 后用 emb.shape[0] 决定。
"""
import json
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistoryAvailabilityError,
    HistoryPlanError,
    HistoryPrefixMatch,
    HistorySessionMissingError,
    HistorySessionPlan,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistorySchemaError,
    PersistedHistorySchema,
)
from omni_flow.data_flow.memory_manager_client import (
    create_output_tensors,
    synchronize_output_tensors_for_publication,
)
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.utils import logging
from omni_flow.utils.utils import hash_to_int

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JoinModalitySegment:
    """One prompt-ordered modality item and its originating graph facet.

    The graph runtime keeps fields from one ``inputs_or`` facet together.  A
    segment preserves that association while the joiner reorders independently
    scheduled encoder results by their prompt offsets.  Model hooks can ask the
    common joiner for a named companion (for example Qwen deepstack rows)
    without maintaining a framework field-name registry.
    """

    source_offset: int
    source_length: int
    pad_token_id_or_ids: Any
    hash_id_or_ids: Any
    embedding: Any
    group_index: int
    item_index: int
    item_count: int
    item_embedding_lengths: Tuple[int, ...]
    group: Mapping[str, Any]


# ─── sglang chat-template helpers ────────────────────────────────────────────
# 使用 sglang 的 jinja_template_utils.process_content_for_template_format 抽取
# image/video/audio 列表，并把 content 中的多模态项替换成 {"type":"image"}
# 占位符，确保后续 ``apply_chat_template`` 行为与 sglang OpenAI 服务一致。


def _detect_template_content_format(tokenizer) -> str:
    """复用 sglang 的 detect_jinja_template_content_format。

    没有 jinja chat_template 时（如 HunyuanImage-3），fallback 成 "openai"
    而不是 "string"——后者在 process_content_for_template_format 里会
    **忽略 image/audio chunks**（jinja_template_utils.py:220-222），导致
    image_data 提取不出来；后续 _split_prompt_ids_into_runs 看到 prompt 里
    有 <img> placeholder 但 image_data 为空，会抛
    "image placeholder run but image_data exhausted"。

    "openai" 分支总是从 content list 里收集 image_url/video_url/audio_url
    到对应 *_data 列表，且对纯文本场景无副作用。
    """
    try:
        from sglang.srt.parser.jinja_template_utils import (
            detect_jinja_template_content_format,
        )
    except Exception as _e:  # pragma: no cover
        logger.warning(f"[preprocess] sglang jinja_template_utils import failed: {_e}")
        return "openai"

    chat_template = getattr(tokenizer, "chat_template", None)
    if not chat_template:
        return "openai"
    try:
        return detect_jinja_template_content_format(chat_template)
    except Exception as _e:
        logger.warning(f"[preprocess] detect content format failed: {_e}")
        return "openai"


def _process_messages_via_sglang(
    messages: List[Dict[str, Any]], tokenizer
) -> Tuple[List[Dict[str, Any]], List[Any], List[Any], List[Any]]:
    """调 sglang 的 process_content_for_template_format。

    Returns
    -------
    processed_messages : 多模态项被换成占位符后的 messages，可直接喂 apply_chat_template
    image_data / video_data / audio_data : 各自按出现顺序排好的多模态 payload 列表
    """
    try:
        from sglang.srt.parser.jinja_template_utils import (
            process_content_for_template_format,
        )
    except Exception as _e:
        logger.warning(
            f"[preprocess] sglang process_content_for_template_format unavailable: {_e}; "
            f"falling back to passthrough"
        )

        def process_content_for_template_format(msg, fmt, image_data, video_data, audio_data, modalities):  # type: ignore
            return msg

    fmt = _detect_template_content_format(tokenizer)
    image_data: List[Any] = []
    video_data: List[Any] = []
    audio_data: List[Any] = []
    modalities: List[Any] = []
    processed: List[Dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        if m.get("content") is None:
            m["content"] = ""
        processed.append(
            process_content_for_template_format(
                m, fmt, image_data, video_data, audio_data, modalities
            )
        )
    # sglang 的 process_content_for_template_format 把 image_url 包装成
    # ImageData(url, detail, max_dynamic_patch) 对象。omni-flow 下游
    # （memory_manager.wrap_output_for_return / _split_prompt_ids_into_runs）
    # 只认 str/dict 类型，会在 wrap_output_for_return 触发 AssertionError。
    # 这里把 ImageData 拍成普通 url string，下游路径与"用户原始字符串 url"等价。
    image_data = [
        getattr(item, "url", None) or item if not isinstance(item, str) else item
        for item in image_data
    ]
    return processed, image_data, video_data, audio_data


# ─── modality placeholder split ──────────────────────────────────────────────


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

    2. **多模态 payload 已被 sglang 抽走**：``image_data`` / ``video_data`` /
       ``audio_data`` 由 ``_process_messages_via_sglang`` 从 message content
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


# ─── PreprocessMixin ─────────────────────────────────────────────────────────


class PreprocessMixin:
    """``parse_request`` / ``prefix_matching`` (LLM/diffusion 共用 mixin)。

    依赖宿主类（``SglangBackend``）提供：
      * ``self.memory_manager`` / ``self.server_args`` / ``self.engine``
      * ``self.history_input_ids_key`` / ``self.history_input_hash_ids_key`` /
        ``self.history_input_embs_key`` / ``self.input_keys``

    Extension points (override in subclasses):

      * ``_messages_to_prompt_ids(messages, tokenizer)`` —
        return ``prompt_ids`` (List[int]) from an OpenAI-style messages list.
        Default: ``tokenizer.apply_chat_template`` (LLM behaviour).
        Diffusion subclass overrides to skip tokenize and return a
        synthetic ID list (one int per "concept" word — used only as
        a hash basis for prefix matching, not fed to a transformer).

      * ``_assemble_run_frame(...)`` —
        produce the per-frame yield dict. Default builds the LLM-style
        frame (text_ids / pad_token_id / hash_id / max_new_tokens).
        Diffusion overrides to layer on a ``prompt`` field while keeping
        the rest of the frame LLM-shaped.

      * ``preprocess_engine_handle`` — duck-typed object exposing
        ``tokenizer_manager.tokenizer``. LLM uses ``self.engine``;
        diffusion has no engine and provides a tiny shim.
    """

    # Host-owned placement for tensors newly produced by join_input. CPU is
    # the backward-compatible default; accelerator-backed models set this once
    # during initialization and use it throughout their forward implementation.
    compute_device = "cpu"

    # ── modality placeholder token id 解析 ───────────────────────────────────

    _MODALITY_TOKEN_KEYS = {
        "image": ("image_token_id", "im_token_id", "image_token_index"),
        "video": ("video_token_id", "video_token_index"),
        "audio": ("audio_token_id", "audio_token_index"),
    }

    # ── extension hooks (subclasses override) ────────────────────────────────

    # Subclasses without LLM-style sampling_params.max_new_tokens (e.g.
    # diffusion's one-shot generate) should set this to False.
    _require_max_new_tokens: bool = True

    # When ``prefix_matching`` detects ``recompute_len > 0`` it yields a
    # dedicated ``{prefix_len, recompute_len, max_new_tokens=0}`` frame so
    # the host's ``generate`` can rebuild KV via re-prefill. Subclasses
    # that handle recompute internally inside their own ``generate``
    # should set this to False so ``prefix_matching`` only emits the
    # canonical aggregate frame.
    _emit_recompute_frame: bool = True

    # Modalities whose frame is mixed-modality (NOT a single-placeholder
    # non-text run) and therefore need a model-specific assembler instead of
    # the generic pad_token_id/hash_id machinery. Default empty — only models
    # whose chat-template emits a composite span (e.g. HunyuanImage-3
    # ``cond_joint_image`` = vae + mid-text + vit in one frame) populate it.
    _COMPOSITE_MODALITIES: set = set()

    def _match_history_session(
        self,
        session_id: str,
        *,
        truncate_len: Optional[int] = None,
    ) -> Tuple[Optional[HistorySessionPlan], HistoryPrefixMatch]:
        """Apply a history control action and preserve its authoritative match.

        ``match_session_prefix`` remains the mutation/availability boundary: it
        performs an optional rollback and keeps the existing candidate-provider
        checks.  ``get_history_plan_strict`` is the authoritative typed physical
        read contract; the client validates its wire dictionary before
        preprocessing consumes the logical range.

        A missing plan is valid for an append to a new session.  Malformed plans
        are deliberately not converted to an empty history; ``HistoryPlanError``
        propagates and fails closed.  Callers must use ``matched.total_len`` as
        the reusable KV boundary: it is the exact token length returned by the
        history match after any requested truncation, rather than a length
        independently reconstructed from a later plan or local state.
        """
        matched = HistoryPrefixMatch.from_wire(
            self.memory_manager.match_session_prefix_strict(
                "history_info",
                session_id,
                None,
                truncate_mismatch=False,
                truncate_len=truncate_len,
                check_candidate_groups=True,
            )
        )
        try:
            plan = self.memory_manager.get_history_plan_strict(session_id)
        except HistorySessionMissingError as exc:
            if matched.exists:
                raise HistoryPlanError(
                    "history match reported an existing session but its "
                    f"typed plan is missing: session={session_id!r}"
                ) from exc
            return None, matched
        if not matched.exists:
            raise HistoryPlanError(
                "history match reported a missing session but a typed plan "
                f"exists: session={session_id!r}"
            )
        if matched.candidate_invalid_at >= 0:
            raise HistoryAvailabilityError(
                "history provider availability is incomplete: "
                f"session={session_id!r} "
                f"candidate_invalid_at={matched.candidate_invalid_at}"
            )
        matched.require_covers(plan)
        return plan, matched

    def _build_join_aux_inputs(
        self, *, input_params: Dict[str, Any], final_ids: List[int],
        final_ranges: List[Tuple[int, int]],
        join_segments: Sequence[JoinModalitySegment] = (),
        req_id: str, session_id: str,
    ) -> Dict[str, torch.Tensor]:
        """Build model-specific dense per-token join inputs.

        ``join_segments`` is already in prompt order and retains the graph
        facet that produced each primary embedding.  Use
        ``_join_segment_companions`` for an explicitly consumed auxiliary
        field; the framework never guesses token alignment from a name or
        tensor shape.
        """
        return {}

    def _finalize_join_sequence(
        self, *, input_params: Dict[str, Any], input_ids: List[int],
        hash_ids: List[int], modality_ranges: List[Tuple[int, int]],
        join_segments: Sequence[JoinModalitySegment] = (),
    ) -> Tuple[List[int], List[int]]:
        """Apply a model-specific final transform to an assembled join.

        Most models use content-addressed modality hash IDs unchanged.  A
        model may override this hook when its execution contract deliberately
        forbids prefix reuse (for example, a fully bidirectional prefill),
        without having to reimplement the generic join_input machinery.
        Implementations must preserve sequence length and modality ranges.
        """
        del input_params, modality_ranges, join_segments
        return input_ids, hash_ids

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
            run_hash = hash_to_int(str(payload), "uint64")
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

    def _get_tokenizer(self):
        """Return the tokenizer used by ``_messages_to_prompt_ids`` and
        modality-token-id resolution. Default: ``self.engine.tokenizer_manager.tokenizer``
        (LLM). Subclasses without a sglang engine (e.g. diffusion) should
        return None or a duck-typed shim — the mixin tolerates None.
        """
        engine = getattr(self, "engine", None)
        if engine is None:
            return None
        try:
            return engine.tokenizer_manager.tokenizer
        except AttributeError:
            return None

    def _messages_to_prompt_ids(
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
            return tokenizer.encode(full_text)
        try:
            ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
        except Exception as _e:
            logger.error(
                f"[preprocess] apply_chat_template failed: {_e}; messages={messages!r}"
            )
            raise
        return list(ids)

    def _resolve_token_id_by_name(self, tokenizer, attr: str):
        """最后兜底：把字面 token 名解析成 token id。默认返回 ``None``。

        ``_MODALITY_TOKEN_KEYS`` 里大多是 tokenizer/model_config 属性名（如
        ``image_token_id``）。少数 tokenizer 没有这类属性、只能通过字面 token
        名查（如 longcat_next 的 ``<longcat_img_pad>`` / ``<longcat_audio_pad>``）
        —— 这类子类 override 此 hook 返回 ``tokenizer.convert_tokens_to_ids(attr)``。
        默认不做名→id 转换，避免把普通属性名误当 token 名解析出无意义 id。
        """
        return None

    def _resolve_modality_token_ids(self) -> Dict[str, set]:
        """收集 image / video / audio 的 placeholder token id 集合。

        查找顺序：tokenizer 上的属性 → model_config 字段 →
        ``_resolve_token_id_by_name`` hook（默认 no-op；字面 token 名子类用）。
        允许 single int 或 list。未找到时该模态返回空集（纯文本模型本来就不需要
        image_token_id 等属性）。

        约束：本方法不校验"集合是否应该非空"。真正的 fail-fast 在
        ``_split_prompt_ids_into_runs``：image_data 非空但本集合为空（或漏配）
        时，prompt_ids 切不出 image-placeholder run，末尾的
        ``image_data has N items but prompt_ids only contains 0 image
        placeholder run(s)`` 会直接 raise——不做"静默把 image 当 text 处理"
        的兜底。
        """
        tokenizer = self._get_tokenizer()
        model_config = getattr(self, "model_config", {}) or {}

        result: Dict[str, set] = {}
        for modality, attr_names in self._MODALITY_TOKEN_KEYS.items():
            ids: set = set()
            for attr in attr_names:
                v = getattr(tokenizer, attr, None) if tokenizer is not None else None
                if v is None:
                    v = model_config.get(attr)
                if v is None:
                    v = self._resolve_token_id_by_name(tokenizer, attr)
                if v is None:
                    continue
                if isinstance(v, (list, tuple, set)):
                    ids.update(int(x) for x in v if x is not None)
                else:
                    ids.add(int(v))
            result[modality] = ids
        return result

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

    # ── 请求解析（OpenAI messages → prompt_ids + 多模态数据列表） ─────────────

    def _parse_request(
        self, input_params: Dict[str, TensorMeta]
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
        request = input_params.get("input_request")
        req_obj = request if isinstance(request, dict) else json.loads(request)

        messages = req_obj.get("messages")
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
                _process_messages_via_sglang(messages, tokenizer)
            )
        else:
            # No tokenizer (diffusion-style backend) — keep messages as-is,
            # let subclass extract whatever it needs from them.
            processed_messages = list(messages)
            image_data = []
            video_data = []
            audio_data = []
        _t1 = time.monotonic()

        prompt_ids = self._messages_to_prompt_ids(
            processed_messages, tokenizer, raw_text=raw_text,
            request=req_obj,
        )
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

    # ── parse_request ─────────────────────────────────────────────────────────

    def parse_request(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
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
        session_id = meta.session_id
        req_id = meta.gc_id
        _ts_enter = time.monotonic()
        input_params = self.memory_manager.get_real_tensor(input_params)
        _ts_after_get_real = time.monotonic()
        self._timeline.mark("parse_request_content_begin")
        step, prompt_ids, image_data, video_data, audio_data, input_params, req_obj = (
            self._parse_request(input_params)
        )
        _ts_after_parse = time.monotonic()
        self._timeline.mark("parse_request_content_end")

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
            yield self.memory_manager.wrap_output_for_return(step_frame)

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
                yield self.memory_manager.wrap_output_for_return(frame)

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
            yield self.memory_manager.wrap_output_for_return(full_frame)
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
            yield self.memory_manager.wrap_output_for_return(ret)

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

    # ── merge_input：history_info 合并/回滚 ─────────────────────────────────
    def _complete_history_tensors(
        self,
        values: Dict[str, Any],
        row_count: int,
    ) -> Dict[str, torch.Tensor]:
        """Validate and complete one atomic ``history_info`` row group.

        Every history writer, including autoregressive decode, goes through
        this boundary so input defaults and output-only persisted fields cannot
        drift between preprocessing and compute-side appends.
        """

        schema = getattr(self, "_history_schema", None)
        if not isinstance(schema, PersistedHistorySchema):
            raise RuntimeError(
                "history_info is enabled but no persisted history schema "
                "was initialized"
            )
        defaults = getattr(self, "request_cache_input_defaults", {}) or {}
        return dict(
            schema.complete_tensors(
                values,
                row_count,
                defaults=defaults,
            )
        )

    def _author_history_tensor(
        self,
        field_name: str,
        value: torch.Tensor,
        row_count: int,
        *,
        req_id: str,
        session_id: str,
        output_name: str,
    ) -> torch.Tensor:
        """Materialize one supplied history field in its storage dtype.

        Encoder and tokenizer transport dtypes are implementation details
        (for example Hunyuan VAE embeddings arrive as float16 and SGLang token
        IDs as int64).  Persisted history instead follows the frozen request
        cache schema.  Normalize only at this explicit writer boundary and use
        ``create_output`` for converted rows so the new tensor remains owned by
        MemoryManager.  ``_complete_history_tensors`` still performs the final
        strict validation and is intentionally not made coercive.
        """

        schema = getattr(self, "_history_schema", None)
        if not isinstance(schema, PersistedHistorySchema):
            raise RuntimeError(
                "history_info is enabled but no persisted history schema "
                "was initialized"
            )
        field = schema.field(field_name)
        if not isinstance(value, torch.Tensor):
            raise HistorySchemaError(
                f"history field {field.name!r} must be a tensor"
            )
        if tuple(value.shape) not in field.accepted_value_shapes(row_count):
            raise HistorySchemaError(
                f"history field {field.name!r} shape={tuple(value.shape)}; "
                f"expected one of {field.accepted_value_shapes(row_count)}"
            )
        if value.dtype == field.dtype:
            return value

        def _integer_bounds(dtype):
            try:
                return torch.iinfo(dtype)
            except TypeError:
                return None

        source_bounds = _integer_bounds(value.dtype)
        target_bounds = _integer_bounds(field.dtype)
        if source_bounds is not None and target_bounds is not None:
            if value.numel() > 0:
                source_min = int(value.min().item())
                source_max = int(value.max().item())
                if source_min < target_bounds.min or source_max > target_bounds.max:
                    raise HistorySchemaError(
                        f"history field {field.name!r} cannot represent source "
                        f"range [{source_min}, {source_max}] as {field.dtype}"
                    )
        elif not (
            value.dtype.is_floating_point and field.dtype.is_floating_point
        ):
            raise HistorySchemaError(
                f"history field {field.name!r} cannot author {value.dtype} "
                f"transport rows as {field.dtype} storage rows"
            )

        authored = self.memory_manager.create_output(
            output_name,
            req_id=req_id,
            session_id=session_id,
            shape=tuple(value.shape),
            dtype=field.dtype,
            device="cpu",
        )
        # copy_ performs the dtype conversion directly into MM-owned storage;
        # avoid a process-heap ``value.to(dtype=...)`` intermediate.
        authored.copy_(value)
        return authored

    def _write_one_page(
        self,
        *,
        session_id: str,
        req_id: str,
        round_hash: int,
        prefix_len: int,
        text_ids,
        emb,
        pad_token_id: Optional[int],
        input_params: Dict[str, Any],
        frame_index: int,
    ) -> int:
        """把一帧（一个 modality run）写进 history_info。返回 frame_extend。

        三轴写入语义：

          * text 帧 (``text_ids`` 给定)：
              - ``input_ids`` = ``text_ids``（真实 token 序列）
              - ``hash_ids`` = ``input_ids``（同 prompt 同 page，多轮 KV 复用）
              - ``extend_len`` = ``len(text_ids)``
          * 非文本帧 (``pad_token_id`` 给定，``text_ids`` 为 None)：
              - ``extend_len`` = ``emb.shape[0]``（emb 是 ground truth；
                parse_request 阶段不知道这个长度，所以这里才决定）
              - ``input_ids`` = ``[pad_token_id] * extend_len``（让
                ``history_input_ids`` 的内容与 chat template 渲染的 prompt_ids
                一致）
              - ``hash_ids[i]`` = ``(round_hash ^ (i * 2654435761)) & 0x7FFFFFFF``，
                避免 1024 个相同 token id 都得到同一个 page_id 而撞车
                （&0x7FFFFFFF 保留 31 位 —— history_input_hash_ids 是 int32
                tensor，超过 2^31 会 overflow）。
        """
        is_text = text_ids is not None
        if is_text:
            extend_len = int(text_ids.shape[0]) if hasattr(text_ids, "shape") else len(text_ids)
        else:
            if emb is None:
                raise ValueError(
                    "_write_one_page: non-text frame requires `emb` to derive "
                    "extend_len; got emb=None"
                )
            if pad_token_id is None:
                raise ValueError(
                    "_write_one_page: non-text frame requires `pad_token_id`; "
                    "got None"
                )
            extend_len = int(emb.shape[0])

        if is_text:
            # ``embedding_lookup`` follows SGLang's native token contract and
            # returns int64 input IDs.  Persisted history has its own canonical
            # schema (normally int32), so author the rows in that dtype before
            # handing them to the strict schema validator.  Keep the cast at
            # this writer boundary: ``complete_tensors`` must continue to
            # reject non-canonical persisted rows rather than silently fixing
            # arbitrary callers.
            source_ids = (
                text_ids
                if isinstance(text_ids, torch.Tensor)
                else torch.as_tensor(text_ids)
            )
            input_ids = self._author_history_tensor(
                self.history_input_ids_key,
                source_ids,
                extend_len,
                req_id=req_id,
                session_id=session_id,
                output_name=f"history_text_input_ids_{frame_index}",
            )
            hash_ids = self._author_history_tensor(
                self.history_input_hash_ids_key,
                input_ids,
                extend_len,
                req_id=req_id,
                session_id=session_id,
                output_name=f"history_text_hash_ids_{frame_index}",
            )
        else:
            input_ids = self.memory_manager.create_output(
                "mock_input_ids", req_id=req_id, session_id=session_id,
                shape=(extend_len,), dtype=torch.int32, device="cpu",
            )
            input_ids[:] = int(pad_token_id)
            hash_ids = self.memory_manager.create_output(
                "mock_hash_ids", req_id=req_id, session_id=session_id,
                shape=(extend_len,), dtype=torch.int32, device="cpu",
            )
            for _pos in range(extend_len):
                hash_ids[_pos] = (round_hash ^ (_pos * 2654435761)) & 0x7FFFFFFF

        update_dict = {
            self.history_input_ids_key: input_ids,
            self.history_input_hash_ids_key: hash_ids,
        }
        # 只有当宿主类启用 emb 跟踪（默认 LLM 行为，_emit_recompute_frame=True）
        # 时才写 history_input_embs；否则跳过，与 __init__ 中跳过 RC 注册保持一致。
        if emb is not None and getattr(self, "_emit_recompute_frame", True):
            update_dict[self.history_input_embs_key] = self._author_history_tensor(
                self.history_input_embs_key,
                emb,
                extend_len,
                req_id=req_id,
                session_id=session_id,
                output_name=f"history_input_embs_{frame_index}",
            )

        update_dict = self._complete_history_tensors(update_dict, extend_len)

        session_metadata = self._build_history_session_metadata(
            session_id=session_id, req_id=req_id, prefix_len=prefix_len,
            extend_len=extend_len, is_text=is_text,
            input_params=input_params, frame_index=frame_index,
        )
        self.memory_manager.append_to_global_parameters(
            "history_info", session_id, req_id, update_dict,
            start_idx=prefix_len, session_metadata=session_metadata,
        )
        return extend_len

    def _build_history_session_metadata(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool,
        input_params: Dict[str, Any], frame_index: int,
        assembled_input_ids: Optional[List[int]] = None,
        modality_ranges: Optional[List[Tuple[int, int]]] = None,
    ) -> Optional[Tuple[str, Any]]:
        """Return ``(namespace, value)`` committed with the history append.

        ``merge_input`` invokes the hook once per logical frame. ``join_input``
        invokes it once for the assembled sequence and supplies the optional
        ``assembled_input_ids`` and ``modality_ranges`` arguments. Range
        offsets are relative to ``prefix_len``. This lets a model persist
        compact attention-block metadata without modifying the request or
        replacing either common preprocessing implementation.
        """
        return None

    def _build_merge_output_fields(
        self, *, session_id: str, prefill_len: int,
        input_params: Dict[str, Any], base_offset: int,
        frame_extends: List[int], prefix_lens_per_frame: List[int],
    ) -> Dict[str, Any]:
        """Hook for model-specific logical-layout outputs at the graph boundary."""
        return {}

    def _assemble_emb_and_frame_extends(
        self, *, input_params: Dict[str, Any],
        text_ids_list: List[Any], n_text: int, n_non_text: int,
        base_offset: int,
    ) -> Tuple[Any, List[int]]:
        """Hook: from the fanned-in encoder outputs, build the concatenated
        full embedding plus per-frame token lengths.

        Default handles the generic single-stream case: a ``text_emb``
        plus at most one extra non-text modality (``image_emb`` /
        ``audio_emb``), with even split when per-frame spatial shapes are
        unavailable. Models with multiple distinct non-text encoder
        streams that must be concatenated in a model-specific frame order
        (e.g. HunyuanImage-3 vae→vit cond images) override this.

        Returns ``(full_emb, frame_extends)``. Model-specific layout data
        remains in ``input_params`` and is consumed by metadata hooks.
        """
        def _resolve_full_emb(field):
            v = input_params.get(field)
            if v is None:
                return None
            if isinstance(v, list):
                if len(v) == 1:
                    return v[0]
                if all(isinstance(x, torch.Tensor) for x in v):
                    return torch.cat(v, dim=0)
                return v[0]
            return v

        full_text_emb = _resolve_full_emb("text_emb")
        full_image_emb = _resolve_full_emb("image_emb")
        full_audio_emb = _resolve_full_emb("audio_emb")

        emb_segments: List[Any] = []
        if full_text_emb is not None:
            emb_segments.append(full_text_emb)
        if full_image_emb is not None:
            emb_segments.append(full_image_emb)
        if full_audio_emb is not None:
            emb_segments.append(full_audio_emb)
        if len(emb_segments) == 0:
            full_emb = None
        elif len(emb_segments) == 1:
            full_emb = emb_segments[0]
        elif all(isinstance(x, torch.Tensor) for x in emb_segments):
            full_emb = torch.cat(emb_segments, dim=0)
        else:
            full_emb = emb_segments[0]

        text_extends: List[int] = [
            int(seg.shape[0]) if hasattr(seg, "shape") else len(seg)
            for seg in text_ids_list
        ]
        non_text_total = (
            (int(full_image_emb.shape[0]) if full_image_emb is not None else 0)
            + (int(full_audio_emb.shape[0]) if full_audio_emb is not None else 0)
        )
        if n_non_text > 0 and non_text_total <= 0:
            raise ValueError(
                f"merge_input: have {n_non_text} non-text frame(s) but "
                f"image_emb/audio_emb total={non_text_total}; "
                "encoder Role must yield the corresponding emb"
            )
        non_text_extends: List[int] = []
        if n_non_text > 0:
            avg = non_text_total // n_non_text
            for k in range(n_non_text):
                fe = (non_text_total - avg * (n_non_text - 1)
                      if k == n_non_text - 1 else avg)
                non_text_extends.append(fe)
        frame_extends = list(text_extends) + list(non_text_extends)
        return full_emb, frame_extends

    @staticmethod
    def _join_as_list(value):
        """Normalize one fan-in field to its per-frame value list."""
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    @staticmethod
    def _join_int_list(value):
        """Flatten transported scalar metadata into Python integers."""
        if value is None:
            return []
        if isinstance(value, torch.Tensor):
            return [int(item) for item in value.reshape(-1).tolist()]
        if isinstance(value, (list, tuple)):
            result = []
            for item in value:
                result.extend(PreprocessMixin._join_int_list(item))
            return result
        return [int(value)]

    @classmethod
    def _join_segment_companions(
        cls,
        join_segments: Sequence[JoinModalitySegment],
        *,
        field: str,
    ) -> List[Any]:
        """Resolve one explicitly requested facet companion in prompt order.

        Association comes from the graph facet that produced the primary
        embedding, never from a field-name registry or shape-only discovery.
        A facet may provide one value per item, or one packed tensor whose
        first dimension is partitioned by the already-resolved embedding row
        lengths.  Facets without ``field`` are skipped (for example audio in a
        visual-deepstack join); partial or ambiguous coverage fails closed.
        """

        resolved_groups: Dict[Tuple[int, str], List[Any]] = {}
        result: List[Any] = []
        for segment in join_segments:
            raw = segment.group.get(field)
            if raw is None:
                continue
            cache_key = (segment.group_index, field)
            values = resolved_groups.get(cache_key)
            if values is None:
                values = cls._join_as_list(raw)
                if segment.item_count == 1:
                    if len(values) != 1:
                        raise ValueError(
                            "join_input companion value/item count mismatch: "
                            f"group={segment.group_index} field={field!r} "
                            f"values={len(values)} items=1"
                        )
                elif len(values) == 1:
                    packed = values[0]
                    if (
                        isinstance(packed, torch.Tensor)
                        and packed.ndim > 0
                        and sum(segment.item_embedding_lengths)
                        == int(packed.shape[0])
                    ):
                        values = list(
                            packed.split(segment.item_embedding_lengths, dim=0)
                        )
                if len(values) != segment.item_count:
                    raise ValueError(
                        "join_input companion value/item count mismatch: "
                        f"group={segment.group_index} field={field!r} "
                        f"values={len(values)} items={segment.item_count}"
                    )
                resolved_groups[cache_key] = values
            result.append(values[segment.item_index])
        return result

    @classmethod
    def _join_aligned_token_vectors(cls, value, embeddings):
        """Return per-embedding token vectors when rows are sequence aligned."""
        if not embeddings:
            return None
        if isinstance(value, torch.Tensor):
            if len(embeddings) != 1 or value.ndim == 0:
                return None
            values = [value]
        elif isinstance(value, (list, tuple)):
            # ``wrap_output_for_return`` serializes a CPU token vector as a
            # flat scalar list.  Preserve that one-vector meaning for one
            # packed embedding instead of interpreting every token as a
            # separate modality item.  A one-element list remains the legacy
            # scalar/broadcast form because the two representations would be
            # ambiguous for a single-row embedding.
            if (
                len(embeddings) == 1
                and len(value) > 1
                and all(
                    not isinstance(item, (torch.Tensor, list, tuple))
                    for item in value
                )
            ):
                values = [value]
            else:
                if (
                    len(value) != len(embeddings)
                    or any(
                        not isinstance(item, torch.Tensor) or item.ndim == 0
                        for item in value
                    )
                ):
                    return None
                values = value
        else:
            return None
        candidates = [cls._join_int_list(item) for item in values]
        if any(
            len(items) != int(embedding.shape[0])
            for items, embedding in zip(candidates, embeddings)
        ):
            return None
        return candidates

    def join_input(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """Logged public wrapper for the join-mode sequence assembler."""
        try:
            yield from self._join_input_impl(meta, input_params)
        except Exception:
            logger.exception(
                f"[join_input.failed] session={meta.session_id} gc_id={meta.gc_id}"
            )
            raise

    def _join_input_impl(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """Build one final token sequence after all modality encoders finish.

        ``activate_by_count`` supplies one dict per active ``inputs_or`` facet.
        Keeping those dicts separate preserves the association between each
        modality embedding and its offset/length/pad/hash metadata. Scalar
        pad/hash values broadcast within a facet; vector values select a
        different value per embedding. Some sequence-aligned encoders return
        one input-ID/hash-ID vector per dense embedding instead. When both
        vectors match the embedding rows exactly, they replace the source span
        verbatim rather than being interpreted as per-item scalar metadata.

        Offsets refer to the untouched chat-template token stream. Each source
        placeholder span is replaced by ``emb.shape[0]`` pad tokens, which also
        determines the shifted final offsets of all following spans.
        """
        session_id, req_id = meta.session_id, meta.gc_id
        real_inputs = self.memory_manager.get_real_tensor(input_params)
        groups = real_inputs if isinstance(real_inputs, list) else [real_inputs]
        ip: Dict[str, Any] = {}
        for group in groups:
            for key, value in group.items():
                ip.setdefault(key, value)

        raw_ids = ip.get("full_text_ids")
        if isinstance(raw_ids, list) and len(raw_ids) == 1 and not isinstance(raw_ids[0], int):
            raw_ids = raw_ids[0]
        if isinstance(raw_ids, torch.Tensor):
            template_ids = [int(x) for x in raw_ids.view(-1).tolist()]
        else:
            template_ids = [int(x) for x in (raw_ids or [])]
        if not template_ids:
            raise ValueError("join_input requires non-empty full_text_ids")

        embedding_names = (
            "modality_emb",
            "ext_emb",
            "visual_emb",
            "image_emb",
            "audio_emb",
            "video_emb",
        )
        modality_rows: List[JoinModalitySegment] = []
        emb_values: List[Any] = []
        for group_index, group in enumerate(groups):
            emb_name = next(
                (name for name in embedding_names if group.get(name) is not None),
                None,
            )
            if emb_name is None:
                continue
            group_embs = self._join_as_list(group[emb_name])
            aligned = {
                field: self._join_int_list(group.get(field))
                for field in (
                    "modality_offset",
                    "modality_source_length",
                    "pad_token_id",
                    "hash_id",
                )
            }
            expected_count = len(aligned["modality_offset"])
            # Some transports concatenate a facet's conditioning rows while
            # retaining one offset/source-length entry per original item.
            # Recover the item boundaries only when the source lengths exactly
            # partition that tensor; graph-native grouped tensors remain
            # untouched.
            if len(group_embs) == 1 and len(group_embs) != expected_count:
                packed = group_embs[0]
                source_lengths = aligned["modality_source_length"]
                if expected_count == 0 and isinstance(packed, torch.Tensor) and packed.shape[0] == 0:
                    group_embs = []
                elif (
                    isinstance(packed, torch.Tensor)
                    and len(source_lengths) == expected_count
                    and sum(source_lengths) == int(packed.shape[0])
                ):
                    group_embs = list(packed.split(source_lengths, dim=0))
            aligned_pad_ids = self._join_aligned_token_vectors(
                group.get("pad_token_id"), group_embs
            )
            aligned_hash_ids = self._join_aligned_token_vectors(
                group.get("hash_id"), group_embs
            )
            has_aligned_tokens = (
                aligned_pad_ids is not None and aligned_hash_ids is not None
            )
            for field in (
                "modality_offset", "modality_source_length",
                "pad_token_id", "hash_id",
            ):
                if has_aligned_tokens and field in ("pad_token_id", "hash_id"):
                    continue
                values = aligned[field]
                if len(values) == 1 and len(group_embs) > 1:
                    values = values * len(group_embs)
                if len(values) != len(group_embs):
                    raise ValueError(
                        "join_input grouped modality field count mismatch: "
                        f"group={group_index} emb={len(group_embs)} "
                        f"{field}={len(values)}"
                    )
                aligned[field] = values
            item_embedding_lengths = tuple(
                int(embedding.shape[0]) for embedding in group_embs
            )
            for index, emb in enumerate(group_embs):
                modality_rows.append(
                    JoinModalitySegment(
                        source_offset=int(aligned["modality_offset"][index]),
                        source_length=int(
                            aligned["modality_source_length"][index]
                        ),
                        pad_token_id_or_ids=(
                            aligned_pad_ids[index]
                            if has_aligned_tokens
                            else int(aligned["pad_token_id"][index])
                        ),
                        hash_id_or_ids=(
                            aligned_hash_ids[index]
                            if has_aligned_tokens
                            else int(aligned["hash_id"][index])
                        ),
                        embedding=emb,
                        group_index=group_index,
                        item_index=index,
                        item_count=len(group_embs),
                        item_embedding_lengths=item_embedding_lengths,
                        group=group,
                    )
                )
                emb_values.append(emb)

        declared_count = ip.get("modality_count", len(modality_rows))
        if isinstance(declared_count, (list, tuple)):
            declared_count = sum(int(value) for value in declared_count)
        if isinstance(declared_count, torch.Tensor):
            declared_count = declared_count.sum().item()
        declared_count = int(declared_count)
        if len(modality_rows) != declared_count:
            raise ValueError(
                "join_input modality count mismatch: "
                f"declared={declared_count} assembled={len(modality_rows)}"
            )

        logger.info(
            f"[join_input.enter] session={session_id} rid={req_id} "
            f"template_len={len(template_ids)} declared_count={declared_count} "
            f"groups={len(groups)} emb_shapes={[tuple(x.shape) for x in emb_values]}"
        )

        # Encoder facets execute independently, so their arrival/group order is
        # not the prompt order (for example a visual result can precede the
        # system reference-audio result).  Keep every embedding attached to its
        # source offset after sorting; final_ranges below is prompt ordered.
        segments = sorted(modality_rows, key=lambda item: item.source_offset)
        ordered_emb_values = [item.embedding for item in segments]
        final_ids, final_hash_ids, final_ranges = [], [], []
        cursor = 0
        for segment in segments:
            source_offset = segment.source_offset
            source_len = segment.source_length
            pad_id_or_ids = segment.pad_token_id_or_ids
            hash_id_or_ids = segment.hash_id_or_ids
            emb = segment.embedding
            if source_offset < cursor or source_len <= 0:
                raise ValueError(
                    f"join_input invalid/overlapping source span "
                    f"[{source_offset}, {source_offset + source_len}) cursor={cursor}"
                )
            source_end = source_offset + source_len
            if source_end > len(template_ids):
                raise ValueError("join_input modality source span exceeds full_text_ids")
            if not isinstance(pad_id_or_ids, list) and any(
                token != pad_id_or_ids for token in template_ids[source_offset:source_end]
            ):
                raise ValueError(
                    "join_input source span contains token other than "
                    f"pad_token_id={pad_id_or_ids}"
                )
            final_ids.extend(template_ids[cursor:source_offset])
            final_hash_ids.extend(template_ids[cursor:source_offset])
            emb_len = int(emb.shape[0])
            final_start = len(final_ids)
            if isinstance(pad_id_or_ids, list):
                final_ids.extend(pad_id_or_ids)
                final_hash_ids.extend(hash_id_or_ids)
            else:
                final_ids.extend([pad_id_or_ids] * emb_len)
                final_hash_ids.extend(
                    (hash_id_or_ids ^ (i * 2654435761)) & 0x7FFFFFFF
                    for i in range(emb_len)
                )
            final_ranges.append((final_start, final_start + emb_len))
            cursor = source_end
        final_ids.extend(template_ids[cursor:])
        final_hash_ids.extend(template_ids[cursor:])

        original_token_count = len(final_ids)
        final_ids, final_hash_ids = self._finalize_join_sequence(
            input_params=ip,
            input_ids=final_ids,
            hash_ids=final_hash_ids,
            modality_ranges=final_ranges,
            join_segments=segments,
        )
        final_ids = [int(token_id) for token_id in final_ids]
        final_hash_ids = [int(hash_id) for hash_id in final_hash_ids]
        if (
            len(final_ids) != original_token_count
            or len(final_hash_ids) != original_token_count
        ):
            raise ValueError(
                "join sequence finalizer must preserve sequence length: "
                f"before={original_token_count} input_ids={len(final_ids)} "
                f"hash_ids={len(final_hash_ids)}"
            )

        token_count = len(final_ids)
        logger.info(
            f"[join_input.assembled] session={session_id} rid={req_id} "
            f"token_count={token_count} modality_ranges={final_ranges}"
        )
        hidden_size = int(ordered_emb_values[0].shape[1]) if ordered_emb_values else 0
        emb_dtype = ordered_emb_values[0].dtype if ordered_emb_values else None
        if ordered_emb_values and any(
            int(emb.shape[1]) != hidden_size for emb in ordered_emb_values
        ):
            raise ValueError("join_input modality embedding hidden sizes differ")
        # L3 history has a fixed per-token embedding axis even for pure text.
        # Resolve it from the request-cache schema so history rows remain dense;
        # the model mask guarantees these zero text rows are never consumed.
        if hidden_size <= 0 and (
            bool(getattr(self, "_has_history_info", False))
            or bool(getattr(self, "_always_dense_join_emb", False))
        ):
            for name, dtype, dim in getattr(self, "all_cache_info", ()):
                if name == self.history_input_embs_key:
                    hidden_size, emb_dtype = int(dim), dtype
                    break
        output_specs = [
            {
                "param_name": "joined_input_ids", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.int32, "device": "cpu",
            },
            {
                "param_name": "joined_hash_ids", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.int32, "device": "cpu",
            },
            {
                "param_name": "joined_modality_mask", "req_id": req_id,
                "session_id": session_id, "shape": (token_count,),
                "dtype": torch.bool, "device": "cpu",
            },
        ]
        if hidden_size > 0:
            output_specs.append({
                "param_name": "joined_emb", "req_id": req_id,
                "session_id": session_id,
                "shape": (token_count, hidden_size), "dtype": emb_dtype,
                "device": self.compute_device,
            })
        output_tensors = create_output_tensors(
            self.memory_manager, output_specs
        )
        ids_out, hashes_out, mask_out = output_tensors[:3]
        joined_emb = output_tensors[3] if hidden_size > 0 else None
        ids_out[:] = torch.tensor(final_ids, dtype=torch.int32)
        hashes_out[:] = torch.tensor(final_hash_ids, dtype=torch.int32)
        mask_out.zero_()
        if joined_emb is not None:
            joined_emb.zero_()
            for (start, end), emb in zip(final_ranges, ordered_emb_values):
                joined_emb[start:end].copy_(
                    emb.to(device=joined_emb.device, dtype=joined_emb.dtype)
                )
                mask_out[start:end] = True
        synchronize_output_tensors_for_publication(output_tensors)

        aux_inputs = self._build_join_aux_inputs(
            input_params=ip,
            final_ids=final_ids,
            final_ranges=final_ranges,
            join_segments=segments,
            req_id=req_id, session_id=session_id,
        )
        for key, value in aux_inputs.items():
            if int(value.shape[0]) != token_count:
                raise ValueError(
                    f"join auxiliary input {key!r} has {value.shape[0]} rows; "
                    f"expected {token_count}"
                )

        step = ip.get("request_step")
        if isinstance(step, (list, tuple)):
            step = step[0] if step else None
        if isinstance(step, torch.Tensor):
            step = step.item()
        step = int(step) if step is not None and int(step) >= 0 else None
        has_history = bool(getattr(self, "_has_history_info", False))
        base_offset = 0
        if has_history:
            logger.info(
                f"[join_input.history.begin] session={session_id} rid={req_id} step={step}"
            )
            history_plan, history_match = self._match_history_session(
                session_id,
                truncate_len=step,
            )
            base_offset = history_match.total_len
            logger.info(
                f"[join_input.history.matched] session={session_id} rid={req_id} "
                f"exists={history_plan is not None} base_offset={base_offset} "
                f"storage_pages={len(history_plan.storage_page_ids) if history_plan else 0}"
            )
            update = {
                self.history_input_ids_key: ids_out,
                self.history_input_hash_ids_key: hashes_out,
                self.history_input_embs_key: joined_emb,
            }
            update.update(aux_inputs)
            update = self._complete_history_tensors(update, token_count)

            # A joined request is one logical frame. Reuse the history metadata
            # hook and pass its assembled layout explicitly; do not smuggle
            # framework-only values through the user request dictionary.
            session_metadata = self._build_history_session_metadata(
                session_id=session_id,
                req_id=req_id,
                prefix_len=base_offset,
                extend_len=token_count,
                is_text=not bool(modality_rows),
                input_params=ip,
                frame_index=0,
                assembled_input_ids=[int(value) for value in final_ids],
                modality_ranges=[
                    (int(start), int(end)) for start, end in final_ranges
                ],
            )
            self.memory_manager.append_to_global_parameters(
                "history_info", session_id, req_id, update,
                start_idx=base_offset, session_metadata=session_metadata,
            )
            logger.info(
                f"[join_input.history.appended] session={session_id} rid={req_id} "
                f"base_offset={base_offset} token_count={token_count}"
            )
            if base_offset > 0:
                full_len = base_offset + token_count
                full_ids = self.memory_manager.create_output(
                    "joined_full_input_ids", req_id=req_id, session_id=session_id,
                    shape=(full_len,), dtype=torch.int32, device="cpu",
                )
                full_hashes = self.memory_manager.create_output(
                    "joined_full_hash_ids", req_id=req_id, session_id=session_id,
                    shape=(full_len,), dtype=torch.int32, device="cpu",
                )
                full_emb = self.memory_manager.create_output(
                    "joined_full_emb", req_id=req_id, session_id=session_id,
                    shape=(full_len, joined_emb.shape[1]), dtype=joined_emb.dtype,
                    device="cpu",
                )
                full_aux = {}
                for key, value in aux_inputs.items():
                    full_aux[key] = self.memory_manager.create_output(
                        f"joined_full_{key}", req_id=req_id, session_id=session_id,
                        shape=(full_len, *value.shape[1:]), dtype=value.dtype,
                        device="cpu",
                    )
                history_buffer = {
                    self.history_input_ids_key: full_ids,
                    self.history_input_hash_ids_key: full_hashes,
                    self.history_input_embs_key: full_emb,
                    **full_aux,
                }
                post_append_plan = self.memory_manager.get_history_plan_strict(
                    session_id,
                    start_len=0,
                    end_len=full_len,
                )
                if post_append_plan.total_len != full_len:
                    raise HistoryPlanError(
                        "joined history changed at the append boundary: "
                        f"total={post_append_plan.total_len} expected={full_len}"
                    )
                post_append_plan.require_end(full_len)
                snapshot = self.memory_manager.read_history_snapshot(
                    post_append_plan,
                    tuple(history_buffer),
                    req_id=req_id,
                    tensor_buffer=history_buffer,
                )
                if (
                    snapshot.row_count != full_len
                    or set(snapshot.values) != set(history_buffer)
                ):
                    raise RuntimeError(
                        "joined history snapshot did not confirm the exact "
                        "requested fields and rows"
                    )
                ids_out, hashes_out, joined_emb = full_ids, full_hashes, full_emb
                aux_inputs = full_aux

        out = {
            "joined_input_ids": ids_out,
            "joined_hash_ids": hashes_out,
            "joined_modality_mask": mask_out,
            "prefill_len": base_offset + token_count,
            "kv_prefix_len": base_offset,
        }
        if joined_emb is not None:
            out["joined_emb"] = joined_emb
        out.update(aux_inputs)
        # sampling_params/input_extra_infos are control-plane passthrough
        # fields configured by the graph; sequence assembly does not consume
        # or copy them.
        raw_max_new_tokens = ip.get("max_new_tokens", 0)
        if isinstance(raw_max_new_tokens, (list, tuple)):
            raw_max_new_tokens = raw_max_new_tokens[0] if raw_max_new_tokens else 0
        if isinstance(raw_max_new_tokens, torch.Tensor):
            raw_max_new_tokens = raw_max_new_tokens.item()
        joined_max_new_tokens = int(raw_max_new_tokens or 0)
        # ``generate.inputs_or`` routes by field presence, not boolean value.
        # Keep decode and prefill-only schemas disjoint; emitting
        # only_prefill=False would still activate the prefill-only branch.
        if joined_max_new_tokens > 0:
            out["max_new_tokens"] = ip.get("max_new_tokens", joined_max_new_tokens)
            out["need_decode"] = True
        else:
            out["only_prefill"] = True
        logger.info(
            f"[join_input.output] session={session_id} rid={req_id} "
            f"prefill_len={base_offset + token_count} max_new_tokens={joined_max_new_tokens} "
            f"only_prefill={joined_max_new_tokens <= 0} keys={list(out)}"
        )
        compute_device = torch.device(self.compute_device)
        if compute_device.type != "cpu":
            torch.get_device_module(compute_device).synchronize(compute_device)
        yield self.memory_manager.wrap_output_for_return(out)

    def merge_input(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """回退或追加 history，返回 ``prefill_len`` 与 ``kv_prefix_len``。

        独立 ``request_step`` 控制帧只把 history 元数据截断到指定 token 边界；
        数据 run 随后从当前 history 尾部追加。``kv_prefix_len`` 直接采用
        ``history_info`` match 在追加前返回的 ``total_len``，graph 应把它原样
        传给 ``generate``。实际 KV content-page 命中仍由 generate 在执行期完成；
        本函数不读取 history tensor、不检查 KV，也不清理 session。

        Multi-frame scenarios (parse_request emits N modality runs) come
        through with each yielded field accumulated into a list. Modality
        is determined by **field presence** — ``text_ids`` only exists
        for text frames; ``hash_id`` + ``pad_token_id`` only exist for
        non-text frames. We don't have a per-frame interleave marker, so
        the convention is **all text frames first, then all non-text
        frames** when writing to ``history_info``. This matches typical
        OpenAI chat structures (text prompt followed by image_url
        attachments) for multimodal requests.

        Single-frame is auto-unwrapped — we re-wrap into 1-element lists
        below to share the loop.
        """
        session_id = meta.session_id
        req_id = meta.gc_id

        input_params = self.memory_manager.get_real_tensor(input_params)
        # ── 单帧/多帧统一成 list ──────────────────────────────────────────
        def _as_list(v):
            return v if isinstance(v, list) else [v]

        # ── request_step 解析：parse_request 只在显式回退时产生独立控制帧。
        step: Optional[int] = None
        step_field = input_params.get("request_step")
        if step_field is not None:
            if step_field >= 0:
                step = step_field


        # 模态识别完全靠字段在场：``text_ids`` 仅 text 帧 yield；
        # ``hash_id`` / ``pad_token_id`` 仅非文本帧 yield。
        # n_text   = len(text_ids 列表)
        # n_non_text = len(hash_id 列表) = len(pad_token_id 列表)
        text_ids_field = "input_ids" if input_params.get("input_ids") is not None else "text_ids"
        text_ids_value = input_params.get(text_ids_field)
        if text_ids_value is None:
            text_ids_list: List[Any] = []
        elif (
            isinstance(text_ids_value, list)
            and (not text_ids_value or isinstance(text_ids_value[0], int))
        ):
            # A non-pool-backed token tensor is transferred inline and decoded
            # as a flat list[int]. It is still one text frame, not N frames.
            text_ids_list = [text_ids_value]
        else:
            text_ids_list = _as_list(text_ids_value)
        non_text_hash_ids: List[int] = (
            [int(x) for x in _as_list(input_params["hash_id"])]
            if input_params.get("hash_id") is not None
            else []
        )
        non_text_pad_token_ids: List[int] = (
            [int(x) for x in _as_list(input_params["pad_token_id"])]
            if input_params.get("pad_token_id") is not None
            else []
        )
        n_text = len(text_ids_list)
        n_non_text = len(non_text_hash_ids)
        if n_non_text != len(non_text_pad_token_ids):
            raise ValueError(
                f"merge_input: hash_id list length ({n_non_text}) != "
                f"pad_token_id list length ({len(non_text_pad_token_ids)}); "
                "parse_request must yield both per non-text frame"
            )
        n_frames = n_text + n_non_text

        # 轻量元数据操作：控制帧执行真实截断，run 只读取当前尾部。这样无需读取
        # history tensor，也无需在两个 invocation 之间维护 actor 本地临时状态。
        _history_plan, history_match = self._match_history_session(
            session_id,
            truncate_len=step if n_frames == 0 else None,
        )
        base_offset = history_match.total_len
        if n_frames == 0:
            logger.info(
                f"[merge_input.rollback] session={session_id} rid={req_id} "
                f"requested_step={step} prefill_len={base_offset}"
            )
            return

        # ── 跨帧 emb 拼接 + per-frame extend 计算 ─────────────────────────
        # 多帧场景下 dep_manager 把同一字段的多个 yield 累积成 list[Tensor]。
        # ``_assemble_emb_and_frame_extends`` 负责把各 encoder 流（text_emb /
        # image_emb / audio_emb / 模型特定的 vae_emb 等）按模型约定的帧序
        # 拼成单条 ``full_emb``，并给出每帧 ``(extend_len, spatial_shape)``。
        # 默认实现处理通用单流场景；多 non-text 流的模型（如 HunyuanImage-3
        # 的 vae→vit cond image）在子类里 override。
        full_emb, frame_extends = (
            self._assemble_emb_and_frame_extends(
                input_params=input_params,
                text_ids_list=text_ids_list,
                n_text=n_text, n_non_text=n_non_text,
                base_offset=base_offset,
            )
        )

        # ── BOS strip for raw_text multi-round ────────────────────────────
        # In raw_text mode, tokenizer.encode() adds a leading BOS to each
        # round's prompt_ids. For the first round (base_offset==0) this is
        # correct. For subsequent rounds (base_offset>0), the BOS is a
        # duplicate that must be stripped from both text_ids and embedding
        # to avoid corrupting the model's generation.
        if base_offset > 0 and n_text > 0:
            tokenizer = self._get_tokenizer()
            bos_id = getattr(tokenizer, "bos_token_id", None) if tokenizer else None
            if bos_id is not None:
                first_seg = text_ids_list[0]
                if isinstance(first_seg, torch.Tensor):
                    has_bos = first_seg.numel() > 0 and int(first_seg[0].item()) == bos_id
                else:
                    has_bos = len(first_seg) > 0 and first_seg[0] == bos_id
                if has_bos:
                    if isinstance(first_seg, torch.Tensor):
                        text_ids_list[0] = first_seg[1:]
                    else:
                        text_ids_list[0] = first_seg[1:]
                    if full_emb is not None:
                        full_emb = full_emb[1:]
                    # OFF-BY-ONE FIX: strip 砍掉了首个 text 帧的 1 个 token
                    # （重复 BOS），必须同步把该帧的 frame_extend 减 1，否则下游
                    # 长度账与实际写入不一致：
                    #   * total_extend(=sum(frame_extends)) 仍按未 strip 的长度算
                    #   * cursor / prefix_lens_per_frame 顺延也偏大 1
                    #   * return 帧的 extend_len(=total_extend) 偏大 1
                    #   * 但 _write_one_page 实际只写 strip 后的 (extend-1) 个 token
                    # 结果：history_info 实际写到 base_offset+Σ(extend)-1，而
                    # generate 侧按 prefix_len+extend_len 期望多 1，读回
                    # actual_len 比 prefill_len 少 1 → 触发 generate 的
                    # "history_hash_ids len < prefill_len" fail-fast（暖复用第二轮
                    # 必现，冷启 base_offset=0 不进此分支故不复现）。
                    # frame_extends 是可变 list（见 _assemble_emb_and_frame_extends），
                    # 这里就地修正第一个 text 帧；strip 早于 total_extend 求和
                    # (下方) 与 cursor 累加，修正自动向全链路传播。
                    if frame_extends:
                        # BUG-49 FIX: frame_extends 已由
                        # _assemble_emb_and_frame_extends 基于 strip 前的
                        # text_ids_list 算出（含 BOS 的 296），必须同步减 1，否则：
                        #   * total_extend = sum(frame_extends) 保留 strip 前长度
                        #     → 下游 generate 拿到的 extend_len 比实际写入 history_info
                        #       的字节数多 1 → prefill_len 比 history_info 实际 size
                        #       多 1 → 触发 BUG-15 fallback → decode 帧仍按图静态契约
                        #       的 prefix_len 调入 → match_slots < prefix_full_page_count
                        #       断言失败（详见日志 [BUG-15] 与 sglang_backend.py:861）。
                        #   * 后续帧的 prefix_lens_per_frame 累加也会错位。
                        frame_extends[0] = max(0, int(frame_extends[0]) - 1)

                    logger.info(
                        f"[merge_input] session={session_id} rid={req_id} "
                        f"stripped leading BOS (id={bos_id}) for multi-round "
                        f"raw_text (base_offset={base_offset}); "
                        f"frame_extends[0] -> {frame_extends[0] if frame_extends else None}"
                    )

        total_extend = int(sum(frame_extends))
        if total_extend == 0:
            raise ValueError(
                f"merge_input: no embedding or ids found in input_params keys="
                f"{list(input_params.keys())}"
            )

        # ── 帧序约定：所有 text 帧先写、所有非文本帧后写 ──────────────────
        # 框架 fan-in 后输入 input_params 仅按字段聚合 list，丢失了模态间
        # 交错信息。``frame_extends`` 已按"先 text 后非文本"的约定排好——这与
        # hunyuan_image3 等模型 messages 中"先文本提示、后挂 image_url"的
        # 常见结构一致。如果未来出现真正交错（image-text-image-text）的
        # multi-frame 请求，需要另加一个 frame_idx 通道恢复顺序；当前数据
        # 路径不暴露这种 case。
        prefix_lens_per_frame: List[int] = []
        cursor = base_offset
        for fe in frame_extends:
            prefix_lens_per_frame.append(cursor)
            cursor += fe
        first_prefix_len = prefix_lens_per_frame[0] if prefix_lens_per_frame else base_offset

        # ── 按帧循环写 page ───────────────────────────────────────────────
        self._timeline.mark("merge_history_page_write_begin")
        for i in range(n_frames):
            frame_start_len = prefix_lens_per_frame[i]
            frame_extend = frame_extends[i]

            if i < n_text:
                frame_text_ids = text_ids_list[i]
                frame_pad_token_id = None
                # text 帧不需要 round_hash —— _write_one_page 走 text 分支时
                # hash_ids 直接复用 text_ids 自身。
                round_hash = 0
            else:
                k = i - n_text
                frame_text_ids = None
                frame_pad_token_id = non_text_pad_token_ids[k]
                round_hash = non_text_hash_ids[k]

            # 本帧 emb 段（按 frame_start_len 切完整 emb）
            if full_emb is not None:
                seg_start = frame_start_len - first_prefix_len
                seg_end = seg_start + frame_extend
                emb_for_frame = full_emb[seg_start:seg_end]
            else:
                emb_for_frame = None

            self._write_one_page(
                session_id=session_id,
                req_id=req_id,
                round_hash=round_hash,
                prefix_len=frame_start_len,
                text_ids=frame_text_ids,
                emb=emb_for_frame,
                pad_token_id=frame_pad_token_id,
                input_params=input_params,
                frame_index=i,
            )

        self._timeline.mark("merge_history_page_write_end")

        ret_dict = {
            "prefill_len": base_offset + total_extend,
            "kv_prefix_len": base_offset,
        }
        extra_outputs = self._build_merge_output_fields(
            session_id=session_id, prefill_len=ret_dict["prefill_len"],
            input_params=input_params, base_offset=base_offset,
            frame_extends=frame_extends,
            prefix_lens_per_frame=prefix_lens_per_frame,
        ) or {}
        if not isinstance(extra_outputs, dict):
            raise TypeError("_build_merge_output_fields must return a dict")
        protected_outputs = {"prefill_len", "kv_prefix_len"}
        overridden = protected_outputs.intersection(extra_outputs)
        if overridden:
            raise ValueError(
                "model merge outputs cannot override framework outputs: "
                f"{sorted(overridden)}"
            )
        ret_dict.update(extra_outputs)
        logger.debug(
            f"[merge_input.return] session={session_id} rid={req_id} "
            f"base_offset={base_offset} total_extend={total_extend} "
            f"prefill_len={ret_dict['prefill_len']} "
            f"kv_prefix_len={ret_dict['kv_prefix_len']}"
        )
        yield self.memory_manager.wrap_output_for_return(ret_dict)
