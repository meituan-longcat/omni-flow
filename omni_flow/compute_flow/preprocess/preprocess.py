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
from typing import Any, Dict, List, Optional, Tuple

import torch

from omni_flow.utils import logging
from omni_flow.utils.utils import hash_to_int
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids
from omni_flow.data_flow.tensor_meta import TensorMeta
from omni_flow.control_flow.roles.role import RequestMeta

logger = logging.getLogger(__name__)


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
    # tail) become text runs. ``gen_trailing`` is folded into the
    # surrounding text — it's a sequence-layout placeholder that
    # diffusion will populate at denoise time, and preprocess has no
    # encoder to call for it.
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
                # Fold into surrounding text — no encoder consumes it.
                _emit_text(s, e)
            elif kind in ("cond_vae_image", "cond_vit_image"):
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
        # 多帧 fan-in 下，框架会把同名字段聚合成 list 送给下游（preprocess.py
        # L1163-L1177 / L1093-L1098 都按 list 处理）。``sampling_params`` /
        # ``input_extra_infos`` 在下游（llm.generate / diffusion.generate_image）
        # 是 ``json.loads(input_params["sampling_params"])`` 当 string 用，
        # 多帧聚合成 list 直接报 ``TypeError: JSON object must be str ...``。
        # ``max_new_tokens`` 同理（int → list[int] 触发奇怪比较）。
        # 解决方案：这三个字段只在最后一帧、且 ``max_new_tokens > 0`` 时
        # yield。
        #   - ``max_new_tokens > 0`` 是 generate 路径才触发的标志；纯 prefill /
        #     recompute 帧不需要这三个字段，下游也不会把它们当激活键。
        #   - 仅末帧 yield 让 fan-in 后这三个字段都是 ``list[1]``（实际上
        #     framework 单值会自动 unwrap），下游 ``json.loads`` 拿到 string
        #     不再报错。
        #   - 副作用：避免每帧 yield ``sampling_params`` 让 diffusion.generate_image
        #     的 inputs_or Group A `[..., sampling_params, input_extra_infos]`
        #     在 ti2t 这种纯 understand 路径下被误激活（understand 不该跑生图）。
        ret: Dict[str, Any] = {}
        if is_last and max_new_tokens > 0:
            ret["sampling_params"] = sampling_params
            ret["input_extra_infos"] = input_extra_infos
            ret["max_new_tokens"] = max_new_tokens
            # NB: ``diffusion_params`` is NOT emitted here. It used to ride
            # the last frame too, but diffusion.generate_image fires off the
            # frame-0 embedding path (full_text_ids → full_text_emb) and the
            # last frame can arrive tens of seconds later (after the big
            # gen-image run), so the abc-merge bucket fired with default
            # steps/gs/seed. It now rides frame 0 instead (see the idx==0
            # block in ``parse_request``). ``sampling_params`` /
            # ``input_extra_infos`` stay on the last frame because
            # ``llm.generate`` (auto_llm / understand decode group) consumes
            # them there — they are NOT diffusion-only.
        else:
            ret["max_new_tokens"] = 0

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
            run_hash_for_log = run_hash
            self._emit_modality_payload_fields(
                ret=ret, modality=modality, payload=payload,
            )
        logger.info(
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

    # ── KV cache 前缀匹配（基于 step + history_hash_ids） ─────────────────────

    def _prefix_match(
        self,
        param_name,
        session_id,
        page_ids,
        truncate_mismatch: bool = False,
        truncate_len: Optional[int] = None,
    ):
        # ``check_candidate_groups=False`` 关掉 MM 端的 candidate-groups 二次校验。
        # 单角色 LLM 场景下 candidate_groups 是 set-cover 算法生成的多 layout
        # 组合（典型 30+ 组、每组 4+ 个 layout_id），但 cprov 只在 group_layout_id
        # 这一个 layout 上有 provider，二次校验必然把 matched_count 砍到 0、于是
        # 永远 recompute_len = base_offset、generate 死循环重 prefill。
        # candidate_groups 是 P/D 分离场景下的副本驱逐保护，与本地单 role 的前缀
        # 复用语义无关——这里关掉以走纯字面匹配。
        ret = self.memory_manager.match_session_prefix(
            param_name,
            session_id,
            page_ids,
            truncate_mismatch=truncate_mismatch,
            truncate_len=truncate_len,
            check_candidate_groups=False,
        )
        return min(ret["total_len"], ret["page_size"] * ret["matched_count"])

    def _match_by_step(
        self,
        session_id: str,
        rid: str,
        step: Optional[int],
    ) -> Tuple[int, int, int]:
        """计算「历史前缀」长度并对其做 KV cache 前缀匹配。

        请求语义：``messages`` 是**新追加**内容（不含历史回填）。``step``
        指定历史前缀的截断点：

          * ``None`` 或 ``< 0`` — 不回溯，使用 ``history_info`` 当前全部长度作为前缀
            （客户端常默认 ``-1`` 表示 "auto-append"；语义与 ``None`` 一致）
          * ``int>=0`` — 回滚到 step 位置作为前缀（历史超出 step 的部分被丢弃）

        Returns
        -------
        prefix_len     : KV cache 命中长度（前 N token 已在 kv_cache）
        recompute_len  : ``base_offset - prefix_len``，需要 prefill 重建 KV 的长度
        base_offset    : 整个历史前缀的长度（messages 的新 token 从这里开始）
        """
        # 把负数 step 归一为 None：``end_len=step`` 在 MM 端必须 >=0，否则会被
        # 当成 "截到位置 -1" 读到空数组。
        effective_step = step if (step is not None and step >= 0) else None
        history_hash_ids = self.memory_manager.get_global_params(
            "history_info",
            sub_names_list=[[self.history_input_hash_ids_key]],
            session_id=session_id,
            req_id=rid,
            end_len=effective_step,
            tolist=True,
        )
        # MM 在 session pages 列表里残留指向已 evict 页的 page_id 时（典型场景：
        # 同 session_id 跨进程重启 / 上一轮脏数据未清），``get_global_params`` 按
        # session 元数据反查 page 全 miss，此时返回空列表（memory_manager 把这种
        # 「自查 session pages 命中不到」视为预期内 cold-start，不抛错——语义与老版
        # RoundInfo「读不到历史就当无历史、重算」一致）。这种情况下若直接当
        # cold-start 处理、然后 ``prefix_matching`` 走 ``update_session_pages`` 写入
        # 新 page_id，旧 list 的 lset 只会覆盖前几页索引、留下残留 page_id 在尾部，
        # 下一轮再读又撞同样的空读，永远走不出 cold start。
        # 这里在「读到空但 Redis 显示 session 仍存在」的场景下主动 purge 残留状态，
        # 把 history_info / kv_cache 两边的 session pages list + meta 一并清空。
        # 全量空读（含真正 fresh session）下 purge 是 no-op，对热路径无副作用。
        if not history_hash_ids:
            try:
                self.memory_manager.purge_session_pages("history_info", session_id)
                self.memory_manager.purge_session_pages("kv_cache", session_id)
                logger.info(
                    f"[_match_by_step] session={session_id} rid={rid} "
                    f"empty history read — purged stale session pages "
                    "(history_info + kv_cache) defensively"
                )
            except Exception as _pe:
                logger.warning(
                    f"[_match_by_step] session={session_id} rid={rid} "
                    f"defensive purge failed: {_pe}"
                )
            history_hash_ids = []
        total_len = len(history_hash_ids)
        if effective_step is None:
            base_offset = total_len
        elif total_len < effective_step:
            logger.warning(
                f"[_match_by_step] session={session_id} rid={rid} "
                f"history_info actual_len={total_len} < requested step={step}; clamping"
            )
            base_offset = total_len
        else:
            base_offset = effective_step

        history_hash_ids = history_hash_ids[:base_offset]
        page_ids = gen_page_ids(history_hash_ids, self.server_args.page_size)
        match_len = self._prefix_match(
            "kv_cache", session_id, page_ids=page_ids, truncate_len=base_offset
        )
        recompute_len = base_offset - match_len
        # diagnostic: dump head/tail of hash_ids so we can see if MM reports a stale total_len
        _h_head = history_hash_ids[:8] if isinstance(history_hash_ids, list) else list(history_hash_ids[:8])
        _h_tail = history_hash_ids[-8:] if isinstance(history_hash_ids, list) else list(history_hash_ids[-8:])
        logger.info(
            f"[_match_by_step] session={session_id} rid={rid} "
            f"step={step} history_total_len={total_len} base_offset={base_offset} "
            f"match_len={match_len} recompute_len={recompute_len} "
            f"hash_ids_head={_h_head} hash_ids_tail={_h_tail} "
            f"page_ids={page_ids}"
        )
        return match_len, recompute_len, base_offset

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

        logger.info(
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
        req_id = meta.rid
        _ts_enter = time.monotonic()
        input_params = self.memory_manager.get_real_tensor(input_params)
        _ts_after_get_real = time.monotonic()
        step, prompt_ids, image_data, video_data, audio_data, input_params, req_obj = (
            self._parse_request(input_params)
        )
        _ts_after_parse = time.monotonic()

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

        logger.info(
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
        # mRoPE positions for image regions are pushed through the
        # ``history_input_positions`` axis at ``_write_one_page`` time
        # (not through ``input_extra_infos``) — so the model's forward
        # path reads per-token (t, h, w) directly off
        # ``forward_batch.request_cache_input``, with no
        # chat-template-side global parameters. Keep this dict purely
        # for sampling / bot_task plumbing.
        input_extra_infos = json.dumps(input_params.get("input_extra_infos", {}))

        # ``diffusion_params`` — diffusion-only scalar bag (height/width/
        # num_inference_steps/guidance_scale/seed/cfg_distilled), kept
        # disjoint from the text ``sampling_params`` so the AR/CoT
        # ``llm.generate`` hop never sees diffusion keys. Empty ("{}") for
        # any example that doesn't set it → guarded out of the frame below.
        diffusion_params = json.dumps(input_params.get("diffusion_params", {}))

        # ── 1) 专门的 request_step 帧：仅当请求显式指定非 -1 step 时发出 ────
        if step is not None and step != -1:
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
        # Model-specific frame-0 side-channel fields (e.g. HunyuanImage-3
        # cond image counts vit_count / vae_count, CFG uncond ids). The
        # default returns ``{}``; subclasses compute their own from the
        # run list + request. These MUST ride frame 0 (no extra yield) to
        # keep the per-run frame numbering that prefix_matching depends on.
        frame0_extra = self._frame0_extra_fields(
            req_obj=req_obj, runs=runs,
            session_id=session_id, req_id=req_id,
        )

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

    # ── prefix_matching variation hooks (subclasses override) ────────────────

    def _should_emit_recompute_frame(self, input_params: Dict[str, Any]) -> bool:
        """是否发出 recompute frame。默认：仅看 ``self._emit_recompute_frame``。

        多模态多段 run 的模型（如 longcat_next）override 此 hook：额外要求
        ``sampling_params`` 在场（即仅 parse_request 末帧才带该字段），避免
        非末帧 invocation 在 history 尚未写完时基于「部分 history」过早判断
        recompute_len、触发多余的重 prefill 破坏 decode 状态。
        """
        return getattr(self, "_emit_recompute_frame", True)

    def _aggregate_prefix_extend(
        self, *, match_len: int, base_offset: int, total_extend: int,
    ) -> Tuple[int, int]:
        """汇总帧的 ``(prefix_len, extend_len)``。

        默认：``(base_offset, total_extend)`` —— BUG-51，prefix_len 取整个
        历史前缀长度（base_offset）而非 page-aligned 命中长度（match_len），
        否则 generate 会少算 ``base_offset - match_len`` 个 recompute token。

        多模态多段 run 的模型（如 longcat_next）override：返回
        ``(match_len, (base_offset - match_len) + total_extend)`` —— 把未被 KV
        cache 命中的历史前缀折叠进 extend_len，使各段独立 invocation 下
        generate 用 ``prefill_len = prefix_len + extend_len`` 读到完整历史。
        两种切分的 ``prefix_len + extend_len`` 之和相同，只是 prefix/extend
        边界不同。
        """
        return base_offset, total_extend

    # ── prefix_matching (was merge_input) ─────────────────────────────────────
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
        spatial_shape: Optional[Tuple[int, int]] = None,
        block_id: int = -1,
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
            extend_len = int(getattr(text_ids, "shape", [len(text_ids)])[0])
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
            input_ids = text_ids
            hash_ids = text_ids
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
            update_dict[self.history_input_embs_key] = emb

        # ``history_input_positions`` (optional, model-specific): a
        # subclass that needs per-token positions written into
        # ``history_info`` overrides ``_write_input_positions`` to return
        # ``{key: tensor}`` (e.g. HunyuanImage-3 3D mRoPE). The default is
        # a no-op so generic LLM / diffusion paths write nothing extra.
        pos_update = self._write_input_positions(
            session_id=session_id, req_id=req_id,
            prefix_len=prefix_len, extend_len=extend_len,
            is_text=is_text, spatial_shape=spatial_shape,
            block_id=block_id,
        )
        if pos_update:
            update_dict.update(pos_update)

        for k in self.input_keys:
            if k not in update_dict:
                update_dict[k] = None

        self.memory_manager.append_to_global_parameters(
            "history_info", session_id, req_id, update_dict, start_idx=prefix_len
        )
        return extend_len

    def _write_joint_frame(
        self, *, session_id: str, req_id: str,
        input_params: Dict[str, Any], base_offset: int,
    ) -> int:
        """Hook: write a model-specific ``cond_joint_image`` frame as a set
        of ordered, contiguous pages within ONE ``prefix_matching``
        invocation, returning the total extend length (Σ page extends).

        Only models whose chat-template carries a single vae+text+vit cond
        image span (HunyuanImage-3 ``cond_image_type="vae_vit"``) ever emit
        a ``joint_layout`` field, so the default raises. The override must
        write each sub-region with ``_write_one_page`` at the correct
        accumulated offset (``base_offset`` + Σ prior extends), tagging the
        image sub-regions with a shared non-negative ``block_id`` and the
        mid text with ``-1`` so the attention backend's ``joint_full``
        custom_mask makes vae↔vit bidirectional.
        """
        raise NotImplementedError(
            "_write_joint_frame: a joint_layout frame was emitted but the "
            "host does not implement joint cond-image page writing"
        )

    def _write_input_positions(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool,
        spatial_shape: Optional[Tuple[int, int]],
        block_id: int = -1,
    ) -> Optional[Dict[str, Any]]:
        """Hook: produce per-token position tensors to merge into the page's
        ``history_info`` update dict.

        Default: no-op (returns ``None``). Models that carry per-token
        positions through ``history_info`` (e.g. HunyuanImage-3 3D mRoPE)
        override this to return ``{positions_key: tensor}``. The position
        layout / dim is model-specific, so it lives entirely in the
        subclass — the base mixin makes no assumption about dim or grid.
        """
        return None

    def _assemble_emb_and_frame_extends(
        self, *, input_params: Dict[str, Any],
        text_ids_list: List[Any], n_text: int, n_non_text: int,
        base_offset: int,
    ) -> Tuple[Any, List[int], List[Optional[Tuple[int, int]]], List[int]]:
        """Hook: from the fanned-in encoder outputs, build the concatenated
        full embedding plus per-frame ``(extend_len, spatial_shape)``.

        Default handles the generic single-stream case: a ``text_emb``
        plus at most one extra non-text modality (``image_emb`` /
        ``audio_emb``), with even split when per-frame spatial shapes are
        unavailable. Models with multiple distinct non-text encoder
        streams that must be concatenated in a model-specific frame order
        (e.g. HunyuanImage-3 vae→vit cond images) override this.

        Returns ``(full_emb, frame_extends, non_text_spatial,
        frame_block_ids)`` where ``frame_extends`` has ``n_text +
        n_non_text`` entries (text frames first), ``non_text_spatial`` has
        ``n_non_text`` entries, and ``frame_block_ids`` has one int per
        frame (``n_text + n_non_text``). ``frame_block_ids`` is a per-frame
        attention-block tag (default all ``-1`` = no special block); models
        that need per-image bidirectional blocks (HunyuanImage-3
        ``joint_full``) override to assign a shared non-negative id to the
        frames of one image. It is written per-token into the page so the
        attention backend can build a custom_mask.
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
            int(getattr(seg, "shape", [len(seg)])[0]) for seg in text_ids_list
        ]
        non_text_total = (
            (int(full_image_emb.shape[0]) if full_image_emb is not None else 0)
            + (int(full_audio_emb.shape[0]) if full_audio_emb is not None else 0)
        )
        if n_non_text > 0 and non_text_total <= 0:
            raise ValueError(
                f"prefix_matching: have {n_non_text} non-text frame(s) but "
                f"image_emb/audio_emb total={non_text_total}; "
                "encoder Role must yield the corresponding emb"
            )
        non_text_extends: List[int] = []
        non_text_spatial: List[Optional[Tuple[int, int]]] = []
        if n_non_text > 0:
            avg = non_text_total // n_non_text
            for k in range(n_non_text):
                fe = (non_text_total - avg * (n_non_text - 1)
                      if k == n_non_text - 1 else avg)
                non_text_extends.append(fe)
                non_text_spatial.append(None)
        frame_extends = list(text_extends) + list(non_text_extends)
        frame_block_ids = [-1] * len(frame_extends)
        return full_emb, frame_extends, non_text_spatial, frame_block_ids

    def prefix_matching(self, meta: RequestMeta, input_params: Dict[str, TensorMeta]):
        """Run KV-cache prefix matching, then write each parse_request frame
        as a page in ``history_info``.

        Inputs come from ``parse_request``: an optional leading
        ``{"step": int}`` frame followed by N run frames. We:

          1. Resolve ``step`` (first frame's value if provided, else None).
          2. Call ``_match_by_step`` → ``match_len / recompute_len /
             base_offset``.
          3. If ``recompute_len > 0`` and the host opts in, yield a
             dedicated ``{recompute_len, prefix_len=match_len,
             max_new_tokens=0}`` frame so ``generate`` can rebuild the KV
             cache via re-prefill.
          4. For each run frame, compute its absolute write offset
             (``base_offset + Σ frame_extend``) and write the page.
          5. Yield the aggregate ``{prefix_len=match_len, extend_len, ...}``
             frame for downstream ``generate``.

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
        req_id = meta.rid

        input_params = self.memory_manager.get_real_tensor(input_params)
        # logger.debug(f"prefix_matching input_params get_real_tensor: {input_params}")

        # ── 单帧/多帧统一成 list ──────────────────────────────────────────
        def _as_list(v):
            return v if isinstance(v, list) else [v]

        # ── request_step 解析：优先看显式 step 帧（parse_request 顶端 yield），
        #    否则从 run 帧的 request_step 字段里取（默认 -1）。
        step: Optional[int] = None
        step_field = input_params.get("request_step")
        if step_field is not None:
            step_list = [int(x) for x in _as_list(step_field)]
            # 第 0 帧若是显式 step 帧，会在这里给出真值；run 帧默认 -1。
            # 取第一个非 -1 的值，全 -1 则按 None（append）处理。
            for s in step_list:
                if s != -1:
                    step = s
                    break

        # 模态识别完全靠字段在场：``text_ids`` 仅 text 帧 yield；
        # ``hash_id`` / ``pad_token_id`` 仅非文本帧 yield。
        # n_text   = len(text_ids 列表)
        # n_non_text = len(hash_id 列表) = len(pad_token_id 列表)
        text_ids_field = "input_ids" if input_params.get("input_ids") is not None else "text_ids"
        text_ids_list: List[Any] = (
            _as_list(input_params[text_ids_field])
            if input_params.get(text_ids_field) is not None
            else []
        )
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
                f"prefix_matching: hash_id list length ({n_non_text}) != "
                f"pad_token_id list length ({len(non_text_pad_token_ids)}); "
                "parse_request must yield both per non-text frame"
            )
        n_frames = n_text + n_non_text

        # ── KV cache 前缀匹配（之前在 preprocess 里做） ────────────────────
        match_len, recompute_len, base_offset = self._match_by_step(
            session_id, req_id, step
        )

        # ── recompute 帧：历史前缀有部分未在 KV cache 中，需要重 prefill ──
        # 与改造前 `preprocess` 的 recompute frame 语义一致；下游 generate 看到
        # 帧里带 ``recompute_len`` 即识别为 recompute 分支，并用 recompute_len
        # 兜底初始化 extend_len（见 sglang_backend.generate），图侧无需再做
        # ``input_name_map`` 改名。
        emit_recompute = self._should_emit_recompute_frame(input_params)
        if recompute_len > 0:
            if emit_recompute:
                rc_frame = {
                    "prefix_len": match_len,
                    "recompute_len": recompute_len,
                }
                logger.info(
                    f"[prefix_matching.recompute_frame] session={session_id} rid={req_id} "
                    f"prefix_len={match_len} recompute_len={recompute_len}"
                )
                yield self.memory_manager.wrap_output_for_return(rc_frame)
            else:
                logger.warning(
                    f"[prefix_matching] session={session_id} rid={req_id} "
                    f"recompute_len={recompute_len}>0 but host opted out "
                    "of recompute frames; downstream generate must "
                    "validate KV/history consistency and fail fast."
                )

        # ── ctrl 帧早退：仅 request_step、无模态字段时（独立 [request_step]
        #    slot 触发的 invocation）。_match_by_step 已经完成前缀匹配 /
        #    clamp / 必要时 purge / 异常校验；recompute frame 也已（按需）
        #    yield 给下游触发重 prefill。这里不写 page、不 yield 聚合帧，
        #    避免与"text_ids / 非文本帧"那次 invocation 重复或参与 fan-in。
        #    模态帧那次 invocation 会在现有 history_info 基础上正常追加。
        if n_frames == 0:
            logger.info(
                f"[prefix_matching.ctrl] session={session_id} rid={req_id} "
                f"step={step} match_len={match_len} recompute_len={recompute_len} "
                f"base_offset={base_offset} — ctrl-only frame, early return"
            )
            return

        # ── joint cond-image frame (HunyuanImage-3 vae_vit) ───────────────
        # A single frame carrying one cond image's vae region + mid text
        # (``<joint_img_sep>`` + vit meta) + vit region. Dedicated path: it
        # writes 3 ordered, contiguous pages (vae → sep → vit) in THIS one
        # invocation, so ``generate`` prefills them in a SINGLE extend-batch
        # — the only layout under which the triton ``joint_full`` custom_mask
        # can make this image's vae and vit tokens bidirectional. Bypasses
        # the generic text/non-text split: the frame is mixed-modality and
        # the ``n_text`` / ``n_non_text`` accounting can't express the
        # vae-text-vit interleave. ``_write_joint_frame`` is a host hook
        # (only models with a vae_vit cond layout implement it).
        if input_params.get("joint_layout") is not None:
            total_extend = self._write_joint_frame(
                session_id=session_id, req_id=req_id,
                input_params=input_params, base_offset=base_offset,
            )
            ret_dict = {"prefix_len": match_len, "extend_len": int(total_extend)}
            mnt = input_params.get("max_new_tokens", None)
            if mnt is not None:
                ret_dict["need_decode" if mnt > 0 else "only_prefill"] = True
            logger.info(
                f"[prefix_matching.joint.return] session={session_id} rid={req_id} "
                f"prefix_len={match_len} extend_len={total_extend}"
            )
            yield self.memory_manager.wrap_output_for_return(ret_dict)
            return

        # ── 跨帧 emb 拼接 + per-frame extend 计算 ─────────────────────────
        # 多帧场景下 dep_manager 把同一字段的多个 yield 累积成 list[Tensor]。
        # ``_assemble_emb_and_frame_extends`` 负责把各 encoder 流（text_emb /
        # image_emb / audio_emb / 模型特定的 vae_emb 等）按模型约定的帧序
        # 拼成单条 ``full_emb``，并给出每帧 ``(extend_len, spatial_shape)``。
        # 默认实现处理通用单流场景；多 non-text 流的模型（如 HunyuanImage-3
        # 的 vae→vit cond image）在子类里 override。
        full_emb, frame_extends, non_text_spatial, frame_block_ids = (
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
                        f"[prefix_matching] session={session_id} rid={req_id} "
                        f"stripped leading BOS (id={bos_id}) for multi-round "
                        f"raw_text (base_offset={base_offset}); "
                        f"frame_extends[0] -> {frame_extends[0] if frame_extends else None}"
                    )

        total_extend = int(sum(frame_extends))
        if total_extend == 0:
            raise ValueError(
                f"prefix_matching: no embedding or ids found in input_params keys="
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
        for i in range(n_frames):
            frame_prefix_len = prefix_lens_per_frame[i]
            frame_extend = frame_extends[i]

            frame_spatial_shape: Optional[Tuple[int, int]] = None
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
                if k < len(non_text_spatial):
                    frame_spatial_shape = non_text_spatial[k]

            # 本帧 emb 段（按 frame_prefix_len 切完整 emb）
            if full_emb is not None:
                seg_start = frame_prefix_len - first_prefix_len
                seg_end = seg_start + frame_extend
                emb_for_frame = full_emb[seg_start:seg_end]
            else:
                emb_for_frame = None

            self._write_one_page(
                session_id=session_id,
                req_id=req_id,
                round_hash=round_hash,
                prefix_len=frame_prefix_len,
                text_ids=frame_text_ids,
                emb=emb_for_frame,
                pad_token_id=frame_pad_token_id,
                spatial_shape=frame_spatial_shape,
                block_id=(
                    frame_block_ids[i] if i < len(frame_block_ids) else -1
                ),
            )

        # 汇总帧只带 prefix_len + extend_len。``recompute_len`` 是分支信号 ——
        # 仅当 recompute_len>0 时由前面专门的 recompute 帧承载（带
        # max_new_tokens=0），下游 generate 的 OR-group
        # ``[prefix_len, recompute_len]`` 才会激活；汇总帧若也带
        # ``recompute_len``，会让 OR-group 1 在 recompute_len==0 的正常路径下
        # 误激活，把 recompute_len（0）经 input_name_map 映射成 extend_len（0）
        # 喂给 generate，导致后续 prefill_len=0 的脏请求挂掉。
        # BUG-51 FIX (5a Step 3 / Bug B): 汇总帧的 prefix_len 必须等于 base_offset
        # （整个历史前缀长度），而不是 match_len（page-aligned 命中长度）。
        # 否则 generate 看到 prefill_len = match_len + total_extend，会少算
        # (base_offset - match_len) 个 token —— 即 recompute 区间被遗漏，
        # 导致 PD R1 step 比非 PD 少 1。
        # 切分由 ``_aggregate_prefix_extend`` hook 决定（默认 base_offset /
        # total_extend；多段 run 的子类把未命中前缀折叠进 extend_len）。
        agg_prefix_len, agg_extend_len = self._aggregate_prefix_extend(
            match_len=match_len, base_offset=base_offset, total_extend=total_extend,
        )
        ret_dict = {
            "prefix_len": agg_prefix_len,
            "extend_len": agg_extend_len,
        }
        max_new_tokens = input_params.get("max_new_tokens", None)
        if max_new_tokens is not None:
            if max_new_tokens > 0:
                ret_dict["need_decode"] = True
            else:
                ret_dict["only_prefill"] = True
        logger.info(
            f"[prefix_matching.return] session={session_id} rid={req_id} "
            f"prefix_len={agg_prefix_len} recompute_len={recompute_len} "
            f"extend_len={agg_extend_len}"
        )
        yield self.memory_manager.wrap_output_for_return(ret_dict)
