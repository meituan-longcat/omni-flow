# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 LLM backbone backend.

:class:`SglangBackend` owns the generic OpenAI-chat → prefix_matching →
generate machinery. Everything that is HunyuanImage-3-specific lives
here, plugged in through PreprocessMixin / SglangBackend hooks:

  * ``_register_extra_request_cache_params`` — register the 3D mRoPE
    ``history_input_positions`` axis in the RequestCache.
  * ``_post_engine_init`` — arch detection + lazy tokenizer / processor.
  * ``_canonicalize_sampling_params`` — snap gen_image H/W onto the VAE
    resolution group, stamp ``token_height`` / ``token_width``.
  * ``_messages_to_prompt_ids`` — gen_image chat-template dispatch with
    cond image stubs; stashes per-segment classification + CFG uncond row
    on the request dict.
  * ``_resolve_runs_segments`` / ``_frame0_extra_fields`` — surface the
    stashed segments and cond-image counts / uncond ids to preprocess.
  * ``_write_input_positions`` — per-token 3D mRoPE positions.
  * ``_assemble_emb_and_frame_extends`` — vae→vit cond-image emb ordering.

Activate by pointing the LLM role's ``role_class`` at this class.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.cache_keys import (
    HISTORY_INPUT_POSITIONS_KEY,
    HISTORY_IMAGE_BLOCK_ID_KEY,
)
from omni_flow.utils.utils import hash_to_int

import json
import logging
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hunyuan-Image-3 chat-prompt helpers
# (originally lived in hunyuan_image3_understanding/entry.py; moved here so
#  both e2e/entry.py and understanding/entry.py can share them without a
#  cross-example import dependency)
# ---------------------------------------------------------------------------

# HunyuanImage3 ViT naflex always pads to ``max_num_patches`` patches
# (config.json: vit_processor.max_num_patches=1024). The ViT + projector
# pipeline therefore emits exactly this many image embeddings per image,
# regardless of source resolution or aspect ratio. Keep in sync with the
# config if upstream ever changes the default.
_HUNYUAN_IMAGE3_NUM_IMAGE_TOKENS = 1024
_HUNYUAN_IMAGE3_IMG_TOKEN = "<img>"
# ``<boi>`` / ``<eoi>`` wrap an image region per the Hunyuan tokenizer's
# cond_vit_image section layout (tokenization_hunyuan_image_3.py L1024-1051).
# Token ids: <boi>=128000, <eoi>=128001, <img>=128006.
_HUNYUAN_IMAGE3_BOI_TOKEN = "<boi>"
_HUNYUAN_IMAGE3_EOI_TOKEN = "<eoi>"
# ``<answer>`` (token 128025) primes the model into "answer mode" so it
# directly emits the answer instead of expanding into <think> reasoning.
_HUNYUAN_IMAGE3_ANSWER_OPEN = "<answer>"

# Hunyuan-Image-3.0-Instruct chat template — 严格按官方模板（见
# tokenization_hunyuan_image_3.py L517-530）。
_HUNYUAN_IMAGE3_UNIFIED_SYSTEM_PROMPT_EN = (
    "You are an advanced multimodal model whose core mission is to analyze "
    "user intent and generate high-quality text and images.\n\n"
    "#### Four Core Capabilities\n"
    "1.  **Text-to-Text (T2T):** Generate coherent text responses from text prompts.\n"
    "2.  **Text-to-Image (T2I):** Generate high-quality images from text prompts.\n"
    "3.  **Text & Image to Text (TI2T):** Generate accurate text responses based on a combination of images and text.\n"
    "4.  **Text & Image to Image (TI2I):** Generate modified images based on a reference image and editing instructions."
)


def _build_hunyuan_chat_prompt(input_request: Dict) -> Dict:
    """Format the user request as a Hunyuan-Image-3 chat prompt.

    Without an image:
        {system}\\n\\nUser: {message}\\n\\nAssistant: <answer>
    With an image:
        {system}\\n\\nUser: <boi><img>*1024<eoi>{message}\\n\\nAssistant: <answer>

    The ``<img>`` slots are where the LLM-side
    ``HunyuanImage3ARForCausalLM.forward`` substitutes the vision Role's
    ``image_embeds``. ``<boi>`` and ``<eoi>`` bracket the image region per
    the tokenizer's cond_vit_image layout — they're consumed by mRoPE position
    accounting (1-D position increment per marker, not part of the 2-D grid).

    Reads OpenAI-style ``messages`` from ``input_request`` and rewrites it as a
    single-message list whose ``content`` is the fully-formatted Hunyuan prompt
    string. Combined with ``raw_text: true`` this bypasses tokenizer.chat_template
    (HunyuanImage-3 ships none) and tokenizes the prompt verbatim.
    """
    if not isinstance(input_request, dict):
        return input_request

    messages = input_request.get("messages")
    if not isinstance(messages, list) or not messages:
        return input_request

    # Extract user text + image_url chunks. OpenAI vision schema: content can be
    # plain string (text-only) or list[{type:"text"|"image_url", ...}].
    # 我们要把 image_url chunks 保留在 messages 里（preprocess 通过
    # _process_messages_via_sglang 从中提取 image_data），而文本部分自己拼成
    # hunyuan native chat 模板，配合 raw_text=true 跳过 chat_template。
    user_text_parts: List[str] = []
    image_chunks: List[Dict] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            user_text_parts.append(content)
        elif isinstance(content, list):
            for chunk in content:
                if not isinstance(chunk, dict):
                    continue
                ctype = chunk.get("type")
                if ctype == "text":
                    user_text_parts.append(chunk.get("text", ""))
                elif ctype == "image_url":
                    image_chunks.append(chunk)
    user_msg = "".join(user_text_parts)

    if image_chunks:
        # 一个 image -> 一段 <boi><img>*1024<eoi> placeholder run。preprocess 端
        # _split_prompt_ids_into_runs 期望 prompt 里的 <img> token run 数 == image_data
        # 元素数；现在我们 entry 端只支持 1 张图（vision Role 也只 forward 1 张），
        # 所以拼 1 段 placeholder run，对应 messages 里 1 个 image_url chunk。
        # 多图扩展时这里要按顺序拼 N 段。
        image_block = (
            _HUNYUAN_IMAGE3_BOI_TOKEN
            + (_HUNYUAN_IMAGE3_IMG_TOKEN * _HUNYUAN_IMAGE3_NUM_IMAGE_TOKENS)
            + _HUNYUAN_IMAGE3_EOI_TOKEN
        )
        user_section = f"{image_block}{user_msg}"
    else:
        user_section = user_msg

    if image_chunks:
        # 带图请求：保留 unified system prompt（覆盖了 TI2T 模式），
        # 直接复用 fluentllm 老版的写法。
        chat_prompt = (
            f"<|startoftext|>{_HUNYUAN_IMAGE3_UNIFIED_SYSTEM_PROMPT_EN}\n\n"
            f"User: {user_section}\n\n"
            f"Assistant:"
        )
    else:
        # 纯文本：不带 system prompt，最简结构
        chat_prompt = (
            f"<|startoftext|>User: {user_section}\n\n"
            f"Assistant:"
        )
    # messages 写法：raw_text=True 路径下，preprocess 的 _messages_to_prompt_ids
    # 只挑 ``content[].type == "text"`` 拼接 tokenize（见 preprocess.py:367），
    # image_url chunks 不会污染文本；但 _process_messages_via_sglang 仍会扫
    # messages 提取 image_url 进 image_data 列表（preprocess 用它和 prompt 里
    # 的 <img> placeholder run 数对齐校验）。所以必须把 image_chunks 保留在
    # content list 里，否则 preprocess 会报 "image placeholder run but image_data
    # exhausted"。同时顶层 image_url 字段保留，给 vision_role 直读用。
    new_content: List[Dict] = [{"type": "text", "text": chat_prompt}]
    new_content.extend(image_chunks)
    input_request["messages"] = [{"role": "user", "content": new_content}]
    input_request["raw_text"] = True

    if image_chunks:
        first = image_chunks[0]
        url_obj = first.get("image_url") or {}
        url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
        if url:
            input_request["image_url"] = url
    return input_request


class HunyuanImage3LlmBackend(SglangBackend):
    """SglangBackend specialised for the HunyuanImage-3 AR backbone."""

    # ── __init__-time RequestCache registration ──────────────────────────
    def _register_extra_request_cache_params(
        self, request_cache_config, request_cache_add_default_params,
        *, dtype, hidden_size: int, emit_recompute_frame: bool,
    ) -> None:
        # ``history_input_positions`` (optional): 3 int32 per token =
        # (t, h, w) mRoPE positions. text / audio tokens get the trivial
        # 1-D layout (t = h = w = global token index); image regions get
        # the 2-D grid coords centered inside the region. prefix_matching
        # builds the final ints at write time so the model's forward path
        # treats positions as a read-only side channel.
        self.history_input_positions_key = HISTORY_INPUT_POSITIONS_KEY
        if emit_recompute_frame:
            request_cache_add_default_params(
                self.history_input_positions_key, "int32", 3,
            )
        # ``history_image_block_id`` (optional): 1 int32 per token. -1 for
        # text / audio / decode tokens; cond-image-region tokens (vae + vit)
        # share a non-negative block id so the triton extend backend can
        # promote intra-block attention to full (官方 ``joint_full``) while
        # keeping causal elsewhere. Written in ``_write_input_positions``
        # alongside the mRoPE positions, on the same prefix_matching page.
        self.history_image_block_id_key = HISTORY_IMAGE_BLOCK_ID_KEY
        if emit_recompute_frame:
            request_cache_add_default_params(
                self.history_image_block_id_key, "int32", 1,
            )

    # ── post-Engine setup ────────────────────────────────────────────────
    def _post_engine_init(self) -> None:
        # HunyuanImage-3 detection: when the loaded model class is the
        # HunyuanImage-3 AR backbone, ``_messages_to_prompt_ids`` opts into
        # the chat-template gen_image dispatch (driven by the request's
        # ``input_extra_infos.mode`` field).
        archs = self.model_config.get("omni_architectures") \
            or self.model_config.get("architectures") or []
        if isinstance(archs, str):
            archs = [archs]
        archs_str = ",".join(str(a) for a in archs)
        self._is_hunyuan_image3 = "HunyuanImage3" in archs_str
        # Lazy tokenizer / image_processor — only loaded on the first
        # gen_image request.
        self._hyi3_tokenizer = None
        self._hyi3_image_processor = None
        self._hyi3_model_path = str(getattr(self.server_args, "model_path", "") or "")

    def _ensure_hunyuan_chat_helpers(self):
        """Lazy-load Hunyuan tokenizer + image_processor on first
        gen_image request. Returns (tokenizer, image_processor)."""
        if self._hyi3_tokenizer is not None:
            return self._hyi3_tokenizer, self._hyi3_image_processor
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
            load_hunyuan_tokenizer, load_hunyuan_processor,
        )
        path = self._hyi3_model_path
        if not path:
            raise RuntimeError(
                "[HunyuanImage3LlmBackend] gen_image mode needs a model_path "
                "on server_args; got empty"
            )
        self._hyi3_tokenizer = load_hunyuan_tokenizer(path)
        self._hyi3_image_processor = load_hunyuan_processor(path)
        return self._hyi3_tokenizer, self._hyi3_image_processor

    # ── PreprocessMixin: sampling param canonicalization ─────────────────
    def _canonicalize_sampling_params(self, request: Dict[str, Any]) -> None:
        """For ``mode="gen_image"`` requests, snap
        ``diffusion_params['height']`` / ``['width']`` onto
        ``vae_reso_group`` and stamp the derived ``token_height`` /
        ``token_width`` into the same dict. No-op otherwise.

        Diffusion scalars live in ``diffusion_params`` (disjoint from the
        text ``sampling_params``); this stamps the snapped sizes that
        ``diffusion.generate_image`` reads back from that bag."""
        if not getattr(self, "_is_hunyuan_image3", False):
            return
        if not isinstance(request, dict):
            return
        ies = request.get("input_extra_infos") or {}
        if not isinstance(ies, dict):
            return
        if str(ies.get("mode") or "gen_text") != "gen_image":
            return
        dp = request.setdefault("diffusion_params", {})
        if not isinstance(dp, dict):
            dp = {}
            request["diffusion_params"] = dp
        height = int(dp.get("height") or ies.get("height") or 1024)
        width = int(dp.get("width") or ies.get("width") or 1024)
        try:
            _, ip = self._ensure_hunyuan_chat_helpers()
        except Exception as e:
            logger.warning(
                "[HunyuanImage3LlmBackend] _canonicalize_sampling_params: "
                "ensure_hunyuan_chat_helpers failed: %s; leaving "
                "diffusion_params untouched", e,
            )
            return
        gen_info = ip.build_gen_image_info(
            (height, width),
            add_guidance_token=False,
            add_timestep_r_token=False,
        )
        dp["height"] = int(gen_info.image_height)
        dp["width"] = int(gen_info.image_width)
        dp["token_height"] = int(gen_info.token_height)
        dp["token_width"] = int(gen_info.token_width)
        logger.info(
            f"[HunyuanImage3LlmBackend] canonicalized gen_image diffusion_params: "
            f"({height}x{width}) → ({dp['height']}x{dp['width']}, "
            f"token_grid={dp['token_height']}x{dp['token_width']})"
        )

    # ── PreprocessMixin: tokenization ────────────────────────────────────
    @staticmethod
    def _segments_with_url_payloads(
        segments: List[Dict[str, Any]], urls: List[str],
    ) -> List[Dict[str, Any]]:
        """Attach the source image url to each cond_vae/cond_vit segment.

        Joint ``vae_vit`` mode emits a vae span then a vit span for one
        image; both map to the same url. The first cond span (vae, or vit
        when vae-only is absent) advances the per-image url cursor.
        """
        url_iter = iter(urls)
        seen_url_for_cond_idx: Dict[int, str] = {}
        cond_idx = -1
        out: List[Dict[str, Any]] = []
        for seg in segments:
            kind = seg["kind"]
            payload = None
            if kind == "cond_joint_image":
                # One joint segment == one cond image == one url.
                cond_idx += 1
                try:
                    seen_url_for_cond_idx[cond_idx] = next(url_iter)
                except StopIteration:
                    seen_url_for_cond_idx[cond_idx] = None
                payload = seen_url_for_cond_idx.get(cond_idx)
            elif kind in ("cond_vae_image", "cond_vit_image"):
                if kind == "cond_vae_image" or (
                    kind == "cond_vit_image" and cond_idx == -1
                ):
                    cond_idx += 1
                    try:
                        seen_url_for_cond_idx[cond_idx] = next(url_iter)
                    except StopIteration:
                        seen_url_for_cond_idx[cond_idx] = None
                payload = seen_url_for_cond_idx.get(cond_idx)
            out.append({**seg, "payload": payload})
        return out

    def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        """gen_image / gen_text(+cond image) dispatch.

        For ``mode="gen_image"`` uses the Hunyuan chat-template with cond
        image stubs (t2i / ti2i). For ``mode="gen_text"`` with cond images
        it routes to ``tokenize_for_understand`` (TI2T, vae+vit joint) or
        ``tokenize_for_cot_ar`` (auto-path CoT). Falls back to the mixin
        default otherwise.

        IMPORTANT: cond image urls are read from the **original**
        ``request["messages"]`` (which still carries the ``image_url``
        chunks), NOT the ``messages`` arg — by the time parse_request hands
        us ``messages`` here, sglang's ``_process_messages_via_sglang`` has
        already stripped each ``image_url`` chunk into a bare
        ``{"type": "image"}`` placeholder, so its url (and thus the cond
        image meta + segment payloads) would be lost.
        """
        extras = (request or {}).get("input_extra_infos") or {}
        dp = (request or {}).get("diffusion_params") or {}
        mode = str(extras.get("mode") or "gen_text")
        bot_task_raw = str(extras.get("bot_task") or "")
        is_hyi3 = bool(getattr(self, "_is_hunyuan_image3", False))
        # Original messages retain image_url chunks; the ``messages`` arg has
        # been stripped to {"type":"image"} placeholders by sglang.
        orig_messages = (request or {}).get("messages") or messages
        has_cond_image = False
        if is_hyi3:
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                _extract_cond_image_urls as _hyi3_extract_cond_urls,
            )
            has_cond_image = bool(_hyi3_extract_cond_urls(orig_messages))
        if (
            is_hyi3
            and mode == "gen_text"
            and bot_task_raw in ("think", "recaption", "think_recaption")
        ):
            # auto-path AR (chain-of-thought) stage: build a gen_text prompt
            # ending in the assistant <think>/<recaption> prefix so the model
            # AR-generates think→recaption→ratio. The model ``sample`` stage
            # state machine drives the transitions and ``trigger_token_map``
            # aborts on the ratio token. The real gen_image (DiT) prompt is
            # rebuilt at the entry layer (``_dispatch_auto_split``) from the
            # extracted cot_text + resolved ratio size, then re-prefilled in
            # the auto_dit graph under a separate ``-dit`` session.
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                tokenize_for_cot_ar,
                _extract_cond_image_urls,
            )
            tk, ip = self._ensure_hunyuan_chat_helpers()
            cfg_factor = int(extras.get("cfg_factor") or 1)
            system_prompt = extras.get("system_prompt") or None
            cond_image_type = extras.get("cond_image_type") or None
            rows, cond_meta, segments = tokenize_for_cot_ar(
                tokenizer=tk,
                image_processor=ip,
                messages=orig_messages,
                bot_task=bot_task_raw,
                cfg_factor=cfg_factor,
                system_prompt=system_prompt,
                cond_image_type=cond_image_type,
            )
            logger.info(
                f"[HunyuanImage3LlmBackend] cot_ar tokenize: bot_task={bot_task_raw} "
                f"cfg_factor={cfg_factor} rows[0]_len={len(rows[0]) if rows else 0} "
                f"cond_imgs={len(cond_meta)} segments={[s['kind'] for s in segments]}"
            )

            urls = _extract_cond_image_urls(orig_messages)
            seg_with_payload = self._segments_with_url_payloads(segments, urls)

            if request is not None:
                request["_omni_flow_runs_segments"] = seg_with_payload
                if cfg_factor >= 2 and len(rows) >= 2:
                    request["_omni_flow_uncond_ids"] = list(rows[1])
                # Build the gen_image re-tokenize context and surface it as a
                # frame-0 graph field (``gen_rebuild_ctx``, see
                # _frame0_extra_fields) — NOT a per-session backend stash. It
                # rides parse_request → generate (decode group) as a declared
                # graph INPUT; generate's ``_on_trigger_token`` hook reads it
                # from its own input_params at the ratio-token frame and rebuilds
                # the DiT prompt inline, so the dataflow is fully declared in
                # graph_auto.py and the downstream consumers stay single-producer.
                # The DiT prompt it rebuilds uses ``bot_task="image"`` (CoT is
                # done by then); ``cot_bot_task`` records the original task so it
                # knows whether to extract a think or recaption span from the AR
                # output tokens. ``diffusion_params`` is NOT bundled here — it is
                # already its own top-level graph field (parse_request emits it
                # separately; wired into generate's decode group), so the hook
                # reads it from ``input_params["diffusion_params"]`` directly.
                request["_omni_flow_gen_rebuild_ctx"] = {
                    "messages": orig_messages,
                    "bot_task": "image",
                    "cot_bot_task": bot_task_raw,
                    "cfg_factor": int(cfg_factor),
                    "system_prompt": system_prompt,
                    "cond_image_type": cond_image_type,
                }
            return list(rows[0]) if rows else []

        if (
            getattr(self, "_is_hunyuan_image3", False)
            and mode == "gen_text"
            and has_cond_image
        ):
            # TI2T (understand) path with cond image(s): tokenize the prompt
            # with BOTH a cond_vae and a cond_vit span per image (joint
            # vae_vit), aligning the understand path to the official
            # cond_image_type="vae_vit" contract. Previously this fell through
            # to the raw-text mixin default which only carried a single ViT
            # placeholder run → the VAE half of each cond image was dropped and
            # image understanding degraded.
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                tokenize_for_understand,
                _extract_cond_image_urls,
            )
            tk, ip = self._ensure_hunyuan_chat_helpers()
            cfg_factor = int(extras.get("cfg_factor") or 1)
            system_prompt = extras.get("system_prompt") or None
            cond_image_type = extras.get("cond_image_type") or None
            rows, cond_meta, segments = tokenize_for_understand(
                tokenizer=tk,
                image_processor=ip,
                messages=orig_messages,
                cfg_factor=cfg_factor,
                system_prompt=system_prompt,
                cond_image_type=cond_image_type,
            )
            logger.info(
                f"[HunyuanImage3LlmBackend] gen_text tokenize: "
                f"cfg_factor={cfg_factor} rows[0]_len={len(rows[0]) if rows else 0} "
                f"cond_imgs={len(cond_meta)} "
                f"segments={[s['kind'] for s in segments]}"
            )
            urls = _extract_cond_image_urls(orig_messages)
            seg_with_payload = self._segments_with_url_payloads(segments, urls)
            if request is not None:
                request["_omni_flow_runs_segments"] = seg_with_payload
            return list(rows[0]) if rows else []

        if getattr(self, "_is_hunyuan_image3", False) and mode == "gen_image":
            from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                tokenize_for_gen_image,
                _extract_cond_image_urls,
            )
            tk, ip = self._ensure_hunyuan_chat_helpers()
            height = int(dp.get("height") or extras.get("height") or 1024)
            width = int(dp.get("width") or extras.get("width") or 1024)
            bot_task = str(extras.get("bot_task") or "image")
            cfg_factor = int(extras.get("cfg_factor") or 1)
            system_prompt = extras.get("system_prompt") or None
            cond_image_type = extras.get("cond_image_type") or None
            # ``cot_text``: present on the split auto_dit path — entry runs the
            # AR/CoT phase (auto_llm graph) first, extracts the think/recaption
            # span itself, and threads it here so the DiT prompt conditions on
            # the rewritten caption (HF generate_image cot_text parity). Plain
            # task=generate leaves it absent → unchanged behavior.
            cot_text = extras.get("cot_text") or None
            rows, gen_image_info, cond_meta, segments = tokenize_for_gen_image(
                tokenizer=tk,
                image_processor=ip,
                messages=orig_messages,
                height=height, width=width,
                bot_task=bot_task,
                cfg_factor=cfg_factor,
                system_prompt=system_prompt,
                cond_image_type=cond_image_type,
                cot_text=cot_text,
            )
            logger.info(
                f"[HunyuanImage3LlmBackend] gen_image tokenize: cfg_factor={cfg_factor} "
                f"rows[0]_len={len(rows[0]) if rows else 0} "
                f"cond_imgs={len(cond_meta)} "
                f"snapped_h={int(gen_image_info.image_height)} "
                f"snapped_w={int(gen_image_info.image_width)} "
                f"token_h={int(gen_image_info.token_height)} "
                f"token_w={int(gen_image_info.token_width)} "
                f"segments={[s['kind'] for s in segments]}"
            )

            # Map each cond_vae_image / cond_vit_image segment to its source
            # url (joint mode emits vae then vit adjacently for one image).
            # Read from orig_messages: ``messages`` has been stripped of
            # image_url by sglang (see _messages_to_prompt_ids docstring).
            urls = _extract_cond_image_urls(orig_messages)
            seg_with_payload = self._segments_with_url_payloads(segments, urls)

            if request is not None:
                request["_omni_flow_runs_segments"] = seg_with_payload
                request["_omni_flow_gen_trailing_len"] = (
                    int(gen_image_info.token_height) * int(gen_image_info.token_width)
                )
                if cfg_factor >= 2 and len(rows) >= 2:
                    request["_omni_flow_uncond_ids"] = list(rows[1])
            return list(rows[0]) if rows else []

        return super()._messages_to_prompt_ids(
            messages, tokenizer, raw_text=raw_text, request=request,
        )

    # ── interface: 第二段 embedding lookup 的别名节点 ─────────────────────
    async def get_embedding_full(self, meta, input_params):
        """``get_embedding`` 的别名，仅为在 auto 图里给「ratio 解析后整段 prompt
        的 embedding lookup」一个**独立 NodeKey**（``llm.interface.get_embedding_full``）。

        auto 图需要在两个拓扑点各做一次 embedding lookup：parse_request 之后的
        per-frame ``text_emb``（喂 prefix_matching），以及 generate 在 ratio 帧
        重建出 ``full_text_ids2`` 之后的整段 ``full_text_emb2``（喂 diffusion）。
        若两处都用 ``get_embedding``，会塌缩成同一节点、后者的输入组覆盖前者，
        导致 ``text_ids→get_embedding`` 边丢失、prefix_matching 永远等不到
        text_emb、整图在 parse_request 后 drain。用别名拆成两个节点即可消除塌缩。
        逻辑与基类 ``embedding_lookup`` 完全一致。

        注：这两个别名节点不经 DynamicBatching 的 ``_wrap_batched_forward``
        包装器，所以没有框架统一构建的 ``batch_rid``。单请求直传 ``meta.rid``
        作 batch_rid：引擎据此把聚合输出块直接登记在该请求的 gc_rid 下，正好
        是框架收尾时 ``release_tmp_cache`` 释放的那个 rid，无需额外 reassign。
        """
        results = await super().embedding_lookup(
            {meta.rid: (meta, input_params)}, meta.rid
        )
        out = results.get(meta.rid)
        if out is not None:
            yield out

    async def get_embedding_sep(self, meta, input_params):
        """Embedding lookup for a cond image's **mid text** (the
        ``<joint_img_sep>`` + any vit meta tokens between the vae and vit
        regions of a ``cond_joint_image`` frame).

        Identical lookup to ``get_embedding`` but (a) a distinct NodeKey so
        it doesn't collapse with the head/tail ``get_embedding(text_ids)``
        node, and (b) emits the result under ``sep_emb`` so the joint
        ``prefix_matching`` group consumes it without colliding with the
        text frames' ``text_emb`` edge. The AR backbone consumes
        ``history_input_embs`` wholesale, so the sep row MUST be embedded
        and written like any other text token.
        """
        results = await super().embedding_lookup(
            {meta.rid: (meta, input_params)}, meta.rid
        )
        out = results.get(meta.rid)
        if out is not None:
            sep = {"sep_emb": out["text_emb"]}
            if "input_ids" in out:
                sep["input_ids"] = out["input_ids"]
            yield sep

    # ── trigger hook: auto-path ratio → gen size resolution (inline) ─────
    @staticmethod
    def _is_understand_request(input_params: Dict[str, Any]) -> bool:
        """True for a TI2T / pure-text understand decode frame.

        ``input_extra_infos`` rides the decode group as a JSON string (see
        ``generate``; same source as ``sampling_params``). Understand requests
        carry ``mode=="gen_text"`` with NO gen-image ``bot_task`` — the auto /
        CoT image path is the only caller that injects
        ``bot_task in {think, recaption, think_recaption, image, img_ratio}``
        (entry.py ``_build_understand_input_request`` only sets bot_task for the
        auto path). Used to skip the ratio-token trigger hijack on this path.
        """
        raw = input_params.get("input_extra_infos")
        if isinstance(raw, str):
            try:
                extras = json.loads(raw) or {}
            except Exception:
                return False
        elif isinstance(raw, dict):
            extras = raw
        else:
            return False
        if str(extras.get("mode") or "gen_text") != "gen_text":
            return False
        bot_task = str(extras.get("bot_task") or "").strip()
        return bot_task in ("", "auto")

    def _on_trigger_token(self, tok_id, output_dict, input_params, full_output_tokens):
        """auto 路径：LLM AR 在 generate 的 decode loop 内采到 ratio token 时，
        把扩散生成尺寸从 entry 烘焙的默认值改成模型预测的 ratio 尺寸——直接在
        generate 的 trigger 帧内联完成（取代独立的 resolve_ratio_size 节点）。

        基类默认行为只做 ``trigger_token_map`` 查表 + 挂 ``to_diffusion``；这里
        额外在同一**单生产者帧**上挂 ``full_text_ids2`` / ``diffusion_params2`` /
        ``full_text_uncond_ids2``，供下游 ``get_embedding_full`` / ``generate_image``
        当声明的 graph 边消费（三者同源 generate 这一帧，故 direct node，不成桶、
        不 tombstone）。

        TI2T（understand）守卫：``trigger_token_map`` 是 backend 实例级、全
        session 共享的配置（config.yaml 的 llm 块），为 graph_auto 生图链路而设。
        understand 请求复用同一 backend 实例会**继承**这份 map——graph_understand
        的 generate 调用不声明 ``to_diffusion`` 边并不能让它失效。若不守卫，模型在
        理解路径吐出 ratio token（generate 想"理解后顺手生图"）时会命中 map →
        被劫持去重建 DiT prompt、硬停 AR 解码 → 文本输出全空。理解请求的
        ``input_extra_infos`` 是 ``mode=="gen_text"`` 且**不带生图 bot_task``
        （think/recaption/image/img_ratio 只在 auto/CoT 生图路径注入），据此早退
        不劫持，让模型继续 AR 出理解文本到 EOS。
        """
        if self._is_understand_request(input_params):
            return None
        field = self._trigger_token_map.get(tok_id)
        if field is None:
            return None
        output_dict[field] = tok_id  # to_diffusion = ratio token id
        try:
            self._attach_gen_image_prompt(
                tok_id, output_dict, input_params, full_output_tokens,
            )
        except Exception as e:
            logger.exception(
                "[HunyuanImage3LlmBackend._on_trigger_token] gen-image prompt "
                "rebuild failed: %s", e,
            )
        return field

    def _attach_gen_image_prompt(
        self, tok_id, output_dict, input_params, full_output_tokens,
    ):
        """[原 resolve_ratio_size body] ratio token → (h,w) via vae_reso_group →
        用 ``gen_rebuild_ctx``（generate 的声明输入 graph 边：parse_request frame-0
        产出、随 decode 组流入）在新尺寸重跑 ``tokenize_for_gen_image`` → 产出新
        ``full_text_ids2``（+ CFG uncond ``full_text_uncond_ids2``）与更新过
        height/width/token_height/token_width 的 ``diffusion_params2``，全部写进
        ``output_dict``（generate loop 随后统一 ``wrap_output_for_return``）。
        """
        def _as_dict(v):
            if isinstance(v, str):
                try:
                    return json.loads(v) or {}
                except Exception:
                    return {}
            return dict(v) if isinstance(v, dict) else {}

        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
            resolve_image_size_from_ratio_token,
            tokenize_for_gen_image,
        )

        ratio_tok = int(tok_id)
        tk, ip = self._ensure_hunyuan_chat_helpers()

        # ``gen_rebuild_ctx`` 与 ``diffusion_params`` 都是 generate 的**独立**声明输入
        # （plain JSON 串，与 sampling_params / input_extra_infos 同源 decode 组）。
        # diffusion_params 已是单独字段，不再嵌套进 gen_rebuild_ctx；这里 copy 一份
        # 以免下面的 height/width 改写污染源 dict。它携带 num_inference_steps /
        # guidance_scale / seed / cfg_distilled 给 DiT stage。
        ctx = _as_dict(input_params.get("gen_rebuild_ctx"))
        diffusion_params = _as_dict(input_params.get("diffusion_params"))

        hw = resolve_image_size_from_ratio_token(tk, ip, ratio_tok)
        if hw is None:
            h = int(diffusion_params.get("height") or 1024)
            w = int(diffusion_params.get("width") or 1024)
        else:
            h, w = hw

        messages = ctx.get("messages") or []
        bot_task = ctx.get("bot_task") or "image"
        cot_bot_task = ctx.get("cot_bot_task") or ""
        system_prompt = ctx.get("system_prompt")
        cfg_factor = int(ctx.get("cfg_factor") or 1)
        cond_image_type = ctx.get("cond_image_type")

        # HF parity: inject the AR-generated think/recaption text as an assistant
        # CoT message so the DiT conditions on the rewritten caption.
        # ``full_output_tokens`` 是 generate 逐 token 累积的整条链（think→…→
        # recaption→…→ratio），trigger 帧已含整链（per-frame output_tokens 只带
        # 单 token，无法重建 CoT）。
        cot_text = self._extract_cot_text(tk, full_output_tokens, cot_bot_task)

        rows, gen_info, _cond_meta, _segments = tokenize_for_gen_image(
            tokenizer=tk, image_processor=ip, messages=messages,
            height=h, width=w, bot_task=bot_task, cfg_factor=cfg_factor,
            system_prompt=system_prompt, cond_image_type=cond_image_type,
            cot_text=cot_text,
        )

        diffusion_params["height"] = int(gen_info.image_height)
        diffusion_params["width"] = int(gen_info.image_width)
        diffusion_params["token_height"] = int(gen_info.token_height)
        diffusion_params["token_width"] = int(gen_info.token_width)

        # plain 值写进 output_dict；generate loop 随后统一 wrap_output_for_return。
        output_dict["full_text_ids2"] = list(rows[0]) if rows else []
        output_dict["diffusion_params2"] = json.dumps(diffusion_params)
        if cfg_factor >= 2 and len(rows) >= 2:
            output_dict["full_text_uncond_ids2"] = list(rows[1])

        logger.info(
            "[HunyuanImage3LlmBackend._attach_gen_image_prompt] "
            "ratio_token=%d → (h=%d,w=%d) snapped=(%dx%d) token_grid=%dx%d "
            "cfg_factor=%d ids_len=%d uncond=%s cot_chars=%d",
            ratio_tok, h, w,
            diffusion_params["height"], diffusion_params["width"],
            diffusion_params["token_height"], diffusion_params["token_width"],
            cfg_factor, len(output_dict["full_text_ids2"]),
            "full_text_uncond_ids2" in output_dict, len(cot_text or ""),
        )

    def _extract_cot_text(
        self, tokenizer, output_tokens: Any, cot_bot_task: str,
    ) -> Optional[str]:
        """Extract the AR-generated think/recaption span and format it as a
        CoT string for assistant-message injection. Returns ``None`` (no
        injection) when the span can't be recovered, so the diffusion path
        degrades to the plain user prompt rather than failing.
        """
        if not cot_bot_task:
            return None
        # Normalize output_tokens (tensor / nested list / list) → flat ints.
        toks = output_tokens
        if isinstance(toks, torch.Tensor):
            toks = toks.flatten().tolist()
        elif isinstance(toks, (list, tuple)):
            flat: List[int] = []
            for t in toks:
                if isinstance(t, torch.Tensor):
                    flat.extend(int(x) for x in t.flatten().tolist())
                elif isinstance(t, (list, tuple)):
                    flat.extend(int(x) for x in t)
                else:
                    flat.append(int(t))
            toks = flat
        else:
            return None
        if not toks:
            return None

        first_bot_task = cot_bot_task.split("_")[0]
        if "recaption" in cot_bot_task:
            end_id = getattr(tokenizer, "end_of_recaption_token_id", None)
        else:
            end_id = getattr(tokenizer, "end_of_think_token_id", None)
        prefix = (
            getattr(tokenizer, "think_token", "")
            if first_bot_task == "think"
            else getattr(tokenizer, "recaption_token", "")
        )
        # Slice up to and including the first CoT end token (HF L3347-3352).
        cot_ids = toks
        if end_id is not None and end_id in toks:
            cot_ids = toks[: toks.index(int(end_id)) + 1]
        try:
            body = tokenizer.decode(cot_ids)
        except Exception as e:
            logger.warning(
                "[HunyuanImage3LlmBackend._extract_cot_text] decode failed "
                "(cot_bot_task=%s, err=%s); skipping injection", cot_bot_task, e,
            )
            return None
        if not body:
            return None
        return f"{prefix}{body}"

    # ── PreprocessMixin: segment override + frame-0 side channels ────────
    def _resolve_runs_segments(
        self, req_obj: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        return req_obj.get("_omni_flow_runs_segments")

    # ── PreprocessMixin: HunyuanImage-3 modality frame fields ────────────
    # ``cond_joint_image`` (vae + mid-text + vit in one span) is the only
    # composite frame; its assembly can't be expressed by the generic
    # single-placeholder machinery, so it goes through
    # ``_assemble_composite_frame``.
    _COMPOSITE_MODALITIES = {"cond_joint_image"}

    def _emit_modality_payload_fields(
        self, *, ret: Dict[str, Any], modality: str, payload: Any,
    ) -> None:
        """Map HunyuanImage-3's segment-driven cond image spans to their
        encoder fields, then defer to the base for generic image/video/audio.

        ``cond_vae_image`` / ``cond_vit_image`` are emitted by
        ``_resolve_runs_segments`` (same ``<img>`` token id, distinct
        semantics). vae → decoder.encode, vit → vision.encode; they share the
        source url but ride independent frames so each encoder sees its own
        per-frame fan-out.
        """
        if modality == "cond_vae_image":
            ret["vae_image"] = payload
        elif modality == "cond_vit_image":
            ret["vit_image"] = payload
        else:
            super()._emit_modality_payload_fields(
                ret=ret, modality=modality, payload=payload,
            )

    def _assemble_composite_frame(
        self, *, ret: Dict[str, Any], modality: str, run_start: int,
        run_token_ids: List[int], payload: Any,
    ) -> Any:
        """Assemble the ``cond_joint_image`` frame: one cond image as a SINGLE
        frame carrying vae region + mid text (``<joint_img_sep>`` + any vit
        meta) + vit region.

        ``vae_image`` / ``vit_image`` fan out to decoder.encode / vision.encode
        (diamond — both share this frame's activation, so prefix_matching joins
        their outputs in one invocation → one prefill → ``joint_full``
        vae↔vit). The mid text rides as ``joint_sep_ids`` (embedded via
        get_embedding so its rows land in history_input_embs like any other
        text); ``joint_layout`` carries the per-region 2D-mRoPE grids for the
        joint page writer. ``payload`` is the dict built by
        ``_split_prompt_ids_into_runs`` (url + intra-span layout).
        """
        if modality != "cond_joint_image":
            return super()._assemble_composite_frame(
                ret=ret, modality=modality, run_start=run_start,
                run_token_ids=run_token_ids, payload=payload,
            )
        if not isinstance(payload, dict):
            raise ValueError(
                "cond_joint_image run requires a dict payload "
                f"(url + layout); got {type(payload)!r}"
            )
        if not run_token_ids:
            raise ValueError("cond_joint_image run produced empty run_token_ids")
        url = payload.get("url")
        vae_end = int(payload["vae_end"])
        vit_start = int(payload["vit_start"])
        # run_start == vae_start (joint span starts at the vae region).
        rel_vae_end = vae_end - run_start
        rel_vit_start = vit_start - run_start
        mid_ids = [int(t) for t in run_token_ids[rel_vae_end:rel_vit_start]]
        img_pad_id = int(run_token_ids[0])  # vae & vit share the <img> id
        run_hash = hash_to_int(str(url), "uint64")
        ret["pad_token_id"] = img_pad_id
        ret["hash_id"] = run_hash
        ret["vae_image"] = url
        ret["vit_image"] = url
        ret["joint_sep_ids"] = mid_ids
        ret["joint_layout"] = json.dumps({
            "vae_token_h": int(payload["vae_token_h"]),
            "vae_token_w": int(payload["vae_token_w"]),
            "vit_token_h": int(payload["vit_token_h"]),
            "vit_token_w": int(payload["vit_token_w"]),
            "mid_len": len(mid_ids),
        })
        return run_hash

    def _frame0_extra_fields(
        self, *, req_obj: Dict[str, Any],
        runs: List[Tuple[str, int, int, Any]],
        session_id: str, req_id: str,
    ) -> Dict[str, Any]:
        # cond image 数量标量 vit_count / vae_count——给下游 activate_by_count
        # 当 int 阈值用。``image`` 也算 ViT 类输入。
        vit_count = sum(
            1 for r in runs
            if r[0] in ("cond_vit_image", "image", "cond_joint_image")
        )
        vae_count = sum(
            1 for r in runs if r[0] in ("cond_vae_image", "cond_joint_image")
        )
        logger.info(
            f"[HunyuanImage3LlmBackend.count_meta] session={session_id} rid={req_id} "
            f"vit_count={vit_count} vae_count={vae_count}"
        )
        out: Dict[str, Any] = {
            "vit_count": int(vit_count),
            "vae_count": int(vae_count),
        }
        # CFG=2 uncond row → 正式 prompt_uncond_input_ids 字段，与 full_text_ids
        # 平级，graph 端各自 lookup embedding 后送 diffusion 拼 [cond, uncond]。
        uncond_ids = req_obj.get("_omni_flow_uncond_ids")
        if isinstance(uncond_ids, (list, tuple)) and len(uncond_ids) > 0:
            out["prompt_uncond_input_ids"] = list(uncond_ids)
        return out

    # ── PreprocessMixin: per-token 3D mRoPE positions ────────────────────
    @staticmethod
    def _build_2d_mrope_positions(
        prefix_len: int, length: int,
        spatial: Optional[Tuple[int, int]], is_text: bool,
    ) -> "torch.Tensor":
        """Per-token mRoPE positions ``(t, h, w)`` as a plain ``(length, 3)``
        int32 CPU tensor — vectorized (no per-token Python loop). Mirrors HF
        ``build_2d_rope`` (modeling_hunyuan_image_3.py:403):

          * text / audio / non-image: 1-D layout ``t = h = w = prefix_len + i``.
          * image region (``spatial = (h_grid, w_grid)``): 2-D layout
              t = prefix_len                               (region anchor)
              h = prefix_len + (n_grid - h_grid)//2 + row
              w = prefix_len + (n_grid - w_grid)//2 + col
            tokens past ``n_grid`` (defensive; normally length == n_grid)
            fall back to the 1-D layout.

        Shared by ``_write_input_positions`` (single vae/vit frame, gen_image
        path) and ``_write_joint_frame`` (understand joint frame). The
        ``//2`` integer beta is equivalent to the older ``/2.0`` float beta:
        ``int(beta_float + int_row) == (beta_float // 1) + int_row``.
        """
        if (not is_text) and spatial and int(spatial[0]) > 0 and int(spatial[1]) > 0:
            h_grid, w_grid = int(spatial[0]), int(spatial[1])
            n_grid = h_grid * w_grid
            t = torch.full((length,), int(prefix_len), dtype=torch.int32)
            h = torch.empty(length, dtype=torch.int32)
            w = torch.empty(length, dtype=torch.int32)
            beta_y = int(prefix_len + (n_grid - h_grid) // 2)
            beta_x = int(prefix_len + (n_grid - w_grid) // 2)
            g = min(length, n_grid)
            gi = torch.arange(g, dtype=torch.int32)
            h[:g] = beta_y + (gi // w_grid)
            w[:g] = beta_x + (gi % w_grid)
            if g < length:  # defensive (length == n_grid for vae/vit)
                tail = torch.arange(
                    prefix_len + n_grid, prefix_len + n_grid + (length - g),
                    dtype=torch.int32,
                )
                t[g:] = tail
                h[g:] = tail
                w[g:] = tail
            return torch.stack([t, h, w], dim=1)
        gpos = torch.arange(
            int(prefix_len), int(prefix_len) + length, dtype=torch.int32,
        )
        return torch.stack([gpos, gpos, gpos], dim=1)

    def _write_input_positions(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool,
        spatial_shape: Optional[Tuple[int, int]],
        block_id: int = -1,
    ) -> Optional[Dict[str, Any]]:
        """Per-token mRoPE positions ``(t, h, w)`` int32×3. Text / audio
        frames get the trivial 1-D layout ``t = h = w = prefix_len + i``.
        Image-region frames get the HunyuanImage-3 2-D mRoPE layout:
          t = prefix_len  (region anchor — constant across the region)
          h = prefix_len + (n_grid - h_grid) / 2 + row
          w = prefix_len + (n_grid - w_grid) / 2 + col
        Mirrors HF ``build_2d_rope`` (modeling_hunyuan_image_3.py:403)."""
        pos_key = getattr(self, "history_input_positions_key", None)
        if not pos_key or not getattr(self, "_emit_recompute_frame", True):
            return None
        positions = self.memory_manager.create_output(
            "mock_input_positions", req_id=req_id, session_id=session_id,
            shape=(extend_len, 3), dtype=torch.int32, device="cpu",
        )
        positions.copy_(self._build_2d_mrope_positions(
            prefix_len, extend_len, spatial_shape, is_text,
        ))
        update = {pos_key: positions}

        # ``history_image_block_id``: per-frame attention-block tag supplied
        # by ``_assemble_emb_and_frame_extends`` (a cond image's vae frame
        # and vit frame share one non-negative id; text / audio / decode
        # frames are -1). Written per token so the triton extend backend can
        # build a custom_mask that makes each image's vae+vit emb tokens
        # jointly bidirectional (官方 ``joint_full``) and keeps distinct cond
        # images separate, while everything else stays causal.
        block_key = getattr(self, "history_image_block_id_key", None)
        if block_key:
            block_ids = self.memory_manager.create_output(
                "mock_image_block_id", req_id=req_id, session_id=session_id,
                shape=(extend_len, 1), dtype=torch.int32, device="cpu",
            )
            block_ids[:] = int(block_id) if not is_text else -1
            update[block_key] = block_ids
        return update

    # ── PreprocessMixin: joint cond-image (vae_vit) page writer ───────────
    def _write_joint_frame(
        self, *, session_id: str, req_id: str,
        input_params: Dict[str, Any], base_offset: int,
    ) -> int:
        """Write one ``cond_joint_image`` frame as 3 ordered contiguous
        pages — vae → mid-text(sep) → vit — in this single invocation, so
        ``generate`` prefills them in ONE extend-batch and the triton
        ``joint_full`` custom_mask makes this image's vae↔vit bidirectional.

        Each page's emb is the INPUT pool tensor written by reference (zero
        client-side copy); the small per-token aux axes (input_ids /
        hash_ids / mRoPE positions / block_id) are plain non-pool tensors
        that ``append_to_global_parameters`` serialises inline. We therefore
        never call ``create_output`` while the big emb inputs are still live
        — which is what previously made the pool hand back an overlapping
        slot and corrupt vae_emb. vae/vit pages get block_id=k (2-D mRoPE
        anchored at their own offset); the mid text gets block_id=-1 / 1-D
        positions, matching the official ``build_2d_rope`` layout.
        """
        def _resolve_emb(field):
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

        def _resolve_scalar(field):
            v = input_params.get(field)
            return v[0] if isinstance(v, list) and v else v

        def _resolve_spatial(field):
            v = input_params.get(field)
            if v is None:
                return None
            t = v[0] if isinstance(v, list) else v
            if isinstance(t, torch.Tensor) and t.numel() >= 2:
                hw = t.reshape(-1, 2)[0].tolist()
                return (int(hw[0]), int(hw[1]))
            return None

        layout_raw = _resolve_scalar("joint_layout")
        layout = json.loads(layout_raw) if isinstance(layout_raw, str) else (layout_raw or {})
        vae_shape = _resolve_spatial("vae_spatial_shapes") or (
            int(layout.get("vae_token_h", 0)), int(layout.get("vae_token_w", 0))
        )
        vit_shape = _resolve_spatial("vit_spatial_shapes") or (
            int(layout.get("vit_token_h", 0)), int(layout.get("vit_token_w", 0))
        )

        vae_emb = _resolve_emb("vae_emb")
        vit_emb = _resolve_emb("image_emb")
        sep_emb = _resolve_emb("sep_emb")
        if vae_emb is None or vit_emb is None:
            raise ValueError(
                "_write_joint_frame: joint frame missing vae_emb/image_emb "
                f"(have keys={list(input_params.keys())})"
            )

        sep_ids = input_params.get("joint_sep_ids")
        if isinstance(sep_ids, list) and sep_ids and isinstance(sep_ids[0], list):
            sep_ids = sep_ids[0]  # unwrap framework-accumulated [[...]]
        if isinstance(sep_ids, torch.Tensor):
            sep_ids_t = sep_ids.to(torch.int32).reshape(-1).cpu()
        elif sep_ids:
            sep_ids_t = torch.tensor([int(t) for t in sep_ids], dtype=torch.int32)
        else:
            sep_ids_t = None

        hash_id = int(_resolve_scalar("hash_id"))
        pad_token_id = int(_resolve_scalar("pad_token_id"))
        emb_dtype = vae_emb.dtype
        const = 2654435761
        # Distinct hash seeds so vae token i and vit token i don't collide
        # in history_input_hash_ids (used by session prefix matching).
        vae_hash = hash_id & 0x7FFFFFFFFFFFFFFF
        vit_hash = (hash_id * 1000003 + 0x9E3779B1) & 0x7FFFFFFFFFFFFFFF

        n_vae = int(vae_emb.shape[0])
        n_vit = int(vit_emb.shape[0])
        has_sep = (
            sep_emb is not None and sep_ids_t is not None and sep_ids_t.numel() > 0
        )
        n_sep = int(sep_emb.shape[0]) if has_sep else 0

        pos_key = getattr(self, "history_input_positions_key", None)
        block_key = getattr(self, "history_image_block_id_key", None)
        emit_emb = getattr(self, "_emit_recompute_frame", True)

        # ── Three direct page writes — NO create_output, NO clone ─────────
        # Each page's emb is the INPUT pool tensor passed by reference, so the
        # server copies pool→history with zero client-side copy. The small
        # aux axes (input_ids / hash_ids / positions / block_id) are plain
        # (non-pool) tensors — append serialises them inline (a few thousand
        # ints each, cheap). Crucially this means we never call create_output
        # while the big emb inputs are live, so the pool can't hand us a slot
        # overlapping them (the overlap that previously corrupted vae_emb).
        # Per-token mRoPE positions reuse the shared vectorized builder
        # ``_build_2d_mrope_positions`` (same formula as _write_input_positions).
        def _append_page(emb, prefix_len, text_ids_t, round_hash, spatial, blk):
            length = int(emb.shape[0])
            if text_ids_t is not None:  # mid text (sep) page
                input_ids = text_ids_t.to(torch.int32).reshape(-1)
                hash_ids = input_ids.clone()
                is_text = True
            else:  # vae / vit image page
                input_ids = torch.full((length,), int(pad_token_id), dtype=torch.int32)
                pos = torch.arange(length, dtype=torch.int64)
                hash_ids = (((pos * const) ^ int(round_hash)) & 0x7FFFFFFF).to(torch.int32)
                is_text = False
            # emb by reference (no copy); cast only on dtype mismatch — a
            # no-op for the bf16 vae/vit inputs, a tiny copy for sep if needed.
            emb_out = emb if emb.dtype == emb_dtype else emb.to(emb_dtype)
            upd: Dict[str, Any] = {
                self.history_input_ids_key: input_ids,
                self.history_input_hash_ids_key: hash_ids,
            }
            if emit_emb:
                upd[self.history_input_embs_key] = emb_out
            if pos_key:
                upd[pos_key] = self._build_2d_mrope_positions(
                    prefix_len, length, spatial, is_text,
                )
                if block_key:
                    upd[block_key] = torch.full(
                        (length, 1), int(blk), dtype=torch.int32,
                    )
            for k in self.input_keys:
                if k not in upd:
                    upd[k] = None
            self.memory_manager.append_to_global_parameters(
                "history_info", session_id, req_id, upd, start_idx=int(prefix_len),
            )
            return length

        block = 0  # vae+sep+vit share one joint_full bidirectional block id
        cursor = base_offset
        cursor += _append_page(vae_emb, cursor, None, vae_hash, vae_shape, block)
        if has_sep:
            # sep (``<joint_img_sep>``) joins the bidirectional block too:
            # official ``joint_image_slices`` spans [vae_start, vit_end]
            # INCLUSIVE of the sep (tokenization_hunyuan_image_3.py
            # <joint_img>_start=vae / <joint_img>_end=vit), so the whole
            # span is one full-attn region. Its positions stay 1-D linear
            # (text), only its attention becomes bidirectional.
            cursor += _append_page(sep_emb, cursor, sep_ids_t, 0, None, block)
        cursor += _append_page(vit_emb, cursor, None, vit_hash, vit_shape, block)
        total = cursor - base_offset

        logger.info(
            f"[HunyuanImage3LlmBackend._write_joint_frame] session={session_id} "
            f"rid={req_id} base={base_offset} 3-page-direct total={total} "
            f"vae={n_vae}({vae_shape}) sep={n_sep} vit={n_vit}({vit_shape}) "
            f"block={block} block_key={'set' if block_key else 'MISSING'} "
            f"pos_key={'set' if pos_key else 'MISSING'} emit_emb={emit_emb}"
        )
        return total

    # ── PreprocessMixin: vae→vit emb ordering ────────────────────────────
    def _assemble_emb_and_frame_extends(
        self, *, input_params: Dict[str, Any],
        text_ids_list: List[Any], n_text: int, n_non_text: int,
        base_offset: int,
    ) -> Tuple[Any, List[int], List[Optional[Tuple[int, int]]], List[int]]:
        """HunyuanImage-3 multi-stream emb assembly. Concatenates in the
        canonical frame order ``text → vae → vit → audio`` (matching the
        chat-template's per-image [vae, vit] adjacency) and computes each
        non-text frame's extend from its spatial shape when available.
        Also returns per-frame ``frame_block_ids`` pairing each cond image's
        vae+vit frames under one id (for ``joint_full`` attention)."""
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
        full_vae_emb = _resolve_full_emb("vae_emb")
        full_audio_emb = _resolve_full_emb("audio_emb")

        def _resolve_spatial_list(field: str) -> List[Tuple[int, int]]:
            v = input_params.get(field)
            if v is None:
                return []
            tensors = v if isinstance(v, list) else [v]
            out: List[Tuple[int, int]] = []
            for t in tensors:
                if not isinstance(t, torch.Tensor) or t.numel() == 0:
                    continue
                t2 = t.reshape(-1, 2).to(torch.int32).tolist()
                for hw in t2:
                    out.append((int(hw[0]), int(hw[1])))
            return out
        vit_spatial_list = _resolve_spatial_list("vit_spatial_shapes")
        vae_spatial_list = _resolve_spatial_list("vae_spatial_shapes")

        # cond image 在 chat-template 中是 [vae, vit] 邻接布局；emb 拼接
        # 顺序依此与帧序保持一致——单张图先 vae 后 vit。
        emb_segments: List[Any] = []
        if full_text_emb is not None:
            emb_segments.append(full_text_emb)
        if full_vae_emb is not None:
            emb_segments.append(full_vae_emb)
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

        image_emb_total = (
            int(full_image_emb.shape[0]) if full_image_emb is not None else 0
        )
        vae_emb_total = (
            int(full_vae_emb.shape[0]) if full_vae_emb is not None else 0
        )
        audio_emb_total = (
            int(full_audio_emb.shape[0]) if full_audio_emb is not None else 0
        )
        non_text_total = image_emb_total + vae_emb_total + audio_emb_total
        if n_non_text > 0 and non_text_total <= 0:
            raise ValueError(
                f"prefix_matching: have {n_non_text} non-text frame(s) but "
                f"image_emb/vae_emb/audio_emb total={non_text_total}; "
                "vision/decoder/audio Role 必须 yield 对应 emb"
            )

        # 帧顺序：vae 帧在前、vit 帧在后、audio 帧最后。
        n_vae_frames_est = len(vae_spatial_list) if vae_spatial_list else (
            1 if vae_emb_total > 0 else 0
        )
        n_vit_frames_est = len(vit_spatial_list) if vit_spatial_list else (
            (n_non_text - n_vae_frames_est) if image_emb_total > 0 else 0
        )
        n_audio_frames_est = max(
            0, n_non_text - n_vae_frames_est - n_vit_frames_est,
        )

        non_text_extends: List[int] = []
        non_text_spatial: List[Optional[Tuple[int, int]]] = []
        # Per-image attention block id. A cond image's vae frame and vit
        # frame share the same id (positional: vae frame k <-> vit frame k),
        # so the triton custom_mask makes that image's vae+vit emb tokens
        # jointly bidirectional (官方 ``joint_full``), while different cond
        # images stay separate. Audio / non-image frames get -1.
        non_text_block_ids: List[int] = []

        def _push_modality_frames(
            n_frames: int, total_len: int,
            spatial_list: List[Tuple[int, int]],
            is_image: bool,
        ) -> None:
            if n_frames <= 0:
                return
            if spatial_list and len(spatial_list) == n_frames:
                accumulated = 0
                for k, (h, w) in enumerate(spatial_list):
                    fe = int(h) * int(w)
                    if k == n_frames - 1:
                        fe = max(fe, total_len - accumulated)
                    non_text_extends.append(fe)
                    non_text_spatial.append((int(h), int(w)))
                    non_text_block_ids.append(k if is_image else -1)
                    accumulated += fe
            else:
                avg = total_len // n_frames
                for k in range(n_frames):
                    fe = total_len - avg * (n_frames - 1) if k == n_frames - 1 else avg
                    non_text_extends.append(fe)
                    non_text_spatial.append(None)
                    non_text_block_ids.append(k if is_image else -1)

        _push_modality_frames(n_vae_frames_est, vae_emb_total, vae_spatial_list, True)
        _push_modality_frames(n_vit_frames_est, image_emb_total, vit_spatial_list, True)
        _push_modality_frames(n_audio_frames_est, audio_emb_total, [], False)

        # If our modality-aware split disagrees with the framework's
        # n_non_text head count, fall back to even split (no per-image
        # blocks — can't pair vae/vit reliably in that degenerate case).
        if len(non_text_extends) != n_non_text:
            non_text_extends = []
            non_text_spatial = []
            non_text_block_ids = []
            if n_non_text > 0:
                avg = non_text_total // n_non_text
                for k in range(n_non_text):
                    fe = (non_text_total - avg * (n_non_text - 1)
                          if k == n_non_text - 1 else avg)
                    non_text_extends.append(fe)
                    non_text_spatial.append(None)
                    non_text_block_ids.append(-1)

        frame_extends = list(text_extends) + list(non_text_extends)
        frame_block_ids = [-1] * len(text_extends) + list(non_text_block_ids)
        return full_emb, frame_extends, non_text_spatial, frame_block_ids
