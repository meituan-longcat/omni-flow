# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 LLM backbone backend.

:class:`SglangBackend` owns the generic OpenAI-chat → prefix_matching →
generate machinery. Everything that is HunyuanImage-3-specific lives
here, plugged in through PreprocessMixin / SglangBackend hooks:

  * ``_build_history_session_metadata`` — persist compact attention and
    position segments in generic session metadata.
  * ``_post_engine_init`` — arch detection + lazy tokenizer / processor.
  * ``_canonicalize_sampling_params`` — snap gen_image H/W onto the VAE
    resolution group, stamp ``token_height`` / ``token_width``.
  * ``_messages_to_prompt_ids`` — gen_image chat-template dispatch with
    cond image stubs; stashes per-segment classification + CFG uncond row
    on the request dict.
  * ``_resolve_runs_segments`` / ``_frame0_extra_fields`` — surface the
    stashed segments and cond-image counts / uncond ids to preprocess.
  * forward-time reconstruction of only the active mRoPE/mask slice.
  * ``join_input`` — pair VAE/ViT facets and author the joint image span.

Activate by pointing the LLM role's ``role_class`` at this class.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from omni_flow.compute_flow.llm.sglang_backend import SglangBackend
from omni_flow.compute_flow.utils.device import resolve_actor_device
from omni_flow.compute_flow.utils.gen_page_ids import gen_page_ids
from omni_flow.utils.utils import hash_to_int

import json
import logging
import os
import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hunyuan-Image-3 chat-prompt helpers
# Kept beside request preparation and tokenization so Entry never needs model
# assets or model-specific prompt construction.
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

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.compute_device = resolve_actor_device()

    # ── Compact history attention layout ───────────────────────────────
    @staticmethod
    def _build_prefill_atomic_ranges(history_metadata: Dict[str, Any]) -> List[List[int]]:
        namespace = (history_metadata or {}).get("hunyuan_image3") or {}
        if int(namespace.get("version", 0)) != 1:
            return []
        ranges = []
        for block in namespace.get("blocks") or []:
            if block.get("attention") != "joint_full":
                continue
            start, end = int(block.get("start", -1)), int(block.get("end", -1))
            if 0 <= start < end:
                ranges.append([start, end])
        ranges.sort()
        return ranges

    def _adjust_matched_prefix_len(
        self, *, meta, input_params: Dict[str, Any],
        history_hash_ids: List[int], prefix_len: int, prefill_len: int,
    ) -> int:
        """Select a reusable boundary from the shared attention-block axis.

        A causal seam is directly reusable. A seam inside an atomic non-causal
        block first checks whether the exact block-end KV chain was previously
        published; if so it advances to that boundary. Otherwise it rolls back
        to the block start, where generic allocation performs residual-page
        COW. The same compact ranges also drive the forward attention mask.
        """
        if prefix_len <= 0 or prefill_len <= 0:
            return prefix_len
        chunk_size = int(getattr(self.server_args, "chunked_prefill_size", -1) or -1)
        if chunk_size > 0:
            for block_start, block_end in self._validated_prefill_atomic_ranges(
                input_params.get("history_extra_metadata") or {},
                total_len=prefill_len,
            ):
                if block_end - block_start > chunk_size:
                    raise ValueError(
                        "joint_full attention block exceeds chunked prefill "
                        f"capacity: block=[{block_start},{block_end}) "
                        f"size={block_end - block_start} chunked_prefill_size={chunk_size}"
                    )
        # Strict reproducibility mode deliberately bypasses every matched KV
        # page. This is the only mode that promises one execution path across
        # cold and warm requests.
        if os.environ.get("OMNI_FLOW_HUNYUAN3_STRICT_NO_KV_REUSE", 0) == "1":
            logger.info(
                "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
                "matched_prefix_len=%s -> 0 (strict no-KV-reuse mode)",
                meta.session_id, meta.gc_id, prefix_len,
            )
            return 0

        # Max-reuse mode only judges the actual match seam. If the last
        # matched token belongs to a joint-full block, recomputing a suffix
        # from the middle of that block is invalid, so roll back to its exact
        # start. If the seam is causal text, all preceding KV remains reusable.
        probe = prefix_len - 1
        history_plan = self.memory_manager.get_history_page_plan(
            meta.session_id, start_len=probe, end_len=prefix_len,
        )
        if not history_plan.get("exists", False):
            logger.warning(
                "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
                "matched_prefix_len=%s but no history page plan; keeping "
                "the match in max-reuse mode",
                meta.session_id, meta.gc_id, prefix_len,
            )
            return prefix_len
        extras = history_plan.get("extra_metadata") or {}
        namespace = extras.get("hunyuan_image3") or {}
        blocks = list(namespace.get("blocks") or [])
        seam_block = next((
            b for b in reversed(blocks)
            if int(b.get("start", -1)) <= probe < int(b.get("end", -1))
        ), None)
        if seam_block is None:
            return prefix_len
        block_start = int(seam_block.get("start", -1))
        block_end = int(seam_block.get("end", -1))
        if not (0 <= block_start <= probe < block_end <= prefill_len):
            logger.warning(
                "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
                "invalid seam block tag token=%s block=[%s,%s) prefill_len=%s; "
                "disabling prefix reuse",
                meta.session_id, meta.gc_id, probe, block_start, block_end,
                prefill_len,
            )
            return 0
        # A seam exactly at the end of the atomic block is already safe.
        if prefix_len == block_end:
            logger.info(
                "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
                "matched_prefix_len=%s block=[%s,%s) "
                "(exact block boundary)",
                meta.session_id, meta.gc_id, prefix_len, block_start, block_end,
            )
            return prefix_len

        # A page-aligned matcher can stop inside an atomic block even when an
        # earlier invocation already published the exact (possibly residual)
        # block-end page. Recover that stronger boundary by checking the full
        # content-addressed chain through block_end. Do not promote to the end
        # of a decode prefill: decode still needs its seam token forwarded.
        can_promote = block_end > prefix_len and (
            block_end < prefill_len
            or bool(input_params.get("only_prefill", False))
        )
        if can_promote:
            block_page_ids = gen_page_ids(
                history_hash_ids[:block_end], self.server_args.page_size,
            )
            block_match = self.memory_manager.match_global_page_prefix(
                "kv_cache", block_page_ids,
            )
            if int(block_match.get("matched_count", 0)) == len(block_page_ids):
                logger.info(
                    "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
                    "matched_prefix_len=%s -> %s block=[%s,%s) "
                    "(exact block-end cache hit)",
                    meta.session_id, meta.gc_id, prefix_len, block_end,
                    block_start, block_end,
                )
                return block_end

        # No exact block-end chain is reusable. Keep the non-aligned block-start
        # boundary; generic slot allocation COWs its residual page.
        logger.info(
            "[HunyuanImage3.attention_block_prefix] session=%s rid=%s "
            "matched_prefix_len=%s -> %s block=[%s,%s) prefill_len=%s "
            "(atomic-block rollback)",
            meta.session_id, meta.gc_id, prefix_len, block_start,
            block_start, block_end, prefill_len,
        )
        return block_start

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
        self._joint_sep_token_id: Optional[int] = None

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

    @staticmethod
    def _flatten_for_single_turn(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Keep user text and the most recent image for the legacy TI2T prompt."""
        text_parts: List[str] = []
        latest_image: Optional[Dict[str, Any]] = None
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ("user", "assistant"):
                continue
            if isinstance(content, str):
                if role == "user":
                    text_parts.append(content)
                continue
            if not isinstance(content, list):
                continue
            for chunk in content:
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("type") == "text" and role == "user":
                    text_parts.append(str(chunk.get("text") or ""))
                elif chunk.get("type") == "image_url":
                    latest_image = chunk
        content: List[Dict[str, Any]] = []
        if latest_image is not None:
            content.append(latest_image)
        content.append({"type": "text", "text": "\n".join(text_parts)})
        return [{"role": "user", "content": content}]

    def _prepare_hunyuan_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Lower the Hunyuan public request into the common preprocess schema.

        Entry supplies only protocol fields plus ``_hunyuan_flow``. All model
        interpretation—prompt shape, image dimensions, resolution buckets,
        system prompts, ratio tokens and CoT decoding—happens here beside the
        tokenizer and image processor that consume the result.
        """
        flow = request.get("_hunyuan_flow")
        if not isinstance(flow, dict):
            return request

        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
            _extract_cond_image_urls,
            peek_image_size,
            resolve_image_size_from_ratio_token,
        )

        messages = list(request.get("messages") or [])
        sampling = dict(request.get("sampling_params") or {})
        diffusion = dict(request.get("diffusion_params") or {})
        task = str(flow.get("task") or "").strip().lower()
        bot_task = str(flow.get("bot_task") or "image")
        system_prompt = flow.get("system_prompt") or None
        urls = _extract_cond_image_urls(messages)

        use_system_prompt = flow.get("use_system_prompt")
        infer_align_image_size = flow.get("infer_align_image_size")
        if task in {"auto_llm", "auto_dit"} and urls:
            if use_system_prompt is None and not system_prompt:
                use_system_prompt = "en_unified"
            if infer_align_image_size is None:
                infer_align_image_size = True
        if use_system_prompt is not None and not system_prompt:
            from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import (
                get_system_prompt,
            )
            try:
                system_prompt = get_system_prompt(
                    str(use_system_prompt), bot_task, system_prompt,
                ) or None
            except Exception:
                system_prompt = None

        if (
            task in {"auto_llm", "auto_dit"}
            and "think_recaption" in bot_task
            and not system_prompt
            and use_system_prompt is None
            and not urls
        ):
            from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import (
                get_system_prompt,
            )
            system_prompt = (
                get_system_prompt("en_think_recaption", "think_recaption").rstrip()
                + "\n\nRespond in the same language as the user's input."
            )

        if task == "understand":
            flattened = self._flatten_for_single_turn(messages)
            normalized: Dict[str, Any] = {
                "messages": flattened,
                "sampling_params": sampling,
            }
            if _extract_cond_image_urls(flattened):
                normalized.update({
                    "raw_text": False,
                    "input_extra_infos": {
                        "mode": "gen_text",
                        "cond_image_type": "vae_vit",
                        "system_prompt": None,
                        "height": 1024,
                        "width": 1024,
                    },
                })
            else:
                normalized["raw_text"] = True
                _build_hunyuan_chat_prompt(normalized)
            return normalized

        if task not in {"generate", "auto_llm", "auto_dit"}:
            raise ValueError(f"unsupported Hunyuan flow task: {task!r}")
        if task == "generate":
            has_user_text = False
            for message in messages:
                if not isinstance(message, dict) or message.get("role") != "user":
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    has_user_text = bool(content)
                elif isinstance(content, list):
                    has_user_text = any(
                        isinstance(chunk, dict)
                        and chunk.get("type") == "text"
                        and bool(chunk.get("text"))
                        for chunk in content
                    )
                if has_user_text:
                    break
            if not has_user_text:
                raise ValueError("task=generate requires user text in messages")

        height = int(diffusion.get("height") or 1024)
        width = int(diffusion.get("width") or 1024)
        if bool(infer_align_image_size) and urls:
            size = peek_image_size(urls[0])
            if size is not None:
                height, width = size
        if task == "auto_llm":
            _, image_processor = self._ensure_hunyuan_chat_helpers()
            gen_image_info = image_processor.build_gen_image_info(
                (height, width),
                add_guidance_token=False,
                add_timestep_r_token=False,
            )
            height = int(gen_image_info.image_height)
            width = int(gen_image_info.image_width)
        diffusion["height"] = height
        diffusion["width"] = width
        diffusion.setdefault("num_inference_steps", 50)
        diffusion.setdefault("guidance_scale", 2.5)
        diffusion.setdefault("seed", 42)
        diffusion.setdefault("cfg_distilled", False)

        guidance = float(diffusion["guidance_scale"])
        cfg_factor = 2 if guidance > 1.0 and not bool(diffusion["cfg_distilled"]) else 1
        mode = "gen_text" if task == "auto_llm" else "gen_image"
        cot_text = None
        if task == "auto_dit":
            tokens = [int(item) for item in flow.get("cot_tokens") or []]
            if not tokens:
                raise ValueError("auto_dit requires cot_tokens")
            tokenizer, image_processor = self._ensure_hunyuan_chat_helpers()
            resolved = None
            for token in reversed(tokens):
                candidate = resolve_image_size_from_ratio_token(
                    tokenizer, image_processor, token,
                )
                if candidate is not None:
                    resolved = candidate
                    break
            if resolved is None:
                raise ValueError("auto_dit cot_tokens contain no valid ratio token")
            diffusion["height"], diffusion["width"] = resolved
            cot_text = self._extract_cot_text(tokenizer, tokens, bot_task)
            bot_task = "image"

        max_new_tokens = (
            int(sampling.get("max_new_tokens") or 2048)
            if task == "auto_llm"
            else (16 if task == "auto_dit" else 1)
        )
        normalized_sampling: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
        }
        if task == "auto_llm" and sampling.get("temperature") is not None:
            normalized_sampling["temperature"] = float(sampling["temperature"])

        return {
            "messages": messages,
            "raw_text": False,
            "sampling_params": normalized_sampling,
            "diffusion_params": diffusion,
            "input_extra_infos": {
                "mode": mode,
                "bot_task": bot_task,
                "cfg_factor": cfg_factor,
                "cond_image_type": str(flow.get("cond_image_type") or "vae_vit"),
                "height": int(diffusion["height"]),
                "width": int(diffusion["width"]),
                "system_prompt": system_prompt,
                "need_ratio": bool(flow.get("need_ratio", task == "auto_llm")),
                "cot_text": cot_text,
            },
        }

    def _parse_request(self, input_params):
        request = input_params.get("input_request")
        request = request if isinstance(request, dict) else json.loads(request)
        if isinstance(request.get("_hunyuan_flow"), dict):
            input_params = dict(input_params)
            input_params["input_request"] = self._prepare_hunyuan_request(request)
        return super()._parse_request(input_params)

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
                emit_joint_segment=True,
            )
            row0 = rows[0] if rows else []
            cond_spans = [
                (
                    int(seg["start"]), int(seg["end"]),
                    int(seg.get("vae_start", -1)), int(seg.get("vae_end", -1)),
                    int(seg.get("vit_start", -1)), int(seg.get("vit_end", -1)),
                )
                for seg in segments if seg.get("kind") == "cond_joint_image"
            ]
            logger.info(
                f"[HunyuanImage3LlmBackend] cot_ar tokenize: bot_task={bot_task_raw} "
                f"cfg_factor={cfg_factor} rows[0]_len={len(row0)} "
                f"prompt_hash={hash_to_int(json.dumps(row0), 'uint64')} "
                f"cond_imgs={len(cond_meta)} segments={[s['kind'] for s in segments]} "
                f"joint_spans={cond_spans}"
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
            # ``cot_text`` is prepared from the first phase's tokens by the
            # auto_dit preprocess path. Plain task=generate leaves it absent.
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
                n_patches = int(gen_image_info.token_height) * int(gen_image_info.token_width)
                n_meta = 1 + int(bool(extras.get("cfg_distilled", False)))
                gen_seg = next(
                    (s for s in seg_with_payload if s.get("kind") == "gen_trailing"),
                    None,
                )
                if gen_seg is None:
                    raise RuntimeError("gen_image tokenization did not produce gen_trailing")
                dynamic_start = int(gen_seg["start"]) - n_meta
                dynamic_end = int(gen_seg["start"]) + n_patches
                if dynamic_start < 0 or dynamic_end > len(rows[0]):
                    raise RuntimeError("invalid Hunyuan gen-image dynamic token range")
                # Prefix prefill stops before dynamic timestep and excludes all
                # trailing tokens. Diffusion receives only [meta | patches].
                gen_seg["start"] = dynamic_start
                gen_seg["end"] = len(rows[0])
                request["_omni_flow_runs_segments"] = seg_with_payload
                request["_omni_flow_full_ids_rows"] = [list(row) for row in rows]
                request["_omni_flow_dynamic_ids_rows"] = [
                    list(row[dynamic_start:dynamic_end]) for row in rows
                ]
                if cfg_factor >= 2 and len(rows) >= 2:
                    request["_omni_flow_uncond_ids"] = list(rows[1])
                logger.info(
                    "[HunyuanImage3LlmBackend] gen_image split: "
                    "prefix_len=%d dynamic=[%d,%d) dynamic_len=%d full_len=%d",
                    dynamic_start, dynamic_start, dynamic_end,
                    dynamic_end - dynamic_start, len(rows[0]),
                )
                # parse_request must never prefill dynamic timestep/image tokens.
                # Return only the immutable prefix; the dynamic matrix travels via
                # _frame0_extra_fields to diffusion.
                return list(rows[0][:dynamic_start])
            return list(rows[0]) if rows else []

        return super()._messages_to_prompt_ids(
            messages, tokenizer, raw_text=raw_text, request=request,
        )

    def _fixed_joint_sep_id(self) -> int:
        if self._joint_sep_token_id is None:
            tokenizer, _ = self._ensure_hunyuan_chat_helpers()
            self._joint_sep_token_id = int(tokenizer.joint_img_sep_token_id)
        return self._joint_sep_token_id

    async def join_input(self, meta, input_params):
        """Normalize Hunyuan's VAE → separator → ViT span, then join once.

        Text embeddings are deliberately absent from the graph.  The joined
        history contains encoder rows only at ``<img>`` positions and zeroes
        elsewhere.  Model-side ``multimodal_fill_mask`` selects those rows;
        ordinary text and the separator use the model's native embedding.
        """
        decoded = self.memory_manager.get_real_tensor(input_params)
        groups = decoded if isinstance(decoded, list) else [decoded]
        # Vision and VAE are independent graph branches. Keep each branch in
        # its own join facet (so ABC can count it independently), then pair the
        # two results here by their original chat-template source offset.
        partials: Dict[int, Dict[str, Any]] = {}
        plain_groups = []
        for raw_group in groups:
            raw_group = dict(raw_group)
            layouts = self._join_as_list(raw_group.get("joint_layout"))
            if not layouts:
                plain_groups.append(raw_group)
                continue
            offsets = self._join_int_list(raw_group.get("modality_offset"))
            if len(offsets) != len(layouts):
                raise ValueError(
                    "joint branch layout/offset count mismatch: "
                    f"layouts={len(layouts)} offsets={len(offsets)}"
                )
            for index, offset in enumerate(offsets):
                record = partials.setdefault(int(offset), {})
                for field in (
                    "joint_layout", "modality_offset",
                    "modality_source_length", "hash_id", "pad_token_id",
                    "image_emb", "vit_spatial_shapes",
                    "vae_emb", "vae_spatial_shapes",
                ):
                    values = self._join_as_list(raw_group.get(field))
                    if not values:
                        continue
                    if len(values) == 1 and len(layouts) > 1:
                        values = values * len(layouts)
                    if len(values) != len(layouts):
                        raise ValueError(
                            "joint branch companion count mismatch: "
                            f"layouts={len(layouts)} {field}={len(values)}"
                        )
                    value = values[index]
                    if field in record:
                        if isinstance(value, torch.Tensor) and isinstance(
                            record[field], torch.Tensor
                        ):
                            same = torch.equal(record[field], value)
                        else:
                            same = record[field] == value
                        if not same:
                            raise ValueError(
                                f"joint branch field {field!r} disagrees at offset {offset}"
                            )
                    else:
                        record[field] = value
        if partials:
            ordered = [partials[key] for key in sorted(partials)]
            required = {
                "joint_layout", "modality_offset", "modality_source_length",
                "hash_id", "pad_token_id", "image_emb", "vit_spatial_shapes",
                "vae_emb", "vae_spatial_shapes",
            }
            for record in ordered:
                missing = required - set(record)
                if missing:
                    raise ValueError(
                        "incomplete Hunyuan joint encoder pair at offset "
                        f"{record.get('modality_offset')}: {sorted(missing)}"
                    )
            paired_group = {
                field: [record[field] for record in ordered]
                for field in required
            }
            groups = [paired_group, *plain_groups]
        else:
            groups = plain_groups
        normalized = []
        for group in groups:
            group = dict(group)
            raw_layouts = self._join_as_list(group.get("joint_layout"))
            if not raw_layouts:
                normalized.append(group)
                continue

            vae_embs = self._join_as_list(group.get("vae_emb"))
            vit_embs = self._join_as_list(group.get("image_emb"))
            offsets = self._join_int_list(group.get("modality_offset"))
            source_lengths = self._join_int_list(
                group.get("modality_source_length")
            )
            original_hashes = self._join_int_list(group.get("hash_id"))
            vae_shapes = self._join_as_list(group.get("vae_spatial_shapes"))
            vit_shapes = self._join_as_list(group.get("vit_spatial_shapes"))
            count = len(raw_layouts)
            companions = {
                "vae_emb": vae_embs,
                "image_emb": vit_embs,
                "modality_offset": offsets,
                "modality_source_length": source_lengths,
                "hash_id": original_hashes,
                "vae_spatial_shapes": vae_shapes,
                "vit_spatial_shapes": vit_shapes,
            }
            for name, values in companions.items():
                if len(values) != count:
                    raise ValueError(
                        "joint join_input companion count mismatch: "
                        f"joint_layout={count} {name}={len(values)}"
                    )

            joined_embs, joined_ids, joined_hashes, joint_metadata = [], [], [], []
            image_token_id = int(self.model_config.get("image_token_id", 128006))
            separator_id = self._fixed_joint_sep_id()
            history_emb_dtype = next(
                (
                    dtype
                    for name, dtype, _dim in getattr(self, "all_cache_info", ())
                    if name == self.history_input_embs_key
                ),
                None,
            )
            for index in range(count):
                layout_raw = raw_layouts[index]
                layout = (
                    json.loads(layout_raw)
                    if isinstance(layout_raw, str)
                    else dict(layout_raw or {})
                )
                vae_emb, vit_emb = vae_embs[index], vit_embs[index]
                if not isinstance(vae_emb, torch.Tensor) or not isinstance(
                    vit_emb, torch.Tensor
                ):
                    raise ValueError(
                        "joint frame requires tensor vae_emb and image_emb; "
                        f"got vae={type(vae_emb)} vit={type(vit_emb)}"
                    )
                for name, shape in (
                    ("vae", vae_shapes[index]), ("vit", vit_shapes[index])
                ):
                    if isinstance(shape, torch.Tensor) and shape.numel() >= 2:
                        values = shape.detach().to("cpu").reshape(-1, 2)[0]
                        layout[f"{name}_token_h"] = int(values[0])
                        layout[f"{name}_token_w"] = int(values[1])

                n_vae, n_vit = int(vae_emb.shape[0]), int(vit_emb.shape[0])
                if tuple(vae_emb.shape[1:]) != tuple(vit_emb.shape[1:]):
                    raise ValueError(
                        "joint embedding hidden shapes differ: "
                        f"vae={tuple(vae_emb.shape)} vit={tuple(vit_emb.shape)}"
                    )
                expected_vae = int(layout.get("vae_token_h", 0)) * int(
                    layout.get("vae_token_w", 0)
                )
                expected_vit = int(layout.get("vit_token_h", 0)) * int(
                    layout.get("vit_token_w", 0)
                )
                if expected_vae != n_vae or expected_vit > n_vit:
                    raise ValueError(
                        "joint embedding/layout mismatch: "
                        f"vae={n_vae}/{expected_vae} vit={n_vit}/{expected_vit} "
                        f"layout={layout}"
                    )

                # The separator row remains zero. Its token ID is not a
                # multimodal pad ID, so model-side mask logic replaces it with
                # the native word embedding together with all other text rows.
                joined = self.memory_manager.create_output(
                    f"hyi3_joint_image_emb_{index}",
                    req_id=meta.gc_id,
                    session_id=meta.session_id,
                    shape=(n_vae + 1 + n_vit, *tuple(vae_emb.shape[1:])),
                    dtype=history_emb_dtype or vae_emb.dtype,
                    device=self.compute_device,
                )
                joined.zero_()
                joined[:n_vae].copy_(
                    vae_emb.to(device=joined.device, dtype=joined.dtype)
                )
                joined[n_vae + 1:].copy_(
                    vit_emb.to(device=joined.device, dtype=joined.dtype)
                )
                ids = [image_token_id] * n_vae + [separator_id] + [image_token_id] * n_vit
                digest = hash_to_int(
                    "hyi3-joint-image-v3:"
                    f"{original_hashes[index]}:{n_vae}:{separator_id}:{n_vit}:"
                    f"{layout['vae_token_h']}x{layout['vae_token_w']}:"
                    f"{layout['vit_token_h']}x{layout['vit_token_w']}",
                    "uint64",
                ) & 0x7FFFFFFF
                hashes = [
                    ((digest ^ (row * 2654435761)) & 0x7FFFFFFF)
                    if token_id == image_token_id else token_id
                    for row, token_id in enumerate(ids)
                ]
                ids_out = self.memory_manager.create_output(
                    f"hyi3_joint_input_ids_{index}",
                    req_id=meta.gc_id,
                    session_id=meta.session_id,
                    shape=(len(ids),),
                    dtype=torch.int32,
                    device="cpu",
                )
                hashes_out = self.memory_manager.create_output(
                    f"hyi3_joint_hash_ids_{index}",
                    req_id=meta.gc_id,
                    session_id=meta.session_id,
                    shape=(len(hashes),),
                    dtype=torch.int32,
                    device="cpu",
                )
                ids_out.copy_(torch.tensor(ids, dtype=torch.int32))
                hashes_out.copy_(torch.tensor(hashes, dtype=torch.int32))
                joined_embs.append(joined)
                joined_ids.append(ids_out)
                joined_hashes.append(hashes_out)
                joint_metadata.append({
                    "source_offset": int(offsets[index]),
                    "vae_len": n_vae,
                    "sep_len": 1,
                    "vit_len": n_vit,
                    "vae_shape": [
                        int(layout["vae_token_h"]), int(layout["vae_token_w"]),
                    ],
                    "vit_shape": [
                        int(layout["vit_token_h"]), int(layout["vit_token_w"]),
                    ],
                })
                logger.info(
                    "[HunyuanImage3LlmBackend.join_cond_image] "
                    "session=%s rid=%s index=%d vae=%d sep=1 vit=%d total=%d",
                    meta.session_id, meta.gc_id, index, n_vae, n_vit, len(ids),
                )

            group["image_emb"] = joined_embs
            group["pad_token_id"] = joined_ids
            group["hash_id"] = joined_hashes
            group["_hyi3_joint_layout"] = joint_metadata
            for field in (
                "joint_layout", "vae_emb", "vae_spatial_shapes",
                "vit_spatial_shapes", "sep_emb",
            ):
                group.pop(field, None)
            normalized.append(group)

        # ``activate_by_count`` keeps every encoder facet in a separate
        # dictionary.  MemoryManager wraps one dictionary at a time, while a
        # multi-image request produces ``list[dict]`` here.  Preserve that
        # outer grouping and independently encode tensor lists; passing the
        # outer list to ``wrap_output_for_return`` would try ``list.items()``.
        wrapped_groups = []
        for group in normalized:
            wrapped_group = {}
            for key, value in group.items():
                if key == "_hyi3_joint_layout":
                    value = [
                        item if isinstance(item, str) else json.dumps(item)
                        for item in self._join_as_list(value)
                    ]
                if (
                    isinstance(value, list)
                    and value
                    and all(isinstance(item, torch.Tensor) for item in value)
                ):
                    wrapped_group[key] = []
                    for item in value:
                        wrapped_group[key].extend(
                            self.memory_manager.wrap_output_for_return(
                                {key: item}
                            )[key]
                        )
                else:
                    wrapped_group.update(
                        self.memory_manager.wrap_output_for_return({key: value})
                    )
            wrapped_groups.append(wrapped_group)
        wrapped = wrapped_groups if isinstance(decoded, list) else wrapped_groups[0]
        for output in super().join_input(meta, wrapped):
            yield output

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
        把扩散生成尺寸从请求默认值改成模型预测的 ratio 尺寸——直接在
        generate 的 trigger 帧内联完成（取代独立的 resolve_ratio_size 节点）。

        基类默认行为只做 ``trigger_token_map`` 查表 + 挂 ``to_diffusion``；这里
        额外在同一**单生产者帧**上挂 ``full_text_ids2`` / ``diffusion_params2`` /
        ``full_text_uncond_ids2``，供下游 ``generate_image``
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
        vae↔vit). The fixed ``<joint_img_sep>`` embedding is injected from the
        backend cache; ``joint_layout`` carries the per-region 2D-mRoPE grids
        for the joint page writer. ``payload`` is the dict built by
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
        expected_sep_id = self._fixed_joint_sep_id()
        if mid_ids != [expected_sep_id]:
            raise ValueError(
                "cond_joint_image middle tokens are not the fixed separator: "
                f"got={mid_ids}, expected={[expected_sep_id]}"
            )
        img_pad_id = int(run_token_ids[0])  # vae & vit share the <img> id
        run_hash = hash_to_int(str(url), "uint64")
        ret["pad_token_id"] = img_pad_id
        ret["hash_id"] = run_hash
        ret["modality_offset"] = int(run_start)
        ret["modality_source_length"] = len(run_token_ids)
        ret["vae_image"] = url
        ret["vit_image"] = url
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
        _uncond_for_count = req_obj.get("_omni_flow_uncond_ids")
        out: Dict[str, Any] = {
            "vit_count": int(vit_count),
            "vae_count": int(vae_count),
            "uncond_count": int(
                isinstance(_uncond_for_count, (list, tuple))
                and len(_uncond_for_count) > 0
            ),
        }
        full_rows = req_obj.get("_omni_flow_full_ids_rows")
        if isinstance(full_rows, list) and full_rows:
            # Base parse_request only sees the immutable prefix returned by
            # _messages_to_prompt_ids. The no-prefix generate graph needs the
            # original complete gen-image row for from-scratch denoising.
            out["full_text_ids"] = list(full_rows[0])
        dynamic_rows = req_obj.get("_omni_flow_dynamic_ids_rows")
        if isinstance(dynamic_rows, list) and dynamic_rows:
            # MemoryManager's inline list transport is one-dimensional. Encode
            # the CFG row matrix as JSON and decode it at the diffusion boundary.
            out["dynamic_input_ids"] = json.dumps(dynamic_rows)
        # Full uncond ids remain available to the no-prefix graph. The prefix
        # graph consumes dynamic_input_ids directly and does not transport them.
        uncond_ids = req_obj.get("_omni_flow_uncond_ids")
        if isinstance(uncond_ids, (list, tuple)) and len(uncond_ids) > 0:
            out["prompt_uncond_input_ids"] = list(uncond_ids)
        return out

    # ── PreprocessMixin: compact multimodal history layout ───────────────
    def _build_history_session_metadata(
        self, *, session_id: str, req_id: str, prefix_len: int,
        extend_len: int, is_text: bool,
        input_params: Dict[str, Any], frame_index: int,
        assembled_input_ids=None, modality_ranges=None,
    ) -> Optional[Tuple[str, Any]]:
        del req_id, is_text, frame_index
        if assembled_input_ids is None or modality_ranges is None:
            return None
        if len(assembled_input_ids) != int(extend_len):
            raise ValueError("Hunyuan joined metadata length mismatch")
        plan = self.memory_manager.get_history_page_plan(session_id)
        extras = dict(plan.get("extra_metadata") or {})
        namespace = dict(extras.get("hunyuan_image3") or {})
        blocks = [
            b for b in list(namespace.get("blocks") or [])
            if int(b.get("end", -1)) <= int(prefix_len)
        ]
        raw_layouts = self._join_as_list(input_params.get("_hyi3_joint_layout"))
        layouts = []
        for raw in raw_layouts:
            if isinstance(raw, str):
                raw = json.loads(raw)
            if not isinstance(raw, dict):
                raise ValueError("joint image frame requires compact layout metadata")
            layouts.append(dict(raw))
        layouts.sort(key=lambda item: int(item["source_offset"]))
        if len(layouts) != len(modality_ranges):
            raise ValueError(
                "Hunyuan joined layout/range count mismatch: "
                f"layouts={len(layouts)} ranges={len(modality_ranges)}"
            )
        for joint_layout, (range_start, range_end) in zip(layouts, modality_ranges):
            n_vae = int(joint_layout["vae_len"])
            n_sep = int(joint_layout["sep_len"])
            n_vit = int(joint_layout["vit_len"])
            if n_vae + n_sep + n_vit != int(range_end) - int(range_start):
                raise ValueError("compact joined layout length mismatch")
            start = int(prefix_len) + int(range_start)
            vae_end = start + n_vae
            sep_end = vae_end + n_sep
            end = sep_end + n_vit
            blocks.append({
                "start": start, "end": end, "attention": "joint_full",
                "positions": [
                    {"start": start, "end": vae_end, "kind": "grid",
                     "shape": [int(x) for x in joint_layout["vae_shape"]]},
                    {"start": vae_end, "end": sep_end, "kind": "linear"},
                    {"start": sep_end, "end": end, "kind": "grid",
                     "shape": [int(x) for x in joint_layout["vit_shape"]]},
                ],
            })
        return "hunyuan_image3", {"version": 1, "blocks": blocks}
