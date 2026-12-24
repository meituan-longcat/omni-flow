"""Entry request hooks shared with the model compute adapter."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from omni_flow.utils.hashing import hash_to_int

import json

import logging

import torch

logger = logging.getLogger(__name__)


_HUNYUAN_IMAGE3_NUM_IMAGE_TOKENS = 1024


_HUNYUAN_IMAGE3_IMG_TOKEN = "<img>"


_HUNYUAN_IMAGE3_BOI_TOKEN = "<boi>"


_HUNYUAN_IMAGE3_EOI_TOKEN = "<eoi>"


_HUNYUAN_IMAGE3_UNIFIED_SYSTEM_PROMPT_EN = (
    "You are an advanced multimodal model whose core mission is to analyze "
    "user intent and generate high-quality text and images.\n\n"
    "#### Four Core Capabilities\n"
    "1.  **Text-to-Text (T2T):** Generate coherent text responses from text prompts.\n"
    "2.  **Text-to-Image (T2I):** Generate high-quality images from text prompts.\n"
    "3.  **Text & Image to Text (TI2T):** Generate accurate text responses based on a combination of images and text.\n"
    "4.  **Text & Image to Image (TI2I):** Generate modified images based on a reference image and editing instructions."
)


from functools import lru_cache


def _request_policy_assets():
    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.system_prompt import get_system_prompt
    return {"system": _HUNYUAN_IMAGE3_UNIFIED_SYSTEM_PROMPT_EN,
        "prompts": {key: get_system_prompt(key, "image") for key in (
            "en_unified", "en_vanilla", "en_recaption", "en_think_recaption")}}


@lru_cache(maxsize=1)
def _request_policy():
    from omni_flow.control_flow import native
    return native().RustImplementation("hunyuan.request_policy", _request_policy_assets())


def _build_hunyuan_chat_prompt(input_request: Dict) -> Dict:
    if not isinstance(input_request, dict):
        return input_request
    if not isinstance(input_request.get("messages"), list) or not input_request["messages"]:
        return input_request
    result = _request_policy().transform({"operation": "chat", "request": input_request})
    output = result["request"]
    if output.get("raw_text") is True and output.get("messages"):
        # Preserve the original media handles; a JSON URL is not read authority.
        images = [input_request["messages"][mi]["content"][pi]
                  for mi, pi in result["image_sources"]]
        output["messages"][0]["content"][1:] = images
        input_request["messages"] = output["messages"]
        input_request["raw_text"] = True
        if images and images[0].get("image_url"):
            input_request["image_url"] = images[0]["image_url"]
    return input_request


from omni_flow.compute_flow.entry.preprocess.runtime import RequestParser
from omni_flow.utils.native_runtime.calls import async_business_call as async_parse_call


class HunyuanRequestAssets:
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
        # This compiler returns structured multimodal rows and metadata, not
        # rendered chat text. Keep its Compute contract outside the text-only
        # NativeRequestTokenizer adapter; its fast BPE backend is still native.
        tokenizer = load_hunyuan_tokenizer(path)
        processor = load_hunyuan_processor(path)
        # Publish the ready sentinel last: concurrent parsers must never see
        # a tokenizer paired with a not-yet-initialized image processor.
        self._hyi3_image_processor = processor
        self._hyi3_tokenizer = tokenizer
        return tokenizer, processor


class HunyuanImage3LlmBackendRequestHooks(HunyuanRequestAssets):
    @staticmethod
    def _flatten_for_single_turn(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        result = _request_policy().transform({"operation": "flatten", "messages": messages})
        if result["image_source"] is not None:
            mi, pi = result["image_source"]
            result["messages"][0]["content"][0] = messages[mi]["content"][pi]
        return result["messages"]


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

        from omni_flow.control_flow import native
        original_messages = request.get("messages")
        request = native().prepare_chat_request(request)["request"]
        if original_messages is not None:
            request["messages"] = original_messages

        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
            _extract_cond_image_urls,
            peek_image_size,
            resolve_image_size_from_ratio_token,
        )

        messages = list(request.get("messages") or [])
        sampling = dict(request.get("sampling_params") or {})
        diffusion = dict(request.get("diffusion_params") or {})
        urls = _extract_cond_image_urls(messages)
        plan = _request_policy().transform({
            "operation": "plan", "flow": flow, "messages": messages, "has_images": bool(urls),
        })
        task, bot_task = plan["task"], plan["bot_task"]
        system_prompt = plan["system_prompt"]
        infer_align_image_size = plan["infer_align_image_size"]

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

        result = _request_policy().transform({
            "operation": "generation", "task": task, "flow": flow,
            "messages": messages, "diffusion": diffusion, "sampling": sampling,
            "bot_task": bot_task, "system_prompt": system_prompt, "cot_text": cot_text,
        })
        result["messages"] = messages
        return result


    async def _parse_request(self, input_params):
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import run_async
        return await run_async(self._prepared_request_steps(input_params), native(), business_steps=True)

    def _prepared_request_steps(self, input_params):
        from omni_flow.utils.native_runtime.calls import paired_adapter_call
        request = input_params.get("input_request")
        request = request if isinstance(request, dict) else json.loads(request)
        if isinstance(request.get("_hunyuan_flow"), dict):
            input_params = dict(input_params)
            input_params["input_request"] = self._prepare_hunyuan_request(request)
        return (yield async_parse_call(super()._parse_request, input_params))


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
            if "source_index" in seg:
                index = int(seg["source_index"])
                if not 0 <= index < len(urls):
                    raise ValueError("compiled condition image source index is out of range")
                out.append({**seg, "payload": urls[index]})
                continue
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


    async def _messages_to_prompt_ids(
        self, messages: List[Dict[str, Any]], tokenizer, raw_text: bool = False,
        request: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        from omni_flow.control_flow import native
        from omni_flow.utils.native_runtime.calls import run_async
        return await run_async(self._structured_prompt_steps(messages, tokenizer, raw_text, request),
                               native(), business_steps=True)

    def _structured_prompt_steps(self, messages, tokenizer, raw_text=False, request=None):
        from omni_flow.utils.native_runtime.calls import paired_adapter_call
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

            from omni_flow.compute_flow.entry.preprocess.media import extracted_media_descriptors
            urls = extracted_media_descriptors(orig_messages, "image_url")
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
            from omni_flow.compute_flow.entry.preprocess.media import extracted_media_descriptors
            urls = extracted_media_descriptors(orig_messages, "image_url")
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
            from omni_flow.compute_flow.entry.preprocess.media import extracted_media_descriptors
            urls = extracted_media_descriptors(orig_messages, "image_url")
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

        return (yield async_parse_call(super()._messages_to_prompt_ids,
            messages, tokenizer, raw_text=raw_text, request=request,
        ))


    def _fixed_joint_sep_id(self) -> int:
        if self._joint_sep_token_id is None:
            tokenizer, _ = self._ensure_hunyuan_chat_helpers()
            self._joint_sep_token_id = int(tokenizer.joint_img_sep_token_id)
        return self._joint_sep_token_id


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
        from omni_flow.control_flow import native
        binding = getattr(tokenizer, "_omni_native_cot", None)
        if binding is None:
            binding = native().RustImplementation("hunyuan.cot", {
                "tokenizer_json": tokenizer.backend_tokenizer.to_str(),
            })
            tokenizer._omni_native_cot = binding
        try:
            return binding.transform({"tokens": toks, "end_id": end_id, "prefix": prefix,
                "cleanup": bool(getattr(tokenizer, "clean_up_tokenization_spaces", False))})
        except ValueError as error:
            logger.warning("Hunyuan native CoT decode failed: %s", error)
            return None


    def _resolve_runs_segments(
        self, req_obj: Dict[str, Any],
    ) -> Optional[List[Dict[str, Any]]]:
        return req_obj.get("_omni_flow_runs_segments")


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
        from omni_flow.control_flow import native
        binding = getattr(self, "_native_joint_frame", None)
        if binding is None:
            binding = native().RustImplementation("hunyuan.joint_frame", {})
            self._native_joint_frame = binding
        frame = binding.transform({"start": run_start, "ids": run_token_ids,
                                   "payload": payload, "separator": self._fixed_joint_sep_id()})
        # JSON identity is diagnostic; retain the media capability supplied by
        # the actual preprocessing owner for both consumers.
        frame["vae_image"] = payload.get("url")
        frame["vit_image"] = payload.get("url")
        ret.update(frame)
        return frame["hash_id"]


    def _frame0_extra_fields(
        self, *, req_obj: Dict[str, Any],
        runs: List[Tuple[str, int, int, Any]],
        session_id: str, req_id: str,
    ) -> Dict[str, Any]:
        from omni_flow.control_flow import native
        binding = getattr(self, "_native_control_frame", None)
        if binding is None:
            binding = native().RustImplementation("hunyuan.control_frame", {})
            self._native_control_frame = binding
        # Pass compiler metadata only; media and user messages stay with their owner.
        compiled = {key: req_obj[key] for key in (
            "_omni_flow_full_ids_rows", "_omni_flow_dynamic_ids_rows", "_omni_flow_uncond_ids",
        ) if key in req_obj}
        return binding.transform({"request": compiled, "modalities": [run[0] for run in runs]})


    _COMPOSITE_MODALITIES = {"cond_joint_image"}


class HunyuanImage3RequestParser(HunyuanRequestAssets, RequestParser):
    def initialize_request_assets(self):
        self._is_hunyuan_image3 = True
        self._hyi3_tokenizer = None
        self._hyi3_image_processor = None
        self._hyi3_model_path = self.request_model_options.model_path
        self._joint_sep_token_id = None
        tokenizer, _ = self._ensure_hunyuan_chat_helpers()
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import native_prompt_compiler
        native_prompt_compiler(tokenizer)
        _request_policy()

    def native_graph_config(self):
        from omni_flow.compute_flow.entry.preprocess.native_graph import require_default_runtime_hooks
        require_default_runtime_hooks(self)
        from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import native_prompt_compiler_assets
        tokenizer, processor = self._ensure_hunyuan_chat_helpers()
        factors = [processor.vae_info.h_factor, processor.vae_info.w_factor]
        return "hunyuan.parse_request", {
            "compiler": native_prompt_compiler_assets(tokenizer), "policy": _request_policy_assets(),
            "gen_resolution": {"table": [[int(r.height), int(r.width)] for r in processor.gen_vae_reso_group], "factors": factors},
            "cond_resolution": {"table": [[int(r.height), int(r.width)] for r in processor.vae_reso_group], "factors": factors},
            "gen_base": int(processor.gen_vae_reso_group.base_size), "cond_base": int(processor.vae_reso_group.base_size),
            "cond_image_type": processor.cond_image_type, "cond_joint": processor.cond_token_attn_type == "joint_full",
            "end_recaption": getattr(tokenizer, "end_of_recaption_token_id", None),
            "end_think": getattr(tokenizer, "end_of_think_token_id", None),
            "think_token": getattr(tokenizer, "think_token", ""), "recaption_token": getattr(tokenizer, "recaption_token", ""),
            "cleanup": bool(getattr(tokenizer, "clean_up_tokenization_spaces", False)),
        }

    def native_request_services(self, entry):
        store = entry._media_store
        return {"forward_service": store.native_read_service()} if store is not None else {}
