# SPDX-License-Identifier: Apache-2.0
"""Startup assets and media-metadata adapters for Hunyuan serving prompts.

Generation, CoT AR and understanding token rows/encoder spans are compiled by
native_entry/src/compiler.rs. Python exports immutable vocabulary/conversation
assets once and prepares image metadata. Image-size IO and the graph parser
owner are still migration items; this module is not a fully native Entry.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Tokenizer and image-info helpers are vendored under this example. Runtime
# imports stay repository-local; the checkpoint is data only and no external
# HunyuanImage source checkout is consulted.
# ─────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────
# MiniImageProcessor — replicates only what apply_chat_template needs
# (``vae_reso_group`` for resolution lookup, ``build_gen_image_info``
# for the gen_image_info object). Avoids pulling in the full
# ``HunyuanImage3ImageProcessor`` (drags Siglip2ImageProcessorFast +
# hundreds of MB of vit processor cfg, which we don't need for prompt
# rendering).
# ─────────────────────────────────────────────────────────────────────


class MiniImageProcessor:
    def __init__(self, model_path: str):
        from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
            ResolutionGroup, Resolution, ImageInfo,
        )

        cfg_path = os.path.join(model_path, "config.json")
        with open(cfg_path) as f:
            self._cfg = json.load(f)

        cfg_base_size = self._cfg.get("image_base_size")
        conditioning_base_size = int(cfg_base_size) if cfg_base_size else 1024
        configured_base_size = os.environ.get(
            "OMNI_FLOW_HUNYUAN_IMAGE3_GENERATION_BASE_SIZE"
        )
        generation_base_size = int(
            configured_base_size
            or conditioning_base_size
        )
        # These are the immutable size tokens shipped by the model tokenizer.
        # Refuse unsupported values instead of silently snapping the output to
        # a different size than the request contract.
        if generation_base_size not in {512, 768, 1024}:
            raise ValueError(
                "HunyuanImage-3 generation base size must be one of "
                f"512, 768 or 1024, got {generation_base_size}"
            )
        self._ResolutionGroup = ResolutionGroup
        self._Resolution = Resolution
        self._ImageInfo = ImageInfo

        vae_factor = self._cfg.get("vae_downsample_factor") or [16, 16]
        vae_h_factor = int(vae_factor[0])
        vae_w_factor = int(vae_factor[1])
        # ResolutionGroup accepts a single alignment for both axes.  Use the
        # common VAE alignment so every bucket can pass all encoder
        # downsampling stages.  This matters for scaled extra buckets: for
        # example 720 * 0.5 is 360, which reaches an odd 45-pixel feature map
        # before the final 2x downsample and fails in DownsampleDCAE.
        vae_alignment = math.lcm(vae_h_factor, vae_w_factor)
        def _build_resolution_group(base_size: int):
            scale = base_size / 1024.0

            def _sc(s: str) -> str:
                w, h = s.split("x")
                scaled_w = max(
                    vae_alignment,
                    (int(int(w) * scale) + vae_alignment // 2)
                    // vae_alignment
                    * vae_alignment,
                )
                scaled_h = max(
                    vae_alignment,
                    (int(int(h) * scale) + vae_alignment // 2)
                    // vae_alignment
                    * vae_alignment,
                )
                return f"{scaled_w}x{scaled_h}"

            return ResolutionGroup(
                base_size=base_size,
                align=vae_alignment,
                extra_resolutions=[
                    Resolution(_sc("1024x768")),
                    Resolution(_sc("1280x720")),
                    Resolution(_sc("768x1024")),
                    Resolution(_sc("720x1280")),
                ],
            )

        # Conditional images are part of the checkpoint's learned input
        # contract and remain on the official 1024-base resolution group.  A
        # lower generation resolution must not also shrink conditional VAE
        # latents or change their <img_size_*> tokens.  In particular, the
        # SigLIP branch remains 1024-based, so sharing the generation group
        # here would create inconsistent VAE/ViT metadata for a joint image.
        self.vae_reso_group = _build_resolution_group(conditioning_base_size)
        self.gen_vae_reso_group = _build_resolution_group(generation_base_size)
        from omni_flow.control_flow import native
        self._native_gen_resolution = native().RustImplementation("hunyuan.resolution", {
            "table": [(int(r.height), int(r.width)) for r in self.gen_vae_reso_group],
            "factors": [vae_h_factor, vae_w_factor],
        })
        self._native_cond_resolution = native().RustImplementation("hunyuan.resolution", {
            "table": [(int(r.height), int(r.width)) for r in self.vae_reso_group],
            "factors": [vae_h_factor, vae_w_factor],
        })
        patch_size = int(self._cfg.get("patch_size") or 1)
        self.vae_info = type(
            "_VAEInfo", (),
            {"h_factor": vae_h_factor, "w_factor": vae_w_factor,
             "patch_size": patch_size},
        )()
        # Keep the conditioning layout flags aligned with the full official
        # image processor. Prompt segmentation needs both values to decide
        # whether VAE + separator + ViT form one joint attention block.
        self.cond_image_type: str = str(
            self._cfg.get("cond_image_type") or "vae_vit"
        )
        cond_token_attn_type = self._cfg.get("cond_token_attn_type")
        if not cond_token_attn_type:
            raise ValueError(
                f"HunyuanImage-3 model config {cfg_path!r} is missing "
                "'cond_token_attn_type'; refusing to guess the conditional-image "
                "attention layout"
            )
        self.cond_token_attn_type = str(cond_token_attn_type)

    def build_gen_image_info(self, image_size, add_guidance_token=False, add_timestep_r_token=False):
        h, w = int(image_size[0]), int(image_size[1])
        selected = self._native_gen_resolution.transform({"size": [h, w]})
        image_width, image_height = selected["width"], selected["height"]
        token_height = selected["token_height"]
        token_width = selected["token_width"]
        base_size, ratio_idx = self.gen_vae_reso_group.base_size, selected["index"]
        return self._ImageInfo(
            image_type="gen_image", image_width=image_width, image_height=image_height,
            token_width=token_width, token_height=token_height,
            base_size=base_size, ratio_index=ratio_idx,
            add_guidance_token=add_guidance_token,
            add_timestep_r_token=add_timestep_r_token,
        )


# ─────────────────────────────────────────────────────────────────────
# Tokenizer cache — shared across all callers in a process. Loading the
# Hunyuan tokenizer + patching the BPE backend takes ~1-2 sec and
# pulls in tokenizer.json (~10MB). Doing it once per process is
# enough; the resulting tokenizer is read-only.
# ─────────────────────────────────────────────────────────────────────


_TOKENIZER_CACHE: Dict[str, Any] = {}
_PROCESSOR_CACHE: Dict[str, MiniImageProcessor] = {}
_LOCK = threading.Lock()


def _patch_backend_tokenizer(hf_tokenizer, model_path: str) -> None:
    """Restore pre_tokenizer / decoder / model dropped by transformers 5.x.

    Without this, BPE no longer runs and ``encode("photo")`` falls
    through to per-byte ids.
    """
    import tokenizers
    try:
        raw = tokenizers.Tokenizer.from_file(
            os.path.join(model_path, "tokenizer.json")
        )
    except Exception as e:
        logger.warning(
            "[hunyuan3_chat] could not reload tokenizer.json for BPE "
            "patch: %s — proceeding without patch", e,
        )
        return
    bt = hf_tokenizer.backend_tokenizer
    merges_count = 0
    try:
        merges_count = len(bt.model.merges) if hasattr(bt.model, "merges") else 0
    except Exception:
        pass
    needs_patch = (
        bt.pre_tokenizer is None or bt.decoder is None or merges_count == 0
    )
    if not needs_patch:
        return
    bt.pre_tokenizer = raw.pre_tokenizer
    bt.decoder = raw.decoder
    bt.model = raw.model
    if raw.normalizer is not None:
        bt.normalizer = raw.normalizer


def load_hunyuan_tokenizer(model_path: str):
    """Return a process-cached, BPE-patched ``HunyuanImage3TokenizerFast``."""
    with _LOCK:
        cached = _TOKENIZER_CACHE.get(model_path)
        if cached is not None:
            return cached
        from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
            HunyuanImage3TokenizerFast,
        )
        tk = HunyuanImage3TokenizerFast.from_pretrained(
            model_path, sequence_template="instruct",
        )
        _patch_backend_tokenizer(tk, model_path)
        _TOKENIZER_CACHE[model_path] = tk
        logger.info(
            "[hunyuan3_chat] loaded Hunyuan tokenizer from %s "
            "(vocab_size=%d)", model_path, tk.vocab_size,
        )
        return tk


def load_hunyuan_processor(model_path: str) -> MiniImageProcessor:
    with _LOCK:
        cached = _PROCESSOR_CACHE.get(model_path)
        if cached is not None:
            return cached
        proc = MiniImageProcessor(model_path)
        _PROCESSOR_CACHE[model_path] = proc
        return proc


# ─────────────────────────────────────────────────────────────────────
# Cond image stub builder
#
# Each cond image's chat-template placeholder layout depends on
# cond_image_type (vae / vit / vae_vit). For vae_vit (HF Instruct ckpt
# default) the chat template emits ``<boi><img>×K<eoi>`` where
# K = vae_token_count + vit_token_count, and a ``<joint_img_sep>``
# inside.
#
# For prompt rendering all we need is a stub object with:
#   .image_type
#   .section_type ("cond_vae_image" / "cond_vit_image" / "cond_joint_image")
#   .i (ImageInfo or JointImageInfo carrying token_height/width)
# The chat template never reads pixel data off the stub.
# ─────────────────────────────────────────────────────────────────────


def build_cond_image_stub(
    *,
    vae_token_h: int,
    vae_token_w: int,
    vit_token_count: int,
    image_h: int,
    image_w: int,
    cond_image_type: str = "vae_vit",
    base_size: Optional[int] = None,
    ratio_index: Optional[int] = None,
    add_cond_timestep_token: bool = True,
):
    """Synthesize a stub `CondImage`-shaped object for one cond image.

    Returns an object whose attribute surface (`.image_type`,
    `.section_type`, `.i`) matches what ``apply_chat_template``
    inspects when rendering cond image placeholder runs.

    ``base_size`` / ``ratio_index`` MUST be supplied for the vae section:
    the chat template renders ``add_image_shape_token`` →
    ``_add_image_meta_info_token`` (tokenization_hunyuan_image_3.py:789)
    which calls ``size_token_id(base_size)`` / ``ratio_token_id(ratio_idx)``.
    A ``None`` ``base_size`` yields a ``None`` token id and crashes the
    downstream ``torch.tensor(...)``. Compute them via
    ``image_processor.vae_reso_group.get_base_size_and_ratio_index(w, h)``.
    """
    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.tokenization_hunyuan_image_3 import (
        ImageInfo, JointImageInfo,
    )

    vae_info = ImageInfo(
        image_type="vae",
        token_height=int(vae_token_h), token_width=int(vae_token_w),
        image_height=int(image_h), image_width=int(image_w),
        base_size=int(base_size) if base_size is not None else None,
        ratio_index=int(ratio_index) if ratio_index is not None else None,
        # Official understand path emits <boi><img_size><img_ratio><timestep>
        # before the VAE tokens (cond image is a clean t=0 image). The joint
        # image inherits this flag from the VAE info (JointImageInfo). The raw
        # learned embedding of <timestep> is never used — the model overwrites
        # that position with timestep_emb(t=0); see HunyuanImage3ForCausalLM.
        add_timestep_token=bool(add_cond_timestep_token),
        add_image_shape_token=True,
        use_front_boi_token=True,
    )
    vit_info = ImageInfo(
        image_type="vit",
        token_height=1, token_width=int(vit_token_count),
        image_height=int(image_h), image_width=int(image_w),
        add_timestep_token=False,
        add_image_shape_token=True,
        use_front_boi_token=True,
    )

    _Stub = type("_StubCondImage", (), {})
    obj = _Stub()
    if cond_image_type == "vae_vit":
        obj.image_type = "vae_vit"
        obj.section_type = "cond_joint_image"
        obj.i = JointImageInfo(vae_info, vit_info)
    elif cond_image_type == "vae":
        obj.image_type = "vae"
        obj.section_type = "cond_vae_image"
        obj.i = vae_info
    elif cond_image_type == "vit":
        obj.image_type = "vit"
        obj.section_type = "cond_vit_image"
        obj.i = vit_info
    else:
        raise ValueError(
            f"cond_image_type must be vae_vit/vae/vit, got {cond_image_type!r}"
        )
    return obj


def vae_token_count_for_size(image_h: int, image_w: int,
                             vae_factor: int = 16) -> Tuple[int, int]:
    """Compute (token_h, token_w) of a cond image after VAE encode +
    /vae_factor-aligned resize. Mirrors decoder Role's
    ``encode_cond_image._resize_for_vae`` math so chat-template
    placeholders match the actual VAE latent count."""
    h = max(vae_factor, (int(image_h) // vae_factor) * vae_factor)
    w = max(vae_factor, (int(image_w) // vae_factor) * vae_factor)
    return h // vae_factor, w // vae_factor


def peek_image_size(src: str) -> Optional[Tuple[int, int]]:
    """Read just an image's pixel (h, w) without loading it into a
    tensor. Returns None on decode failure (caller falls back to
    request defaults).
    """
    from PIL import Image
    import base64 as _b64
    import io as _io
    try:
        if src.startswith("omniflow-media://"):
            from omni_flow.compute_flow.encoder.vision_encoder.image_io import (
                image_size,
            )

            w, h = image_size(src)
            return int(h), int(w)
        if src.startswith("data:"):
            _, payload = src.split(",", 1)
            buf = _io.BytesIO(_b64.b64decode(payload))
            img = Image.open(buf)
        elif src.startswith("file://"):
            img = Image.open(src[len("file://"):])
        elif src.startswith("http://") or src.startswith("https://"):
            return None  # remote fetch out of scope here
        else:
            img = Image.open(src)
        w, h = img.size
        return int(h), int(w)
    except Exception as e:
        logger.warning(
            "[hunyuan3_chat] peek_image_size failed for %s: %s",
            src[:80], e,
        )
        return None


# ─────────────────────────────────────────────────────────────────────
# Top-level helpers consumed by ``_messages_to_prompt_ids``.
# ─────────────────────────────────────────────────────────────────────


def _extract_cond_image_urls(messages: List[Dict[str, Any]]) -> List[str]:
    """Walk message_list (含 user uploads + assistant 历史生图回流)
    按时间序提取所有 ``image_url.url`` 字符串。同 entry 端的
    `_extract_cond_image_urls`，集中放这里供 LLM Role 复用。"""
    urls: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for chunk in c:
            if not isinstance(chunk, dict):
                continue
            if chunk.get("type") != "image_url":
                continue
            url_obj = chunk.get("image_url") or {}
            url = url_obj.get("url") if isinstance(url_obj, dict) else url_obj
            if url:
                # Preserve consumer-local media authority carried by str subclasses.
                urls.append(url if isinstance(url, str) else str(url))
    return urls


def build_cond_images_meta_from_messages(
    messages: List[Dict[str, Any]], default_h: int, default_w: int,
    image_processor: Optional["MiniImageProcessor"] = None,
) -> Tuple[List[str], List[Dict[str, int]]]:
    """For each ``image_url`` chunk in messages, peek its pixel size and
    compute the (vae_token_h, vae_token_w, vit_token_count) tuple chat
    template needs. SigLIP2 naflex always produces 1024 ViT tokens.
    Returns (urls, meta_list).

    When ``image_processor`` is given, each meta also carries
    ``base_size`` / ``ratio_index`` (from
    ``vae_reso_group.get_base_size_and_ratio_index(w, h)``) so the cond
    vae section renders its ``<img_size_*>`` / ``<img_ratio_*>`` shape
    tokens — without them ``size_token_id(None)`` crashes (see
    ``build_cond_image_stub``)."""
    urls = _extract_cond_image_urls(messages)
    meta: List[Dict[str, int]] = []
    for u in urls:
        sz = peek_image_size(u)
        if sz is None:
            img_h, img_w = default_h, default_w
        else:
            img_h, img_w = sz
        # VAE token count MUST be computed from the resolution the cond image
        # is actually resized to before VAE encode — the official path aligns
        # each cond image to its ``vae_reso_group`` target (a base_size≈1024
        # bucket), NOT the raw pixel size. Using the raw size under-resolves
        # the latent grid (e.g. 643×654 → 40×40=1600 instead of 1024×1024 →
        # 64×64=4096), so the LLM sees a blurry/low-res image and describes it
        # as "pixelated". The decoder Role's ``_resize_for_vae`` resizes to the
        # SAME ``get_target_size`` so placeholder count == actual latent count.
        if image_processor is not None:
            selected = image_processor._native_cond_resolution.transform({"size": [img_h, img_w]})
            vae_th, vae_tw = selected["token_height"], selected["token_width"]
        else:
            vae_th, vae_tw = vae_token_count_for_size(img_h, img_w)
        m: Dict[str, int] = {
            "vae_token_h": vae_th, "vae_token_w": vae_tw,
            "vit_token_count": 1024,
            "image_h": img_h, "image_w": img_w,
        }
        if image_processor is not None:
            m["base_size"] = int(image_processor.vae_reso_group.base_size)
            m["ratio_index"] = selected["index"]
        meta.append(m)
    return urls, meta


def resolve_image_size_from_ratio_token(
    tokenizer, image_processor: MiniImageProcessor, ratio_token_id: int,
) -> Optional[Tuple[int, int]]:
    """Map a model-emitted ``<img_ratio_X>`` token id to the (height, width)
    it selects in ``image_processor.vae_reso_group``.

    HunyuanImage-3 ``image_size="auto"``: the AR samples a ratio token whose
    ratio_index is a direct index into ``vae_reso_group`` (the same index
    ``get_base_size_and_ratio_index`` would return). ``get_all_ratio_token_ids``
    yields token ids in ratio_index order, so we invert that to a dict and look
    up the index. A token outside a successfully loaded table is not a ratio
    token. The ``start_ratio_token_id`` + other-slices arithmetic is only a
    compatibility fallback for tokenizers that cannot provide the table.
    Returns ``None`` on failure (caller keeps the request's default H/W).
    """
    try:
        all_ids = list(tokenizer.get_all_ratio_token_ids())
    except Exception as e:
        logger.warning("[hunyuan3_chat] get_all_ratio_token_ids failed: %s", e)
        all_ids = None

    if all_ids is not None:
        try:
            height, width = image_processor._native_gen_resolution.transform({
                "ratio_ids": [int(value) for value in all_ids],
                "tokens": [int(ratio_token_id)],
            })
            return int(height), int(width)
        except ValueError:
            return None
    else:
        # Fallback: contiguous main range anchored at start_ratio_token_id,
        # plus the small "other slices" range (HunyuanImage-3-Instruct maps
        # <img_ratio_0..32> contiguously then a separate <img_ratio_33+>
        # range — see tokenization_hunyuan_image_3.py L611-L618).
        start_ratio = int(getattr(tokenizer, "start_ratio_token_id", 0) or 0)
        ratio_index = int(ratio_token_id) - start_ratio
        if ratio_index < 0:
            cumulative = 33
            for slc in getattr(tokenizer, "ratio_token_other_slices", []) or []:
                if isinstance(slc, tuple) and len(slc) == 2:
                    s, e = int(slc[0]), int(slc[1])
                    if s <= int(ratio_token_id) < e:
                        ratio_index = cumulative + (int(ratio_token_id) - s)
                        break
                    cumulative += (e - s)
                else:
                    if int(ratio_token_id) == int(slc):
                        ratio_index = cumulative
                        break
                    cumulative += 1
    group = getattr(
        image_processor, "gen_vae_reso_group", image_processor.vae_reso_group
    )
    n = len(group) if hasattr(group, "__len__") else None
    if ratio_index is None or (n is not None and not (0 <= ratio_index < n)):
        logger.warning(
            "[hunyuan3_chat] resolve_image_size: ratio_index=%r out of range "
            "[0,%r) for ratio_token_id=%d", ratio_index, n, ratio_token_id,
        )
        return None
    reso = group[ratio_index]
    h, w = int(reso.height), int(reso.width)
    logger.info(
        "[hunyuan3_chat] resolve_image_size: ratio_token_id=%d → ratio_index=%d "
        "→ (h=%d, w=%d)", int(ratio_token_id), int(ratio_index), h, w,
    )
    return h, w


def native_prompt_compiler_assets(tokenizer):
    conversation = tokenizer.conversation
    ids = {name: int(getattr(tokenizer, name + "_token_id"))
           for name in ("bos", "pad", "img", "boi", "eoi", "cfg", "timestep", "joint_img_sep")}
    return {
        "tokenizer_json": tokenizer.backend_tokenizer.to_str(), "ids": ids,
        "sizes": {str(size): int(tokenizer.size_token_id(size)) for size in (512, 768, 1024)},
        "ratios": [int(token) for token in tokenizer.get_all_ratio_token_ids()],
        "user_prefix": conversation.get_role_prefix(conversation.roles[0]),
        "assistant_prefix": conversation.get_role_prefix(conversation.roles[1]),
        "separator": conversation.sep,
    }


def native_prompt_compiler(tokenizer):
    """Export immutable checkpoint assets once, during Entry startup."""
    from omni_flow.control_flow import native
    compiler = getattr(tokenizer, "_omni_native_prompt_compiler", None)
    if compiler is None:
        compiler = native().RustImplementation("hunyuan.compile_prompt", native_prompt_compiler_assets(tokenizer))
        tokenizer._omni_native_prompt_compiler = compiler
    return compiler


def _compile_native_prompt(tokenizer, image_processor, messages, *, mode, bot_task,
                           cfg_factor, system_prompt, cond_image_type, height=1024,
                           width=1024, cot_text=None, cond_timestep=True, joint=True,
                           cond_as_assistant_turn=False):
    """Thin asset/metadata bridge to the example Rust serving compiler."""
    compiler = native_prompt_compiler(tokenizer)
    parts = []
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(chunk.get("text", "") for chunk in content
                         if isinstance(chunk, dict) and chunk.get("type") == "text")
    _, metadata = build_cond_images_meta_from_messages(
        messages, default_h=height, default_w=width, image_processor=image_processor)
    generation = (image_processor.build_gen_image_info((height, width),
        add_guidance_token=False, add_timestep_r_token=False) if mode == "gen_image" else None)
    generation_fields = ({name: int(getattr(generation, name)) for name in
        ("token_height", "token_width", "base_size", "ratio_index")} if generation else None)
    result = compiler.transform({"prompt": "".join(parts), "images": metadata,
        "mode": mode, "bot_task": bot_task, "cfg_factor": cfg_factor,
        "system_prompt": system_prompt, "cond_image_type": cond_image_type or image_processor.cond_image_type,
        "cond_timestep": cond_timestep, "joint": joint, "cot_text": cot_text,
        "generation": generation_fields, "cond_as_assistant_turn": cond_as_assistant_turn})
    return result["rows"], generation, metadata, result["segments"]


def tokenize_for_gen_image(*, tokenizer, image_processor, messages, height, width,
                           bot_task="image", cfg_factor=1, system_prompt=None,
                           cond_image_type=None, cot_text=None):
    return _compile_native_prompt(tokenizer, image_processor, messages,
        mode="gen_image", bot_task=bot_task, cfg_factor=cfg_factor,
        system_prompt=system_prompt, cond_image_type=cond_image_type,
        height=height, width=width, cot_text=cot_text,
        joint=image_processor.cond_token_attn_type == "joint_full")


def tokenize_for_cot_ar(*, tokenizer, image_processor, messages, bot_task="think_recaption",
                        cfg_factor=1, system_prompt=None, cond_image_type=None,
                        emit_joint_segment=False, add_cond_timestep_token=True,
                        cond_as_assistant_turn=False):
    rows, _, metadata, segments = _compile_native_prompt(tokenizer, image_processor, messages,
        mode="gen_text", bot_task=(bot_task or "think").split("_")[0], cfg_factor=cfg_factor,
        system_prompt=system_prompt, cond_image_type=cond_image_type,
        cond_timestep=add_cond_timestep_token, joint=emit_joint_segment,
        cond_as_assistant_turn=cond_as_assistant_turn)
    return rows, metadata, segments


def tokenize_for_understand(*, tokenizer, image_processor, messages, cfg_factor=1,
                            system_prompt=None, cond_image_type=None):
    return tokenize_for_cot_ar(tokenizer=tokenizer, image_processor=image_processor,
        messages=messages, bot_task="auto", cfg_factor=cfg_factor,
        system_prompt=system_prompt, cond_image_type=cond_image_type,
        emit_joint_segment=True, add_cond_timestep_token=True)
