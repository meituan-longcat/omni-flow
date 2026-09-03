# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 chat-template and conditional-image helpers.

These helpers are owned by the Hunyuan LLM preprocess path:

  1. Loading the upstream ``HunyuanImage3TokenizerFast`` (BPE patch
     for transformers 5.x compat) + the ad-hoc image_processor stub
     that exposes ``vae_reso_group`` / ``build_gen_image_info``.
  2. Synthesizing ``CondImage`` stubs from cond-image metadata so
     ``apply_chat_template(batch_message_list=..., batch_cond_images=...)``
     can emit the right number of ``<boi><img>×N<eoi>`` placeholder runs.
  3. Driving ``apply_chat_template`` in ``mode="gen_image"`` for the
     generate path.

The e2e graph pipes user requests through ``llm.parse_request`` (which
internally calls ``_messages_to_prompt_ids``); when the request's
``input_extra_infos.mode == "gen_image"`` the LLM Role uses these
helpers to produce the model input IDs. Entry does not import model assets or
interpret media.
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
        image_width, image_height = self.gen_vae_reso_group.get_target_size(w, h)
        token_height = image_height // self.vae_info.h_factor
        token_width = image_width // self.vae_info.w_factor
        base_size, ratio_idx = self.gen_vae_reso_group.get_base_size_and_ratio_index(w, h)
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
    add_cond_timestep_token: bool = False,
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
        #
        # Scoped to the understand path only (add_cond_timestep_token). The
        # DiT/gen path (tokenize_for_gen_image) leaves it False: its forward
        # runs in dit_mode where the cond-timestep scatter is intentionally
        # skipped, so emitting the token there would leave it with a raw
        # (wrong) embedding. Keeping gen/auto byte-for-byte unchanged.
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
                urls.append(str(url))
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
            tgt_w, tgt_h = image_processor.vae_reso_group.get_target_size(
                img_w, img_h,
            )
            h_factor = int(getattr(image_processor.vae_info, "h_factor", 16))
            w_factor = int(getattr(image_processor.vae_info, "w_factor", 16))
            vae_th = int(tgt_h) // h_factor
            vae_tw = int(tgt_w) // w_factor
        else:
            vae_th, vae_tw = vae_token_count_for_size(img_h, img_w)
        m: Dict[str, int] = {
            "vae_token_h": vae_th, "vae_token_w": vae_tw,
            "vit_token_count": 1024,
            "image_h": img_h, "image_w": img_w,
        }
        if image_processor is not None:
            base_size, ratio_index = (
                image_processor.vae_reso_group.get_base_size_and_ratio_index(
                    img_w, img_h,
                )
            )
            m["base_size"] = int(base_size)
            m["ratio_index"] = int(ratio_index)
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
        ratio_index = {
            int(token_id): index for index, token_id in enumerate(all_ids)
        }.get(int(ratio_token_id))
        if ratio_index is None:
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


def tokenize_for_gen_image(
    *,
    tokenizer,
    image_processor: MiniImageProcessor,
    messages: List[Dict[str, Any]],
    height: int,
    width: int,
    bot_task: str = "image",
    cfg_factor: int = 1,
    system_prompt: Optional[str] = None,
    cond_image_type: Optional[str] = None,
    cot_text: Optional[str] = None,
) -> Tuple[List[List[int]], Any, List[Dict[str, int]], List[Dict[str, int]]]:
    """Apply chat template in mode=gen_image with cond images.

    Returns ``(rows, gen_image_info, cond_image_meta, row0_segments)`` where:
      - rows: list-of-lists of int ids (length == cfg_factor)
      - gen_image_info: ImageInfo describing the gen_image block
      - cond_image_meta: per-cond-image {vae_token_h/w, vit_token_count,
        image_h/w} — caller uses to compute total vae_token_lengths
      - row0_segments: ordered list of ``{kind, start, end}`` covering
        the first row's image-bearing spans. In ``vae_vit + joint_full``
        mode VAE, separator and ViT are represented by one
        ``cond_joint_image`` segment; other modes use separate
        ``cond_vae_image`` / ``cond_vit_image`` segments. The generated
        image uses ``gen_trailing``;
        ``[start, end)`` are token indices into ``rows[0]``. Lets
        downstream preprocess split the prompt into runs without
        re-classifying ``<img>`` tokens by id (which conflates
        cond image and DiT trailing in HunyuanImage-3 — both share
        ``img_token_id``).
    """
    cond_image_type = cond_image_type or image_processor.cond_image_type

    # Extract user-text (joining all user-text chunks across messages
    # preserves chat content while letting cond image stubs ride in
    # batch_cond_images instead of as inline image chunks).
    user_text_parts: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            user_text_parts.append(c)
        elif isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    user_text_parts.append(chunk.get("text", ""))
    prompt = "".join(user_text_parts)

    _urls, cond_meta = build_cond_images_meta_from_messages(
        messages, default_h=height, default_w=width,
        image_processor=image_processor,
    )
    stub_objs = [
        build_cond_image_stub(
            vae_token_h=ci["vae_token_h"], vae_token_w=ci["vae_token_w"],
            vit_token_count=ci["vit_token_count"],
            image_h=ci["image_h"], image_w=ci["image_w"],
            cond_image_type=cond_image_type,
            base_size=ci.get("base_size"), ratio_index=ci.get("ratio_index"),
        )
        for ci in cond_meta
    ]

    gen_image_info = image_processor.build_gen_image_info(
        (height, width),
        add_guidance_token=False,
        add_timestep_r_token=False,
    )

    kwargs = dict(
        batch_prompt=[prompt],
        mode="gen_image",
        batch_gen_image_info=[gen_image_info],
        batch_system_prompt=[system_prompt] if system_prompt else [None],
        max_length=None,
        bot_task=bot_task,
        image_base_size=image_processor.gen_vae_reso_group.base_size,
        sequence_template="instruct",
        cfg_factor=cfg_factor,
    )
    if cot_text:
        # AR-generated think/recaption injected as an assistant CoT message
        # so the DiT conditions on the rewritten caption (HF parity, see
        # tokenization_hunyuan_image_3.py:1523-1524 / get_cot_sections).
        kwargs["batch_cot_text"] = [cot_text]
    if stub_objs:
        kwargs["batch_cond_images"] = [stub_objs]

    out = tokenizer.apply_chat_template(**kwargs)
    tok_out = out["output"]
    tokens = tok_out.tokens
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    rows: List[List[int]] = []
    for r in range(tokens.shape[0]):
        ids = tokens[r].tolist()
        while ids and ids[-1] == pad_id:
            ids.pop()
        rows.append(ids)

    # Extract row[0]'s image-bearing segments from the tokenizer's
    # slices side-output (the source of truth: tokenizer knows which
    # <img>-id tokens are cond vae vs cond vit vs gen trailing because
    # it placed them itself). row0_len caps the range — pad tokens past
    # it have already been stripped from ids. Each segment also carries
    # the (token_height, token_width) HF uses to drive 2D mRoPE.
    #
    # ``apply_chat_template`` batches per-row outputs by appending each
    # row's slice list into a parent list (tokenization_hunyuan_image_3.py
    # L1672-1673), so ``tok_out.<X>_image_slices`` is ``list[list[slice]]``.
    # We only consume row 0 (cfg cond row) here.
    row0_len = len(rows[0]) if rows else 0

    def _row0_in_range(s: slice) -> bool:
        return s is not None and 0 <= int(s.start) < row0_len

    def _row0_slices(attr: str) -> List[slice]:
        v = getattr(tok_out, attr, None)
        if not v:
            return []
        # Batched layout: list[list[slice]] (one inner list per row).
        if v and isinstance(v[0], list):
            return list(v[0])
        # Single-row layout: list[slice].
        return list(v)

    segments: List[Dict[str, int]] = []
    # cond_vae / cond_vit shapes come from per-image cond_meta in the
    # order that the chat-template emitted them (joint mode appends
    # vae then vit per image; vit-only mode skips vae; vae-only skips vit).
    vae_shape_iter = iter([
        (int(ci["vae_token_h"]), int(ci["vae_token_w"]))
        for ci in cond_meta
    ])
    vit_shape_iter = iter([
        # ViT side is 1×N (single row of N visual tokens), matching the
        # ImageInfo built in ``build_cond_image_stub`` (token_height=1,
        # token_width=vit_token_count).
        (1, int(ci["vit_token_count"]))
        for ci in cond_meta
    ])
    gen_shape = (
        int(gen_image_info.token_height),
        int(gen_image_info.token_width),
    )
    for kind, attr in (
        ("cond_vae_image", "vae_image_slices"),
        ("cond_vit_image", "vit_image_slices"),
        ("gen_trailing",   "gen_image_slices"),
    ):
        for s in _row0_slices(attr):
            if not _row0_in_range(s):
                continue
            start = int(s.start)
            end = min(int(s.stop), row0_len)
            if end <= start:
                continue
            if kind == "cond_vae_image":
                shape = next(vae_shape_iter, gen_shape)
            elif kind == "cond_vit_image":
                shape = next(vit_shape_iter, gen_shape)
            else:
                shape = gen_shape
            segments.append({
                "kind": kind, "start": start, "end": end,
                "token_h": int(shape[0]), "token_w": int(shape[1]),
            })
    segments.sort(key=lambda d: d["start"])

    # ``vae_vit + joint_full`` must be one composite prefix frame, exactly
    # like the CoT/understand path below. Keeping VAE and ViT as independent
    # frames lets the one-token separator participate in join_input while
    # the two encoder outputs arrive on different graph activations. The
    # resulting DiT prefix then contains neither conditional-image embedding.
    if (
        cond_image_type == "vae_vit"
        and image_processor.cond_token_attn_type == "joint_full"
    ):
        vae_segments = [s for s in segments if s["kind"] == "cond_vae_image"]
        vit_segments = [s for s in segments if s["kind"] == "cond_vit_image"]
        other_segments = [
            s for s in segments
            if s["kind"] not in ("cond_vae_image", "cond_vit_image")
        ]
        if len(vae_segments) != len(vit_segments):
            raise ValueError(
                "gen_image joint segment count mismatch: "
                f"vae={len(vae_segments)} vit={len(vit_segments)}"
            )
        joint_segments: List[Dict[str, int]] = []
        for vae_seg, vit_seg in zip(vae_segments, vit_segments):
            if int(vae_seg["end"]) >= int(vit_seg["start"]):
                raise ValueError(
                    "gen_image joint segment order is invalid: "
                    f"vae={vae_seg} vit={vit_seg}"
                )
            joint_segments.append({
                "kind": "cond_joint_image",
                "start": int(vae_seg["start"]),
                "end": int(vit_seg["end"]),
                "vae_start": int(vae_seg["start"]),
                "vae_end": int(vae_seg["end"]),
                "vit_start": int(vit_seg["start"]),
                "vit_end": int(vit_seg["end"]),
                "vae_token_h": int(vae_seg["token_h"]),
                "vae_token_w": int(vae_seg["token_w"]),
                "vit_token_h": int(vit_seg["token_h"]),
                "vit_token_w": int(vit_seg["token_w"]),
            })
        segments = sorted(other_segments + joint_segments, key=lambda d: d["start"])

    return rows, gen_image_info, cond_meta, segments


def tokenize_for_cot_ar(
    *,
    tokenizer,
    image_processor: MiniImageProcessor,
    messages: List[Dict[str, Any]],
    bot_task: str = "think_recaption",
    cfg_factor: int = 1,
    system_prompt: Optional[str] = None,
    cond_image_type: Optional[str] = None,
    emit_joint_segment: bool = False,
    add_cond_timestep_token: bool = False,
    cond_as_assistant_turn: bool = False,
) -> Tuple[List[List[int]], List[Dict[str, int]], List[Dict[str, int]]]:
    """Apply chat template in ``mode="gen_text"`` for the auto-path AR
    (chain-of-thought) stage.

    Builds the prompt ``[system][user(+cond image stubs)][<bot_prefix>]``
    where the assistant prefix is ``<think>`` / ``<recaption>`` per
    ``first_bot_task = bot_task.split("_")[0]`` (mirrors HF
    modeling_hunyuan_image_3.py:3281 / tokenization L1432-1438). Unlike
    ``tokenize_for_gen_image`` there is NO gen_image trailing block — the
    model AR-generates think→recaption→ratio over this prompt, and the
    real gen_image (DiT) prompt is rebuilt later by generate's
    ``_on_trigger_token`` hook at the model-predicted ratio size.

    Returns ``(rows, cond_image_meta, row0_segments)``; ``row0_segments``
    covers only the cond-image spans (``cond_vae_image`` / ``cond_vit_image``).
    """
    cond_image_type = cond_image_type or image_processor.cond_image_type
    first_bot_task = (bot_task or "think").split("_")[0]

    user_text_parts: List[str] = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, str):
            user_text_parts.append(c)
        elif isinstance(c, list):
            for chunk in c:
                if isinstance(chunk, dict) and chunk.get("type") == "text":
                    user_text_parts.append(chunk.get("text", ""))
    prompt = "".join(user_text_parts)

    _urls, cond_meta = build_cond_images_meta_from_messages(
        messages, default_h=1024, default_w=1024,
        image_processor=image_processor,
    )
    stub_objs = [
        build_cond_image_stub(
            vae_token_h=ci["vae_token_h"], vae_token_w=ci["vae_token_w"],
            vit_token_count=ci["vit_token_count"],
            image_h=ci["image_h"], image_w=ci["image_w"],
            cond_image_type=cond_image_type,
            base_size=ci.get("base_size"), ratio_index=ci.get("ratio_index"),
            add_cond_timestep_token=add_cond_timestep_token,
        )
        for ci in cond_meta
    ]

    if cond_as_assistant_turn and stub_objs:
        # Understand path: render each cond image as its own LEADING
        # assistant turn (role="assistant"), with the user's question in a
        # SEPARATE following user turn — matching the official inference path
        # (modeling_hunyuan_image_3.py prepare_message_list:2593 reassigns
        # input images to role="assistant"). The convenience
        # batch_prompt+batch_cond_images path instead inlines the image into
        # the user turn (apply_chat_template:1515-1521 → role="user"), a
        # layout the released checkpoint was not trained on for TI2T.
        message_list: List[Dict[str, Any]] = []
        if system_prompt:
            message_list.append(
                dict(role="system", type="text", content=system_prompt)
            )
        for stub in stub_objs:
            message_list.append(
                dict(role="assistant", type=stub.section_type, content=stub.i)
            )
        message_list.append(dict(role="user", type="text", content=prompt))
        kwargs = dict(
            batch_message_list=[message_list],
            mode="gen_text",
            max_length=None,
            bot_task=first_bot_task,
            add_assistant_prefix=True,
            image_base_size=image_processor.gen_vae_reso_group.base_size,
            sequence_template="instruct",
            cfg_factor=cfg_factor,
        )
    else:
        kwargs = dict(
            batch_prompt=[prompt],
            mode="gen_text",
            batch_gen_image_info=[None],
            batch_system_prompt=[system_prompt] if system_prompt else [None],
            max_length=None,
            bot_task=first_bot_task,
            add_assistant_prefix=True,
            image_base_size=image_processor.gen_vae_reso_group.base_size,
            sequence_template="instruct",
            cfg_factor=cfg_factor,
        )
        if stub_objs:
            kwargs["batch_cond_images"] = [stub_objs]

    out = tokenizer.apply_chat_template(**kwargs)
    tok_out = out["output"]
    tokens = tok_out.tokens
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    rows: List[List[int]] = []
    for r in range(tokens.shape[0]):
        ids = tokens[r].tolist()
        while ids and ids[-1] == pad_id:
            ids.pop()
        rows.append(ids)

    row0_len = len(rows[0]) if rows else 0

    def _row0_in_range(s: slice) -> bool:
        return s is not None and 0 <= int(s.start) < row0_len

    def _row0_slices(attr: str) -> List[slice]:
        v = getattr(tok_out, attr, None)
        if not v:
            return []
        if v and isinstance(v[0], list):
            return list(v[0])
        return list(v)

    segments: List[Dict[str, int]] = []
    vae_shapes = [
        (int(ci["vae_token_h"]), int(ci["vae_token_w"])) for ci in cond_meta
    ]
    vit_shapes = [(1, int(ci["vit_token_count"])) for ci in cond_meta]

    def _in_range_spans(attr: str) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for s in _row0_slices(attr):
            if not _row0_in_range(s):
                continue
            start = int(s.start)
            end = min(int(s.stop), row0_len)
            if end > start:
                out.append((start, end))
        return out

    vae_spans = _in_range_spans("vae_image_slices")
    vit_spans = _in_range_spans("vit_image_slices")

    if emit_joint_segment and vae_spans and vit_spans:
        # Joint ``vae_vit``: pair vae span i with vit span i (same cond
        # image). The two image regions PLUS the text gap between them
        # (``<joint_img_sep>`` + any vit meta tokens) form ONE
        # ``cond_joint_image`` span, so downstream emits a single frame
        # whose vae+vit land in the SAME prefill forward — the only way the
        # triton ``joint_full`` custom_mask (per extend-batch) can make a
        # cond image's vae and vit tokens bidirectional, matching the
        # official ``cond_image_type="vae_vit"`` layout. Distinct cond
        # images stay separate joint spans (never merged across images).
        n_pair = min(len(vae_spans), len(vit_spans))
        for i in range(n_pair):
            v_s, v_e = vae_spans[i]
            t_s, t_e = vit_spans[i]
            vh, vw = vae_shapes[i] if i < len(vae_shapes) else (1, 1)
            th, tw = vit_shapes[i] if i < len(vit_shapes) else (1, 1)
            segments.append({
                "kind": "cond_joint_image",
                "start": int(v_s), "end": int(t_e),
                "vae_start": int(v_s), "vae_end": int(v_e),
                "vit_start": int(t_s), "vit_end": int(t_e),
                "vae_token_h": int(vh), "vae_token_w": int(vw),
                "vit_token_h": int(th), "vit_token_w": int(tw),
            })
    else:
        # vae-only / vit-only mode: keep the per-modality individual spans.
        for i, (start, end) in enumerate(vae_spans):
            vh, vw = vae_shapes[i] if i < len(vae_shapes) else (1, 1)
            segments.append({
                "kind": "cond_vae_image", "start": start, "end": end,
                "token_h": int(vh), "token_w": int(vw),
            })
        for i, (start, end) in enumerate(vit_spans):
            th, tw = vit_shapes[i] if i < len(vit_shapes) else (1, 1)
            segments.append({
                "kind": "cond_vit_image", "start": start, "end": end,
                "token_h": int(th), "token_w": int(tw),
            })
    segments.sort(key=lambda d: d["start"])

    return rows, cond_meta, segments


def tokenize_for_understand(
    *,
    tokenizer,
    image_processor: MiniImageProcessor,
    messages: List[Dict[str, Any]],
    cfg_factor: int = 1,
    system_prompt: Optional[str] = None,
    cond_image_type: Optional[str] = None,
) -> Tuple[List[List[int]], List[Dict[str, int]], List[Dict[str, int]]]:
    """Apply chat template in ``mode="gen_text"`` for the TI2T (understand)
    path: ``[system][user(+cond image stubs)][Assistant:]``.

    Aligns the understand path to the official ``cond_image_type="vae_vit"``
    contract — each cond image emits BOTH a ``cond_vae_image`` span (VAE
    latent tokens) and a ``cond_vit_image`` span (ViT feature tokens), so
    the AR backbone sees both modalities (previously the understand path
    only fed ViT, dropping the VAE half → degraded image understanding).

    Unlike ``tokenize_for_gen_image`` there is NO trailing gen-image block
    (this is text generation), and unlike ``tokenize_for_cot_ar`` the
    assistant prefix is the plain answer prefix (``bot_task="auto"`` →
    ``"Assistant:"``), not ``<think>`` / ``<recaption>``.

    Returns ``(rows, cond_image_meta, row0_segments)``; ``row0_segments``
    covers only the cond-image spans (``cond_vae_image`` / ``cond_vit_image``).
    """
    return tokenize_for_cot_ar(
        tokenizer=tokenizer,
        image_processor=image_processor,
        messages=messages,
        bot_task="auto",
        cfg_factor=cfg_factor,
        system_prompt=system_prompt,
        cond_image_type=cond_image_type,
        emit_joint_segment=True,
        # Understand path only: emit the cond image's <timestep> meta token
        # (t=0). This path is pure AR text-gen (never dit_mode), so the
        # forward-time timestep_emb(0) scatter always applies to it.
        add_cond_timestep_token=True,
        # 路径 A：图和文同在一个 role="user" turn（batch_prompt+batch_cond_images
        # → apply_chat_template:1515-1521 → role="user"），对齐官方
        # prepare_model_inputs(prompt=, image=) 的便捷单轮接口。实测该接口下官方
        # 输出准确描述，且 prompt 结构为 `User: <图>describe this image`（图文同
        # turn，无中间 `\n\nUser:`）。此前 cond_as_assistant_turn=True 走路径 B
        # （图=assistant turn）会多插 `\n\nUser:`，与该接口不一致。
        cond_as_assistant_turn=False,
    )
