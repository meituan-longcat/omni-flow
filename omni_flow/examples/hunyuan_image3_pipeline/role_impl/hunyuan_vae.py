# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 VAE loader + decode stage + VaeBackend (LLM-backbone path).

The official HunyuanImage-3 ckpt ships as a single HuggingFace
transformers repo where the VAE weights are interleaved with the LLM
weights across 32 sharded ``model-XXXX-of-0032.safetensors`` files;
``HunyuanImage-3-Instruct/model.safetensors.index.json`` confirms all
``vae.*`` keys land in the last two shards (``model-0031`` /
``model-0032``). There's no diffusers-style ``vae/`` subdirectory, so
the ``DiffusersVaeBackend.load_required_modules`` path that works for FLUX
is not applicable here.

This module provides:

  * :func:`load_hunyuan_vae` — instantiate
    :class:`AutoencoderKLConv3D` from ``config.json:vae`` and populate
    its weights from the two relevant shards.
  * :class:`HunyuanImage3DecodingStage` — :class:`PipelineStage`-shaped
    wrapper that mirrors HF
    ``hunyuan_image_3_pipeline.py:896-913`` (scaling_factor unscale,
    optional shift, ``unsqueeze(2)`` for the time dim, autocast fp16
    decode, squeeze, postprocess to ``[-1, 1]``).
  * :class:`HunyuanImage3VaeBackend` — :class:`VaeBackend` subclass that
    wires the above together as a Role-deployable backend.

The stage writes the decoded image tensor to ``req.output`` in
``[-1, 1]`` range as ``(B, C, H, W)``; the backend converts that to PNG.
"""
from __future__ import annotations

import base64
import io as _io
import json
import logging
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
from PIL import Image

from omni_flow.compute_flow.diffusion.vae_backend import VaeBackend
from omni_flow.compute_flow.utils._encode_cache import encode_cache_enabled
from omni_flow.control_flow.roles.role import RequestMeta

# Env kill-switch for the VAE encode LRU cache (default ON; set "0" to disable).
_VAE_ENCODE_CACHE_ENV = "OMNI_FLOW_VAE_ENCODE_CACHE"

# Heavy sglang.multimodal_gen.runtime imports are deferred to function
# bodies to avoid a multi-threaded import deadlock when launch.py loads
# role_class in parallel — see the traceback in
# ``_frozen_importlib._DeadlockError`` for the original symptom.
if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


def _PipelineStage_cls():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
    return PipelineStage


_HunyuanImage3DecodingStage_cls = None


def _make_hunyuan_decoding_stage_cls():
    """Build the real DecodingStage class on demand.

    Defining a subclass of ``PipelineStage`` at module-import time would
    pull ``sglang.multimodal_gen.runtime`` into the import graph during
    role_class resolution. launch.py resolves role_classes from multiple
    threads in parallel, which deadlocks Python's import lock on that
    subtree. Building the class lazily — inside ``_build_stage`` — keeps
    the role_class resolution path free of sglang.runtime imports.
    """
    global _HunyuanImage3DecodingStage_cls
    if _HunyuanImage3DecodingStage_cls is not None:
        return _HunyuanImage3DecodingStage_cls

    PipelineStage = _PipelineStage_cls()

    class HunyuanImage3DecodingStage(PipelineStage):
        """VAE decode stage. Mirrors HF ``hunyuan_image_3_pipeline.py:896-913``.

        Reads ``req.latents`` (4-D ``(B, C, H_lat, W_lat)``), runs
        ``vae.decode(latents.unsqueeze(2))`` under fp16 autocast, writes
        decoded ``(B, C, H, W)`` image tensor in ``[-1, 1]`` to
        ``req.output``.
        """

        def __init__(self, vae) -> None:
            super().__init__()
            self.vae = vae

        def forward(self, batch, server_args):
            latents = batch.latents
            if latents is None:
                raise RuntimeError(
                    "[HunyuanImage3DecodingStage] req.latents is None"
                )
            device = next(self.vae.parameters()).device
            dtype = next(self.vae.parameters()).dtype

            scaling_factor = float(getattr(self.vae, "scaling_factor", 1.0) or 1.0)
            latents = latents.to(device=device, dtype=dtype) / scaling_factor
            shift_factor = getattr(self.vae, "shift_factor", None)
            if shift_factor is not None:
                latents = latents + float(shift_factor)

            # AutoencoderKLConv3D is a 3-D conv VAE; HF inserts a singleton
            # time axis right before decode.
            if latents.dim() == 4:
                latents = latents.unsqueeze(2)

            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=True,
            ):
                decoded = self.vae.decode(latents, return_dict=False)[0]

            if hasattr(self.vae, "ffactor_temporal") and decoded.dim() == 5:
                assert decoded.shape[2] == 1, (
                    f"[HunyuanImage3DecodingStage] expected T=1, got "
                    f"shape={tuple(decoded.shape)}"
                )
                decoded = decoded.squeeze(2)

            batch.output = decoded
            print(
                f"[HunyuanImage3DecodingStage] decoded shape={tuple(decoded.shape)} "
                f"dtype={decoded.dtype} min={float(decoded.min().item()):.4f} "
                f"max={float(decoded.max().item()):.4f} "
                f"mean={float(decoded.mean().item()):.4f} "
                f"std={float(decoded.std().item()):.4f}",
                flush=True,
            )
            return batch

    _HunyuanImage3DecodingStage_cls = HunyuanImage3DecodingStage
    return HunyuanImage3DecodingStage


_py_logger = logging.getLogger(__name__)


def _logger():
    # init_logger pulls in sglang.multimodal_gen.runtime.* — defer it so
    # the role_class import phase doesn't touch that subtree.
    from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
    return init_logger(__name__)


# Lazy logger proxy: most callers do ``logger.info(...)`` once, so just
# resolve on demand the first time it's used.
class _LoggerProxy:
    _real = None

    def _get(self):
        if _LoggerProxy._real is None:
            _LoggerProxy._real = _logger()
        return _LoggerProxy._real

    def __getattr__(self, name):
        return getattr(self._get(), name)


logger = _LoggerProxy()


def load_hunyuan_vae(
    model_path: str,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    with_encoder: bool = False,
):
    """Instantiate :class:`AutoencoderKLConv3D` from the HunyuanImage-3
    ckpt directory and load its weights.

    Args:
        model_path: ``HunyuanImage-3-Instruct/`` (or equivalent) — the
            directory holding ``config.json`` +
            ``model.safetensors.index.json`` + sharded safetensors.
        device: CUDA device for the VAE module (the decoder is the
            heavy bit; encoder is dropped to save HBM unless
            ``with_encoder=True``).
        dtype: ``torch.float32`` matches HF's
            ``vae_dtype: float32`` config; the decoding stage runs an
            ``autocast(fp16)`` window per HF's
            ``vae_autocast_dtype: float16``.
        with_encoder: If True, also load the VAE encoder branch — needed
            for cond image encoding in TI2I (HunyuanImage-3 Instruct's
            ``cond_image_type=vae_vit`` requires VAE-encoded cond images
            in addition to ViT). Default False keeps the
            decoder-only image_generate path unchanged.

    Returns:
        An ``AutoencoderKLConv3D`` instance already in ``.eval()`` with
        all parameters frozen.
    """
    from omni_flow.examples.hunyuan_image3_pipeline.hunyuan_image_3_hf.autoencoder_kl_3d import (
        AutoencoderKLConv3D,
    )

    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)
    vae_cfg = cfg.get("vae")
    if not vae_cfg:
        raise RuntimeError(
            f"[hunyuan_image_3] config.json at {cfg_path} has no 'vae' "
            "section; can't reconstruct AutoencoderKLConv3D."
        )

    # Drop diffusers-internal book-keeping fields that ``from_config``
    # doesn't accept as kwargs (they're produced by save_config).
    vae_kwargs = {
        k: v for k, v in vae_cfg.items()
        if not k.startswith("_") and k != "diffusers_version"
    }
    # Skip the encoder branch — we only need decode here. Saves ~half
    # the VAE's HBM footprint and avoids loading encoder weights from
    # disk. In e2e (TI2I), set ``with_encoder=True`` to keep the encoder
    # available for cond image VAE-encoding.
    vae_kwargs["only_decoder"] = not with_encoder

    vae = AutoencoderKLConv3D.from_config(vae_kwargs)

    # ── load weights (vae.* prefix only) ───────────────────────────────
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        raise RuntimeError(
            f"[hunyuan_image_3] expected sharded ckpt index at {idx_path}; "
            "VAE loader only supports the sharded layout."
        )
    with open(idx_path) as f:
        index = json.load(f)
    weight_map: dict[str, str] = index.get("weight_map", {})
    vae_keys = [k for k in weight_map if k.startswith("vae.")]
    if not vae_keys:
        raise RuntimeError(
            f"[hunyuan_image_3] no 'vae.*' keys in {idx_path}; this is "
            "not a HunyuanImage-3 ckpt?"
        )
    shard_files = sorted({weight_map[k] for k in vae_keys})

    from safetensors import safe_open
    state_dict: dict[str, torch.Tensor] = {}
    for shard_name in shard_files:
        shard_path = os.path.join(model_path, shard_name)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("vae."):
                    continue
                # Strip the leading 'vae.' so the dict lines up with
                # AutoencoderKLConv3D's own parameter namespace.
                sub_k = k[len("vae."):]
                state_dict[sub_k] = f.get_tensor(k)

    # Filter out encoder.* if we built the decode-only variant; otherwise
    # missing-key checks would complain.
    if with_encoder:
        decoder_state = state_dict
    else:
        decoder_state = {
            k: v for k, v in state_dict.items()
            if not k.startswith("encoder.")
        }
    missing, unexpected = vae.load_state_dict(decoder_state, strict=False)
    if unexpected:
        logger.warning(
            "[load_hunyuan_vae] unexpected keys (first 5): %s ...",
            unexpected[:5],
        )
    if missing:
        # ``only_decoder=True`` removes ``encoder.*`` from the module,
        # so the only surviving 'missing' should be ``empty_cache`` (a
        # buffer the model class allocates fresh in __init__).
        non_trivial = [k for k in missing if not k.endswith("empty_cache")]
        if non_trivial:
            logger.warning(
                "[load_hunyuan_vae] missing keys (first 5): %s ...",
                non_trivial[:5],
            )

    vae = vae.to(device=device, dtype=dtype).eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    print(
        f"[load_hunyuan_vae] loaded {len(decoder_state)} tensors from "
        f"{len(shard_files)} shard(s) into {type(vae).__name__} "
        f"(latent_channels={vae.config.latent_channels}, "
        f"ffactor_spatial={vae.config.ffactor_spatial}, "
        f"scaling_factor={vae.scaling_factor}, dtype={dtype}, device={device}) "
        f"missing={len(missing) if missing else 0} unexpected={len(unexpected) if unexpected else 0}",
        flush=True,
    )
    return vae


def load_hunyuan_patch_embed(
    model_path: str,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Instantiate the ``patch_embed`` module (``UNetDown``) and populate
    its weights from the HunyuanImage-3 sharded safetensors.

    This is the same module the LLM-backbone ``HunyuanImage3ForCausalLM``
    constructs (config-driven hyper-params identical to
    ``llm/models/hunyuan_image3.py:_build_dit_modules``). Owning a copy
    on the decoder Role lets ``decoder.encode`` project cond image VAE
    latents into LLM hidden_size before yielding — so downstream consumers
    receive ready-to-splice embeddings instead of raw latents (which lose
    the (h_lat, w_lat) split and force a "assume square" hack on the
    consumer side).

    Args:
        model_path: ckpt directory containing ``config.json`` +
            ``model.safetensors.index.json`` + sharded safetensors.
        device: CUDA device for the module.
        dtype: parameter dtype. ``torch.bfloat16`` matches the LLM
            backbone's DiT-mode dtype.

    Returns:
        A ``UNetDown`` instance in ``.eval()`` with grads frozen.
    """
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_dit import UNetDown

    cfg_path = os.path.join(model_path, "config.json")
    with open(cfg_path) as f:
        cfg = json.load(f)

    vae_cfg = cfg.get("vae") or {}
    if isinstance(vae_cfg, dict):
        latent_channels = int(vae_cfg["latent_channels"])
    else:
        latent_channels = int(getattr(vae_cfg, "latent_channels"))
    hidden_size = int(cfg["hidden_size"])
    # patch_embed_hidden_dim defaults to 1024 (the HunyuanImage3Config class
    # default), NOT hidden_size. config.json omits this key, so the backbone
    # gets 1024 via the config *object* (getattr default) while reading the raw
    # JSON here would wrongly fall back to hidden_size=4096 → UNetDown channel
    # mismatch vs the checkpoint's patch_embed.* weights. Keep in sync with
    # configuration_hunyuan_image_3.py:184 and hunyuan_image3.py:_build_dit_modules.
    patch_embed_hidden_dim = int(cfg.get("patch_embed_hidden_dim", 1024))
    # patch_size also defaults via the config class (=1), not 2. Same raw-json
    # vs config-object hazard as patch_embed_hidden_dim above.
    patch_size = int(cfg.get("patch_size", 1))

    patch_embed = UNetDown(
        patch_size=patch_size,
        emb_channels=hidden_size,
        in_channels=latent_channels,
        hidden_channels=patch_embed_hidden_dim,
        out_channels=hidden_size,
    )

    # ── load weights (patch_embed.* prefix only) ─────────────────────
    idx_path = os.path.join(model_path, "model.safetensors.index.json")
    if not os.path.exists(idx_path):
        raise RuntimeError(
            f"[hunyuan_image_3] expected sharded ckpt index at {idx_path}; "
            "patch_embed loader only supports the sharded layout."
        )
    with open(idx_path) as f:
        index = json.load(f)
    weight_map: dict[str, str] = index.get("weight_map", {})
    pe_keys = [k for k in weight_map if k.startswith("patch_embed.")]
    if not pe_keys:
        raise RuntimeError(
            f"[hunyuan_image_3] no 'patch_embed.*' keys in {idx_path}; "
            "this ckpt does not ship the DiT patch_embed module."
        )
    shard_files = sorted({weight_map[k] for k in pe_keys})

    from safetensors import safe_open
    state_dict: dict[str, torch.Tensor] = {}
    for shard_name in shard_files:
        shard_path = os.path.join(model_path, shard_name)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith("patch_embed."):
                    continue
                sub_k = k[len("patch_embed."):]
                state_dict[sub_k] = f.get_tensor(k)

    missing, unexpected = patch_embed.load_state_dict(state_dict, strict=False)
    if unexpected:
        logger.warning(
            "[load_hunyuan_patch_embed] unexpected keys (first 5): %s ...",
            unexpected[:5],
        )
    if missing:
        logger.warning(
            "[load_hunyuan_patch_embed] missing keys (first 5): %s ...",
            missing[:5],
        )

    patch_embed = patch_embed.to(device=device, dtype=dtype).eval()
    for p in patch_embed.parameters():
        p.requires_grad_(False)
    # Stash config-derived dims on the module so callers can read them
    # without re-parsing config.json.
    patch_embed.hidden_size = hidden_size
    patch_embed.latent_channels = latent_channels
    patch_embed.patch_size = patch_size
    print(
        f"[load_hunyuan_patch_embed] loaded {len(state_dict)} tensors from "
        f"{len(shard_files)} shard(s) into UNetDown "
        f"(latent_channels={latent_channels}, hidden_size={hidden_size}, "
        f"patch_embed_hidden_dim={patch_embed_hidden_dim}, "
        f"patch_size={patch_size}, dtype={dtype}, device={device}) "
        f"missing={len(missing) if missing else 0} "
        f"unexpected={len(unexpected) if unexpected else 0}",
        flush=True,
    )
    return patch_embed


# ─────────────────────────────────────────────────────────────────────────────
# VaeBackend subclass
# ─────────────────────────────────────────────────────────────────────────────


class HunyuanImage3VaeBackend(VaeBackend):
    """:class:`VaeBackend` subclass for HunyuanImage-3 (LLM-backbone ckpt).

    Loads VAE (and optionally patch_embed) from the sharded safetensors
    layout, builds :class:`HunyuanImage3DecodingStage`, and overrides
    :meth:`encode` to VAE-encode cond images for the TI2I path.

     Encoder branch is loaded only when ``OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER=1`` so the
    decode-only image_generate example keeps a smaller HBM footprint.
    """

    _WITH_ENCODER_ENV = "OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER"

    def _get_vae_target_size(self, w: int, h: int) -> Optional[Tuple[int, int]]:
        """Official ``vae_reso_group.get_target_size`` for a cond image of
        raw size (w, h). Returns (target_w, target_h) aligned to the
        base_size≈1024 resolution bucket — the SAME resolution the tokenize
        side (``build_cond_images_meta_from_messages``) uses to compute the
        VAE placeholder count, so the actual latent count matches. Returns
        ``None`` if the reso group can't be built (caller falls back to the
        raw /16 round-down)."""
        mip = getattr(self, "_mini_image_processor", None)
        if mip is None:
            try:
                from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_chat import (
                    MiniImageProcessor,
                )
                mip = MiniImageProcessor(self.server_args.model_path)
                self._mini_image_processor = mip
            except Exception as e:
                _py_logger.warning(
                    "[%s] could not build MiniImageProcessor for cond-image "
                    "target sizing (%s); falling back to raw /16",
                    type(self).__name__, e,
                )
                self._mini_image_processor = False  # sentinel: don't retry
                return None
        if mip is False:
            return None
        try:
            tgt_w, tgt_h = mip.vae_reso_group.get_target_size(int(w), int(h))
            return int(tgt_w), int(tgt_h)
        except Exception as e:
            _py_logger.warning(
                "[%s] get_target_size(%s,%s) failed: %s",
                type(self).__name__, w, h, e,
            )
            return None

    def _load_modules(self) -> Dict[str, Any]:
        run_device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        with_encoder = os.environ.get(self._WITH_ENCODER_ENV, "0") == "1"

        vae = load_hunyuan_vae(
            self.server_args.model_path,
            device=run_device,
            dtype=torch.float32,
            with_encoder=with_encoder,
        )
        modules: Dict[str, Any] = {"vae": vae}

        # When the encoder branch is loaded we're on the e2e TI2I path
        # and encode() will be invoked with cond images; load patch_embed
        # alongside so the encode output is already projected to LLM
        # hidden_size. Pure-decode (image_generate) path skips this load.
        if with_encoder:
            self._patch_embed = load_hunyuan_patch_embed(
                self.server_args.model_path,
                device=run_device,
                dtype=torch.bfloat16,
            )
        print(
            f"[{type(self).__name__}] LLM-backbone mode: loaded "
            f"HunyuanImage-3 VAE from sharded safetensors at "
            f"{self.server_args.model_path} "
            f"(patch_embed={'loaded' if self._patch_embed is not None else 'skipped'})",
            flush=True,
        )
        return modules

    def _build_stage(self, modules: Dict[str, Any]):
        vae = modules.get("vae")
        if vae is None:
            raise ValueError(f"{type(self).__name__} requires 'vae' module")
        self._configure_vae_tiling(vae)
        stage_cls = _make_hunyuan_decoding_stage_cls()
        return stage_cls(vae=vae)

    # ── public role entry: encode ────────────────────────────────────────
    #
    # Symmetric counterpart to ``decode`` — VAE-encodes a single image
    # into a flat latent tensor. Mirrors ``vision.encode`` (which is
    # ViT-encode); both Roles expose ``encode`` as their image-→-tokens
    # entrypoint, distinguishing themselves by the kind of encoding
    # they do (VAE vs ViT).
    #
    # E2E TI2I path: ``llm.parse_request`` yields one frame per cond
    # image (modality="image", payload=image_url/path/base64). Graph
    # DSL routes each frame to ``decoder.encode``, so this Role
    # activates **once per image** and produces VAE latents for that
    # single image. Framework auto-accumulates outputs into
    # ``List[Tensor]`` for the downstream sink Role to cat.
    #
    # Multi-image is the norm — HunyuanImage-3-Instruct's README first
    # demo is a 2-image fusion ("基于图一的logo，参考图二中冰箱贴的材质")
    # and the docs advertise up to 3 reference images. cond_image_type
    # =vae_vit (the Instruct ckpt default) means **every** cond image
    # is encoded by both VAE and ViT in parallel, regardless of count.
    #
    # ``HunyuanImage-3-Instruct``'s ``cond_image_type=vae_vit`` requires
    # both VAE-latents and ViT-embeds for each cond image — VAE-latents
    # come from here, ViT-embeds from the vision Role. The two streams
    # are fed into diffusion.generate_image which splices them onto
    # ``<img>`` placeholder rows in the prompt input_embeds before
    # running the DiT denoise loop.
    #
    # Mode-aware short-circuit (E2): if the request's
    # ``input_extra_infos.mode`` is anything other than ``"gen_image"``
    # (e.g. understand mode where we only need ViT embeds for the
    # LLM), this Role yields empty tensors without running VAE encode.
    # Saves ~half a second of VAE forward per image in understand mode.
    #
    # Input (per-frame shape — preferred, used by e2e/graph.py):
    #   ``image``: str — single image_url / path / base64
    # Input (legacy whole-request shape — kept for back-compat):
    #   ``image_urls``: list[str]
    # Common optional:
    #   ``target_size``: "auto" or "HxW"
    #   ``input_extra_infos``: JSON string carrying ``mode``
    # Output (yielded via memory_manager.wrap_output_for_return):
    #   ``vae_latents``: torch.Tensor (n_patches, hidden_size)
    #       VAE latents *after* patch_embed projection, i.e. already in
    #       LLM hidden_size — splice-ready for the consumer's <img> rows.
    #       Per-image fan-out: framework accumulates one such tensor
    #       per call into a List[Tensor] for the consumer; per-image
    #       token count = ``T.shape[0]``.
    #   ``vae_spatial_shapes``: torch.Tensor (B, 2) int32 — per-image
    #       (token_h, token_w) after patch_embed. Drives the LLM Role's
    #       2D mRoPE position grid (matches vision Role's
    #       ``vit_spatial_shapes`` contract).
    async def encode(self, meta: RequestMeta, input_params: Dict[str, Any]):
        session_id = meta.session_id
        rid = meta.rid
        input_params = self.memory_manager.get_real_tensor(input_params, flatten=True)

        # E2: encode any cond image that actually reaches this Role. A
        # ``vae_image`` frame only fans out to decoder.encode when the
        # tokenize step produced a ``cond_vae_image`` segment — i.e. the
        # caller explicitly wants VAE latents (gen_image t2i/ti2i, OR the
        # TI2T understand path now that it tokenizes vae+vit jointly). So
        # the presence of an ``image`` input is itself the signal; we no
        # longer gate on ``mode == "gen_image"`` (that dropped the VAE half
        # of every cond image on the understand path). When no image is
        # present (e.g. a stray gen_text frame) we still short-circuit to
        # empty latents below.
        extras_raw = input_params.get("input_extra_infos") or {}
        if isinstance(extras_raw, str):
            try:
                extras_raw = json.loads(extras_raw)
            except Exception:
                extras_raw = {}
        if not isinstance(extras_raw, dict):
            extras_raw = {}
        mode = str(extras_raw.get("mode") or "gen_text")

        # Two input shapes: single ``image`` (per-frame, e2e) or
        # ``image_urls`` (legacy list).
        raw_urls: List[str] = []
        single_image = input_params.get("image")
        if single_image is not None:
            raw_urls = [str(single_image)]
        else:
            legacy = input_params.get("image_urls")
            if isinstance(legacy, str):
                try:
                    legacy = json.loads(legacy)
                except Exception:
                    legacy = [legacy]
            if isinstance(legacy, list):
                raw_urls = [str(u) for u in legacy if u]
        if not raw_urls:
            _py_logger.info(
                "[%s.encode] no image provided (rid=%s, mode=%s); "
                "yielding empty latents", type(self).__name__, rid, mode,
            )
            yield self.memory_manager.wrap_output_for_return({
                "vae_latents": torch.empty(0),
                "vae_spatial_shapes": torch.zeros(0, 2, dtype=torch.int32),
            })
            return

        self._ensure_pipeline()
        vae = self._pipeline.modules.get("vae") if hasattr(self._pipeline, "modules") else None
        if vae is None:
            for attr in ("vae", "_vae"):
                if hasattr(self._pipeline, attr):
                    vae = getattr(self._pipeline, attr)
                    break
        if vae is None:
            raise RuntimeError(
                f"[{type(self).__name__}.encode] VAE module not found "
                "on pipeline;  "
                "OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER=1 are set so the "
                "encoder branch is loaded."
            )
        if not hasattr(vae, "encode"):
            raise RuntimeError(
                f"[{type(self).__name__}.encode] loaded VAE has no "
                "encode() method — was it loaded with only_decoder=True? "
                "Set OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER=1 to opt in."
            )
        if self._patch_embed is None:
            raise RuntimeError(
                f"[{type(self).__name__}.encode] patch_embed not loaded; "
                "ensure O OMNI_FLOW_HUNYUAN3_VAE_WITH_ENCODER=1 are set so "
                "_ensure_pipeline allocates the patch_embed module."
            )
        pe_dtype = next(self._patch_embed.parameters()).dtype
        pe_hidden = int(self._patch_embed.hidden_size)

        run_device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        target_size_raw = input_params.get("target_size") or "auto"

        def _decode_one(src: str) -> "Image.Image":
            if src.startswith("data:"):
                # data:image/...;base64,<payload>
                _, payload = src.split(",", 1)
                buf = _io.BytesIO(base64.b64decode(payload))
                return Image.open(buf).convert("RGB")
            if src.startswith("file://"):
                src = src[len("file://"):]
            if src.startswith("http://") or src.startswith("https://"):
                with urllib.request.urlopen(src, timeout=30) as resp:
                    buf = _io.BytesIO(resp.read())
                return Image.open(buf).convert("RGB")
            return Image.open(src).convert("RGB")

        def _resize_for_vae(img: "Image.Image") -> "Image.Image":
            # VAE downsample factor is 16 on each axis; require both
            # dims to be /16-aligned. ``target_size=auto`` aligns the cond
            # image to its official ``vae_reso_group`` target (base_size≈1024
            # bucket) so the latent grid matches the tokenize-side placeholder
            # count (see build_cond_images_meta_from_messages). Otherwise
            # parse explicit "HxW".
            if target_size_raw != "auto":
                try:
                    h_str, w_str = str(target_size_raw).lower().split("x")
                    h = int(h_str) // 16 * 16
                    w = int(w_str) // 16 * 16
                    return img.resize((w, h), Image.BICUBIC)
                except Exception:
                    pass
            w0, h0 = img.size
            tgt = self._get_vae_target_size(w0, h0)
            if tgt is not None:
                tw, th = tgt
                w = max(16, int(tw) // 16 * 16)
                h = max(16, int(th) // 16 * 16)
            else:
                # Fallback: raw /16 round-down (under-resolves; only if the
                # reso group is unavailable).
                w = max(16, w0 // 16 * 16)
                h = max(16, h0 // 16 * 16)
            if (w, h) != (w0, h0):
                img = img.resize((w, h), Image.BICUBIC)
            return img

        latents_chunks: list[torch.Tensor] = []
        spatial_chunks: list[torch.Tensor] = []

        # patch_embed expects a zero "timestep" embedding for cond image
        # inputs (clean, not noised). The HF reference and the LLM-side
        # ``_inject_cond_image_embeds`` path do the same.
        t_zero = torch.zeros(
            1, pe_hidden, device=run_device, dtype=pe_dtype,
        )

        def _forward_one(src: str) -> Dict[str, torch.Tensor]:
            """Pure VAE+patch_embed forward for one image → pool-bound tensors.

            Returns per-image ``vae_latents`` (n_patches, hidden) bf16 and
            ``vae_spatial_shapes`` (1, 2) int32. The base-class cache wrapper
            decides hit/miss and skips this on a hit.
            """
            img = _decode_one(str(src))
            img = _resize_for_vae(img)
            arr = torch.from_numpy(
                __import__("numpy").asarray(img)
            ).float().permute(2, 0, 1) / 127.5 - 1.0
            # AutoencoderKLConv3D expects (B, C, T, H, W) for 3D — for
            # static images we add a T=1 dimension.
            x = arr.unsqueeze(0).unsqueeze(2).to(
                device=run_device, dtype=torch.float32,
            )
            with torch.no_grad():
                enc = vae.encode(x)
            if hasattr(enc, "latent_dist"):
                z = enc.latent_dist.mean
            elif isinstance(enc, tuple) and len(enc) >= 1:
                z = enc[0]
            else:
                z = enc
            # Official latent post-processing (modeling_hunyuan_image_3.py
            # vae_encode): ``(latent - shift_factor) * scaling_factor``. The
            # patch_embed was trained on these SCALED latents — feeding raw
            # latents leaves them on the wrong scale and the LLM confabulates
            # an unrelated description. This is the inverse of the decode path
            # (which divides by scaling_factor then adds shift_factor), and
            # reads the factors directly off ``vae`` to match that path.
            shift_factor = getattr(vae, "shift_factor", None)
            scaling_factor = getattr(vae, "scaling_factor", None)
            if shift_factor:
                z = z - float(shift_factor)
            if scaling_factor:
                z = z * float(scaling_factor)
            if z.dim() == 5:
                z = z.squeeze(2)
            _, c, h_lat, w_lat = z.shape
            z_2d = z.to(dtype=pe_dtype)
            with torch.no_grad():
                seq, token_h, token_w = self._patch_embed(z_2d, t_zero)
            emb_flat = seq.reshape(-1, pe_hidden).cpu().to(torch.bfloat16).contiguous()
            grid = torch.tensor(
                [[int(token_h), int(token_w)]], dtype=torch.int32,
            )
            _py_logger.info(
                "[%s.encode] rid=%s src=%s shape=%s → vae_emb (h_lat=%d, "
                "w_lat=%d, c=%d) → patch_embed(token_h=%d, token_w=%d, "
                "hidden=%d), n_patches=%d",
                type(self).__name__, rid, str(src)[:80], tuple(arr.shape),
                h_lat, w_lat, int(c), int(token_h), int(token_w), pe_hidden,
                int(token_h) * int(token_w),
            )
            return {"vae_latents": emb_flat, "vae_spatial_shapes": grid}

        cache_on = encode_cache_enabled(_VAE_ENCODE_CACHE_ENV)
        for idx, src in enumerate(raw_urls):
            try:
                per_img = self._encode_one_cached(
                    meta,
                    str(src),
                    _forward_one,
                    primary_name="vae_latents",
                    aux_names=("vae_spatial_shapes",),
                    salt="vae:",
                    device="cpu",
                    cache_enabled=cache_on,
                )
                latents_chunks.append(per_img["vae_latents"])
                spatial_chunks.append(per_img["vae_spatial_shapes"])
            except Exception as e:
                _py_logger.error(
                    "[%s.encode] rid=%s img[%d] encode failed src=%s err=%s",
                    type(self).__name__, rid, idx, str(src)[:80], e, exc_info=True,
                )
                continue

        if not latents_chunks:
            yield self.memory_manager.wrap_output_for_return({
                "vae_latents": torch.empty(0),
                "vae_spatial_shapes": torch.zeros(0, 2, dtype=torch.int32),
            })
            return

        flat = torch.cat(latents_chunks, dim=0).contiguous()
        spatial = torch.cat(spatial_chunks, dim=0).to(
            torch.int32,
        ).reshape(-1, 2).contiguous()

        # Allocate both outputs in the shared memory pool (cross-process
        # zero-copy), mirroring vision_role.encode's image_embeds /
        # vit_spatial_shapes. A plain torch.cat tensor lives outside the pool,
        # so wrap_output_for_return falls back to an inline (tolist) value —
        # which the LLM prefix_matching vae OR-group does not bucket the same
        # way as a pooled tensor, stalling the cond_vae frame (and every frame
        # sequenced after it → no decode → empty TI2T output).
        out_latents = self.memory_manager.create_output(
            "vae_latents",
            req_id=rid, session_id=session_id,
            shape=tuple(flat.shape), dtype=flat.dtype, device="cpu",
        )
        out_latents.copy_(flat.detach().to(out_latents.device))
        out_spatial = self.memory_manager.create_output(
            "vae_spatial_shapes",
            req_id=rid, session_id=session_id,
            shape=tuple(spatial.shape), dtype=spatial.dtype, device="cpu",
        )
        out_spatial.copy_(spatial.detach().to(out_spatial.device))
        yield self.memory_manager.wrap_output_for_return({
            "vae_latents": out_latents,
            "vae_spatial_shapes": out_spatial,
        })
