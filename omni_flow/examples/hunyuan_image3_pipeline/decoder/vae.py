# SPDX-License-Identifier: Apache-2.0
"""HunyuanImage-3 VAE model definition, loader and decoder specialization.

The official HunyuanImage-3 ckpt ships as a single HuggingFace
transformers repo where the VAE weights are interleaved with the LLM
weights across 32 sharded ``model-XXXX-of-0032.safetensors`` files;
``HunyuanImage-3-Instruct/model.safetensors.index.json`` confirms all
``vae.*`` keys land in the last two shards (``model-0031`` /
``model-0032``). There's no diffusers-style ``vae/`` subdirectory, so
the diffusers-layout VAE loader path that works for FLUX
is not applicable here.

This module provides:

  * :func:`load_hunyuan_vae` — instantiate
    :class:`AutoencoderKLConv3D` from ``config.json:vae`` and populate
    its weights from the two relevant shards.
  * :class:`HunyuanImage3Decoder` — a small decoder callable that mirrors HF
    ``hunyuan_image_3_pipeline.py:896-913`` (scaling_factor unscale,
    optional shift, ``unsqueeze(2)`` for the time dim, autocast fp16
    decode, squeeze, postprocess to ``[-1, 1]``).
  * :class:`HunyuanImage3VaeDecoderRole` — common decoder-role subclass that
    wires the above together as a Role-deployable backend.

The stage writes the decoded image tensor to ``req.output`` in
``[-1, 1]`` range as ``(B, C, H, W)``; the backend converts that to PNG.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, TYPE_CHECKING

import torch
from omni_flow.compute_flow.decoder.vae_decoder import DiffusionVaeDecoderRole
from omni_flow.compute_flow.utils.modeling import load_module_from_safetensors

# Heavy sglang.multimodal_gen.runtime imports are deferred to function
# bodies to avoid a multi-threaded import deadlock when launch.py loads
# role_class in parallel — see the traceback in
# ``_frozen_importlib._DeadlockError`` for the original symptom.
if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.server_args import ServerArgs


class HunyuanImage3Decoder:
    """Stateless VAE decode callable.

    The common decoder role only needs an object exposing ``forward``.  This
    model-specific decoder therefore deliberately does not inherit SGLang's
    mutable ``PipelineStage`` or import the multimodal pipeline runtime.
    """

    def __init__(self, vae, device_adapter) -> None:
        self.vae = vae
        self.device_adapter = device_adapter

    def forward(self, batch, server_args):
        del server_args
        latents = batch.latents
        if latents is None:
            raise RuntimeError("[HunyuanImage3Decoder] req.latents is None")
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

        with self.device_adapter.autocast(
            dtype=torch.float16, enabled=device.type != "cpu"
        ):
            decoded = self.vae.decode(latents, return_dict=False)[0]

        if hasattr(self.vae, "ffactor_temporal") and decoded.dim() == 5:
            if decoded.shape[2] != 1:
                raise ValueError(
                    "[HunyuanImage3Decoder] expected T=1, got "
                    f"shape={tuple(decoded.shape)}"
                )
            decoded = decoded.squeeze(2)

        batch.output = decoded
        logger.debug(
            "[HunyuanImage3Decoder] decoded shape=%s dtype=%s",
            tuple(decoded.shape),
            decoded.dtype,
        )
        return batch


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


def build_hunyuan_vae(
    model_path: str,
    *,
    with_encoder: bool = False,
    only_encoder: bool = False,
):
    """Construct the requested Hunyuan VAE branch without loading weights."""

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

    vae_kwargs = {
        k: v
        for k, v in vae_cfg.items()
        if not k.startswith("_") and k != "diffusers_version"
    }
    if with_encoder and only_encoder:
        raise ValueError("with_encoder and only_encoder are mutually exclusive")
    vae_kwargs["only_encoder"] = only_encoder
    vae_kwargs["only_decoder"] = not with_encoder and not only_encoder
    return AutoencoderKLConv3D.from_config(vae_kwargs)


def load_hunyuan_vae_weights(
    vae,
    model_path: str,
    *,
    with_encoder: bool = False,
    only_encoder: bool = False,
):
    """Load the requested ``vae.*`` namespace into an existing module."""

    if with_encoder and only_encoder:
        raise ValueError("with_encoder and only_encoder are mutually exclusive")
    model_state_names = set(vae.state_dict())

    def select_branch(name: str) -> bool:
        if name not in model_state_names:
            return False
        if only_encoder:
            return not name.startswith("decoder.")
        if not with_encoder:
            return not name.startswith("encoder.")
        return True

    report = load_module_from_safetensors(
        vae,
        model_path,
        prefix="vae.",
        predicate=select_branch,
        strict=False,
    )
    if report.unexpected_keys:
        logger.warning(
            "[load_hunyuan_vae] unexpected keys (first 5): %s ...",
            report.unexpected_keys[:5],
        )
    non_trivial_missing = [
        key for key in report.missing_keys if not key.endswith("empty_cache")
    ]
    if non_trivial_missing:
        logger.warning(
            "[load_hunyuan_vae] missing keys (first 5): %s ...",
            non_trivial_missing[:5],
        )
    return report


def _prepare_hunyuan_vae(
    vae, *, device: torch.device | str, dtype: torch.dtype
) -> None:
    vae.to(device=device, dtype=dtype).eval()
    vae.requires_grad_(False)


def load_hunyuan_vae(
    model_path: str,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    with_encoder: bool = False,
    only_encoder: bool = False,
):
    """Build and locally load :class:`AutoencoderKLConv3D`.

    Model-owning roles should use ``build_hunyuan_vae`` and
    ``load_hunyuan_vae_weights`` with ``load_managed_model`` so the same
    lifecycle can select local or distributed shared-weight loading.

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
        only_encoder: Build and load only the encoder branch. This is used by
            the standalone VAE encoder role and is mutually exclusive with
            ``with_encoder``.

    Returns:
        An ``AutoencoderKLConv3D`` instance already in ``.eval()`` with
        all parameters frozen.
    """
    vae = build_hunyuan_vae(
        model_path, with_encoder=with_encoder, only_encoder=only_encoder
    )
    report = load_hunyuan_vae_weights(
        vae,
        model_path,
        with_encoder=with_encoder,
        only_encoder=only_encoder,
    )
    _prepare_hunyuan_vae(vae, device=device, dtype=dtype)
    print(
        f"[load_hunyuan_vae] loaded {report.tensor_count} tensors from "
        f"{len(report.checkpoint_files)} shard(s) into {type(vae).__name__} "
        f"(latent_channels={vae.config.latent_channels}, "
        f"ffactor_spatial={vae.config.ffactor_spatial}, "
        f"scaling_factor={vae.scaling_factor}, dtype={dtype}, device={device}) "
        f"missing={len(report.missing_keys)} "
        f"unexpected={len(report.unexpected_keys)}",
        flush=True,
    )
    return vae


def build_hunyuan_patch_embed(model_path: str):
    """Build the conditional-image projection without loading its weights.

    This is the same module the LLM-backbone ``HunyuanImage3ForCausalLM``
    constructs (config-driven hyper-params identical to
    ``llm/models/hunyuan_image3.py:_build_dit_modules``). Owning a copy
    on the standalone VAE encoder Role projects cond image VAE
    latents into LLM hidden_size before yielding — so downstream consumers
    receive ready-to-splice embeddings instead of raw latents (which lose
    the (h_lat, w_lat) split and force a "assume square" hack on the
    consumer side).

    Args:
        model_path: ckpt directory containing ``config.json`` +
            ``model.safetensors.index.json`` + sharded safetensors.
    Returns:
        An uninitialized ``UNetDown`` plus its attached timestep embedder.
    """
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_dit import (
        UNetDown,
    )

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

    # Stash config-derived dimensions for the standalone VAE encoder hook.
    patch_embed.hidden_size = hidden_size
    patch_embed.latent_channels = latent_channels
    patch_embed.patch_size = patch_size
    patch_embed.patch_embed_hidden_dim = patch_embed_hidden_dim

    # ── time_embed (TimestepEmbedder) ─────────────────────────────────
    # patch_embed 的 ResBlock 需要一个 timestep embedding 作条件（emb_channels
    # 分支）。cond image 是干净图 t=0，但官方喂的是 ``time_embed(t=0)``——
    # TimestepEmbedder MLP 对 t=0 的输出是**非零**向量，不是零向量。之前这里
    # 用 torch.zeros 代替，丢失了 timestep 条件 → patch_embed 输出失真
    # (std 偏大 ~1.6×) → VAE 视觉特征错 → ti2t 看错图。对齐官方
    # modeling_hunyuan_image_3.py:1858 `t_emb = self.time_embed(timesteps)`。
    from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3_dit import (
        TimestepEmbedder,
    )

    patch_embed.time_embed = TimestepEmbedder(hidden_size=hidden_size)
    return patch_embed


def load_hunyuan_patch_embed_weights(patch_embed, model_path: str):
    """Load both patch and timestep namespaces into an existing module."""

    patch_report = load_module_from_safetensors(
        patch_embed,
        model_path,
        prefix="patch_embed.",
        predicate=lambda name: not name.startswith("time_embed."),
        strict=False,
    )
    non_time_missing = [
        name for name in patch_report.missing_keys if not name.startswith("time_embed.")
    ]
    if patch_report.unexpected_keys or non_time_missing:
        logger.warning(
            "[load_hunyuan_patch_embed] patch missing=%s unexpected=%s",
            non_time_missing[:5],
            patch_report.unexpected_keys[:5],
        )
    time_report = load_module_from_safetensors(
        patch_embed.time_embed,
        model_path,
        prefix="time_embed.",
        strict=False,
    )
    if time_report.missing_keys or time_report.unexpected_keys:
        logger.warning(
            "[load_hunyuan_patch_embed] time_embed missing=%s unexpected=%s",
            time_report.missing_keys[:5],
            time_report.unexpected_keys[:5],
        )
    return patch_report, time_report


def prepare_hunyuan_patch_embed(
    patch_embed, *, device: torch.device | str, dtype: torch.dtype
) -> None:
    patch_embed.to(device=device, dtype=dtype).eval().requires_grad_(False)


def load_hunyuan_patch_embed(
    model_path: str,
    *,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
):
    """Compatibility local loader for the VAE conditional projection.

    Model-owning roles use the separate build/load/prepare functions with
    ``load_managed_model`` so global-parameter sharing covers this encoder
    component too.
    """

    patch_embed = build_hunyuan_patch_embed(model_path)
    patch_report, time_report = load_hunyuan_patch_embed_weights(
        patch_embed, model_path
    )
    prepare_hunyuan_patch_embed(patch_embed, device=device, dtype=dtype)

    hidden_size = int(patch_embed.hidden_size)
    latent_channels = int(patch_embed.latent_channels)
    patch_size = int(patch_embed.patch_size)
    patch_embed_hidden_dim = int(patch_embed.patch_embed_hidden_dim)

    print(
        f"[load_hunyuan_patch_embed] loaded {patch_report.tensor_count} tensors "
        f"from {len(patch_report.checkpoint_files)} shard(s) into UNetDown "
        f"(latent_channels={latent_channels}, hidden_size={hidden_size}, "
        f"patch_embed_hidden_dim={patch_embed_hidden_dim}, "
        f"patch_size={patch_size}, dtype={dtype}, device={device}) "
        f"missing={len(patch_report.missing_keys)} "
        f"unexpected={len(patch_report.unexpected_keys)} "
        f"time_embed_tensors={time_report.tensor_count}",
        flush=True,
    )
    return patch_embed


# ─────────────────────────────────────────────────────────────────────────────
# Common decoder-role specialization
# ─────────────────────────────────────────────────────────────────────────────


class HunyuanImage3VaeDecoderRole(DiffusionVaeDecoderRole):
    """Decode-only HunyuanImage-3 VAE backend.

    Conditional-image encoding is deployed independently through
    :class:`omni_flow.compute_flow.encoder.vae_encoder.role.BatchedVaeEncoderRole`.
    Keeping the branches in separate roles avoids loading unused encoder
    weights into the decoder actor.
    """

    # The checkpoint is a transformers single-repo layout.  This role builds
    # AutoencoderKLConv3D directly from config.json:vae and loads its sharded
    # ``vae.*`` weights below, so probing for a diffusers model_index.json is
    # both unnecessary and misleading.
    resolve_pipeline_config_from_registry = False

    def _load_modules(self) -> Dict[str, Any]:
        model_path = self.server_args.model_path
        vae = self.load_managed_model(
            build_model=lambda: build_hunyuan_vae(model_path),
            load_weights=lambda model: load_hunyuan_vae_weights(model, model_path),
            postprocess=lambda model: _prepare_hunyuan_vae(
                model, device=self.device, dtype=torch.float32
            ),
            weight_root=f"{model_path}::hunyuan_image3_vae_decoder",
            target_device=self.device,
        )
        print(
            f"[{type(self).__name__}] loaded decoder-only HunyuanImage-3 VAE "
            f"from {self.server_args.model_path}",
            flush=True,
        )
        return {"vae": vae}

    def _build_stage(self, modules: Dict[str, Any]):
        vae = modules.get("vae")
        if vae is None:
            raise ValueError(f"{type(self).__name__} requires 'vae' module")
        self._configure_vae_tiling(vae)
        self._configure_vae_memory_format(vae)
        self._validate_tile_geometry(vae)
        return HunyuanImage3Decoder(
            vae=vae, device_adapter=self.device_adapter
        )

    def _validate_tile_geometry(self, vae) -> None:
        """Reject tile settings whose latent/pixel rounding changes output size."""

        if not self._vae_enable_tiling:
            return
        factor = int(vae.ffactor_spatial)
        sample_size = int(vae.tile_sample_min_size)
        latent_size = int(vae.tile_latent_min_size)
        overlap = float(vae.tile_overlap_factor)
        latent_stride = int(latent_size * (1.0 - overlap))
        sample_stride = sample_size - int(sample_size * overlap)
        if latent_stride * factor != sample_stride:
            raise ValueError(
                "Hunyuan VAE tile geometry changes decoded spatial size: "
                f"latent_stride={latent_stride} * factor={factor} != "
                f"sample_stride={sample_stride}"
            )


__all__ = [
    "HunyuanImage3VaeDecoderRole",
    "HunyuanImage3Decoder",
    "build_hunyuan_patch_embed",
    "build_hunyuan_vae",
    "load_hunyuan_patch_embed",
    "load_hunyuan_patch_embed_weights",
    "load_hunyuan_vae",
    "load_hunyuan_vae_weights",
    "prepare_hunyuan_patch_embed",
]
