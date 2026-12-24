"""VAE decoder runtime for split diffusion pipelines."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Mapping

import torch

from omni_flow.compute_flow.utils import sglang_multimodal as _common
from omni_flow.control_flow.sdk.role import RequestMeta

from .base import (
    VaeDecoderBatch,
    VaeDecoderOutput,
    VaeDecoderRequest,
    VaeDecoderRole,
)

logger = logging.getLogger(__name__)


def configure_vae_memory_format(
    vae: torch.nn.Module,
    memory_format: str,
    *,
    owner_name: str | None = None,
) -> None:
    """Apply a convolution-only layout optimization to any VAE module.

    Custom decoder roles often construct their VAE directly instead of using
    :class:`DiffusionVaeDecoderRole`.  Keeping this operation independent from
    pipeline construction lets those roles share the same validated layout
    optimization without duplicating model-specific code.
    """

    memory_format = str(memory_format).strip().lower()
    if memory_format not in {"contiguous", "channels_last", "channels_last_3d"}:
        raise ValueError(
            "vae_memory_format must be one of contiguous, channels_last, "
            "or channels_last_3d"
        )
    if memory_format == "contiguous":
        return
    if memory_format == "channels_last":
        torch.nn.utils.convert_conv2d_weight_memory_format(
            vae, torch.channels_last
        )
        expected_type = torch.nn.Conv2d
        expected_format = torch.channels_last
    else:
        torch.nn.utils.convert_conv3d_weight_memory_format(
            vae, torch.channels_last_3d
        )
        expected_type = torch.nn.Conv3d
        expected_format = torch.channels_last_3d

    converted = sum(
        1
        for module in vae.modules()
        if isinstance(module, expected_type)
        and module.weight.is_contiguous(memory_format=expected_format)
    )
    if converted == 0:
        raise ValueError(
            f"vae_memory_format={memory_format} requested but "
            f"{type(vae).__name__} contains no compatible convolutions"
        )
    logger.info(
        "[%s] converted %d VAE convolutions to %s",
        owner_name or type(vae).__name__,
        converted,
        memory_format,
    )


class DiffusionVaeDecoderRole(VaeDecoderRole):
    """Shared RequestCache/SGLang stage plumbing for diffusion VAE decoders."""

    flatten_inputs = True
    _RC_INPUT_KEYS = ("latents",)
    # Standard decoders load a component from a diffusers pipeline and need
    # registry-derived PipelineConfig.  A model-specific decoder that builds
    # every module/stage itself can disable the irrelevant model_index.json
    # lookup while retaining the common ServerArgs and stage lifecycle.
    resolve_pipeline_config_from_registry = True

    def _initialize_decoder(self) -> None:
        backend_params = dict(self.backend_params)
        self._vae_enable_tiling = bool(
            backend_params.pop("vae_enable_tiling", True)
        )
        self._vae_memory_format = str(
            backend_params.pop("vae_memory_format", "contiguous")
        ).strip().lower()
        if self._vae_memory_format not in {
            "contiguous",
            "channels_last",
            "channels_last_3d",
        }:
            raise ValueError(
                "vae_memory_format must be one of contiguous, channels_last, "
                "or channels_last_3d"
            )
        tile_size = backend_params.pop("vae_tile_sample_min_size", None)
        self._vae_tile_sample_min_size = (
            None if tile_size is None else int(tile_size)
        )
        if (
            self._vae_tile_sample_min_size is not None
            and self._vae_tile_sample_min_size <= 0
        ):
            raise ValueError("vae_tile_sample_min_size must be positive")
        overlap_factor = backend_params.pop("vae_tile_overlap_factor", None)
        self._vae_tile_overlap_factor = (
            None if overlap_factor is None else float(overlap_factor)
        )
        if self._vae_tile_overlap_factor is not None and not (
            0.0 <= self._vae_tile_overlap_factor < 1.0
        ):
            raise ValueError("vae_tile_overlap_factor must be in [0, 1)")
        for key in (
            "device",
            "dtype",
            "model_family",
            "hook_class",
            "output_dir",
            "output_name",
        ):
            backend_params.pop(key, None)
        diff_kwargs, _srt_kwargs, omni_flow_kwargs = _common.split_backend_params(
            backend_params
        )
        self.server_args = _common.build_diff_server_args(
            diff_kwargs,
            resolve_pipeline_config=self.resolve_pipeline_config_from_registry,
        )
        for key, value in omni_flow_kwargs.items():
            setattr(self.server_args, key, value)

        self._pipeline = None
        self._decoding_stage = None
        self._ensure_pipeline()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        # VaeDecoderRole owns one model thread, so pipeline construction is
        # already serialized and needs no second lock/lifecycle abstraction.
        _common.maybe_init_distributed(self.server_args, type(self).__name__)
        _common.set_global_server_args(self.server_args)
        modules = self._load_modules()
        self._pipeline = _common.PipelineShim(modules, self.server_args)
        _common.finalize_pipeline_config(self.server_args)
        self._decoding_stage = self._build_stage(modules)
        logger.info(
            "[%s] pipeline ready modules=%s stage=%s",
            type(self).__name__,
            sorted(modules),
            type(self._decoding_stage).__name__,
        )
        return self._pipeline

    def _load_modules(self) -> Dict[str, Any]:
        """Load the standard VAE module from a diffusers-layout checkpoint."""

        return _common.load_required_modules(
            self.server_args, ["vae"], type(self).__name__
        )

    def _build_stage(self, modules: Dict[str, Any]):
        """Build the standard SGLang VAE decoding stage.

        Model families such as Hunyuan may override this together with
        :meth:`_load_modules` while retaining the same latent-handle and
        batching lifecycle.
        """

        vae = modules.get("vae")
        if vae is None:
            raise ValueError(f"{type(self).__name__} requires 'vae' module")
        self._configure_vae_tiling(vae)
        self._configure_vae_memory_format(vae)
        from sglang.multimodal_gen.runtime.pipelines_core.stages import DecodingStage

        return DecodingStage(
            vae=vae, pipeline=self._pipeline, component_name="vae"
        )

    def _configure_vae_tiling(self, vae) -> None:
        if self._vae_tile_sample_min_size is not None:
            if not hasattr(vae, "tile_sample_min_size"):
                raise ValueError(
                    f"{type(vae).__name__} does not expose tile_sample_min_size"
                )
            spatial_factor = int(getattr(vae, "ffactor_spatial", 1))
            if spatial_factor <= 0:
                raise ValueError("VAE ffactor_spatial must be positive")
            if self._vae_tile_sample_min_size % spatial_factor:
                raise ValueError(
                    "vae_tile_sample_min_size must be divisible by "
                    f"ffactor_spatial={spatial_factor}"
                )
            vae.tile_sample_min_size = self._vae_tile_sample_min_size
            vae.tile_latent_min_size = (
                self._vae_tile_sample_min_size // spatial_factor
            )
        if self._vae_tile_overlap_factor is not None:
            if not hasattr(vae, "tile_overlap_factor"):
                raise ValueError(
                    f"{type(vae).__name__} does not expose tile_overlap_factor"
                )
            vae.tile_overlap_factor = self._vae_tile_overlap_factor
        if not self._vae_enable_tiling:
            return
        if hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling(use_tiling=True)
            except TypeError:
                vae.enable_tiling()
            except Exception as exc:
                logger.warning("VAE tiling could not be enabled: %s", exc)
        elif hasattr(vae, "enable_spatial_tiling"):
            vae.enable_spatial_tiling(True)

    def _configure_vae_memory_format(self, vae) -> None:
        """Select convolution layouts without rewriting model-specific decode.

        PyTorch's targeted converters only rewrite Conv2d/Conv3d weights. This
        is intentionally less aggressive than ``module.to(memory_format=...)``:
        unrelated four/five-dimensional parameters retain their native layout,
        while cuDNN can select NHWC/NDHWC kernels and propagate that layout
        between compatible operations.
        """

        configure_vae_memory_format(
            vae,
            self._vae_memory_format,
            owner_name=type(self).__name__,
        )

    def _normalize_decode_request(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> VaeDecoderRequest:
        del meta
        latent_handle = _common.decode_handle(input_params.get("latent_handle"))
        upstream_outputs = _common.collect_upstream_tensors(
            input_params, latent_handle
        )
        self._ensure_pipeline()
        resolved = _common.consume_inputs(
            self.memory_manager,
            keys=list(self._RC_INPUT_KEYS),
            upstream_outputs=upstream_outputs,
            upstream_shapes=latent_handle.get("upstream_shapes", {}) or {},
            run_device=str(self.device),
        )
        latents = resolved.get("latents")
        if latents is None:
            raise ValueError("VAE decoder input is missing 'latents'")
        if not torch.is_tensor(latents):
            raise TypeError(
                f"diffusion VAE latents must be a tensor, got {type(latents)!r}"
            )
        if os.getenv("OMNI_FLOW_TENSOR_TRANSPORT_PROFILE", "").strip().lower() in {
            "1", "true", "yes", "on",
        }:
            logger.info(
                "[tensor_transport] decoder_input device=%s run_device=%s "
                "shape=%s dtype=%s data_ptr=%#x",
                latents.device,
                self.device,
                tuple(latents.shape),
                latents.dtype,
                latents.data_ptr(),
            )
        # Cross-role diffusion outputs conventionally retain their singleton
        # request batch. The common decoder owns the actual dynamic batch axis.
        if latents.ndim >= 1 and int(latents.shape[0]) == 1:
            latents = latents[0]
        return VaeDecoderRequest(latent=latents, metadata={})

    def _decode_batch(self, batch: VaeDecoderBatch):
        self._ensure_pipeline()

        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        req = Req(prompt="")
        req.is_prompt_processed = True
        req.latents = batch.tensors["latents"]
        req = self._decoding_stage.forward(req, self.server_args)
        if req.output is None:
            raise RuntimeError("VAE decoding stage produced no output")
        return req.output

    def _split_decode_batch(self, output, batch, metas):
        del batch, metas
        if not torch.is_tensor(output) or output.ndim not in (4, 5):
            raise TypeError(
                "diffusion VAE decode must return BCHW or BCTHW tensor, got "
                f"{type(output)!r}"
            )
        results = []
        for image in output.unbind(0):
            if image.ndim == 4:
                if int(image.shape[1]) != 1:
                    raise ValueError(
                        "generic diffusion VAE decoder only persists images; "
                        f"received video shape {tuple(image.shape)}"
                    )
                image = image[:, 0]
            results.append(VaeDecoderOutput(image=image))
        return results

    def stop(self) -> None:
        self._pipeline = None
        self._decoding_stage = None
        super().stop()


__all__ = ["DiffusionVaeDecoderRole"]
