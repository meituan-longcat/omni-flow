# SPDX-License-Identifier: Apache-2.0
"""VAE role: run VAE encode/decode operations.

This module provides:
  * :class:`VaeBackend` — abstract base class for VAE encode/decode roles
  * :class:`DiffusersVaeBackend` — concrete backend for diffusers-layout
    checkpoints (FLUX, etc).
  * :func:`_save_tensor_as_png` — convert CHW/NCHW tensor to PNG

Model-specific subclasses live alongside their pipeline examples.
See :mod:`omni_flow.examples.hunyuan_image3_pipeline.role_impl.hunyuan_vae`
for the HunyuanImage-3 (LLM-backbone) implementation.
"""

from __future__ import annotations

import logging
import os
import threading
from abc import abstractmethod
from typing import Any, Dict, List

from PIL import Image
import torch

from omni_flow.compute_flow.diffusion import _common
from omni_flow.compute_flow.utils._encode_cache import EncodeCacheMixin
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

logger = logging.getLogger(__name__)


def _save_tensor_as_png(image_tensor: torch.Tensor, path: str) -> None:
    """Save a CHW or NCHW float tensor in [-1,1] or [0,1] as PNG.

    Decoder-private: only used inside ``decode()`` to land the VAE output
    on disk. Kept here (not in ``_common``) since no other role writes
    images.
    """

    t = image_tensor.detach()
    if t.dim() == 4:
        t = t[0]
    raw_min = float(t.min())
    raw_max = float(t.max())
    raw_mean = float(t.mean())
    if t.min() < 0:
        t = (t + 1.0) / 2.0
    t = t.clamp(0, 1).cpu().to(torch.float32)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).astype("uint8")
    print(
        f"[_save_tensor_as_png] path={path} raw shape={tuple(image_tensor.shape)} "
        f"min={raw_min:.4f} max={raw_max:.4f} mean={raw_mean:.4f} "
        f"→ uint8 min={arr.min()} max={arr.max()} mean={arr.mean():.1f}",
        flush=True,
    )
    Image.fromarray(arr).save(path, format="PNG")


class VaeBackend(EncodeCacheMixin, RoleImpl):
    """Abstract base class for VAE encode/decode roles.

    Subclasses must implement:
      - _load_modules(): Load VAE and optional patch_embed modules
      - _build_stage(modules): Build the decoding stage

    Hardcoded I/O contract:
        - required modules: ``vae``
        - inputs from RequestCache: ``latents`` → ``Req.latents``
        - outputs: PNG file path (no RequestCache write)
    """

    _RC_INPUT_KEYS = ("latents",)

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        for noisy in (
            "omni_flow.data_flow.memory_manager_client",
            "omni_flow.data_flow.global_params_memory_pool.meta_manager",
            "omni_flow.utils.zmq_server",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        backend_params = dict(config.get("backend_params", {}))
        backend_params.pop("role_io", None)

        # VAE spatial tiling switch (decoder-side knob, not passed to sglang server_args).
        self._vae_enable_tiling = bool(backend_params.pop("vae_enable_tiling", True))

        diff_kwargs, _srt_kwargs, omni_flow_kwargs = _common.split_backend_params(backend_params)
        self.server_args = _common.build_diff_server_args(diff_kwargs)
        for k, v in omni_flow_kwargs.items():
            setattr(self.server_args, k, v)

        super().__init__(
            name, graph_path, config,
            only_master_serve=False, **kwargs,
        )

        self._engine_lock = threading.Lock()
        self._pipeline = None
        self._decoding_stage = None
        self._patch_embed = None

        try:
            self._ensure_pipeline()
        except Exception as e:
            logger.error(
                "[%s] eager init failed: %s", type(self).__name__, e,
                exc_info=True,
            )
            raise
        self.start()

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        with self._engine_lock:
            if self._pipeline is not None:
                return self._pipeline
            _common.maybe_init_distributed(self.server_args, type(self).__name__)
            _common.set_global_server_args(self.server_args)

            modules = self._load_modules()

            self._pipeline = _common.PipelineShim(modules, self.server_args)
            _common.finalize_pipeline_config(self.server_args)
            self._decoding_stage = self._build_stage(modules)
            print(
                f"[{type(self).__name__}] role pipeline ready: modules="
                f"{sorted(modules.keys())} stage="
                f"{type(self._decoding_stage).__name__}",
                flush=True,
            )
        return self._pipeline

    @abstractmethod
    def _load_modules(self) -> Dict[str, Any]:
        """Load required modules (vae, etc.) and return as dict.

        Should also set self._patch_embed if needed for encode().
        """
        raise NotImplementedError

    @abstractmethod
    def _build_stage(self, modules: Dict[str, Any]):
        """Build and return the decoding stage from loaded modules."""
        raise NotImplementedError

    def _configure_vae_tiling(self, vae) -> None:
        """Enable VAE spatial tiling if configured and supported."""
        if self._vae_enable_tiling and hasattr(vae, "enable_tiling"):
            try:
                vae.enable_tiling(use_tiling=True)
                print(
                    f"[{type(self).__name__}] VAE spatial tiling ENABLED "
                    "(set backend_params.vae_enable_tiling=false to opt out)",
                    flush=True,
                )
            except Exception as e:
                logger.warning(
                    "[%s] vae.enable_tiling() failed: %s; "
                    "falling back to one-shot decode (may OOM on 1024+)",
                    type(self).__name__, e,
                )

    async def decode(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """Decode latents to image and save as PNG."""
        session_id = meta.session_id
        rid = meta.rid

        input_params = self.memory_manager.get_real_tensor(input_params, flatten=True)
        latent_handle = _common.decode_handle(input_params.get("latent_handle"))
        upstream_outputs = _common.collect_upstream_tensors(input_params, latent_handle)

        self._ensure_pipeline()
        from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

        req = Req(prompt="")
        req.is_prompt_processed = True

        run_device = f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}"
        resolved = _common.consume_inputs(
            self.memory_manager,
            keys=list(self._RC_INPUT_KEYS),
            upstream_outputs=upstream_outputs,
            upstream_shapes=latent_handle.get("upstream_shapes", {}) or {},
            run_device=run_device,
        )
        latents = resolved.get("latents")
        if latents is not None:
            req.latents = latents
            logger.info(
                "[%s] consume rid=%s latents=%s",
                type(self).__name__, rid, tuple(latents.shape),
            )

        req = self._decoding_stage.forward(req, self.server_args)

        output_path = ""
        if req.output is not None:
            try:
                out_dir = os.environ.get(
                    "OMNI_FLOW_DIFFUSION_OUTPUT_DIR",
                    "/tmp/omni_flow_diffusion_outputs",
                )
                os.makedirs(out_dir, exist_ok=True)
                fname = f"{session_id or 'sess'}_{rid[-8:]}.png"
                output_path = os.path.join(out_dir, fname)
                _save_tensor_as_png(req.output, output_path)
                logger.info(
                    "[%s] saved %s rid=%s", type(self).__name__, output_path, rid,
                )
            except Exception as e:
                logger.error("[%s] PNG save failed: %s", type(self).__name__, e)
                output_path = ""

        yield self.memory_manager.wrap_output_for_return({
            "image_b64": output_path,
        })

    async def encode(self, meta: RequestMeta, input_params: Dict[str, Any]):
        """VAE-encode image(s) to latents.

        Default implementation yields empty tensors. Subclasses that support
        encode() should override this method.
        """
        logger.warning(
            "[%s.encode] not implemented; yielding empty latents",
            type(self).__name__,
        )
        yield self.memory_manager.wrap_output_for_return({
            "vae_latents": torch.empty(0),
            "vae_spatial_shapes": torch.zeros(0, 2, dtype=torch.int32),
        })

    def stop(self) -> None:
        self._pipeline = None
        self._decoding_stage = None
        self._patch_embed = None
        super().stop()


class DiffusersVaeBackend(VaeBackend):
    """VAE backend for diffusers-style checkpoints (FLUX, etc).

    Uses the standard model_index.json driven module loading path.
    """

    def _load_modules(self) -> Dict[str, Any]:
        return _common.load_required_modules(
            self.server_args, ["vae"], type(self).__name__,
        )

    def _build_stage(self, modules: Dict[str, Any]):
        vae = modules.get("vae")
        if vae is None:
            raise ValueError(f"{type(self).__name__} requires 'vae' module")

        self._configure_vae_tiling(vae)

        from sglang.multimodal_gen.runtime.pipelines_core.stages import DecodingStage
        return DecodingStage(vae=vae, pipeline=self._pipeline, component_name="vae")
