"""BAGEL vision specialization for Compute Flow's batched encoder role."""

from __future__ import annotations

import io
import logging
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors import safe_open

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    split_by_lengths,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.ops.transfer import PinnedTransferRing
from omni_flow.data_flow.client.media import is_media_uri

from .source import bagel_configs

logger = logging.getLogger(__name__)

try:
    import torchvision.io as _tvio
except Exception:
    _tvio = None


def _unwrap_image_source(payload: Any) -> Any:
    source = payload
    while isinstance(source, dict):
        for key in ("image", "image_url", "url", "path", "data", "bytes"):
            value = source.get(key)
            if isinstance(value, dict):
                value = value.get("url")
            if value is not None:
                source = value
                break
        else:
            return None
    return source


def _has_alpha_header(data: bytes | bytearray | memoryview) -> bool:
    view = memoryview(data)
    nbytes = len(view)
    if (
        nbytes >= 26
        and view[0] == 0x89
        and view[1] == 0x50
        and view[2] == 0x4E
        and view[3] == 0x47
    ):
        if view[25] in (4, 6):
            return True
        if b"tRNS" in bytes(view[: min(nbytes, 4096)]):
            return True
    if (
        nbytes >= 21
        and view[:4].tobytes() == b"RIFF"
        and view[8:16].tobytes() == b"WEBPVP8X"
        and (view[20] & 0x10) != 0
    ):
        return True
    return False


def _is_gif_header(data: bytes | bytearray | memoryview) -> bool:
    view = memoryview(data)
    return len(view) >= 6 and view[:6].tobytes() in (b"GIF87a", b"GIF89a")


def _decode_bytes_fast(data: bytes | bytearray | memoryview) -> torch.Tensor | None:
    if _tvio is None or not data:
        return None
    if _has_alpha_header(data) or _is_gif_header(data):
        return None
    try:
        buf = torch.frombuffer(bytearray(data), dtype=torch.uint8)
        decoded = _tvio.decode_image(buf, mode=_tvio.ImageReadMode.RGB)
        if decoded.ndim == 3 and decoded.shape[0] == 3:
            return decoded
    except Exception:
        return None
    return None


def _fast_decode_rgb_u8(
    payload: Any,
    pil_img2rgb,
) -> tuple[torch.Tensor | None, bytes | None]:
    """Decode encoded image bytes in memory without /tmp scratch files.

    In bytes-mode hooks, VisionPipeline asynchronously materializes any
    omniflow-media:// URI before calling prepare(), so an unmaterialized media
    URI must never trigger a synchronous MM read here.

    Returns ``(rgb_u8_tensor, raw_bytes)``. When ``rgb_u8_tensor`` is ``None``
    and ``raw_bytes`` is populated, callers can decode via PIL from memory.
    """
    source = _unwrap_image_source(payload)
    if source is None:
        return None, None
    if isinstance(source, str) and is_media_uri(source):
        raise ValueError(
            "media URI requires native request materialization before image decoding"
        )
    raw_bytes: bytes | None = None
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            raw_bytes = bytes(source)
        elif isinstance(source, str):
            candidate = source[7:] if source.startswith("file://") else source
            if os.path.isfile(candidate):
                with open(candidate, "rb") as stream:
                    raw_bytes = stream.read()
    except Exception:
        return None, None

    if raw_bytes is None:
        return None, None

    decoded = _decode_bytes_fast(raw_bytes)
    if decoded is not None:
        return decoded, None

    try:
        with Image.open(io.BytesIO(raw_bytes)) as image:
            rgb_image = pil_img2rgb(image)
            rgb_u8 = (
                torch.from_numpy(np.array(rgb_image, copy=True))
                .permute(2, 0, 1)
                .contiguous()
            )
            return rgb_u8, None
    except Exception:
        return None, raw_bytes


@dataclass(frozen=True)
class _PreparedVision:
    patches: torch.Tensor
    position_ids: torch.Tensor
    raw_rgb_u8: torch.Tensor | None = None
    vae_hw: tuple[int, int] = (0, 0)
    vit_hw: tuple[int, int] = (0, 0)


class _VisionStage(torch.nn.Module):
    def __init__(self, vit_model, connector, position_embedding):
        super().__init__()
        self.vit_model = vit_model
        self.connector = connector
        self.vit_pos_embed = position_embedding

    def forward(self, patches, positions, lengths, cu_seqlens=None, max_seqlen=None):
        if cu_seqlens is None:
            cu_seqlens = torch.nn.functional.pad(torch.cumsum(lengths, dim=0), (1, 0)).int()
        if max_seqlen is None:
            max_seqlen = int(lengths.max().item())
        encoded = self.vit_model(
            packed_pixel_values=patches,
            packed_flattened_position_ids=positions,
            cu_seqlens=cu_seqlens,
            max_seqlen=int(max_seqlen),
        )
        return self.connector(encoded) + self.vit_pos_embed(positions)


@register_vision_encoder_hook("bagel")
class BagelVisionEncoderHook(VisionEncoderHook):
    media_payload_type = "bytes"
    model_family = "bagel"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from .bagel_preprocessing import (
            ImageTransform,
            flattened_position_ids,
            patchify,
            pil_image_to_rgb,
        )
        from .bagel_embeddings import MLPconnector, PositionEmbedding
        from .bagel_vision import SiglipVisionModel

        self._patchify = patchify
        self._pil_img2rgb = pil_image_to_rgb
        self._position_ids = flattened_position_ids
        self._vae_resize = ImageTransform(1024, 512, 16).resize_transform
        self._vit_transform = ImageTransform(980, 224, 14)
        self._vit_resize = self._vit_transform.resize_transform
        self._gpu_preprocess = bool(self.config.get("gpu_preprocess", False))
        self._output_device = str(self.config.get("output_device", "cpu")).lower()
        self._enable_cuda_graph = bool(self.config.get("enable_cuda_graph", False))
        self._compile_enabled = bool(self.config.get("vit_compile", False))
        self._active_max_seqlen: int | None = None
        self._active_lengths: tuple[int, ...] = ()
        self._pinned_input_buf: torch.Tensor | None = None
        _llm, vit_config, _vae, bagel_config = bagel_configs(
            self.model_path, self.config
        )

        def build_stage():
            vit_model = SiglipVisionModel(vit_config)
            vit_model.vision_model.embeddings.convert_conv2d_to_linear(
                vit_config, meta=False
            )
            connector = MLPconnector(
                vit_config.hidden_size,
                bagel_config.llm_config.hidden_size,
                bagel_config.connector_act,
            )
            position = PositionEmbedding(
                bagel_config.vit_max_num_patch_per_side,
                bagel_config.llm_config.hidden_size,
            )
            return _VisionStage(vit_model, connector, position).to(dtype=self.dtype)

        checkpoint = os.path.join(self.model_path, "ema.safetensors")
        prefixes = ("vit_model.", "connector.", "vit_pos_embed.")

        def load_weights(stage):
            state = {}
            with safe_open(checkpoint, framework="pt", device="cpu") as stream:
                for name in stream.keys():
                    if name.startswith(prefixes):
                        state[name] = stream.get_tensor(name)
            incompatible = stage.load_state_dict(state, strict=True)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise RuntimeError(
                    "BAGEL vision checkpoint mismatch: "
                    f"missing={incompatible.missing_keys} "
                    f"unexpected={incompatible.unexpected_keys}"
                )

        def postprocess_stage(stage):
            stage.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
            stage.vit_model.finalize_weights()
            return stage

        self.stage = self.load_managed_model(
            build_model=build_stage,
            load_weights=load_weights,
            postprocess=postprocess_stage,
            weight_root=f"{self.model_path}::bagel_vision",
            target_device=self.device,
        )
        self.stage.vit_model.finalize_weights()
        self._compiled_stage = None
        if self._compile_enabled and self.device.type == "cuda":
            try:
                self._compiled_stage = torch.compile(
                    self.stage,
                    dynamic=True,
                    fullgraph=False,
                )
            except Exception as exc:
                logger.warning(
                    "[bagel.vision] torch.compile setup failed; staying eager: %s",
                    exc,
                )
                self._compiled_stage = None

    def _load_pil_rgb(self, payload: Any) -> Image.Image:
        source = _unwrap_image_source(payload)
        if isinstance(source, str) and is_media_uri(source):
            raise ValueError(
                "media URI requires native request materialization before image decoding"
            )
        if isinstance(source, (bytes, bytearray, memoryview)):
            image = Image.open(io.BytesIO(source))
            rgb = self._pil_img2rgb(image)
            if rgb is image:
                rgb.load()
                return rgb
            image.close()
            return rgb
        return self._pil_img2rgb(load_image(payload))

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedVision:
        count = options.get("vision_count", 1)
        if isinstance(count, list):
            count = count[-1] if count else 0
        if int(count or 0) == 0:
            return _PreparedVision(torch.empty((0, 0)), torch.empty(0, dtype=torch.long))
        if self._gpu_preprocess and self.device.type == "cuda":
            rgb_u8, raw_bytes = _fast_decode_rgb_u8(payload, self._pil_img2rgb)
            if rgb_u8 is None:
                if raw_bytes is not None:
                    with Image.open(io.BytesIO(raw_bytes)) as raw_image:
                        converted = self._pil_img2rgb(raw_image)
                        if converted is raw_image:
                            converted.load()
                        image = converted
                else:
                    image = self._load_pil_rgb(payload)
                rgb_u8 = (
                    torch.from_numpy(np.array(image, copy=True))
                    .permute(2, 0, 1)
                    .contiguous()
                )
            orig_h, orig_w = int(rgb_u8.shape[-2]), int(rgb_u8.shape[-1])
            vae_w, vae_h = self._vae_resize.target_size(orig_w, orig_h)
            vit_w, vit_h = self._vit_resize.target_size(vae_w, vae_h)
            positions = self._position_ids(vit_h, vit_w, 14, 70)
            return _PreparedVision(
                patches=torch.empty((0, 0)),
                position_ids=positions,
                raw_rgb_u8=rgb_u8,
                vae_hw=(vae_h, vae_w),
                vit_hw=(vit_h, vit_w),
            )
        image = self._load_pil_rgb(payload)
        # Generation/editing first uses the VAE resize and feeds that same
        # resized image into SigLIP, matching InterleaveInferencer.
        image = self._vae_resize(image)
        pixels = self._vit_transform(image)
        h, w = pixels.shape[-2:]
        positions = self._position_ids(h, w, 14, 70)
        return _PreparedVision(self._patchify(pixels, 14), positions)

    def _stage_pinned_u8_to_device(self, rgb_u8: torch.Tensor) -> torch.Tensor:
        if rgb_u8.device.type != "cpu":
            return rgb_u8.to(device=self.device, non_blocking=True)
        if self.device.type == "cpu":
            return rgb_u8.to(device=self.device)
        if rgb_u8.is_pinned():
            return rgb_u8.to(device=self.device, non_blocking=True)
        src = rgb_u8.contiguous()
        numel = src.numel()
        ring = getattr(self, "_pinned_input_ring", None)
        if ring is None:
            ring = PinnedTransferRing.for_device(
                self.device,
                slots=2,
                initial_capacity=max(numel, 3 * 1024 * 1024),
                dtype=torch.uint8,
            )
            self._pinned_input_ring = ring
        if ring is None:
            return src.to(device=self.device, non_blocking=True)
        with ring.lease(numel) as slot:
            staged = slot.buffer[:numel].view(src.shape)
            staged.copy_(src)
            return slot.to_device(staged, self.device)

    def _gpu_prepare_item(self, item: _PreparedVision) -> torch.Tensor:
        tensor = (
            self._stage_pinned_u8_to_device(item.raw_rgb_u8)
            .to(dtype=torch.float32)
            .unsqueeze(0)
        )
        orig_h, orig_w = int(tensor.shape[-2]), int(tensor.shape[-1])
        vae_h, vae_w = item.vae_hw
        if (vae_h, vae_w) != (orig_h, orig_w):
            tensor = F.interpolate(
                tensor,
                size=(vae_h, vae_w),
                mode="bicubic",
                antialias=True,
                align_corners=False,
            ).clamp_(0.0, 255.0)
        vit_h, vit_w = item.vit_hw
        if (vit_h, vit_w) != (vae_h, vae_w):
            tensor = F.interpolate(
                tensor,
                size=(vit_h, vit_w),
                mode="bicubic",
                antialias=True,
                align_corners=False,
            ).clamp_(0.0, 255.0)
        tensor = tensor.squeeze(0).mul_(2.0 / 255.0).sub_(1.0).to(self.dtype)
        ph, pw = vit_h // 14, vit_w // 14
        return (
            tensor.reshape(3, ph, 14, pw, 14)
            .permute(1, 3, 2, 4, 0)
            .reshape(-1, 14 * 14 * 3)
        )

    def collate(self, prepared: Sequence[_PreparedVision]) -> VisionEncoderBatch:
        lengths_list = [
            int(item.position_ids.shape[0])
            if item.raw_rgb_u8 is not None
            else int(item.patches.shape[0])
            for item in prepared
        ]
        lengths = torch.tensor(lengths_list, dtype=torch.int32)
        positive_lengths = [length for length in lengths_list if length > 0]
        nonempty = [
            item for item, length in zip(prepared, lengths_list) if length > 0
        ]
        cu_list = [0]
        acc = 0
        for length in positive_lengths:
            acc += length
            cu_list.append(acc)
        if nonempty:
            patch_parts = [
                self._gpu_prepare_item(item)
                if item.raw_rgb_u8 is not None
                else item.patches.to(self.device, self.dtype, non_blocking=True)
                for item in nonempty
            ]
            patches = (
                patch_parts[0]
                if len(patch_parts) == 1
                else torch.cat(patch_parts, dim=0)
            )
            pos_parts = [item.position_ids for item in nonempty]
            positions = (
                pos_parts[0] if len(pos_parts) == 1 else torch.cat(pos_parts, dim=0)
            ).to(self.device, non_blocking=True)
            cu_seqlens = torch.tensor(cu_list, dtype=torch.int32, device=self.device)
        else:
            patches = torch.empty((0, 14 * 14 * 3), device=self.device, dtype=self.dtype)
            positions = torch.empty(0, device=self.device, dtype=torch.long)
            cu_seqlens = torch.zeros((1,), dtype=torch.int32, device=self.device)
        return VisionEncoderBatch(
            tensors={
                "patches": patches,
                "positions": positions,
                "cu_seqlens": cu_seqlens,
            },
            token_lengths=lengths.to(self.device, non_blocking=True),
            metadata={
                "lengths": lengths_list,
                "positive_lengths": tuple(positive_lengths),
                "total_tokens": acc,
                "max_seqlen": max(positive_lengths, default=0),
            },
        )

    def _run_stage(
        self,
        patches: torch.Tensor,
        positions: torch.Tensor,
        lengths: torch.Tensor | None,
        *,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int | None = None,
    ) -> torch.Tensor:
        compiled = getattr(self, "_compiled_stage", None)
        if compiled is not None:
            try:
                return compiled(
                    patches,
                    positions,
                    lengths,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                )
            except Exception as exc:
                logger.warning(
                    "[bagel.vision] torch.compile forward failed; falling back to eager: %s",
                    exc,
                )
                self._compiled_stage = None
        return self.stage(
            patches,
            positions,
            lengths,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
        )

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...] | None:
        if not getattr(self, "_enable_cuda_graph", False):
            return None
        if getattr(self, "_compiled_stage", None) is not None:
            return None
        meta = batch.metadata or {}
        total_tokens = int(meta.get("total_tokens", 0) or 0)
        max_seqlen = int(meta.get("max_seqlen", 0) or 0)
        positive_lengths = tuple(meta.get("positive_lengths") or ())
        cu_seqlens = batch.tensors.get("cu_seqlens")
        if (
            total_tokens <= 0
            or max_seqlen <= 0
            or not positive_lengths
            or cu_seqlens is None
        ):
            return None
        patches = batch.tensors["patches"]
        positions = batch.tensors["positions"]
        self._active_max_seqlen = max_seqlen
        self._active_lengths = positive_lengths
        return (
            self.model_family,
            tuple(patches.shape),
            str(patches.dtype),
            tuple(positions.shape),
            str(positions.dtype),
            tuple(cu_seqlens.shape),
            positive_lengths,
        )

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        max_seqlen = getattr(self, "_active_max_seqlen", None)
        if not max_seqlen:
            raise RuntimeError("BAGEL vision graph_forward has no active max_seqlen")
        return self.stage(
            tensors["patches"],
            tensors["positions"],
            None,
            cu_seqlens=tensors["cu_seqlens"],
            max_seqlen=max_seqlen,
        )

    def forward(self, batch: VisionEncoderBatch):
        meta = batch.metadata or {}
        total_tokens = meta.get("total_tokens")
        if total_tokens is None:
            total_tokens = int(batch.token_lengths.sum().item())
        if total_tokens == 0:
            return torch.empty(
                (0, self.stage.connector.fc2.out_features),
                device=self.device,
                dtype=self.dtype,
            )
        cu_seqlens = batch.tensors.get("cu_seqlens")
        max_seqlen = meta.get("max_seqlen")
        if cu_seqlens is not None and max_seqlen is not None:
            return self._run_stage(
                batch.tensors["patches"],
                batch.tensors["positions"],
                batch.token_lengths,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        positive = batch.token_lengths[batch.token_lengths > 0]
        return self._run_stage(
            batch.tensors["patches"], batch.tensors["positions"], positive
        )

    def split(self, output: Any, batch: VisionEncoderBatch):
        meta = batch.metadata or {}
        lengths = meta.get("lengths")
        if lengths is None:
            lengths = batch.token_lengths.cpu().tolist()
        output_dev = getattr(self, "_output_device", "cpu")
        use_device_out = (
            output_dev != "cpu"
            and isinstance(output, torch.Tensor)
            and output.device.type != "cpu"
        )
        if use_device_out:
            # Clone when CUDA graph is enabled so the next replay on the
            # single-owner forward stream cannot overwrite an in-flight
            # published GPU view owned by an overlapping batch.
            device_output = (
                output.clone()
                if getattr(self, "_enable_cuda_graph", False)
                else output
            )
            values = split_by_lengths(device_output, lengths)
            return [
                VisionEncoderResult(
                    embedding=declare_output(value, device=self.device),
                    token_count=int(length),
                )
                for value, length in zip(values, lengths)
            ]
        if isinstance(output, torch.Tensor) and output.device.type != "cpu":
            # Copy once into a fresh request-owned host tensor (not a shared
            # ring buffer) so overlapping publish tasks cannot alias, while
            # avoiding per-slice GPU->CPU transfers.
            host = output.cpu()
            values = split_by_lengths(host, lengths)
        else:
            values = [value.cpu() for value in split_by_lengths(output, lengths)]
        return [
            VisionEncoderResult(
                embedding=declare_output(value, device="cpu"),
                token_count=int(length),
            )
            for value, length in zip(values, lengths)
        ]


__all__ = ["BagelVisionEncoderHook"]
