"""HunyuanImage3 model-specific hook for the shared vision encoder.

The framework owns cross-request batching, shared-memory transport and the
CUDA Graph cache. This module owns SigLIP2 preprocessing, checkpoint loading,
padded batch assembly, spatial position preparation and result splitting.
"""

from dataclasses import dataclass
import json
import os
from typing import Any, Dict, List, Mapping, Sequence, Union

import torch
from PIL import Image

# 显式子模块路径，绕开 transformers __init__.py lazy-load 在 Ray actor 子进程的偶发问题
from transformers.models.auto.configuration_auto import AutoConfig
from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask
from transformers.models.siglip2.image_processing_siglip2_fast import (
    Siglip2ImageProcessorFast,
)

from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
)
from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.processor import (
    ResolutionGroup,
    _rgba_to_rgb,
)
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.utils.modeling import (
    PackedSequenceMetadata,
    ParallelModule,
    TensorParallelContext,
    load_parameter,
    load_parameter_part,
    materialize_packed_sequence_metadata,
)
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.siglip2 import (
    LightProjector,
    Siglip2VisionTransformer,
)
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


class HunyuanImage3UnderstandingProcessor:
    """Image processor for HunyuanImage3 understanding-mode (image+text → text).

    Wraps ``Siglip2ImageProcessorFast`` and additionally returns
    ``base_size``/``ratio_index`` so the LLM-side prompt builder can emit the
    correct ``<img_size_*>`` / ``<img_ratio_*>`` tokens.

    Output keys (i2t)
    -----------------
    - vit_pixel_values:         (B, num_patches, channels * patch_size**2)
    - vit_pixel_attention_mask: (B, num_patches)
    - vit_spatial_shapes:       (B, 2)  ViT patch grid (H, W)
    - base_size:                (B,)    chosen base size — feeds prompt template's
                                         ``<img_size_X>`` token
    - ratio_index:              (B,)    aspect-ratio bucket — feeds prompt
                                         template's ``<img_ratio_Y>`` token
    """

    def __init__(self, hf_config):
        self.hf_config = hf_config
        base_size = (
            getattr(hf_config, "image_base_size", None)
            or getattr(hf_config, "vit_input_resolution", None)
            or 1024  # Hunyuan default
        )
        self.reso_group = ResolutionGroup(base_size=int(base_size))
        self.vit_processor = Siglip2ImageProcessorFast.from_dict(
            hf_config.vit_processor
        )

    @staticmethod
    def _vit_attr(vit_cfg, key, default=None):
        if isinstance(vit_cfg, dict):
            return vit_cfg.get(key, default)
        return getattr(vit_cfg, key, default)

    def __call__(self, images: Union[Image.Image, List[Image.Image]]):
        if isinstance(images, Image.Image):
            images = [images]
        if not images:
            return {}

        batch = []
        for image in images:
            if (
                self._vit_attr(self.hf_config.vit, "num_channels", 3) == 3
                and image.mode == "RGBA"
            ):
                image = _rgba_to_rgb(image)

            entry = {}

            # ---------- ViT path (Siglip2 fast processor) ----------
            vit_out = self.vit_processor(image)
            for key in ("pixel_values", "pixel_attention_mask", "spatial_shapes"):
                v = vit_out[key]
                if isinstance(v, list):
                    v = (
                        torch.tensor(v, dtype=torch.long)
                        if key == "spatial_shapes"
                        else torch.stack(v, dim=0)
                    )
                entry[f"vit_{key}"] = v.squeeze(0)

            # ---------- Aspect-ratio bucket metadata (used by LLM-side
            # prompt builder for ``<img_size_*> <img_ratio_*>`` tokens) ----
            target_w, target_h = self.reso_group.get_target_size(
                image.width, image.height
            )
            base_size, ratio_index = self.reso_group.get_base_size_and_ratio_index(
                target_w, target_h
            )
            entry["base_size"] = torch.tensor(base_size, dtype=torch.long)
            entry["ratio_index"] = torch.tensor(ratio_index, dtype=torch.long)

            batch.append(entry)

        return {k: torch.stack([d[k] for d in batch], dim=0) for k in batch[0]}


def _has_hunyuan_image3_vision(hf_config) -> bool:
    """检测 hf_config 是否含 HunyuanImage3 的 vision 子配置。"""
    return hasattr(hf_config, "vit") and (
        hasattr(hf_config, "vit_aligner") or hasattr(hf_config, "projector_type")
    )


def _build_aligner_config(hf_config) -> Dict[str, Any]:
    """LightProjector 期望 config 含 projector_type / input_dim / n_embed / depth。
    HunyuanImage3 把它们放在 hf_config.vit_aligner 子 dict。
    """
    if hasattr(hf_config, "vit_aligner") and hf_config.vit_aligner:
        a = (
            hf_config.vit_aligner
            if isinstance(hf_config.vit_aligner, dict)
            else hf_config.vit_aligner.__dict__
        )
    else:
        a = {}
    return {
        "projector_type": a.get("projector_type", "mlp_gelu"),
        "input_dim": a.get(
            "input_dim",
            (
                hf_config.vit.get("hidden_size")
                if isinstance(hf_config.vit, dict)
                else hf_config.vit.hidden_size
            ),
        ),
        "n_embed": a.get("n_embed", hf_config.hidden_size),
        "depth": a.get("depth", 2),
    }


@dataclass
class _PreparedHunyuanImage3Item:
    pixel_values: torch.Tensor
    attention_mask: torch.Tensor
    spatial_shape: torch.Tensor


class HunyuanImage3VisionModels(ParallelModule):
    """One managed weight boundary for the SigLIP2 tower and projector."""

    def __init__(
        self,
        hf_config,
        aligner_config: Mapping[str, Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        context: TensorParallelContext | None = None,
        attention_backend: str = "sdpa",
    ) -> None:
        super().__init__(context=context)
        self.vision_tower = Siglip2VisionTransformer(
            hf_config.vit,
            context=self.tp_context,
            attention_backend=attention_backend,
            device=device,
            dtype=dtype,
        ).to(device=device, dtype=dtype)
        self.projector = LightProjector(
            dict(aligner_config),
            context=self.tp_context,
            device=device,
            dtype=dtype,
        )


@register_vision_encoder_hook("hunyuan_image3", "hunyuan-image3")
class HunyuanImage3VisionEncoderHook(VisionEncoderHook):
    """Padded SigLIP2 batch with graph-safe encoder/projector execution.

    Image decoding and preprocessing stay request-local on CPU. ``collate``
    pads requests to one device batch and computes the image-size-dependent
    position embeddings outside CUDA Graph capture. The captured region then
    contains tensor-only transformer and projector operations.
    """

    model_family = "hunyuan_image3"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        trust_remote_code = bool(self.config.get("trust_remote_code", True))
        self.hf_config = AutoConfig.from_pretrained(
            self.model_path, trust_remote_code=trust_remote_code
        )
        if not _has_hunyuan_image3_vision(self.hf_config):
            raise RuntimeError(
                "checkpoint does not contain HunyuanImage3 vit/vit_aligner config"
            )

        self.processor = HunyuanImage3UnderstandingProcessor(self.hf_config)
        aligner_config = _build_aligner_config(self.hf_config)
        self.hidden_size = int(aligner_config["n_embed"])
        tp_context = TensorParallelContext.from_torch_distributed()
        attention_backend = str(self.config.get("attention_backend", "sdpa"))

        def build_models() -> HunyuanImage3VisionModels:
            return HunyuanImage3VisionModels(
                self.hf_config,
                aligner_config,
                device=self.device,
                dtype=self.dtype,
                context=tp_context,
                attention_backend=attention_backend,
            )

        def load_weights(models: HunyuanImage3VisionModels) -> None:
            self._load_weights(models.vision_tower, models.projector)

        models = self.load_managed_model(
            build_model=build_models,
            load_weights=load_weights,
            postprocess=lambda model: model.eval(),
            weight_root=f"{self.model_path}::hunyuan_vision",
            target_device=self.device,
        )
        self.vision_models = models
        self.vision_tower = models.vision_tower
        self.projector = models.projector

    @staticmethod
    def _load_weight_subset(model_path: str, prefix: str) -> Dict[str, torch.Tensor]:
        """Load one model-owned prefix without importing a legacy Role."""

        from safetensors.torch import safe_open

        index_path = os.path.join(model_path, "model.safetensors.index.json")
        single_path = os.path.join(model_path, "model.safetensors")
        files_to_keys: Dict[str, list[str] | None] = {}
        if os.path.exists(index_path):
            with open(index_path, "r", encoding="utf-8") as stream:
                weight_map = json.load(stream)["weight_map"]
            for name, filename in weight_map.items():
                if name.startswith(prefix):
                    files_to_keys.setdefault(
                        os.path.join(model_path, filename), []
                    ).append(name)
        elif os.path.exists(single_path):
            files_to_keys[single_path] = None
        else:
            raise FileNotFoundError(
                f"no safetensors checkpoint found under {model_path}"
            )

        state: Dict[str, torch.Tensor] = {}
        for filename, selected_names in files_to_keys.items():
            with safe_open(filename, framework="pt", device="cpu") as stream:
                names = selected_names or [
                    name for name in stream.keys() if name.startswith(prefix)
                ]
                for name in names:
                    state[name[len(prefix) :]] = stream.get_tensor(name)
        if not state:
            raise RuntimeError(
                f"checkpoint {model_path} contains no tensors with prefix {prefix!r}"
            )
        return state

    def _load_weights(
        self,
        vision_tower: Siglip2VisionTransformer,
        projector: LightProjector,
    ) -> None:
        vision_state = self._load_weight_subset(self.model_path, "vision_model.")
        aligner_state = self._load_weight_subset(self.model_path, "vision_aligner.")
        vision_missing, vision_unexpected = self._load_parallel_state(
            vision_tower, vision_state
        )
        aligner_missing, aligner_unexpected = self._load_parallel_state(
            projector, aligner_state
        )
        if vision_missing or vision_unexpected or aligner_missing or aligner_unexpected:
            logger.warning(
                "[HunyuanImage3.vision_load] non-strict checkpoint mismatch "
                "vision_missing=%s vision_unexpected=%s aligner_missing=%s "
                "aligner_unexpected=%s",
                vision_missing,
                vision_unexpected,
                aligner_missing,
                aligner_unexpected,
            )
        logger.info(
            "[HunyuanImage3.vision_load] vision_tensors=%d aligner_tensors=%d "
            "device=%s dtype=%s hidden_size=%d",
            len(vision_state),
            len(aligner_state),
            self.device,
            self.dtype,
            self.hidden_size,
        )

    @staticmethod
    def _load_parallel_state(module, state):
        targets = dict(module.named_parameters())
        loaded: set[str] = set()
        unexpected: list[str] = []
        packed: dict[str, set[int]] = {}
        for source_name, value in state.items():
            name = source_name
            part = None
            for source, index in (("q_proj", 0), ("k_proj", 1), ("v_proj", 2)):
                marker = f".self_attn.{source}."
                if marker in name:
                    name = name.replace(marker, ".self_attn.qkv.")
                    part = index
                    break
            name = name.replace(".self_attn.out_proj.", ".self_attn.proj.")
            target = targets.get(name)
            if target is None:
                unexpected.append(source_name)
                continue
            if part is None:
                load_parameter(target, value)
                loaded.add(name)
            else:
                load_parameter_part(target, value, part_index=part)
                pieces = packed.setdefault(name, set())
                pieces.add(part)
                if pieces == {0, 1, 2}:
                    loaded.add(name)
        missing = sorted(set(targets) - loaded)
        return missing, sorted(unexpected)

    def prepare(
        self, payload: Any, options: Mapping[str, Any]
    ) -> _PreparedHunyuanImage3Item:
        modality = str(options.get("modality", "image"))
        if modality != "image":
            raise ValueError(
                f"HunyuanImage3 vision only supports images, got {modality!r}"
            )
        features = self.processor(load_image(payload))
        return _PreparedHunyuanImage3Item(
            pixel_values=features["vit_pixel_values"][0].cpu().contiguous(),
            attention_mask=features["vit_pixel_attention_mask"][0].cpu().contiguous(),
            spatial_shape=features["vit_spatial_shapes"][0]
            .to(dtype=torch.int64, device="cpu")
            .contiguous(),
        )

    def collate(
        self, prepared: Sequence[_PreparedHunyuanImage3Item]
    ) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("HunyuanImage3 collate requires at least one image")
        patch_widths = {int(item.pixel_values.shape[-1]) for item in prepared}
        if len(patch_widths) != 1:
            raise ValueError(
                f"HunyuanImage3 patch widths differ within one batch: {patch_widths}"
            )
        lengths = torch.tensor(
            [int(item.pixel_values.shape[0]) for item in prepared], dtype=torch.int64
        )
        max_length = int(lengths.max().item())
        patch_width = next(iter(patch_widths))
        pixels = torch.zeros(
            len(prepared), max_length, patch_width, dtype=prepared[0].pixel_values.dtype
        )
        masks = torch.zeros(
            len(prepared), max_length, dtype=prepared[0].attention_mask.dtype
        )
        for index, item in enumerate(prepared):
            length = int(lengths[index])
            pixels[index, :length].copy_(item.pixel_values)
            masks[index, :length].copy_(item.attention_mask)
        spatial_shapes_cpu = (
            torch.stack([item.spatial_shape for item in prepared], dim=0)
            .to(dtype=torch.int64, device="cpu")
            .contiguous()
        )
        pixels = pixels.to(device=self.device, dtype=self.dtype, non_blocking=True)
        masks = masks.to(device=self.device, non_blocking=True)
        spatial_shapes = spatial_shapes_cpu.to(device=self.device, non_blocking=True)

        # Spatial interpolation contains Python shape control and therefore is
        # intentionally outside the captured graph. Its output has a stable
        # padded shape and becomes a normal graph input.
        hidden_states = self.vision_tower.embeddings(pixels, spatial_shapes)
        if masks is not None and not self.vision_tower._use_flash_attention_2:
            encoder_mask = _prepare_4d_attention_mask(masks, hidden_states.dtype)
        else:
            encoder_mask = masks
        sequence_lengths = tuple(int(value) for value in lengths.tolist())
        sequence_metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=sum(sequence_lengths),
            device=hidden_states.device,
        )
        return VisionEncoderBatch(
            tensors={
                "hidden_states": hidden_states,
                "attention_mask": encoder_mask,
                **sequence_metadata.to_graph_tensors(),
            },
            token_lengths=lengths,
            metadata={
                "spatial_shapes_cpu": spatial_shapes_cpu,
                "sequence_lengths": sequence_metadata.sequence_lengths,
            },
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        return self.graph_forward(batch.tensors)

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...]:
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        return (
            self.model_family,
            tuple(
                (name, tuple(value.shape), str(value.dtype))
                for name, value in sorted(batch.tensors.items())
            ),
            self._active_sequence_lengths,
        )

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        sequence_lengths = getattr(self, "_active_sequence_lengths", ())
        if not sequence_lengths:
            raise RuntimeError("Hunyuan Image3 graph forward has no sequence lengths")
        sequence_metadata = PackedSequenceMetadata.from_graph_tensors(
            sequence_lengths,
            tensors,
        )
        encoded = self.vision_tower.encoder(
            inputs_embeds=tensors["hidden_states"],
            attention_mask=tensors["attention_mask"],
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            sequence_lengths=sequence_metadata,
        )
        hidden_states = self.vision_tower.post_layernorm(encoded[0])
        return self.projector(hidden_states)

    def split(
        self, output: torch.Tensor, batch: VisionEncoderBatch
    ) -> List[VisionEncoderResult]:
        if output.ndim != 3 or int(output.shape[0]) != batch.size:
            raise ValueError(
                "HunyuanImage3 output must be [batch,tokens,hidden], got "
                f"{tuple(output.shape)} for batch={batch.size}"
            )
        lengths = [int(value) for value in batch.token_lengths.tolist()]
        spatial_shapes = batch.metadata["spatial_shapes_cpu"]
        return [
            VisionEncoderResult(
                embedding=declare_output(
                    output[index, :length], device=self.device
                ),
                token_count=length,
                auxiliary={"vit_spatial_shapes": spatial_shapes[index : index + 1]},
            )
            for index, length in enumerate(lengths)
        ]


__all__ = [
    "HunyuanImage3UnderstandingProcessor",
    "HunyuanImage3VisionEncoderHook",
]
