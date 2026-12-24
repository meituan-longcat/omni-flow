"""Qwen4 vision encoder hook (CPU or CUDA) with two-level cache support."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence

import torch

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    IMAGE_GRID_THW_KEY,
    VIDEO_GRID_THW_KEY,
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
    merged_token_lengths,
    split_by_lengths,
    split_main_and_deepstack,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.encoder.vision_encoder.video_io import (
    VideoSamplingPreprocessor,
    normalize_media_sampling_options,
)
from omni_flow.compute_flow.utils.modeling import (
    PackedSequenceMetadata,
    materialize_packed_sequence_metadata,
)
from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
    Qwen3VLVisionModel,
    load_qwen3_vl_vision_weights,
)
from omni_flow.utils import logging

logger = logging.getLogger(__name__)


@dataclass
class _PreparedQwen4VisionItem:
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor
    modality: str
    token_count: int
    token_ids: torch.Tensor | None = None


def _load_vision_config(model_path: str) -> SimpleNamespace:
    cfg_path = Path(model_path) / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    vision_dict = raw.get("vision_config")
    if not isinstance(vision_dict, dict):
        raise ValueError(f"Qwen4 checkpoint missing vision_config in {cfg_path}")
    return SimpleNamespace(**vision_dict)


@register_vision_encoder_hook("qwen4", "qwen4_moe", "qwen4-vl")
class Qwen4VisionEncoderHook(VisionEncoderHook):
    """Packed image/video encoder for Qwen4-35B-A3B supporting CPU or CUDA.

    - Loads only ``model.visual.*`` tensors (~0.83 GiB BF16) from the checkpoint.
    - Implements ``prepared_token_count`` so ``BatchedVisionEncoderRole.inspect_meta``
      and ``encode`` share the L1 prepared cache + L2 embedding cache cleanly.
    - Can run on CPU (allowing independent per-host encoder placement alongside
      dynamically converted GPUs without blocking exclusive GPU conversion) or CUDA.
    """

    model_family = "qwen4"
    media_payload_type = "bytes"
    supported_processor_accelerators = ("cuda",)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if int(self.config.get("tp_size", 1)) != 1:
            raise ValueError("Qwen4 vision encoder requires tp_size=1")
        self.processor, self.visual, vision_config = self._build_runtime()
        self.video_preprocessor = VideoSamplingPreprocessor.create()
        self.hidden_size = int(vision_config.out_hidden_size)
        self.spatial_merge_size = int(vision_config.spatial_merge_size)
        self.deepstack_count = len(getattr(vision_config, "deepstack_visual_indexes", None) or [])
        self._sequence_lengths_tls = threading.local()

    def _build_runtime(self):
        from transformers import AutoProcessor

        self.activate_device()
        trust_remote_code = bool(self.config.get("trust_remote_code", True))
        vision_config = _load_vision_config(self.model_path)
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
        if self.device.type == "cpu":
            attention_backend = "sdpa"
        tp_context = self.model_parallel_context
        load_info: dict[str, Any] = {}

        def build_visual() -> Qwen3VLVisionModel:
            return Qwen3VLVisionModel(
                vision_config,
                device=self.device,
                dtype=self.dtype,
                attention_backend=attention_backend,
                context=tp_context,
            )

        def load_visual_weights(visual: Qwen3VLVisionModel) -> None:
            loaded_count, shards = load_qwen3_vl_vision_weights(
                visual, self.model_path
            )
            load_info["loaded_count"] = loaded_count
            load_info["shards"] = shards

        visual = self.load_managed_model(
            build_model=build_visual,
            load_weights=load_visual_weights,
            postprocess=lambda model: model.eval(),
            weight_root=self.model_path,
            target_device=self.device,
        )
        processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=trust_remote_code,
        )
        logger.info(
            "[Qwen4.vision_load] parameters=%d shards=%d device=%s dtype=%s backend=%s",
            int(load_info.get("loaded_count", 0)),
            len(load_info.get("shards", ())),
            self.device,
            self.dtype,
            visual.blocks[0].attn.attention.backend_name,
        )
        return processor, visual, vision_config

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedQwen4VisionItem:
        modality = str(options.get("modality", "image"))
        processor_options = normalize_media_sampling_options(options)
        proc_dev = self.processor_device
        if modality == "image":
            image = load_image(payload)
            processed = self.processor.image_processor(
                images=[image],
                return_tensors="pt",
                **processor_options,
            )
            pixels = processed["pixel_values"]
            grid = processed["image_grid_thw"]
            token_ids = None
        elif modality == "video":
            processed = self.video_preprocessor.process(
                self.processor,
                payload,
                processor_options,
                device=proc_dev,
            )
            pixels = processed.get("pixel_values_videos", processed.get("pixel_values"))
            grid = processed["video_grid_thw"]
            token_ids = (
                torch.as_tensor(processed["input_ids"], dtype=torch.int64)
                .reshape(-1)
                .cpu()
                .contiguous()
            )
        else:
            raise ValueError(f"unsupported Qwen4 vision modality {modality!r}")

        grid_cpu = torch.as_tensor(grid, dtype=torch.int32).reshape(-1, 3).cpu()
        token_count = int(merged_token_lengths(grid_cpu, self.spatial_merge_size).sum().item())
        return _PreparedQwen4VisionItem(
            pixel_values=torch.as_tensor(pixels).to(proc_dev).contiguous(),
            grid_thw=grid_cpu,
            modality=modality,
            token_count=token_count,
            token_ids=token_ids,
        )

    def prepared_token_count(self, prepared: _PreparedQwen4VisionItem) -> int:
        return int(prepared.token_count)

    def collate(self, prepared: Sequence[_PreparedQwen4VisionItem]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("Qwen4 vision collate requires at least one item")
        grids = (
            torch.cat([item.grid_thw for item in prepared], dim=0)
            .to(device="cpu", dtype=torch.int32)
            .contiguous()
        )
        if any(int(item.grid_thw.shape[0]) != 1 for item in prepared):
            raise ValueError("each vision graph frame must contain exactly one image/video")
        lengths = merged_token_lengths(grids, self.spatial_merge_size)
        pixels = torch.cat([item.pixel_values for item in prepared], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=(self.device.type == "cuda")
        )
        position_embeddings, rotary_cos, rotary_sin, sequence_lengths = (
            self.visual.position_inputs(grids)
        )
        with torch.no_grad():
            hidden_states = self.visual.embed_patches(pixels, position_embeddings)
        sequence_metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(hidden_states.shape[0]),
            device=hidden_states.device,
        )
        return VisionEncoderBatch(
            tensors={
                "hidden_states": hidden_states,
                "rotary_cos": rotary_cos,
                "rotary_sin": rotary_sin,
                **sequence_metadata.to_graph_tensors(),
            },
            token_lengths=lengths,
            metadata={
                "grid_thw_cpu": grids,
                "modalities": [item.modality for item in prepared],
                "token_layouts": [item.token_ids for item in prepared],
                "sequence_lengths": sequence_metadata.sequence_lengths,
                "pixel_shape": tuple(pixels.shape),
            },
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        self._sequence_lengths_tls.value = tuple(batch.metadata["sequence_lengths"])
        return self.graph_forward(batch.tensors)

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...]:
        lengths = tuple(batch.metadata["sequence_lengths"])
        self._sequence_lengths_tls.value = lengths
        hidden_states = batch.tensors["hidden_states"]
        return (
            "qwen4",
            tuple(hidden_states.shape),
            str(hidden_states.dtype),
            lengths,
        )

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        active_lengths = getattr(self._sequence_lengths_tls, "value", ())
        if not active_lengths:
            raise RuntimeError("Qwen4 vision graph forward has no active sequence metadata")
        sequence_metadata = PackedSequenceMetadata.from_graph_tensors(
            active_lengths,
            tensors,
        )
        return self.visual.forward_encoded(
            tensors["hidden_states"],
            tensors["rotary_cos"],
            tensors["rotary_sin"],
            sequence_metadata,
        )

    def split(
        self, output: torch.Tensor, batch: VisionEncoderBatch
    ) -> List[VisionEncoderResult]:
        main, _ = split_main_and_deepstack(
            output,
            hidden_size=self.hidden_size,
            deepstack_count=self.deepstack_count,
        )
        lengths = [int(value) for value in batch.token_lengths.tolist()]
        main_parts = split_by_lengths(main, lengths)
        grids = batch.metadata["grid_thw_cpu"]
        modalities = batch.metadata["modalities"]
        results: List[VisionEncoderResult] = []
        for index, (main_part, length) in enumerate(zip(main_parts, lengths)):
            grid_key = (
                IMAGE_GRID_THW_KEY
                if modalities[index] == "image"
                else VIDEO_GRID_THW_KEY
            )
            aux: Dict[str, Any] = {grid_key: grids[index : index + 1].to("cpu")}
            if modalities[index] == "video":
                aux["modality_token_ids"] = batch.metadata["token_layouts"][index]
                aux["modality_source_context"] = torch.tensor([1, 1], dtype=torch.int64)
            results.append(
                VisionEncoderResult(
                    embedding=declare_output(
                        main_part.to(self.device), device=self.device
                    ),
                    token_count=length,
                    auxiliary=aux,
                    metadata={
                        "modality": modalities[index],
                        "grid_thw": [int(x) for x in grids[index].tolist()],
                    },
                )
            )
        return results
