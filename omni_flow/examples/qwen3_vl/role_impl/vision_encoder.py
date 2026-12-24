"""Qwen3-VL hook backed by the local packed vision-transformer runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

import torch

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
from omni_flow.compute_flow.encoder.output import declare_output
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

from omni_flow.examples.qwen3_vl.role_impl.config import DEEPSTACK_EMBEDS_KEY
logger = logging.getLogger(__name__)


@dataclass
class _PreparedQwen3VLItem:
    pixel_values: torch.Tensor
    grid_thw: torch.Tensor
    modality: str
    token_ids: torch.Tensor | None = None


@register_vision_encoder_hook("qwen3_vl", "qwen3-vl")
class Qwen3VLVisionEncoderHook(VisionEncoderHook):
    """Packed image/video encoder for dense Qwen3-VL checkpoints.

    Only ``model.visual.*`` weights are streamed into this actor. Variable
    resolutions are packed into one forward, while exact per-frame sequence
    lengths are included in the CUDA Graph key.
    """

    model_family = "qwen3_vl"
    media_payload_type = "bytes"
    supported_processor_accelerators = ("cuda",)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.device.type == "cpu":
            raise RuntimeError("Qwen3-VL vision encoder requires an accelerator device")
        if int(self.config.get("tp_size", 1)) != 1:
            raise ValueError(
                "BatchedVisionEncoderRole currently owns one GPU; qwen3_vl tp_size must be 1"
            )

        self.processor, self.visual, vision_config = self._build_runtime()
        self.video_preprocessor = VideoSamplingPreprocessor.create()
        logger.info(
            "[Qwen3VL.vision_load] video_backend=%s",
            self.video_preprocessor.backend,
        )
        self.hidden_size = int(vision_config.out_hidden_size)
        self.spatial_merge_size = int(vision_config.spatial_merge_size)
        self.deepstack_count = len(vision_config.deepstack_visual_indexes or [])
        self._active_sequence_lengths: tuple[int, ...] = ()

    def _build_runtime(self):
        """Allocate the local ViT and stream only its checkpoint tensors."""

        from transformers import AutoConfig, AutoProcessor
        from omni_flow.compute_flow.utils.modeling import TensorParallelContext

        self.activate_device()
        trust_remote_code = bool(self.config.get("trust_remote_code", True))
        full_config = AutoConfig.from_pretrained(
            self.model_path, trust_remote_code=trust_remote_code
        )
        vision_config = full_config.vision_config
        attention_backend = str(self.config.get("attention_backend", "sdpa"))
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
            use_fast=True,
        )
        logger.info(
            "[Qwen3VL.vision_load] parameters=%d shards=%s device=%s dtype=%s",
            int(load_info.get("loaded_count", 0)),
            list(load_info.get("shards", ())),
            self.device,
            self.dtype,
        )
        logger.info(
            "[Qwen3VL.vision_load] attention_backend=%s",
            visual.blocks[0].attn.attention.backend_name,
        )
        return processor, visual, vision_config

    @staticmethod
    def _processor_options(options: Mapping[str, Any]) -> Dict[str, Any]:
        return normalize_media_sampling_options(options)

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedQwen3VLItem:
        modality = str(options.get("modality", "image"))
        processor_options = self._processor_options(options)
        if modality == "image":
            processed = self.processor(
                text=[self.processor.image_token],
                images=[load_image(payload)],
                return_tensors="pt",
                device=self.processor_device,
                **processor_options,
            )
            pixels = processed["pixel_values"]
            grid = processed["image_grid_thw"]
        elif modality == "video":
            processed = self.video_preprocessor.process(
                self.processor,
                payload,
                processor_options,
                device=self.processor_device,
            )
            pixels = processed.get(
                "pixel_values_videos", processed.get("pixel_values")
            )
            grid = processed["video_grid_thw"]
        else:
            raise ValueError(f"unsupported Qwen3-VL modality {modality!r}")
        return _PreparedQwen3VLItem(
            pixel_values=(
                torch.as_tensor(pixels).to(self.processor_device).contiguous()
            ),
            grid_thw=torch.as_tensor(grid, dtype=torch.int32).reshape(-1, 3).cpu(),
            modality=modality,
            token_ids=(
                torch.as_tensor(processed["input_ids"], dtype=torch.int64)
                .reshape(-1).cpu().contiguous()
                if modality == "video" else None
            ),
        )

    def collate(self, prepared: Sequence[_PreparedQwen3VLItem]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("Qwen3-VL collate requires at least one item")
        grids = torch.cat([item.grid_thw for item in prepared], dim=0).to(
            device="cpu", dtype=torch.int32
        ).contiguous()
        if any(int(item.grid_thw.shape[0]) != 1 for item in prepared):
            raise ValueError("each vision graph frame must contain exactly one image/video")
        lengths = merged_token_lengths(grids, self.spatial_merge_size)
        pixels = torch.cat([item.pixel_values for item in prepared], dim=0).to(
            device=self.device, dtype=self.dtype, non_blocking=True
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
        logger.info(
            "[Qwen3VL.vision_collate] batch_size=%d pixel_shape=%s "
            "pixel_device=%s pixel_dtype=%s hidden_shape=%s grid_shape=%s grid_device=%s "
            "grid_dtype=%s token_lengths=%s sequence_lengths=%s",
            len(prepared),
            tuple(pixels.shape),
            pixels.device,
            pixels.dtype,
            tuple(hidden_states.shape),
            tuple(grids.shape),
            grids.device,
            grids.dtype,
            lengths.tolist(),
            sequence_lengths,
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
                "pixel_dtype": str(pixels.dtype),
            },
        )

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        logger.info(
            "[Qwen3VL.vision_forward] pixel_shape=%s hidden_shape=%s hidden_device=%s "
            "sequence_lengths=%s cuda_graph=%s",
            batch.metadata["pixel_shape"],
            tuple(batch.tensors["hidden_states"].shape),
            batch.tensors["hidden_states"].device,
            self._active_sequence_lengths,
            bool(self.config.get("enable_cuda_graph", False)),
        )
        return self.graph_forward(batch.tensors)

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...]:
        self._active_sequence_lengths = tuple(batch.metadata["sequence_lengths"])
        hidden_states = batch.tensors["hidden_states"]
        return (
            "qwen3_vl",
            tuple(hidden_states.shape),
            str(hidden_states.dtype),
            self._active_sequence_lengths,
        )

    def graph_forward(self, tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        if not self._active_sequence_lengths:
            raise RuntimeError("Qwen3-VL graph forward has no active sequence metadata")
        sequence_metadata = PackedSequenceMetadata.from_graph_tensors(
            self._active_sequence_lengths,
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
        main, deepstack = split_main_and_deepstack(
            output,
            hidden_size=self.hidden_size,
            deepstack_count=self.deepstack_count,
        )
        lengths = [int(value) for value in batch.token_lengths.tolist()]
        main_parts = split_by_lengths(main, lengths)
        deepstack_parts = split_by_lengths(deepstack, lengths)
        grids = batch.metadata["grid_thw_cpu"]
        modalities = batch.metadata["modalities"]
        return [
            VisionEncoderResult(
                embedding=declare_output(
                    main_part.to(self.device), device=self.device
                ),
                token_count=length,
                auxiliary={
                    DEEPSTACK_EMBEDS_KEY: declare_output(
                        deepstack_part.to(self.device), device=self.device
                    ),
                    (
                        IMAGE_GRID_THW_KEY
                        if modalities[index] == "image"
                        else VIDEO_GRID_THW_KEY
                    ): grids[index : index + 1].to("cpu"),
                    **({
                        "modality_token_ids": batch.metadata["token_layouts"][index],
                        # Entry's single video pad is enclosed by one vision
                        # start/end pair. Replace that pair with the processor's
                        # complete timestamped, per-frame token sequence.
                        "modality_source_context": torch.tensor([1, 1], dtype=torch.int64),
                    } if modalities[index] == "video" else {}),
                },
                metadata={
                    "modality": modalities[index],
                    "grid_thw": [int(x) for x in grids[index].tolist()],
                    "deepstack_count": self.deepstack_count,
                    "cuda_graph_enabled": bool(
                        self.config.get("enable_cuda_graph", False)
                    ),
                },
            )
            for index, (main_part, deepstack_part, length) in enumerate(
                zip(main_parts, deepstack_parts, lengths)
            )
        ]
