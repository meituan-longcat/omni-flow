"""Cosmos3 Reasoner hooks for the shared batched vision encoder role."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.aligned_sequence import (
    build_aligned_hash_ids,
    scatter_embeddings_by_token_id,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    register_vision_encoder_hook,
)
from omni_flow.compute_flow.utils.modeling import (
    PackedAttention,
    TensorParallelContext,
    iter_safetensor_weights,
    load_named_weights,
)
from omni_flow.data_flow.client.media import materialize_media_file
from omni_flow.examples.qwen3_vl.role_impl.qwen3_vl_vision import (
    Qwen3VLVisionModel,
    load_qwen3_vl_vision_weights,
)
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    Qwen3VLVisionEncoderHook,
    _PreparedQwen3VLItem,
)

from .patch_processor import CosmosVisionPatchProcessor

ALIGNED_INPUT_IDS_KEY = "ext_input_ids"
ALIGNED_HASH_IDS_KEY = "ext_hash_ids"
ALIGNED_OFFSET_KEY = "ext_modality_offset"
ALIGNED_SOURCE_LENGTH_KEY = "ext_modality_source_length"


def _load_reasoner_vision_weights(model, root: Path, *, is_edge: bool):
    if is_edge:
        return load_named_weights(
            model,
            iter_safetensor_weights(
                root / "vision_encoder",
                prefixes="model.",
                strip_prefix=True,
            ),
            strict=True,
        )
    return load_qwen3_vl_vision_weights(model, root / "vision_encoder")


@dataclass
class _PreparedCosmosVisionItem(_PreparedQwen3VLItem):
    timestamps: torch.Tensor | None = None
    timestamp_token_ids: tuple[tuple[int, ...], ...] = ()
    source_offset: int = 0
    source_length: int = 0
    pad_token_id: int = 0
    content_hash: int = 0


def _scalar_int(value: Any, *, name: str) -> int:
    """Normalize one graph companion scalar after fan-in transport."""

    while isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError(f"Cosmos3 {name} must contain one value")
        value = value[0]
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(
                f"Cosmos3 {name} must be scalar, got {tuple(value.shape)}"
            )
        value = value.item()
    if value is None:
        raise ValueError(f"Cosmos3 vision input is missing {name}")
    return int(value)


def build_timestamped_video_sequence(
    *,
    embeddings: torch.Tensor,
    deepstack_embeddings: torch.Tensor,
    grid_thw: torch.Tensor,
    timestamps: torch.Tensor,
    timestamp_token_ids: tuple[tuple[int, ...], ...],
    video_token_id: int,
    vision_start_token_id: int,
    vision_end_token_id: int,
    content_hash: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the official per-frame timestamp/video replacement sequence.

    The returned main/deepstack tensors are dense and token-aligned: timestamp
    and wrapper rows are zero, while video-token rows contain ViT outputs.
    ``join_input`` can therefore replace the original outer video span without
    knowing anything about frame sampling or Cosmos timestamp syntax.
    """

    grid = torch.as_tensor(grid_thw, dtype=torch.long, device="cpu").reshape(-1, 3)
    if grid.shape[0] != 1:
        raise ValueError("one Cosmos video item must have exactly one grid")
    temporal_patches, height, width = (int(value) for value in grid[0].tolist())
    times = torch.as_tensor(timestamps, dtype=torch.float32, device="cpu").reshape(-1)
    if temporal_patches <= 0 or times.numel() != temporal_patches:
        raise ValueError(
            "Cosmos video timestamp/grid mismatch: "
            f"timestamps={times.numel()} temporal={temporal_patches}"
        )
    if len(timestamp_token_ids) != temporal_patches:
        raise ValueError(
            "Cosmos timestamp-token/grid mismatch: "
            f"token_groups={len(timestamp_token_ids)} temporal={temporal_patches}"
        )
    if int(embeddings.shape[0]) % temporal_patches:
        raise ValueError("Cosmos video embeddings cannot be split by temporal patch")
    rows_per_patch = int(embeddings.shape[0]) // temporal_patches
    token_ids: list[int] = []
    for encoded in timestamp_token_ids:
        token_ids.extend(int(value) for value in encoded)
        token_ids.append(int(vision_start_token_id))
        token_ids.extend([int(video_token_id)] * rows_per_patch)
        token_ids.append(int(vision_end_token_id))
    ids = torch.tensor(token_ids, dtype=torch.int32)
    dense = scatter_embeddings_by_token_id(embeddings, ids, video_token_id)
    dense_deepstack = scatter_embeddings_by_token_id(
        deepstack_embeddings, ids, video_token_id
    )
    hashes = build_aligned_hash_ids(
        ids, external_token_id=video_token_id, content_hash=content_hash
    )
    # Each timestamped vision span is a separate image-like mRoPE block.
    repeated_grid = torch.tensor(
        [[1, height, width]] * temporal_patches, dtype=torch.int32
    )
    return dense, dense_deepstack, ids, hashes, repeated_grid


class _EdgeAttention(nn.Module):
    def __init__(self, hidden_size, heads, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.heads = int(heads)
        self.head_dim = int(hidden_size) // self.heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=True, **factory)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=True, **factory)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=True, **factory)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True, **factory)
        self.attention = PackedAttention(self.head_dim, device=device)

    def forward(self, hidden, lengths):
        shape = (hidden.shape[0], self.heads, self.head_dim)
        q = self.q_proj(hidden).view(shape)
        k = self.k_proj(hidden).view(shape)
        v = self.v_proj(hidden).view(shape)
        # The shared backend supplies the batch axis required by fused SDPA
        # and preserves packed sequence isolation, including graph metadata.
        return self.out_proj(self.attention(q, k, v, lengths).reshape(hidden.shape))


class _EdgeMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True, **factory)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True, **factory)

    def forward(self, hidden):
        return self.fc2(F.gelu(self.fc1(hidden), approximate="tanh"))


class _EdgeVisionLayer(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, **factory
        )
        self.self_attn = _EdgeAttention(
            config.hidden_size,
            config.num_attention_heads,
            device=device,
            dtype=dtype,
        )
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, **factory
        )
        self.mlp = _EdgeMLP(
            config.hidden_size,
            config.intermediate_size,
            device=device,
            dtype=dtype,
        )

    def forward(self, hidden, lengths):
        hidden = hidden + self.self_attn(self.layer_norm1(hidden), lengths)
        return hidden + self.mlp(self.layer_norm2(hidden))


class _EdgeEmbeddings(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        width = config.num_channels * config.patch_size**2
        self.patch_embedding = nn.Linear(width, config.hidden_size, bias=True, **factory)
        self.position_embedding = nn.Embedding(
            config.num_patches, config.hidden_size, **factory
        )


class _EdgeEncoder(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        self.layers = nn.ModuleList(
            [_EdgeVisionLayer(config, device=device, dtype=dtype) for _ in range(config.num_hidden_layers)]
        )


class _EdgeVisual(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.embeddings = _EdgeEmbeddings(config, device=device, dtype=dtype)
        self.encoder = _EdgeEncoder(config, device=device, dtype=dtype)
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps, **factory
        )


class _EdgeProjector(nn.Module):
    def __init__(self, config, *, device, dtype):
        super().__init__()
        factory = {"device": device, "dtype": dtype}
        self.spatial_merge_size = int(config.spatial_merge_size)
        merged = config.input_hidden_size * self.spatial_merge_size**2
        self.norm = nn.LayerNorm(config.input_hidden_size, eps=1e-6, **factory)
        self.linear_fc1 = nn.Linear(
            merged, config.merger_intermediate_size, bias=True, **factory
        )
        self.linear_fc2 = nn.Linear(
            config.merger_intermediate_size,
            config.out_hidden_size,
            bias=True,
            **factory,
        )

    def forward(self, hidden):
        group_size = self.spatial_merge_size**2
        hidden = self.norm(hidden).reshape(hidden.shape[0] // group_size, -1)
        return self.linear_fc2(F.gelu(self.linear_fc1(hidden)))


class Cosmos3EdgeVisionModel(nn.Module):
    """Split Edge ViT/projector matching the official checkpoint namespaces."""

    def __init__(self, config, *, projector_config, device, dtype):
        super().__init__()
        self.config = config
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.visual = _EdgeVisual(config, device=device, dtype=dtype)
        self.projector = _EdgeProjector(projector_config, device=device, dtype=dtype)
        self._active_lengths = ()

    def position_inputs(self, grid_thw):
        rows = torch.as_tensor(grid_thw, dtype=torch.long).reshape(-1, 3).tolist()
        weight = self.visual.embeddings.position_embedding.weight
        side = int(round(weight.shape[0] ** 0.5))
        table = weight.view(side, side, -1).permute(2, 0, 1).unsqueeze(0)
        interpolation_table = table.float() if table.device.type == "cpu" else table
        positions, lengths = [], []
        merge = self.spatial_merge_size
        for frames, height, width in rows:
            resized = F.interpolate(
                interpolation_table,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            ).to(weight.dtype).squeeze(0).permute(1, 2, 0)
            resized = (
                resized.reshape(height // merge, merge, width // merge, merge, -1)
                .permute(0, 2, 1, 3, 4)
                .reshape(height * width, -1)
            )
            positions.append(resized.repeat(frames, 1))
            lengths.extend([height * width] * frames)
        empty = weight.new_empty(0)
        return torch.cat(positions), empty, empty, tuple(lengths)

    def embed_patches(self, pixel_values, position_embeddings):
        return self.visual.embeddings.patch_embedding(pixel_values) + position_embeddings

    def forward_encoded(self, hidden, rotary_cos, rotary_sin, sequence_lengths):
        del rotary_cos, rotary_sin
        for layer in self.visual.encoder.layers:
            hidden = layer(hidden, sequence_lengths)
        return self.projector(self.visual.post_layernorm(hidden))


@register_vision_encoder_hook("cosmos3_reasoner", "cosmos3-reasoner")
class Cosmos3ReasonerVisionHook(Qwen3VLVisionEncoderHook):
    """Nano's Qwen3-VL tower with local preprocessing and common loading."""

    model_family = "cosmos3_reasoner"

    def _build_runtime(self):
        root = Path(self.model_path)
        with (root / "config.json").open("r", encoding="utf-8") as stream:
            full_config = json.load(stream)
        self.image_token_id = int(full_config["image_token_id"])
        self.video_token_id = int(full_config["video_token_id"])
        self.vision_start_token_id = int(full_config["vision_start_token_id"])
        self.vision_end_token_id = int(full_config["vision_end_token_id"])
        # The encoder owns video sampling and therefore also owns the exact
        # timestamp token sequence. Use SGLang's tokenizer boundary rather
        # than importing a second HF processor implementation here.
        from sglang.srt.hf_transformers import get_tokenizer

        self.timestamp_tokenizer = get_tokenizer(
            str(root), trust_remote_code=bool(self.config.get("trust_remote_code", True))
        )
        is_edge = full_config.get("model_type") == "cosmos3_edge"
        raw_vision_config = dict(full_config["vision_config"])
        if is_edge:
            raw_vision_config.update(
                out_hidden_size=full_config["text_config"]["hidden_size"],
                deepstack_visual_indexes=[],
                depth=raw_vision_config["num_hidden_layers"],
                num_heads=raw_vision_config["num_attention_heads"],
                in_channels=raw_vision_config["num_channels"],
            )
        vision_config = SimpleNamespace(**raw_vision_config)
        preprocess = json.loads((root / "preprocessor_config.json").read_text())
        size = preprocess["size"]
        processor = CosmosVisionPatchProcessor(
            patch_size=vision_config.patch_size,
            merge_size=vision_config.spatial_merge_size,
            temporal_patch_size=int(getattr(vision_config, "temporal_patch_size", 1)),
            min_pixels=size["shortest_edge"],
            max_pixels=size["longest_edge"],
            channel_last_patches=is_edge,
        )
        video_preprocess = json.loads(
            (root / "video_preprocessor_config.json").read_text()
        )
        video_size = video_preprocess["size"]
        self.video_processor = CosmosVisionPatchProcessor(
            patch_size=vision_config.patch_size,
            merge_size=vision_config.spatial_merge_size,
            temporal_patch_size=int(
                video_preprocess.get(
                    "temporal_patch_size", getattr(vision_config, "temporal_patch_size", 1)
                )
            ),
            min_pixels=video_size["shortest_edge"],
            max_pixels=video_size["longest_edge"],
            channel_last_patches=is_edge,
        )
        self.activate_device()
        context = self.model_parallel_context

        def build_visual():
            if is_edge:
                return Cosmos3EdgeVisionModel(
                    vision_config,
                    projector_config=SimpleNamespace(**full_config["projector_config"]),
                    device=self.device,
                    dtype=self.dtype,
                )
            return Qwen3VLVisionModel(
                vision_config,
                device=self.device,
                dtype=self.dtype,
                attention_backend=str(self.config.get("attention_backend", "sdpa")),
                context=context,
            )

        visual = self.load_managed_model(
            build_model=build_visual,
            load_weights=partial(
                _load_reasoner_vision_weights, root=root, is_edge=is_edge
            ),
            postprocess=lambda model: model.eval(),
            weight_root=root / "vision_encoder",
            target_device=self.device,
        )
        return processor, visual, vision_config

    @staticmethod
    def _option(options: Mapping[str, Any], name: str):
        value = options.get(name)
        if isinstance(value, (tuple, list)) and len(value) == 1:
            value = value[0]
        return value

    def prepare(self, payload: Any, options: Mapping[str, Any]):
        modality = str(options.get("modality", "image"))
        source_offset = _scalar_int(
            options.get("modality_offset"), name="modality_offset"
        )
        source_length = _scalar_int(
            options.get("modality_source_length"), name="modality_source_length"
        )
        pad_token_id = _scalar_int(options.get("pad_token_id"), name="pad_token_id")
        content_hash = _scalar_int(options.get("hash_id"), name="hash_id")
        expected_pad = self.image_token_id if modality == "image" else self.video_token_id
        if pad_token_id != expected_pad:
            raise ValueError(
                f"Cosmos3 {modality} placeholder id {pad_token_id} != {expected_pad}"
            )
        if modality == "image":
            frames = load_image(payload)
        elif modality == "video":
            if isinstance(payload, dict):
                options = {**options, **payload}
                payload = (
                    payload.get("url")
                    or payload.get("video_url")
                    or payload.get("path")
                    or payload.get("data")
                )
            with materialize_media_file(payload) as video:
                import av

                with av.open(video) as container:
                    stream = container.streams.video[0]
                    source_fps = float(stream.average_rate or 24.0)
                    decoded = [frame.to_image() for frame in container.decode(video=0)]
                if not decoded:
                    raise ValueError("video contains no decodable frames")
                requested = self._option(options, "num_frames")
                if requested is None:
                    requested = self._option(options, "nframes")
                explicit_fps = self._option(options, "fps")
                if requested is not None and explicit_fps is not None:
                    raise ValueError("num_frames/nframes and fps are mutually exclusive")
                if requested is None:
                    target_fps = float(explicit_fps or 2.0)
                    requested = int(len(decoded) / source_fps * target_fps)
                    requested = min(max(int(requested), 4), 768, len(decoded))
                requested = min(max(int(requested), 1), len(decoded))
                indices = torch.linspace(0, len(decoded) - 1, requested).round().long()
                frames = [decoded[int(index)] for index in indices]
                timestamps = indices.to(torch.float32) / source_fps
        else:
            raise ValueError(f"unsupported Cosmos3 Reasoner modality {modality!r}")
        processed = (self.processor if modality == "image" else self.video_processor)(
            frames,
            min_pixels=self._option(options, "min_pixels"),
            max_pixels=self._option(options, "max_pixels"),
            resized_height=self._option(options, "resized_height"),
            resized_width=self._option(options, "resized_width"),
        )
        if modality == "video":
            temporal = self.video_processor.temporal_patch_size
            if pad := (-timestamps.numel()) % temporal:
                timestamps = torch.cat((timestamps, timestamps[-1:].expand(pad)))
            timestamps = timestamps.reshape(-1, temporal)
            timestamps = (timestamps[:, 0] + timestamps[:, -1]) * 0.5
            if timestamps.numel() != int(processed.grid_thw[0, 0]):
                raise RuntimeError("video timestamps do not match temporal patch grid")
            timestamp_token_ids = tuple(
                tuple(
                    int(token)
                    for token in self.timestamp_tokenizer.encode(
                        f"<{timestamp:.1f} seconds>", add_special_tokens=False
                    )
                )
                for timestamp in timestamps.tolist()
            )
        else:
            timestamp_token_ids = ()
        return _PreparedCosmosVisionItem(
            pixel_values=processed.pixel_values.cpu(),
            grid_thw=processed.grid_thw.cpu(),
            modality=modality,
            timestamps=timestamps if modality == "video" else None,
            timestamp_token_ids=timestamp_token_ids,
            source_offset=source_offset,
            source_length=source_length,
            pad_token_id=pad_token_id,
            content_hash=content_hash,
        )

    def collate(self, prepared):
        batch = super().collate(prepared)
        batch.metadata["timestamps"] = [item.timestamps for item in prepared]
        batch.metadata["timestamp_token_ids"] = [
            item.timestamp_token_ids for item in prepared
        ]
        batch.metadata["source_offsets"] = [item.source_offset for item in prepared]
        batch.metadata["source_lengths"] = [item.source_length for item in prepared]
        batch.metadata["pad_token_ids"] = [item.pad_token_id for item in prepared]
        batch.metadata["content_hashes"] = [item.content_hash for item in prepared]
        return batch

    def split(self, output, batch):
        results = super().split(output, batch)
        timestamps = batch.metadata.get("timestamps", [None] * len(results))
        timestamp_token_ids = batch.metadata["timestamp_token_ids"]
        offsets = batch.metadata["source_offsets"]
        source_lengths = batch.metadata["source_lengths"]
        pad_ids = batch.metadata["pad_token_ids"]
        content_hashes = batch.metadata["content_hashes"]
        # This adapter publishes its own complete token-aligned replacement
        # through ext_input_ids/offset/length. The inherited Qwen video
        # companions describe a different layout and may have no token_ids.
        for result in results:
            result.auxiliary.pop("modality_token_ids", None)
            result.auxiliary.pop("modality_source_context", None)
        for (
            result,
            timestamp,
            timestamp_ids,
            offset,
            source_length,
            pad_id,
            content_hash,
        ) in zip(
            results,
            timestamps,
            timestamp_token_ids,
            offsets,
            source_lengths,
            pad_ids,
            content_hashes,
        ):
            deepstack = result.auxiliary["input_deepstack_embeds"]
            grid_key = (
                "video_grid_thw"
                if result.metadata["modality"] == "video"
                else "image_grid_thw"
            )
            grid = result.auxiliary[grid_key]
            if timestamp is not None:
                (
                    aligned_embedding,
                    aligned_deepstack,
                    token_ids,
                    hash_ids,
                    result.auxiliary[grid_key],
                ) = build_timestamped_video_sequence(
                    embeddings=result.embedding,
                    deepstack_embeddings=deepstack,
                    grid_thw=grid,
                    timestamps=timestamp,
                    timestamp_token_ids=timestamp_ids,
                    video_token_id=self.video_token_id,
                    vision_start_token_id=self.vision_start_token_id,
                    vision_end_token_id=self.vision_end_token_id,
                    content_hash=content_hash,
                )
                result.embedding = declare_output(
                    aligned_embedding, device=self.device
                )
                result.auxiliary["input_deepstack_embeds"] = declare_output(
                    aligned_deepstack, device=self.device
                )
                # The official processor replaces the original outer
                # <vision_start><video><vision_end> span with one timestamped
                # wrapper per temporal patch.
                offset -= 1
                source_length += 2
            else:
                token_ids = torch.full(
                    (int(result.embedding.shape[0]),),
                    int(pad_id),
                    dtype=torch.int32,
                )
                hash_ids = build_aligned_hash_ids(
                    token_ids,
                    external_token_id=pad_id,
                    content_hash=content_hash,
                )
            if offset < 0 or source_length <= 0:
                raise ValueError(
                    "Cosmos3 aligned modality source span is invalid: "
                    f"offset={offset} length={source_length}"
                )
            result.token_count = int(token_ids.numel())
            result.auxiliary[ALIGNED_INPUT_IDS_KEY] = token_ids
            result.auxiliary[ALIGNED_HASH_IDS_KEY] = hash_ids
            result.auxiliary[ALIGNED_OFFSET_KEY] = torch.tensor(
                offset, dtype=torch.int32
            )
            result.auxiliary[ALIGNED_SOURCE_LENGTH_KEY] = torch.tensor(
                source_length, dtype=torch.int32
            )
        return results


__all__ = [
    "ALIGNED_HASH_IDS_KEY",
    "ALIGNED_INPUT_IDS_KEY",
    "ALIGNED_OFFSET_KEY",
    "ALIGNED_SOURCE_LENGTH_KEY",
    "Cosmos3ReasonerVisionHook",
    "build_timestamped_video_sequence",
]
