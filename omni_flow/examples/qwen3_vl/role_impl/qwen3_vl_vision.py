"""Local Qwen3-VL vision transformer and checkpoint loader.

The module is intentionally self-contained: the vision actor does not import or
initialize an inference-engine runtime.  The layer layout and position handling
follow the Apache-2.0 Qwen3-VL implementation in Hugging Face Transformers so
that official ``model.visual.*`` checkpoint keys can be loaded directly.
"""

from __future__ import annotations
from omni_flow.compute_flow.utils.modeling.backend import tensor_parallel_context

from collections import OrderedDict
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
import torch.nn.functional as F
from safetensors import safe_open

from omni_flow.compute_flow.ops.norm_rope import (
    apply_vision_rope_qk,
    is_vision_rope_triton_available,
)
from omni_flow.compute_flow.utils.cuda_graph import BucketedSequenceCUDAGraphRunner
from omni_flow.compute_flow.utils.modeling import (
    ColumnParallelLinear,
    PackedSequenceInput,
    PackedSequenceMetadata,
    ParallelModule,
    ParallelPackedAttention,
    RowParallelLinear,
    TensorParallelContext,
    iter_safetensor_weights,
    load_named_weights,
    load_parameter,
    materialize_packed_sequence_metadata,
)
from torch import nn

_POSITION_METADATA_CACHE_SIZE = 64


def _factory_kwargs(device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    return {"device": device, "dtype": dtype}


class Qwen3VLVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        *,
        context: TensorParallelContext,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        factory = _factory_kwargs(device, dtype)
        self.hidden_act = str(config.hidden_act)
        self.linear_fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            context=context,
            **factory,
        )
        self.linear_fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            context=context,
            input_is_parallel=True,
            **factory,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.linear_fc1(hidden_states)
        if self.hidden_act == "gelu_pytorch_tanh":
            hidden_states = F.gelu(hidden_states, approximate="tanh")
        elif self.hidden_act in {"gelu", "gelu_new"}:
            hidden_states = F.gelu(
                hidden_states,
                approximate="tanh" if self.hidden_act == "gelu_new" else "none",
            )
        elif self.hidden_act in {"silu", "swish"}:
            hidden_states = F.silu(hidden_states)
        else:
            raise ValueError(
                f"unsupported Qwen3-VL vision activation {self.hidden_act!r}"
            )
        return self.linear_fc2(hidden_states)


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(
        self,
        config,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.patch_size = int(config.patch_size)
        self.temporal_patch_size = int(config.temporal_patch_size)
        self.in_channels = int(config.in_channels)
        self.embed_dim = int(config.hidden_size)
        kernel = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel,
            stride=kernel,
            bias=True,
            **_factory_kwargs(device, dtype),
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        expected_width = (
            self.in_channels * self.temporal_patch_size * self.patch_size**2
        )
        patches = pixel_values.reshape(-1, expected_width).to(
            dtype=self.proj.weight.dtype
        )
        # This Conv3d has exactly one output position per patch, so execute the
        # equivalent GEMM directly and avoid CUDA slow_conv_dilated3d.
        return F.linear(
            patches,
            self.proj.weight.flatten(1),
            self.proj.bias,
        )


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, *, device: torch.device) -> None:
        super().__init__()
        # The reference constructs this table on CPU and moves the registered
        # buffer with the module. Constructing the exponent directly on CUDA
        # produces small platform rounding differences.
        inv_freq = 1.0 / (
            10000.0
            ** (torch.arange(0, dim, 2, device="cpu", dtype=torch.float32) / dim)
        )
        inv_freq = inv_freq.to(device=device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, sequence_length: int) -> torch.Tensor:
        positions = torch.arange(
            sequence_length, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        return torch.outer(positions, self.inv_freq)


class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(
        self,
        config,
        *,
        use_postshuffle_norm: bool,
        context: TensorParallelContext,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size) * int(config.spatial_merge_size) ** 2
        self.use_postshuffle_norm = bool(use_postshuffle_norm)
        norm_size = (
            self.hidden_size if use_postshuffle_norm else int(config.hidden_size)
        )
        factory = _factory_kwargs(device, dtype)
        self.norm = nn.LayerNorm(norm_size, eps=1e-6, **factory)
        self.linear_fc1 = ColumnParallelLinear(
            self.hidden_size,
            self.hidden_size,
            bias=True,
            context=context,
            **factory,
        )
        self.linear_fc2 = RowParallelLinear(
            self.hidden_size,
            config.out_hidden_size,
            bias=True,
            context=context,
            input_is_parallel=True,
            **factory,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            hidden_states = hidden_states.reshape(-1, self.hidden_size)
        hidden_states = self.norm(hidden_states).reshape(-1, self.hidden_size)
        return self.linear_fc2(F.gelu(self.linear_fc1(hidden_states)))


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def _apply_rotary(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if os.environ.get("OMNI_FLOW_VISION_FUSED_ROPE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    ):
        return apply_vision_rope_qk(query, key, cos, sin, in_place=True)
    query_dtype, key_dtype = query.dtype, key.dtype
    cos = cos.unsqueeze(-2).float()
    sin = sin.unsqueeze(-2).float()
    query_float, key_float = query.float(), key.float()
    query = query_float * cos + _rotate_half(query_float) * sin
    key = key_float * cos + _rotate_half(key_float) * sin
    return query.to(query_dtype), key.to(key_dtype)


class Qwen3VLVisionAttention(ParallelPackedAttention):
    """Packed variable-length attention with a selectable common backend."""

    def __init__(
        self,
        config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        attention_backend: str = "sdpa",
        context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__(
            hidden_size=int(config.hidden_size),
            num_heads=int(config.num_heads),
            context=context,
            attention_backend=attention_backend,
            qkv_bias=True,
            proj_bias=True,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> torch.Tensor:
        return super().forward(
            hidden_states,
            sequence_lengths,
            query_key_transform=lambda query, key: _apply_rotary(query, key, cos, sin),
        )


class Qwen3VLVisionBlock(nn.Module):
    def __init__(
        self,
        config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        attention_backend: str = "sdpa",
        context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__()
        factory = _factory_kwargs(device, dtype)
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6, **factory)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6, **factory)
        self.attn = Qwen3VLVisionAttention(
            config,
            device=device,
            dtype=dtype,
            attention_backend=attention_backend,
            context=context,
        )
        self.mlp = Qwen3VLVisionMLP(
            config,
            context=tensor_parallel_context(context),
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states), cos, sin, sequence_lengths
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen3VLVisionModel(ParallelModule):
    """Dense Qwen3-VL ViT with packed batching and deepstack outputs."""

    def __init__(
        self,
        config,
        *,
        device: torch.device,
        dtype: torch.dtype,
        attention_backend: str = "sdpa",
        context: TensorParallelContext | None = None,
    ) -> None:
        super().__init__(context=context)
        self.config = config
        self.spatial_merge_size = int(config.spatial_merge_size)
        self.hidden_size = int(config.hidden_size)
        self.out_hidden_size = int(config.out_hidden_size)
        self.deepstack_visual_indexes = tuple(config.deepstack_visual_indexes or ())
        self._position_metadata_cache: OrderedDict[
            tuple[tuple[int, int, int], ...],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]],
        ] = OrderedDict()
        self._single_position_metadata_cache: OrderedDict[
            tuple[int, int, int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]],
        ] = OrderedDict()
        factory = _factory_kwargs(device, dtype)

        self.patch_embed = Qwen3VLVisionPatchEmbed(
            config,
            device=device,
            dtype=dtype,
        )
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size, **factory
        )
        self.num_grid_per_side = int(math.sqrt(config.num_position_embeddings))
        head_dim = int(config.hidden_size) // int(config.num_heads)
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2, device=device)
        self.blocks = nn.ModuleList(
            [
                Qwen3VLVisionBlock(
                    config,
                    device=device,
                    dtype=dtype,
                    attention_backend=attention_backend,
                    context=self.tp_context,
                )
                for _ in range(int(config.depth))
            ]
        )
        self.merger = Qwen3VLVisionPatchMerger(
            config,
            use_postshuffle_norm=False,
            context=self.tp_context,
            device=device,
            dtype=dtype,
        )
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(
                    config,
                    use_postshuffle_norm=True,
                    context=self.tp_context,
                    device=device,
                    dtype=dtype,
                )
                for _ in self.deepstack_visual_indexes
            ]
        )
        self._vision_graph_runner: BucketedSequenceCUDAGraphRunner | None = None

    def enable_runtime_optimizations(
        self,
        *,
        enable_cuda_graph: bool = False,
        graph_buckets: Sequence[int] = (1024, 2048, 4096, 8192, 16384),
        max_segments: int = 32,
        warmup_steps: int = 2,
    ) -> tuple[int, ...]:
        """Warm up fused vision RoPE and optionally capture bucketed ViT CUDA graphs."""
        param = next(self.parameters())
        if param.device.type == "cpu":
            return ()
        device = param.device
        from omni_flow.compute_flow.utils.device import get_device_backend

        backend = get_device_backend(device)
        if not backend.is_available():
            return ()
        dtype = param.dtype
        head_dim = int(self.config.hidden_size) // int(self.config.num_heads)
        if device.type == "cuda" and is_vision_rope_triton_available():
            with backend.device_context(device), torch.inference_mode():
                num_heads = int(self.config.num_heads) // self.tp_context.world_size
                probe_q = torch.zeros((16, num_heads, head_dim), device=device, dtype=dtype)
                probe_k = torch.zeros((16, num_heads, head_dim), device=device, dtype=dtype)
                probe_cs = torch.zeros((16, head_dim), device=device, dtype=torch.float32)
                _apply_rotary(probe_q, probe_k, probe_cs, probe_cs)
                backend.synchronize(device)
        if not enable_cuda_graph:
            return ()
        merge_area = int(self.spatial_merge_size) ** 2
        runner = BucketedSequenceCUDAGraphRunner(
            forward_fn=lambda hidden, meta, extras: self._run_encoded_layers(
                hidden, extras["cos"], extras["sin"], meta
            ),
            buckets=graph_buckets,
            hidden_dim=int(self.config.hidden_size),
            device=device,
            dtype=dtype,
            max_segment_len=None,
            max_segments=max_segments,
            extra_tensor_specs={
                "cos": ((head_dim,), torch.float32),
                "sin": ((head_dim,), torch.float32),
            },
            warmup_steps=warmup_steps,
            token_divisible_by=merge_area,
            output_scale=merge_area,
            log_prefix="vision_encoder.cuda_graph",
        )
        captured = runner.warmup_and_capture()
        if captured:
            self._vision_graph_runner = runner
        return captured

    @torch.no_grad()
    def _single_position_inputs(
        self, key: tuple[int, int, int]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
        cached = self._single_position_metadata_cache.get(key)
        if cached is not None:
            self._single_position_metadata_cache.move_to_end(key)
            return cached
        frames, height, width = key
        merge = self.spatial_merge_size
        device = self.pos_embed.weight.device
        height_positions = torch.linspace(
            0, self.num_grid_per_side - 1, height, device="cpu"
        )
        width_positions = torch.linspace(
            0, self.num_grid_per_side - 1, width, device="cpu"
        )
        h0, w0 = height_positions.int(), width_positions.int()
        h1 = (h0 + 1).clamp(max=self.num_grid_per_side - 1)
        w1 = (w0 + 1).clamp(max=self.num_grid_per_side - 1)
        dh, dw = height_positions - h0, width_positions - w0
        base0, base1 = h0 * self.num_grid_per_side, h1 * self.num_grid_per_side
        idx_cpu = torch.stack(
            (
                (base0[:, None] + w0[None]).flatten(),
                (base0[:, None] + w1[None]).flatten(),
                (base1[:, None] + w0[None]).flatten(),
                (base1[:, None] + w1[None]).flatten(),
            ),
            dim=0,
        ).to(dtype=torch.long)
        wt_cpu = torch.stack(
            (
                ((1 - dh)[:, None] * (1 - dw)[None]).flatten(),
                ((1 - dh)[:, None] * dw[None]).flatten(),
                (dh[:, None] * (1 - dw)[None]).flatten(),
                (dh[:, None] * dw[None]).flatten(),
            ),
            dim=0,
        ).to(dtype=self.pos_embed.weight.dtype)
        indices = idx_cpu.to(device=device)
        weights = wt_cpu.to(device=device)
        interpolated = self.pos_embed(indices) * weights[:, :, None]
        interpolated = (
            interpolated[0]
            + interpolated[1]
            + interpolated[2]
            + interpolated[3]
        )
        part = interpolated.repeat(frames, 1)
        position_embeddings = (
            part.reshape(
                frames,
                height // merge,
                merge,
                width // merge,
                merge,
                -1,
            )
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
            .contiguous()
        )
        frequency_table = self.rotary_pos_emb(max(height, width))
        merged_h, merged_w = height // merge, width // merge
        block_rows = torch.arange(merged_h, device=device)
        block_cols = torch.arange(merged_w, device=device)
        intra_rows = torch.arange(merge, device=device)
        intra_cols = torch.arange(merge, device=device)
        row = (
            block_rows[:, None, None, None] * merge
            + intra_rows[None, None, :, None]
        ).expand(merged_h, merged_w, merge, merge)
        col = (
            block_cols[None, :, None, None] * merge
            + intra_cols[None, None, None, :]
        ).expand(merged_h, merged_w, merge, merge)
        coords = torch.stack((row.reshape(-1), col.reshape(-1)), dim=-1).repeat(
            frames, 1
        )
        rotary = frequency_table[coords].flatten(1)
        rotary = torch.cat((rotary, rotary), dim=-1)
        sequence_lengths = tuple(height * width for _ in range(frames))
        result = (
            position_embeddings,
            rotary.cos().contiguous(),
            rotary.sin().contiguous(),
            sequence_lengths,
        )
        self._single_position_metadata_cache[key] = result
        if len(self._single_position_metadata_cache) > max(256, _POSITION_METADATA_CACHE_SIZE * 4):
            self._single_position_metadata_cache.popitem(last=False)
        return result

    @torch.no_grad()
    def position_inputs(
        self, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
        """Build GPU position tensors and static packed sequence boundaries."""
        grid = torch.as_tensor(grid_thw, dtype=torch.long, device="cpu").reshape(-1, 3)
        rows = [tuple(int(value) for value in row) for row in grid.tolist()]
        if not rows:
            raise ValueError("grid_thw must not be empty")
        merge = self.spatial_merge_size
        if any(height % merge or width % merge for _, height, width in rows):
            raise ValueError(
                f"grid_thw spatial sizes must be divisible by {merge}: {rows}"
            )
        cache_key = tuple(rows)
        cached = self._position_metadata_cache.get(cache_key)
        if cached is not None:
            self._position_metadata_cache.move_to_end(cache_key)
            return cached
        if len(rows) == 1:
            result = self._single_position_inputs(rows[0])
        else:
            singles = [self._single_position_inputs(row) for row in rows]
            result = (
                torch.cat([item[0] for item in singles], dim=0),
                torch.cat([item[1] for item in singles], dim=0),
                torch.cat([item[2] for item in singles], dim=0),
                tuple(length for item in singles for length in item[3]),
            )
        self._position_metadata_cache[cache_key] = result
        if len(self._position_metadata_cache) > _POSITION_METADATA_CACHE_SIZE:
            self._position_metadata_cache.popitem(last=False)
        return result

    def forward(
        self,
        pixel_values: torch.Tensor,
        position_embeddings: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> torch.Tensor:
        hidden_states = self.embed_patches(pixel_values, position_embeddings)
        return self.forward_encoded(
            hidden_states, rotary_cos, rotary_sin, sequence_lengths
        )

    def embed_patches(
        self,
        pixel_values: torch.Tensor,
        position_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Run patch projection outside CUDA Graph capture.

        Keeping Conv3d outside the graph matches Qwen3-VL's native ViT graph
        boundary and avoids recording cuDNN patch-embedding state together
        with the transformer blocks.
        """

        return self.patch_embed(pixel_values) + position_embeddings

    def _run_encoded_layers(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        sequence_metadata,
    ) -> torch.Tensor:
        deepstack = []
        for layer_index, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                rotary_cos,
                rotary_sin,
                sequence_metadata,
            )
            if layer_index in self.deepstack_visual_indexes:
                merger_index = self.deepstack_visual_indexes.index(layer_index)
                deepstack.append(
                    self.deepstack_merger_list[merger_index](hidden_states)
                )
        main = self.merger(hidden_states)
        return torch.cat((main, *deepstack), dim=-1)

    def forward_encoded(
        self,
        hidden_states: torch.Tensor,
        rotary_cos: torch.Tensor,
        rotary_sin: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> torch.Tensor:
        """Run transformer blocks, merger and deepstack merger."""
        runner = getattr(self, "_vision_graph_runner", None)
        if (
            runner is not None
            and hidden_states.is_cuda
            and not isinstance(sequence_lengths, PackedSequenceMetadata)
        ):
            graphed = runner.replay(
                hidden_states,
                tuple(int(val) for val in sequence_lengths),
                extra_tensors={"cos": rotary_cos, "sin": rotary_sin},
            )
            if graphed is not None:
                return graphed
        sequence_metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(hidden_states.shape[0]),
            device=hidden_states.device,
        )
        return self._run_encoded_layers(
            hidden_states, rotary_cos, rotary_sin, sequence_metadata
        )


def _normalize_visual_weight_name(name: str) -> str:
    """Normalize Qwen3-Omni's legacy merger names to the local ViT layout."""

    if name.startswith("merger_list."):
        name = "deepstack_merger_list." + name[len("merger_list.") :]
    name = name.replace(".ln_q.", ".norm.")
    name = name.replace(".mlp.0.", ".linear_fc1.")
    name = name.replace(".mlp.2.", ".linear_fc2.")
    return name


def _visual_weight_map(
    model_path: Path,
) -> tuple[str, dict[str, tuple[str, str]]]:
    index_path = model_path / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open("r", encoding="utf-8") as stream:
            weight_map = json.load(stream)["weight_map"]
    else:
        single_file = model_path / "model.safetensors"
        if not single_file.is_file():
            raise FileNotFoundError(
                f"no safetensors checkpoint found under {model_path}"
            )
        with safe_open(single_file, framework="pt", device="cpu") as stream:
            weight_map = {name: single_file.name for name in stream.keys()}

    # Qwen3-Omni nests the same ViT below the thinker while Qwen3-VL exposes
    # it directly.  Keeping prefix selection in the loader lets both actors use
    # one verified local model definition without allocating an HF tower.
    prefixes = ("model.visual.", "thinker.visual.", "visual.")
    for prefix in prefixes:
        selected = {
            _normalize_visual_weight_name(name[len(prefix) :]): (
                name[len(prefix) :],
                shard,
            )
            for name, shard in weight_map.items()
            if name.startswith(prefix)
        }
        if selected:
            return prefix, selected
    raise ValueError(f"checkpoint {model_path} contains no Qwen3-VL visual weights")


@torch.no_grad()
def load_qwen3_vl_vision_weights(
    model: Qwen3VLVisionModel, model_path: str | Path
) -> tuple[int, tuple[str, ...]]:
    """Stream visual tensors through Compute Flow's common weight loader."""

    model_path = Path(model_path)
    try:
        prefix, _ = _visual_weight_map(model_path)
    except ValueError:
        # Split-tower checkpoints expose naked ``blocks.*``/``merger.*`` keys.
        prefix = ""
    weights = iter_safetensor_weights(
        model_path,
        prefixes=prefix or None,
        strip_prefix=bool(prefix),
    )
    loaded = load_named_weights(
        model,
        weights,
        strict=True,
        name_mapper=_normalize_visual_weight_name,
    )
    checkpoint_files = tuple(
        str(path) for path in sorted(model_path.glob("*.safetensors"))
    )
    return len(loaded), checkpoint_files


__all__ = [
    "Qwen3VLVisionModel",
    "load_qwen3_vl_vision_weights",
]
