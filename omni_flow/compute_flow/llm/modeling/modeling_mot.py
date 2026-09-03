# SPDX-License-Identifier: Apache-2.0
"""Inference-only dual-route (MoT) transformer primitives for SGLang.

The route is an explicit per-token boolean supplied by the model-specific
outer shell.  Both projections share one :class:`RadixAttention`, so mixed
ordinary/generation tokens occupy one logical KV sequence and remain compatible
with Compute Flow's global KV pool.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from omni_flow.compute_flow.utils.modeling.cache_dit import (
    TorchCacheDitRegistry,
)

from sglang.srt.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.utils import add_prefix, make_layers
from sglang.srt.utils.hf_transformers_utils import get_rope_config

logger = logging.getLogger(__name__)


class FP32RMSNorm(RMSNorm):
    """RMSNorm with FP32 statistics and weights on every accelerator.

    Some diffusion backbones are trained with FP32 normalization even when
    their linear layers run in BF16.  This remains opt-in because ordinary
    language models generally prefer SGLang's fused accelerator kernel.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__(hidden_size, eps=eps, weight_dtype=torch.float32)

    def forward_cuda(self, x, residual=None, post_residual_addition=None):
        return self.forward_native(x, residual, post_residual_addition)

    def forward_hip(self, x, residual=None, post_residual_addition=None):
        return self.forward_native(x, residual, post_residual_addition)

    def forward_npu(self, x, residual=None, post_residual_addition=None):
        return self.forward_native(x, residual, post_residual_addition)


def _make_rms_norm(config, hidden_size: int):
    if bool(getattr(config, "force_fp32_rms_norm", False)):
        return FP32RMSNorm(hidden_size, eps=float(config.rms_norm_eps))
    return RMSNorm(
        hidden_size,
        eps=float(config.rms_norm_eps),
        cast_x_before_out_mul=bool(
            getattr(config, "rms_norm_cast_before_weight", False)
        ),
    )


class ContinuousMRotaryEmbedding(nn.Module):
    """Weightless 3-D mRoPE supporting fractional temporal positions.

    SGLang's table-backed mRoPE is ideal for ordinary integer token positions,
    but world models may align video and action streams at different frame
    rates.  Their temporal coordinates are therefore fractional.  This module
    computes the same Qwen3-VL interleaved frequencies directly instead of
    treating a floating-point coordinate as a cache-table index.
    """

    def __init__(self, head_dim: int, base: float, mrope_section) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.mrope_section = tuple(int(value) for value in mrope_section)
        if self.head_dim % 2 or sum(self.mrope_section) != self.head_dim // 2:
            raise ValueError(
                "continuous mRoPE sections must sum to half the head dimension"
            )
        inv_freq = 1.0 / (
            float(base)
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _cos_sin(self, positions: torch.Tensor, dtype: torch.dtype):
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        if positions.ndim != 2 or positions.shape[0] != 3:
            raise ValueError("continuous mRoPE positions must have shape [3, N]")
        frequencies = (
            positions.to(device=self.inv_freq.device, dtype=torch.float32)[..., None]
            * self.inv_freq[None, None]
        )
        interleaved = frequencies[0].clone()
        for axis, offset in ((1, 1), (2, 2)):
            stop = self.mrope_section[axis] * 3
            interleaved[:, offset:stop:3] = frequencies[
                axis, :, offset:stop:3
            ]
        phase = torch.cat((interleaved, interleaved), dim=-1)
        return phase.cos().to(dtype), phase.sin().to(dtype)

    @staticmethod
    def _rotate_half(value: torch.Tensor) -> torch.Tensor:
        first, second = value.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply(self, value: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        original_shape = value.shape
        value = value.reshape(value.shape[0], -1, self.head_dim)
        cos = cos[:, None, :]
        sin = sin[:, None, :]
        result = value * cos + self._rotate_half(value) * sin
        return result.reshape(original_shape)

    def forward(self, positions, query, key):
        cos, sin = self._cos_sin(positions, query.dtype)
        return self._apply(query, cos, sin), self._apply(key, cos, sin)


class MoTTimestepEmbedder(nn.Module):
    """Shared sinusoidal timestep MLP used by BAGEL and Lance."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.frequency_embedding_size = int(frequency_embedding_size)
        self.mlp = nn.Sequential(
            nn.Linear(self.frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        timestep = timestep.reshape(-1).float()
        half = self.frequency_embedding_size // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half, device=timestep.device, dtype=torch.float32
            )
            / half
        )
        phase = timestep[:, None] * frequencies[None]
        frequency_embedding = torch.cat(
            (torch.cos(phase), torch.sin(phase)), dim=-1
        )
        # Keep the numerically sensitive sinusoid construction in FP32, then
        # match the loaded projection weights. Native SGLang models are loaded
        # directly in BF16 and do not wrap this scheduler-bypass path in
        # autocast, unlike the upstream eager inference loop.
        projection = self.mlp[0]
        return self.mlp(
            frequency_embedding.to(
                device=projection.weight.device,
                dtype=projection.weight.dtype,
            )
        )


def map_dual_route_weight_name(name: str) -> tuple[str, str | int | None]:
    """Map upstream MoT projections to SGLang packed parameter names."""

    if name.startswith("language_model."):
        name = name[len("language_model.") :]
    for source, target, shard in (
        ("q_proj_moe_gen", "qkv_proj_moe_gen", "q"),
        ("k_proj_moe_gen", "qkv_proj_moe_gen", "k"),
        ("v_proj_moe_gen", "qkv_proj_moe_gen", "v"),
        ("q_proj", "qkv_proj", "q"),
        ("k_proj", "qkv_proj", "k"),
        ("v_proj", "qkv_proj", "v"),
        ("gate_proj", "gate_up_proj", 0),
        ("up_proj", "gate_up_proj", 1),
    ):
        if source in name:
            return name.replace(source, target), shard
    return name, None


def route_select(route_mask: torch.Tensor, ordinary, generation):
    """Select rows from two route tensors without changing their token order."""
    return torch.where(route_mask.reshape(-1, 1), generation, ordinary)


@dataclass(frozen=True, slots=True)
class _RouteRowPartition:
    """One mask-derived row partition reused by every decoder layer."""

    ordinary: torch.Tensor
    generation: torch.Tensor
    row_count: int

    @classmethod
    def from_mask(cls, mask: torch.Tensor) -> "_RouteRowPartition":
        flat = mask.reshape(-1).bool()
        return cls(
            torch.nonzero(~flat, as_tuple=False).reshape(-1),
            torch.nonzero(flat, as_tuple=False).reshape(-1),
            int(flat.numel()),
        )


def route_module_select(
    route_mask: torch.Tensor,
    ordinary_module: nn.Module,
    generation_module: nn.Module,
    value: torch.Tensor,
    *,
    route_indices: (
        tuple[torch.Tensor, torch.Tensor] | _RouteRowPartition | None
    ) = None,
) -> torch.Tensor:
    """Run each row-preserving route module only on its assigned rows.

    MoT diffusion batches are commonly almost entirely generation tokens, but
    evaluating both dense MLPs over the full batch and selecting afterwards
    doubles their dominant GEMM work.  Indices may be computed once by the
    outer model and reused in every decoder layer.
    """

    mask = route_mask.reshape(-1).bool()
    if value.ndim < 1 or int(value.shape[0]) != int(mask.numel()):
        raise ValueError("route mask/value rows do not match")
    trusted_partition = isinstance(route_indices, _RouteRowPartition)
    if route_indices is None:
        route_indices = _RouteRowPartition.from_mask(mask)
        trusted_partition = True
    if trusted_partition:
        ordinary_indices = route_indices.ordinary
        generation_indices = route_indices.generation
        if route_indices.row_count != int(value.shape[0]):
            raise ValueError("route partition/value rows do not match")
    else:
        ordinary_indices, generation_indices = route_indices
    for name, indices in (
        ("ordinary", ordinary_indices),
        ("generation", generation_indices),
    ):
        if (
            not torch.is_tensor(indices)
            or indices.ndim != 1
            or indices.dtype != torch.long
            or indices.device != value.device
        ):
            raise ValueError(
                f"{name} route indices must be a rank-1 int64 tensor on "
                "the value device"
            )
    if int(ordinary_indices.numel() + generation_indices.numel()) != int(
        value.shape[0]
    ):
        raise ValueError("route indices must cover every value row exactly once")
    if not trusted_partition:
        # Raw external tuples get a strict semantic check. The model hot path
        # uses one mask-derived partition object, avoiding this GPU comparison
        # and synchronization in every decoder layer.
        expected = _RouteRowPartition.from_mask(mask)
        if not (
            torch.equal(ordinary_indices, expected.ordinary)
            and torch.equal(generation_indices, expected.generation)
        ):
            raise ValueError("route indices must match the route mask exactly")

    def tensor_output(module: nn.Module, rows: torch.Tensor) -> torch.Tensor:
        output = module(rows)
        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("dual-route module must return a tensor")
        if output.ndim < 1 or int(output.shape[0]) != int(rows.shape[0]):
            raise ValueError("dual-route module must preserve its assigned rows")
        if output.device != rows.device:
            raise ValueError("dual-route module output must remain on the input device")
        return output

    if int(ordinary_indices.numel()) == 0:
        return tensor_output(generation_module, value)
    if int(generation_indices.numel()) == 0:
        return tensor_output(ordinary_module, value)

    ordinary = tensor_output(
        ordinary_module, value.index_select(0, ordinary_indices)
    )
    generation = tensor_output(
        generation_module, value.index_select(0, generation_indices)
    )
    if tuple(ordinary.shape[1:]) != tuple(generation.shape[1:]):
        raise ValueError("dual-route module output shapes do not match")
    if ordinary.dtype != generation.dtype or ordinary.device != generation.device:
        raise ValueError("dual-route module outputs must share dtype and device")
    output = torch.empty(
        (value.shape[0], *ordinary.shape[1:]),
        dtype=ordinary.dtype,
        device=ordinary.device,
    )
    output.index_copy_(0, ordinary_indices, ordinary)
    output.index_copy_(0, generation_indices, generation)
    return output


class DualRouteMLP(nn.Module):
    def __init__(self, config, quant_config=None, prefix: str = ""):
        super().__init__()
        self.relu_squared = str(getattr(config, "hidden_act", "silu")) == "relu2"
        if self.relu_squared:
            self.up_proj = ColumnParallelLinear(
                config.hidden_size,
                config.intermediate_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("up_proj", prefix),
            )
        else:
            self.gate_up_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [config.intermediate_size, config.intermediate_size],
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("gate_up_proj", prefix),
            )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SiluAndMul()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if self.relu_squared:
            value, _ = self.up_proj(value)
            value = F.relu(value).square()
        else:
            value, _ = self.gate_up_proj(value)
            value = self.act_fn(value)
        value, _ = self.down_proj(value)
        return value


class DualRouteAttention(nn.Module):
    """Two QKV/qk-norm/o routes backed by one SGLang attention cache."""

    def __init__(
        self, config, layer_id: int, quant_config=None, prefix: str = "",
        *, attention_bias: Optional[bool] = None,
        ordinary_qk_norm: Optional[bool] = None,
        generation_qk_norm: Optional[bool] = None,
    ):
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("attention heads must divide tensor parallel size")
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("KV heads must divide tensor parallel size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("tensor parallel size must replicate whole KV heads")
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(
            getattr(config, "head_dim", 0)
            or config.hidden_size // config.num_attention_heads
        )
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        bias = bool(
            getattr(config, "attention_bias", True)
            if attention_bias is None else attention_bias
        )
        qkv_kwargs = dict(
            hidden_size=config.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_kv_heads,
            bias=bias,
            quant_config=quant_config,
        )
        self.qkv_proj = QKVParallelLinear(
            **qkv_kwargs, prefix=add_prefix("qkv_proj", prefix)
        )
        self.und_only = bool(getattr(config, "disable_generation_route", False))
        self.qkv_proj_moe_gen = None if self.und_only else QKVParallelLinear(
            **qkv_kwargs, prefix=add_prefix("qkv_proj_moe_gen", prefix)
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        self.o_proj_moe_gen = None if self.und_only else RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj_moe_gen", prefix),
        )
        ordinary_qk_norm = bool(
            getattr(config, "qk_norm_und", getattr(config, "qk_norm", True))
            if ordinary_qk_norm is None else ordinary_qk_norm
        )
        generation_qk_norm = bool(
            getattr(config, "qk_norm_gen", getattr(config, "qk_norm", True))
            if generation_qk_norm is None else generation_qk_norm
        )
        self.q_norm = _make_rms_norm(config, self.head_dim) if ordinary_qk_norm else nn.Identity()
        self.k_norm = _make_rms_norm(config, self.head_dim) if ordinary_qk_norm else nn.Identity()
        self.q_norm_moe_gen = None if self.und_only else (
            _make_rms_norm(config, self.head_dim) if generation_qk_norm else nn.Identity()
        )
        self.k_norm_moe_gen = None if self.und_only else (
            _make_rms_norm(config, self.head_dim) if generation_qk_norm else nn.Identity()
        )
        self.edge_und_k_norm_for_gen = bool(
            getattr(config, "edge_und_k_norm_for_gen", False)
        )
        self.sparse_route_attention = bool(
            getattr(config, "sparse_route_attention", False)
        )
        self.k_norm_und_for_gen = (
            _make_rms_norm(config, self.head_dim)
            if self.edge_und_k_norm_for_gen else None
        )
        rope_theta, rope_scaling = get_rope_config(config)
        if isinstance(rope_scaling, dict) and rope_scaling.get("mrope_section"):
            # Transformers 5 normalizes Qwen2.5-VL's legacy `type=mrope` to
            # `rope_type=mrope`, while SGLang's factory selects MRotary via
            # its `default + mrope_section` branch.
            rope_scaling = dict(rope_scaling)
            rope_scaling["type"] = "default"
            rope_scaling["rope_type"] = "default"
        continuous_mrope = bool(getattr(config, "continuous_mrope", False))
        if continuous_mrope:
            sections = (
                rope_scaling.get("mrope_section")
                if isinstance(rope_scaling, dict) else None
            )
            if not sections:
                raise ValueError("continuous_mrope requires mrope_section")
            self.rotary_emb = ContinuousMRotaryEmbedding(
                self.head_dim, rope_theta, sections
            )
        else:
            self.rotary_emb = get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=int(getattr(config, "max_position_embeddings", 32768)),
                base=rope_theta,
                rope_scaling=rope_scaling,
            )
        if isinstance(rope_scaling, dict) and rope_scaling.get("mrope_section"):
            rotary_name = type(self.rotary_emb).__name__
            if "MRotaryEmbedding" not in rotary_name:
                raise RuntimeError(
                    "dual-route mRoPE config resolved to incompatible rotary "
                    f"embedding {rotary_name}"
                )
            if layer_id == 0:
                logger.info("dual-route rotary embedding: %s", rotary_name)
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.head_dim**-0.5,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    @staticmethod
    def _norm(value, norm, heads, head_dim):
        return norm(value.reshape(-1, heads, head_dim)).reshape(value.shape)

    def _forward_sparse_routes(
        self,
        positions,
        hidden_states,
        forward_batch,
        route_mask,
        route_indices,
    ):
        projected = route_module_select(
            route_mask,
            self.qkv_proj,
            self.qkv_proj_moe_gen,
            hidden_states,
            route_indices=route_indices,
        )
        q, k, v = projected.split(
            (self.q_size, self.kv_size, self.kv_size), dim=-1
        )
        # Norms are small relative to projection GEMMs. Keep their original
        # full-row execution so this fast path changes only the dominant
        # route-specific linear operators.
        q = route_select(
            route_mask,
            self._norm(q, self.q_norm, self.num_heads, self.head_dim),
            self._norm(
                q, self.q_norm_moe_gen, self.num_heads, self.head_dim
            ),
        )
        k = route_select(
            route_mask,
            self._norm(k, self.k_norm, self.num_kv_heads, self.head_dim),
            self._norm(
                k, self.k_norm_moe_gen, self.num_kv_heads, self.head_dim
            ),
        )
        q, k = self.rotary_emb(positions, q, k)
        value = self.attn(q, k, v, forward_batch)
        return route_module_select(
            route_mask,
            self.o_proj,
            self.o_proj_moe_gen,
            value,
            route_indices=route_indices,
        )

    def forward(
        self, positions, hidden_states, forward_batch, route_mask,
        route_indices=None,
    ):
        if self.und_only:
            ordinary, _ = self.qkv_proj(hidden_states)
            q, k, v = ordinary.split(
                (self.q_size, self.kv_size, self.kv_size), dim=-1
            )
            q = self._norm(q, self.q_norm, self.num_heads, self.head_dim)
            k = self._norm(k, self.k_norm, self.num_kv_heads, self.head_dim)
            q, k = self.rotary_emb(positions, q, k)
            value = self.attn(q, k, v, forward_batch)
            return self.o_proj(value)[0]
        if self.sparse_route_attention and not self.edge_und_k_norm_for_gen:
            return self._forward_sparse_routes(
                positions,
                hidden_states,
                forward_batch,
                route_mask,
                route_indices,
            )
        ordinary, _ = self.qkv_proj(hidden_states)
        generation, _ = self.qkv_proj_moe_gen(hidden_states)
        q_u, k_u, v_u = ordinary.split(
            (self.q_size, self.kv_size, self.kv_size), dim=-1
        )
        q_g, k_g, v_g = generation.split(
            (self.q_size, self.kv_size, self.kv_size), dim=-1
        )
        q_u = self._norm(q_u, self.q_norm, self.num_heads, self.head_dim)
        k_u = self._norm(k_u, self.k_norm, self.num_kv_heads, self.head_dim)
        q_g = self._norm(q_g, self.q_norm_moe_gen, self.num_heads, self.head_dim)
        k_g = self._norm(k_g, self.k_norm_moe_gen, self.num_kv_heads, self.head_dim)
        if self.edge_und_k_norm_for_gen:
            if route_mask.any() and not route_mask.all():
                raise RuntimeError("Edge UND and GEN tokens require separate forwards")
            if not route_mask.any():
                q_reasoner, k_reasoner = self.rotary_emb(positions, q_u, k_u)
                k_for_gen = self._norm(
                    k_u, self.k_norm_und_for_gen,
                    self.num_kv_heads, self.head_dim,
                )
                _, k_for_gen = self.rotary_emb(positions, q_u, k_for_gen)
                # Compute Edge UND attention through the same SGLang causal
                # kernel used by the backbone, then overwrite the cache slots
                # with the normalized GEN-facing K.  A separate hand-written
                # SDPA path looks algebraically equivalent but diverges badly
                # for this BF16 Nemotron checkpoint and poisons every later
                # prefix layer.
                reasoner = self.attn(
                    q_reasoner, k_reasoner, v_u, forward_batch
                )
                self.attn(q_reasoner, k_for_gen, v_u, forward_batch)
                prefix_lens = forward_batch.extend_prefix_lens_cpu
                if hasattr(prefix_lens, "tolist"):
                    prefix_lens = prefix_lens.tolist()
                if any(int(value) for value in prefix_lens):
                    raise RuntimeError(
                        "Edge UND cannot extend a GEN-normalized cached prefix; "
                        "materialize the complete UND prefix in private slots"
                    )
                reasoner, _ = self.o_proj(reasoner)
                return reasoner
        q = route_select(route_mask, q_u, q_g)
        k = route_select(route_mask, k_u, k_g)
        v = route_select(route_mask, v_u, v_g)
        q, k = self.rotary_emb(positions, q, k)
        value = self.attn(q, k, v, forward_batch)
        ordinary_out, _ = self.o_proj(value)
        generation_out, _ = self.o_proj_moe_gen(value)
        return route_select(route_mask, ordinary_out, generation_out)


class DualRouteDecoderLayer(nn.Module):
    def __init__(
        self, config, layer_id=0, quant_config=None, prefix="", **_,
    ):
        super().__init__()
        self.self_attn = DualRouteAttention(
            config, layer_id, quant_config, add_prefix("self_attn", prefix)
        )
        self.mlp = DualRouteMLP(config, quant_config, add_prefix("mlp", prefix))
        self.und_only = bool(getattr(config, "disable_generation_route", False))
        self.mlp_moe_gen = None if self.und_only else DualRouteMLP(
            config, quant_config, add_prefix("mlp_moe_gen", prefix)
        )
        self.input_layernorm = _make_rms_norm(config, config.hidden_size)
        self.input_layernorm_moe_gen = (
            None if self.und_only else _make_rms_norm(config, config.hidden_size)
        )
        self.post_attention_layernorm = _make_rms_norm(config, config.hidden_size)
        self.post_attention_layernorm_moe_gen = (
            None
            if self.und_only
            else _make_rms_norm(config, config.hidden_size)
        )
        # Opt in per model after a quality A/B. Changing GEMM row counts can
        # alter BF16 rounding even though routing semantics are unchanged.
        self.sparse_route_mlp = bool(
            getattr(config, "sparse_route_mlp", False)
        )
        self.sparse_route_attention = bool(
            getattr(config, "sparse_route_attention", False)
        )

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        residual,
        route_mask,
        post_residual_addition=None,
        route_indices=None,
    ):
        base = hidden_states if residual is None else residual + hidden_states
        if post_residual_addition is not None:
            base = base + post_residual_addition
        if self.und_only:
            attention = self.self_attn(
                positions,
                self.input_layernorm(base),
                forward_batch,
                route_mask,
            )
            residual = base + attention
            return self.mlp(self.post_attention_layernorm(residual)), residual
        normed = route_select(
            route_mask,
            self.input_layernorm(base),
            self.input_layernorm_moe_gen(base),
        )
        attention = self.self_attn(
            positions,
            normed,
            forward_batch,
            route_mask,
            route_indices=(
                route_indices if self.sparse_route_attention else None
            ),
        )
        residual = base + attention
        normed = route_select(
            route_mask,
            self.post_attention_layernorm(residual),
            self.post_attention_layernorm_moe_gen(residual),
        )
        if self.sparse_route_mlp:
            mlp = route_module_select(
                route_mask,
                self.mlp,
                self.mlp_moe_gen,
                normed,
                route_indices=route_indices,
            )
        else:
            mlp = route_select(
                route_mask, self.mlp(normed), self.mlp_moe_gen(normed)
            )
        return mlp, residual


class DualRouteModel(nn.Module):
    """Embedding + decoder stack; the outer model supplies ``route_mask``."""

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.pp_group = get_pp_group()
        if self.pp_group.world_size != 1:
            raise NotImplementedError("dual-route native model currently supports PP=1")
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            use_attn_tp_group=is_dp_attention_enabled(),
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.layers, self.start_layer, self.end_layer = make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: DualRouteDecoderLayer(
                config, idx, quant_config, prefix
            ),
            pp_rank=0,
            pp_size=1,
            prefix=add_prefix("layers", prefix),
        )
        self.norm = _make_rms_norm(config, config.hidden_size)
        self.und_only = bool(getattr(config, "disable_generation_route", False))
        self.norm_moe_gen = (
            None if self.und_only else _make_rms_norm(config, config.hidden_size)
        )
        self.sparse_route_mlp = bool(
            getattr(config, "sparse_route_mlp", False)
        )
        self.sparse_route_attention = bool(
            getattr(config, "sparse_route_attention", False)
        )
        self.cache_dit_registry = TorchCacheDitRegistry()

    def forward(
        self, input_ids, positions, forward_batch, route_mask,
        input_embeds=None, input_deepstack_embeds=None,
    ):
        hidden = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        residual = None
        cache_invocation = self.cache_dit_registry.begin(
            forward_batch, layer_count=self.end_layer - self.start_layer
        )
        cache_probe = None
        cache_skipped = False
        route_indices = None
        if not self.und_only and (
            self.sparse_route_mlp or self.sparse_route_attention
        ):
            flat_route = route_mask.reshape(-1).bool()
            route_indices = _RouteRowPartition.from_mask(flat_route)
        for index in range(self.start_layer, self.end_layer):
            deepstack = None
            if input_deepstack_embeds is not None:
                # SGLang applies a layer's residual at the beginning of the
                # next layer. Match Qwen/HF by injecting visual stack N after
                # decoder layer N, i.e. before decoder layer N+1.
                relative = index - self.start_layer - 1
                width = int(self.config.hidden_size)
                start = relative * width
                if relative >= 0 and start < input_deepstack_embeds.shape[-1]:
                    deepstack = input_deepstack_embeds[:, start : start + width]
            hidden, residual = self.layers[index](
                positions,
                hidden,
                forward_batch,
                residual,
                route_mask,
                post_residual_addition=deepstack,
                route_indices=route_indices,
            )
            relative_index = index - self.start_layer + 1
            if (
                cache_invocation is not None
                and relative_index == cache_invocation.state.front_block_count
            ):
                cache_probe = hidden if residual is None else hidden + residual
                if self.cache_dit_registry.decision(
                    cache_invocation, cache_probe, forward_batch=forward_batch
                ):
                    hidden = cache_invocation.state.reuse(cache_probe)
                    residual = None
                    cache_skipped = True
                    break
        hidden = hidden if residual is None else hidden + residual
        if cache_invocation is not None:
            if not cache_skipped:
                assert cache_probe is not None
                cache_invocation.state.publish(cache_probe, hidden)
                self.cache_dit_registry.enforce_budget(
                    cache_invocation, forward_batch
                )
            self.cache_dit_registry.finish(cache_invocation)
        ordinary = self.norm(hidden)
        if self.und_only:
            return ordinary
        return route_select(route_mask, ordinary, self.norm_moe_gen(hidden))


__all__ = [
    "DualRouteAttention",
    "DualRouteDecoderLayer",
    "DualRouteMLP",
    "DualRouteModel",
    "FP32RMSNorm",
    "MoTTimestepEmbedder",
    "map_dual_route_weight_name",
    "route_module_select",
    "route_select",
]
