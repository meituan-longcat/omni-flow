# SPDX-License-Identifier: Apache-2.0
"""SGLang dual-route projections and attention over native KV resources."""
from __future__ import annotations
import logging
from typing import Optional
import torch
from torch import nn
from torch.nn.modules import module as torch_module
from torch.nn import functional as F
from omni_flow.compute_flow.utils.device import is_current_stream_capturing
from omni_flow.compute_flow.utils.modeling.regions import tensor_graph_region
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_layers
from sglang.srt.hf_transformers import get_rope_config
from omni_flow.compute_flow.utils.modeling.mot import (
    ContinuousMRotaryEmbedding, _RouteRowPartition, route_select, route_module_select,
)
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


def _supports_routed_batch(value, partition) -> bool:
    """Routed kernels need actual row indices, unavailable during graph capture."""
    return (
        isinstance(partition, _RouteRowPartition)
        and value.is_cuda
        and torch.version.hip is None
        and value.dtype == torch.bfloat16
        and value.stride(-1) == 1
        and not torch.is_grad_enabled()
        and not is_current_stream_capturing(value.device)
        and torch.cuda.get_device_capability(value.device)[0] >= 8
        and not is_batch_invariant_mode_enabled()
        and not torch_module._global_forward_hooks
        and not torch_module._global_forward_pre_hooks
        and partition.row_count == value.shape[0]
        and partition.ordinary.numel() > 0
        and partition.generation.numel() > 0
    )


def _can_use_weight_directly(module, value) -> bool:
    # Calling the kernel directly bypasses module hooks and overridden forwards.
    return (
        module.weight.dtype == value.dtype
        and module.weight.device == value.device
        and module.weight.is_contiguous()
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and module._compiled_call_impl is None
        and "forward" not in vars(module)
    )


def _supports_routed_norm(norm, value) -> bool:
    return (
        type(norm) is RMSNorm
        and _can_use_weight_directly(norm, value)
        and norm._forward_method == norm.forward_cuda
        and norm._quant_linear is None
        and norm.variance_size_override is None
        and norm.override_orig_dtype is None
        and not norm.cast_x_before_out_mul
    )


def _supports_routed_projection(proj, value) -> bool:
    if (
        type(proj) not in (QKVParallelLinear, RowParallelLinear)
        or type(proj.quant_method) is not UnquantizedLinearMethod
        or not _can_use_weight_directly(proj, value)
        or proj.skip_bias_add
    ):
        return False
    bias = proj.bias
    return bias is None or (
        bias.is_contiguous() and bias.dtype == value.dtype and bias.device == value.device
    )


from omni_flow.compute_flow.defaults import (
    MOT_GEN_HEAVY_MAX_ORDINARY_ROWS as _GEN_HEAVY_MAX_ORDINARY_ROWS,
    MOT_GEN_HEAVY_MIN_CUBLAS_GENERATION_ROWS as _GEN_HEAVY_MIN_CUBLAS_GENERATION_ROWS,
    MOT_GEN_HEAVY_MIN_GENERATION_RATIO as _GEN_HEAVY_MIN_GENERATION_RATIO,
)


def _has_module_hooks(module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
    )


def _gen_heavy_partition_eligible(
    value: torch.Tensor,
    partition,
    *,
    capture_row_independent: bool = True,
) -> tuple[int, int] | None:
    if not (
        isinstance(partition, _RouteRowPartition)
        and capture_row_independent
        and not torch.is_grad_enabled()
        and not is_current_stream_capturing(value.device)
        and not is_batch_invariant_mode_enabled()
        and not torch_module._global_forward_hooks
        and not torch_module._global_forward_pre_hooks
        and partition.row_count == int(value.shape[0])
    ):
        return None
    ordinary_count = int(partition.ordinary.numel())
    generation_count = int(partition.generation.numel())
    if ordinary_count <= 0 or generation_count <= 0 or ordinary_count > _GEN_HEAVY_MAX_ORDINARY_ROWS:
        return None
    return ordinary_count, generation_count


def _use_gen_heavy_cublas_projection(
    value: torch.Tensor,
    partition,
    *,
    capture_row_independent: bool = True,
) -> bool:
    counts = _gen_heavy_partition_eligible(
        value, partition, capture_row_independent=capture_row_independent
    )
    return counts is not None and counts[1] >= _GEN_HEAVY_MIN_CUBLAS_GENERATION_ROWS


def _use_gen_heavy_fast_path(
    value: torch.Tensor,
    partition,
    *,
    capture_row_independent: bool = True,
) -> bool:
    counts = _gen_heavy_partition_eligible(
        value, partition, capture_row_independent=capture_row_independent
    )
    return counts is not None and counts[1] > _GEN_HEAVY_MIN_GENERATION_RATIO * counts[0]


def _linear_output(result) -> torch.Tensor:
    return result[0] if isinstance(result, tuple) else result


def _gen_heavy_projection(value, ordinary, generation, ordinary_idx):
    out = _linear_output(generation(value))
    out.index_copy_(
        0, ordinary_idx, _linear_output(ordinary(value.index_select(0, ordinary_idx)))
    )
    return out


def _gen_heavy_norm(value, ordinary, generation, ordinary_idx):
    normed = generation(value)
    normed.index_copy_(
        0, ordinary_idx, ordinary(value.index_select(0, ordinary_idx))
    )
    return normed


def _gen_heavy_add_norm(value, residual, ordinary, generation, ordinary_idx):
    if not value.is_contiguous():
        value = value.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    normed, residual = generation(value, residual)
    normed.index_copy_(
        0, ordinary_idx, ordinary(residual.index_select(0, ordinary_idx))
    )
    return normed, residual


def _route_norm(value, ordinary, generation, mask, partition, head_dim=None):
    original_shape = value.shape
    if head_dim is not None:
        value = value.reshape(value.shape[0], value.shape[1] // head_dim, head_dim)
    if (
        _use_gen_heavy_fast_path(value, partition)
        and isinstance(ordinary, RMSNorm)
        and isinstance(generation, RMSNorm)
        and not _has_module_hooks(ordinary)
        and not _has_module_hooks(generation)
    ):
        return _gen_heavy_norm(
            value, ordinary, generation, partition.ordinary
        ).reshape(original_shape)
    if (
        _supports_routed_batch(value, partition)
        and _supports_routed_norm(ordinary, value)
        and _supports_routed_norm(generation, value)
        and ordinary.variance_epsilon == generation.variance_epsilon
    ):
        from omni_flow.compute_flow.ops import norm_rope as _mot_rms_norm_ops

        return _mot_rms_norm_ops.routed_rms_norm(
            value, ordinary.weight, generation.weight,
            partition.ordinary, partition.generation, eps=ordinary.variance_epsilon,
        ).reshape(original_shape)
    return route_select(
        mask,
        ordinary(value).reshape(original_shape),
        generation(value).reshape(original_shape),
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


@tensor_graph_region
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
        # Unquantized linear projections preserve row independence. Unknown
        # quantizers may share activation scales across rows, so fail capture
        # unless their contract is established separately.
        self.route_capture_row_independent = quant_config is None
        parallel = get_parallel()
        tp_size = parallel.tp_size
        self.tp_size = tp_size
        self.tp_rank = parallel.tp_rank
        self.unquantized = quant_config is None
        self.local_unquantized = quant_config is None and tp_size == 1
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
        self.rope_theta = float(rope_theta)
        self.rotary_is_neox = bool(getattr(self.rotary_emb, "is_neox_style", False))
        self.use_fused_qk_norm_rope = False
        self.use_fused_qk_norm_rope_gen = False
        self._fused_qk_norm_rope = None

        def _norm_fused_compatible(norm) -> bool:
            return (
                type(norm) is RMSNorm
                and bool(getattr(norm, "has_weight", True))
                and not norm.cast_x_before_out_mul
                and norm.variance_size_override is None
                and norm.override_orig_dtype is None
                and norm._quant_linear is None
                and getattr(norm, "_forward_method", None) != norm.forward_native
            )

        try:
            base_struct_ok = (
                not continuous_mrope
                and rope_scaling is None
                and ordinary_qk_norm
                and _norm_fused_compatible(self.q_norm)
                and _norm_fused_compatible(self.k_norm)
                and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
                and type(self.rotary_emb).__name__ == "RotaryEmbedding"
                and int(getattr(self.rotary_emb, "position_start", 0)) == 0
                and not bool(getattr(self.rotary_emb, "_force_native", False))
                and self.rotary_is_neox
                and getattr(self.rotary_emb, "rotary_dim", self.head_dim) == self.head_dim
                and self.head_dim in (64, 128, 256)
                and torch.cuda.is_available()
                and torch.version.hip is None
            )
            if base_struct_ok:
                fused_fn = None
                try:
                    from sglang.kernels.ops.attention.fused_qknorm_rope import (
                        can_use_fused_qk_norm_rope,
                        fused_qk_norm_rope as _jit_fused_qk_norm_rope,
                    )
                    if can_use_fused_qk_norm_rope(
                        self.head_dim, self.rotary_is_neox, torch.bfloat16, False
                    ):
                        fused_fn = _jit_fused_qk_norm_rope
                except Exception:
                    fused_fn = None
                if fused_fn is None:
                    try:
                        from sgl_kernel import fused_qk_norm_rope as _aot_fused_qk_norm_rope
                        fused_fn = _aot_fused_qk_norm_rope
                    except Exception:
                        fused_fn = None
                self._fused_qk_norm_rope = fused_fn
                if fused_fn is not None:
                    if get_exec().kernel.enable_fused_qk_norm_rope:
                        self.use_fused_qk_norm_rope = True
                    if (
                        not self.und_only
                        and generation_qk_norm
                        and _norm_fused_compatible(self.q_norm_moe_gen)
                        and _norm_fused_compatible(self.k_norm_moe_gen)
                        and self.q_norm_moe_gen.variance_epsilon == self.k_norm_moe_gen.variance_epsilon
                    ):
                        self.use_fused_qk_norm_rope_gen = True
        except Exception:
            self.use_fused_qk_norm_rope = False
            self.use_fused_qk_norm_rope_gen = False
            self._fused_qk_norm_rope = None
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

    def _can_apply_fused_qk_norm_rope(self, qkv: torch.Tensor, positions: torch.Tensor, *norms) -> bool:
        return (
            self._fused_qk_norm_rope is not None
            and qkv.is_cuda
            and qkv.dtype == torch.bfloat16
            and qkv.ndim == 2
            and qkv.is_contiguous()
            and int(qkv.shape[1]) == (self.q_size + 2 * self.kv_size)
            and int(positions.numel()) == int(qkv.shape[0])
            and all(_can_use_weight_directly(norm, qkv) for norm in norms)
            and not torch_module._global_forward_hooks
            and not torch_module._global_forward_pre_hooks
        )

    @staticmethod
    def _positions_int32(positions: torch.Tensor, device: torch.device) -> torch.Tensor:
        flat = positions.reshape(-1)
        pos32 = flat if flat.dtype == torch.int32 else flat.to(torch.int32)
        if pos32.device != device:
            pos32 = pos32.to(device)
        return pos32 if pos32.is_contiguous() else pos32.contiguous()

    def _apply_fused_qk_norm_rope(self, qkv: torch.Tensor, q_norm, k_norm, pos32: torch.Tensor) -> None:
        self._fused_qk_norm_rope(
            qkv,
            self.num_heads,
            self.num_kv_heads,
            self.num_kv_heads,
            self.head_dim,
            q_norm.variance_epsilon,
            q_norm.weight,
            k_norm.weight,
            self.rope_theta,
            self.rotary_is_neox,
            pos32,
            1.0,
            1.0,
            1.0,
            1.0,
            self.head_dim,
        )

    def _route_projection(self, value, ordinary, generation, mask, partition):
        if (
            _use_gen_heavy_cublas_projection(
                value,
                partition,
                capture_row_independent=self.route_capture_row_independent,
            )
            and not _has_module_hooks(ordinary)
            and not _has_module_hooks(generation)
        ):
            return _gen_heavy_projection(value, ordinary, generation, partition.ordinary)
        tp_size = int(getattr(self, "tp_size", 1))
        tp_rank = int(getattr(self, "tp_rank", 0))
        unquantized = bool(getattr(self, "unquantized", self.local_unquantized))
        if (
            unquantized
            and _supports_routed_batch(value, partition)
            and _supports_routed_projection(ordinary, value)
            and _supports_routed_projection(generation, value)
        ):
            sp_active = bool(get_forward().sp_active) if tp_size > 1 else False
            is_qkv_parallel = (
                type(ordinary) is QKVParallelLinear
                and type(generation) is QKVParallelLinear
                and not getattr(ordinary, "gather_output", False)
                and not getattr(generation, "gather_output", False)
                and not sp_active
            )
            if is_qkv_parallel and (self.local_unquantized or tp_size > 1):
                from omni_flow.compute_flow.ops import gemm as _routed_linear_ops

                return _routed_linear_ops.routed_linear(
                    value,
                    ordinary.weight,
                    generation.weight,
                    partition.ordinary,
                    partition.generation,
                    ordinary.bias,
                    generation.bias,
                )
            ord_pg = getattr(ordinary, "parallel_group", None)
            gen_pg = getattr(generation, "parallel_group", None)
            ord_pg_name = "tp" if ord_pg is None else ord_pg
            gen_pg_name = "tp" if gen_pg is None else gen_pg
            ord_dp_reduce = bool(getattr(ordinary, "use_dp_attention_reduce", False))
            gen_dp_reduce = bool(getattr(generation, "use_dp_attention_reduce", False))
            ord_reduce = bool(getattr(ordinary, "reduce_results", True))
            gen_reduce = bool(getattr(generation, "reduce_results", True))
            try:
                quant_comm = bool(get_exec().comm.enable_quant_communications) if tp_size > 1 else False
            except Exception:
                quant_comm = False
            is_row_parallel = (
                type(ordinary) is RowParallelLinear
                and type(generation) is RowParallelLinear
                and getattr(ordinary, "input_is_parallel", True)
                and getattr(generation, "input_is_parallel", True)
                and ord_reduce == gen_reduce
                and ord_pg_name == gen_pg_name
                and ord_dp_reduce == gen_dp_reduce
                and not getattr(ordinary, "use_decode_attn_tp", False)
                and not getattr(generation, "use_decode_attn_tp", False)
                and not sp_active
                and not quant_comm
                and (
                    tp_size == 1
                    or not ord_reduce
                    or ord_dp_reduce
                    or ord_pg_name in ("tp", "attn_tp")
                )
            )
            if is_row_parallel and (self.local_unquantized or tp_size > 1):
                from omni_flow.compute_flow.ops import gemm as _routed_linear_ops

                # Match RowParallelLinear: apply bias only on rank 0 before all-reduce.
                apply_bias = (tp_size == 1) or (tp_rank == 0)
                out = _routed_linear_ops.routed_linear(
                    value,
                    ordinary.weight,
                    generation.weight,
                    partition.ordinary,
                    partition.generation,
                    ordinary.bias if apply_bias else None,
                    generation.bias if apply_bias else None,
                )
                if tp_size > 1 and ord_reduce and not should_skip_mlp_all_reduce():
                    parallel = get_parallel()
                    if ord_dp_reduce or ord_pg_name == "attn_tp":
                        out = parallel.attn_tp_group.all_reduce(out)
                    elif ord_pg_name == "tp":
                        out = parallel.tp_group.all_reduce(out)
                    else:
                        raise RuntimeError(
                            f"unsupported RowParallelLinear parallel_group for routed_linear: {ord_pg_name!r}"
                        )
                return out
        if (
            self.local_unquantized
            and _supports_routed_batch(value, partition)
            and _supports_routed_projection(ordinary, value)
            and _supports_routed_projection(generation, value)
        ):
            from omni_flow.compute_flow.ops import gemm as _routed_linear_ops

            return _routed_linear_ops.routed_linear(
                value, ordinary.weight, generation.weight,
                partition.ordinary, partition.generation, ordinary.bias, generation.bias,
            )
        return route_module_select(
            mask, ordinary, generation, value, route_indices=partition,
            capture_row_independent=self.route_capture_row_independent,
        )

    def _forward_sparse_routes(
        self, positions, hidden_states, forward_batch, route_mask, route_indices,
    ):
        projected = self._route_projection(
            hidden_states, self.qkv_proj, self.qkv_proj_moe_gen, route_mask, route_indices,
        )
        if (
            self.use_fused_qk_norm_rope_gen
            and _use_gen_heavy_fast_path(
                projected,
                route_indices,
                capture_row_independent=self.route_capture_row_independent,
            )
            and self._can_apply_fused_qk_norm_rope(
                projected, positions, self.q_norm, self.k_norm, self.q_norm_moe_gen, self.k_norm_moe_gen,
            )
        ):
            ordinary_idx = route_indices.ordinary
            pos32 = self._positions_int32(positions, projected.device)
            has_ord = int(ordinary_idx.numel()) > 0
            ord_qkv = projected.index_select(0, ordinary_idx) if has_ord else None
            self._apply_fused_qk_norm_rope(projected, self.q_norm_moe_gen, self.k_norm_moe_gen, pos32)
            if has_ord:
                self._apply_fused_qk_norm_rope(
                    ord_qkv, self.q_norm, self.k_norm, pos32.index_select(0, ordinary_idx),
                )
                projected.index_copy_(0, ordinary_idx, ord_qkv)
            q, k, v = projected.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        else:
            q, k, v = projected.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = _route_norm(q, self.q_norm, self.q_norm_moe_gen, route_mask, route_indices, self.head_dim)
            k = _route_norm(k, self.k_norm, self.k_norm_moe_gen, route_mask, route_indices, self.head_dim)
            q, k = self.rotary_emb(positions, q, k)
        value = self.attn(q, k, v, forward_batch)
        return self._route_projection(value, self.o_proj, self.o_proj_moe_gen, route_mask, route_indices)

    def forward(
        self, positions, hidden_states, forward_batch, route_mask,
        route_indices=None,
        ordinary_only: bool = False,
    ):
        if self.und_only or ordinary_only:
            ordinary, _ = self.qkv_proj(hidden_states)
            if self.use_fused_qk_norm_rope and self._can_apply_fused_qk_norm_rope(
                ordinary, positions, self.q_norm, self.k_norm,
            ):
                pos32 = self._positions_int32(positions, ordinary.device)
                self._apply_fused_qk_norm_rope(ordinary, self.q_norm, self.k_norm, pos32)
                q, k, v = ordinary.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            else:
                q, k, v = ordinary.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
                q = self._norm(q, self.q_norm, self.num_heads, self.head_dim)
                k = self._norm(k, self.k_norm, self.num_kv_heads, self.head_dim)
                q, k = self.rotary_emb(positions, q, k)
            value = self.attn(q, k, v, forward_batch)
            return self.o_proj(value)[0]
        if self.sparse_route_attention and not self.edge_und_k_norm_for_gen:
            return self._forward_sparse_routes(
                positions, hidden_states, forward_batch, route_mask, route_indices,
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
        self.route_capture_row_independent = quant_config is None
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
        ordinary_only: bool = False,
    ):
        if (self.und_only or ordinary_only) and post_residual_addition is None:
            if residual is None:
                residual = hidden_states
                normed = self.input_layernorm(hidden_states)
            else:
                normed, residual = self.input_layernorm(hidden_states, residual)
            attention = self.self_attn(
                positions,
                normed,
                forward_batch,
                route_mask,
                ordinary_only=True,
            )
            normed, residual = self.post_attention_layernorm(attention, residual)
            return self.mlp(normed), residual
        gen_heavy_fused_norm = (
            not (self.und_only or ordinary_only)
            and post_residual_addition is None
            and hidden_states is not residual
            and _use_gen_heavy_fast_path(
                hidden_states,
                route_indices,
                capture_row_independent=self.route_capture_row_independent,
            )
            and isinstance(self.input_layernorm, RMSNorm)
            and isinstance(self.input_layernorm_moe_gen, RMSNorm)
            and isinstance(self.post_attention_layernorm, RMSNorm)
            and isinstance(self.post_attention_layernorm_moe_gen, RMSNorm)
            and not _has_module_hooks(self.input_layernorm)
            and not _has_module_hooks(self.input_layernorm_moe_gen)
            and not _has_module_hooks(self.post_attention_layernorm)
            and not _has_module_hooks(self.post_attention_layernorm_moe_gen)
        )
        if gen_heavy_fused_norm:
            ordinary_idx = route_indices.ordinary
            if residual is None:
                normed = _gen_heavy_norm(
                    hidden_states,
                    self.input_layernorm,
                    self.input_layernorm_moe_gen,
                    ordinary_idx,
                )
            else:
                normed, residual = _gen_heavy_add_norm(
                    hidden_states,
                    residual,
                    self.input_layernorm,
                    self.input_layernorm_moe_gen,
                    ordinary_idx,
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
            if residual is None:
                # Layer 0 keeps caller-supplied hidden_states unmodified.
                residual = hidden_states + attention
                normed = _gen_heavy_norm(
                    residual,
                    self.post_attention_layernorm,
                    self.post_attention_layernorm_moe_gen,
                    ordinary_idx,
                )
            else:
                normed, residual = _gen_heavy_add_norm(
                    attention,
                    residual,
                    self.post_attention_layernorm,
                    self.post_attention_layernorm_moe_gen,
                    ordinary_idx,
                )
        else:
            base = hidden_states if residual is None else residual + hidden_states
            if post_residual_addition is not None:
                base = base + post_residual_addition
            if self.und_only or ordinary_only:
                attention = self.self_attn(
                    positions,
                    self.input_layernorm(base),
                    forward_batch,
                    route_mask,
                    ordinary_only=True,
                )
                residual = base + attention
                return self.mlp(self.post_attention_layernorm(residual)), residual
            normed = _route_norm(
                base, self.input_layernorm, self.input_layernorm_moe_gen, route_mask, route_indices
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
            normed = _route_norm(
                residual, self.post_attention_layernorm, self.post_attention_layernorm_moe_gen,
                route_mask, route_indices,
            )
        if self.sparse_route_mlp:
            if (
                _use_gen_heavy_fast_path(
                    normed,
                    route_indices,
                    capture_row_independent=self.route_capture_row_independent,
                )
                and not _has_module_hooks(self.mlp)
                and not _has_module_hooks(self.mlp_moe_gen)
            ):
                mlp = self.mlp_moe_gen(normed)
                ordinary_idx = route_indices.ordinary
                mlp.index_copy_(
                    0,
                    ordinary_idx,
                    self.mlp(normed.index_select(0, ordinary_idx)),
                )
            else:
                mlp = route_module_select(
                    route_mask,
                    self.mlp,
                    self.mlp_moe_gen,
                    normed,
                    route_indices=route_indices,
                    capture_row_independent=self.route_capture_row_independent,
                )
        else:
            mlp = route_select(
                route_mask, self.mlp(normed), self.mlp_moe_gen(normed)
            )
        return mlp, residual


class DualRouteModel(nn.Module):
    """Embedding + decoder stack; the outer model supplies ``route_mask``."""

    def __init__(self, config, quant_config=None, prefix="", *, execution_cache=None):
        super().__init__()
        self.config = config
        self.pp_group = get_parallel().pp_group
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
        self.execution_cache = execution_cache

    def forward(
        self, input_ids, positions, forward_batch, route_mask,
        input_embeds=None, input_deepstack_embeds=None,
        ordinary_only: bool = False,
        route_indices: _RouteRowPartition | None = None,
    ):
        hidden = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        residual = None
        cache_invocation = (self.execution_cache.begin(
            forward_batch, layer_count=self.end_layer - self.start_layer
        ) if self.execution_cache is not None else None)
        cache_probe = None
        cache_skipped = False
        if not (self.und_only or ordinary_only) and (
            self.sparse_route_mlp or self.sparse_route_attention
        ):
            if not (
                isinstance(route_indices, _RouteRowPartition)
                and route_indices.row_count == int(hidden.shape[0])
                and route_indices.ordinary.device == hidden.device
                and route_indices.generation.device == hidden.device
                and not is_current_stream_capturing(hidden.device)
            ):
                flat_route = route_mask.reshape(-1).bool()
                route_indices = _RouteRowPartition.from_mask(flat_route)
        else:
            route_indices = None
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
                ordinary_only=ordinary_only,
            )
            relative_index = index - self.start_layer + 1
            if (
                cache_invocation is not None
                and relative_index == cache_invocation.state.front_block_count
            ):
                cache_probe = hidden if residual is None else hidden + residual
                if self.execution_cache.decision(
                    cache_invocation, cache_probe, forward_batch=forward_batch
                ):
                    hidden = cache_invocation.state.reuse(cache_probe)
                    residual = None
                    cache_skipped = True
                    break
        if (
            not (self.und_only or ordinary_only)
            and residual is not None
            and hidden is not residual
            and _use_gen_heavy_fast_path(hidden, route_indices)
            and isinstance(self.norm, RMSNorm)
            and isinstance(self.norm_moe_gen, RMSNorm)
            and not _has_module_hooks(self.norm)
            and not _has_module_hooks(self.norm_moe_gen)
        ):
            normed, hidden = _gen_heavy_add_norm(
                hidden, residual, self.norm, self.norm_moe_gen, route_indices.ordinary
            )
            if cache_invocation is not None:
                if not cache_skipped:
                    assert cache_probe is not None
                    cache_invocation.state.publish(cache_probe, hidden)
                    self.execution_cache.enforce_budget(
                        cache_invocation, forward_batch
                    )
                self.execution_cache.finish(cache_invocation)
            return normed
        hidden = hidden if residual is None else hidden + residual
        if cache_invocation is not None:
            if not cache_skipped:
                assert cache_probe is not None
                cache_invocation.state.publish(cache_probe, hidden)
                self.execution_cache.enforce_budget(
                    cache_invocation, forward_batch
                )
            self.execution_cache.finish(cache_invocation)
        if self.und_only or ordinary_only:
            return self.norm(hidden)
        return _route_norm(
            hidden,
            self.norm,
            self.norm_moe_gen,
            route_mask,
            route_indices,
        )
