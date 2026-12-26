"""Generic online blockwise [128, 128] FP8 quantization plugin for SGLang.

Allows any BF16/FP16 checkpoint served through OmniFlow's SGLang backend to run
blockwise [128, 128] FP8 GEMMs (including Hopper DeepGEMM linear & MoE kernels)
without offline checkpoint conversion and without per-tensor quantization
degradation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn import Module
from torch.nn.parameter import Parameter

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    Fp8LinearMethod,
    Fp8MoEMethod,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.quantization.utils import is_layer_skipped

_DEFAULT_BLOCK_SIZE = [128, 128]


def _use_ue8m0_scales() -> bool:
    try:
        from sglang.srt.layers import deep_gemm_wrapper

        return bool(getattr(deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", False))
    except Exception:
        return False


def _ceil_to_ue8m0(scale: torch.Tensor) -> torch.Tensor:
    bits = scale.abs().float().view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exp = (exp + (mantissa != 0).to(torch.int32)).clamp(1, 254)
    return (exp << 23).view(torch.float32)


def quantize_2d_block_fp8(
    weight: torch.Tensor,
    block_n: int = 128,
    block_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D ``[N, K]`` weight into ``[block_n, block_k]`` E4M3 blocks."""
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows % block_n != 0 or cols % block_k != 0:
        raise ValueError(
            f"blockwise FP8 requires shape divisible by ({block_n}, {block_k}), "
            f"got ({rows}, {cols})"
        )
    blocks_n = rows // block_n
    blocks_k = cols // block_k
    view = weight.view(blocks_n, block_n, blocks_k, block_k)
    amax = view.abs().float().amax(dim=(1, 3), keepdim=True).clamp(min=1e-6)
    scale_inv = amax / 448.0
    if _use_ue8m0_scales():
        scale_inv = _ceil_to_ue8m0(scale_inv)
    quantized = (
        (view.float() / scale_inv)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(rows, cols)
        .contiguous()
    )
    return quantized, scale_inv.view(blocks_n, blocks_k).contiguous()


def quantize_3d_block_fp8(
    weight: torch.Tensor,
    block_n: int = 128,
    block_k: int = 128,
    *,
    expert_chunk: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 3D ``[E, N, K]`` MoE weight into ``[block_n, block_k]`` E4M3 blocks."""
    num_experts, rows, cols = (
        int(weight.shape[0]),
        int(weight.shape[1]),
        int(weight.shape[2]),
    )
    if rows % block_n != 0 or cols % block_k != 0:
        raise ValueError(
            f"blockwise FP8 MoE requires shape divisible by ({block_n}, {block_k}), "
            f"got ({num_experts}, {rows}, {cols})"
        )
    blocks_n = rows // block_n
    blocks_k = cols // block_k
    out_q = torch.empty(
        (num_experts, rows, cols), dtype=torch.float8_e4m3fn, device=weight.device
    )
    out_s = torch.empty(
        (num_experts, blocks_n, blocks_k), dtype=torch.float32, device=weight.device
    )
    use_ue8m0 = _use_ue8m0_scales()
    for start in range(0, num_experts, expert_chunk):
        end = min(start + expert_chunk, num_experts)
        chunk = weight[start:end].view(end - start, blocks_n, block_n, blocks_k, block_k)
        amax = chunk.abs().float().amax(dim=(2, 4), keepdim=True).clamp(min=1e-6)
        scale_inv = amax / 448.0
        if use_ue8m0:
            scale_inv = _ceil_to_ue8m0(scale_inv)
        out_q[start:end] = (
            (chunk.float() / scale_inv)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(end - start, rows, cols)
        )
        out_s[start:end] = scale_inv.view(end - start, blocks_n, blocks_k)
    return out_q, out_s


class OnlineBlockFp8LinearMethod(Fp8LinearMethod):
    """Load BF16/FP16 linear weights and quantize online to [128, 128] block FP8."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        skip_block_quant_check: bool = False,
        **extra_weight_attrs,
    ):
        block_n, block_k = self.weight_block_size
        out_part = sum(output_partition_sizes)
        in_aligned = input_size_per_partition % block_k == 0
        layer._online_block_eligible = in_aligned and out_part >= block_n
        layer._online_keep_bf16 = False
        layer._online_unpadded_out = (
            out_part if (layer._online_block_eligible and out_part % block_n != 0) else 0
        )
        Fp8LinearMethod.create_fp8_weight_(
            layer,
            block_quant=self.block_quant,
            quant_config=self.quant_config,
            use_mxfp8=self.use_mxfp8,
            output_size_per_partition=out_part,
            input_size_per_partition=input_size_per_partition,
            output_partition_sizes=output_partition_sizes,
            weight_loader=extra_weight_attrs.get("weight_loader"),
            skip_block_quant_check=True,
            input_size=input_size,
            output_size=output_size,
            is_checkpoint_fp8_serialized=False,
            params_dtype=params_dtype,
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if not getattr(layer, "_online_block_eligible", False):
            layer._online_keep_bf16 = True
            return
        block_n, block_k = self.weight_block_size
        weight = layer.weight.data
        unpadded_out = int(getattr(layer, "_online_unpadded_out", 0))
        if unpadded_out > 0:
            padded_out = ((unpadded_out + block_n - 1) // block_n) * block_n
            pad_rows = padded_out - int(weight.shape[0])
            if pad_rows > 0:
                zeros = torch.zeros(
                    (pad_rows, weight.shape[1]),
                    dtype=weight.dtype,
                    device=weight.device,
                )
                weight = torch.cat((weight, zeros), dim=0).contiguous()
        w_fp8, scale_inv = quantize_2d_block_fp8(weight, block_n, block_k)
        layer.weight = Parameter(w_fp8, requires_grad=False)
        layer.register_parameter(
            "weight_scale_inv", Parameter(scale_inv, requires_grad=False)
        )
        layer.register_parameter("input_scale", None)
        self.process_weights_after_loading_block_quant(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(layer, "_online_keep_bf16", False):
            return F.linear(x, layer.weight, bias)
        unpadded_out = int(getattr(layer, "_online_unpadded_out", 0))
        if unpadded_out > 0:
            out = super().apply(layer, x, None)[..., :unpadded_out].contiguous()
            if bias is not None:
                out = out + bias
            return out
        return super().apply(layer, x, bias)


class OnlineBlockFp8MoEMethod(Fp8MoEMethod):
    """Load BF16/FP16 MoE weights and quantize online to [128, 128] block FP8."""

    def process_weights_after_loading(self, layer: Module) -> None:
        block_n, block_k = self.weight_block_size
        w2_block_n, w2_block_k = self.w2_weight_block_size or self.weight_block_size
        w13_q, w13_s = quantize_3d_block_fp8(layer.w13_weight.data, block_n, block_k)
        w2_q, w2_s = quantize_3d_block_fp8(layer.w2_weight.data, w2_block_n, w2_block_k)
        layer.w13_weight = Parameter(w13_q, requires_grad=False)
        layer.w13_weight_scale_inv = Parameter(w13_s, requires_grad=False)
        layer.w2_weight = Parameter(w2_q, requires_grad=False)
        layer.w2_weight_scale_inv = Parameter(w2_s, requires_grad=False)
        self.process_weights_after_loading_block_quant(layer)


class OnlineBlockFp8Config(Fp8Config):
    """Online blockwise [128, 128] FP8 quantization config for BF16/FP16 checkpoints."""

    def __init__(
        self,
        ignored_layers: Optional[List[str]] = None,
        weight_block_size: Optional[List[int]] = None,
        packed_modules_mapping: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        super().__init__(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            ignored_layers=ignored_layers,
            weight_block_size=list(weight_block_size or _DEFAULT_BLOCK_SIZE),
            packed_modules_mapping=packed_modules_mapping,
        )
        self.is_checkpoint_fp8_serialized = False

    @classmethod
    def get_name(cls) -> str:
        return "online_block_fp8"

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "OnlineBlockFp8Config":
        ignored_layers = cls.get_from_keys_or(
            config, ["ignored_layers", "modules_to_not_convert"], None
        )
        weight_block_size = cls.get_from_keys_or(
            config, ["weight_block_size"], _DEFAULT_BLOCK_SIZE
        )
        packed_modules_mapping = (
            cls.get_from_keys_or(config, ["packed_modules_mapping"], {}) or {}
        )
        return cls(
            ignored_layers=ignored_layers,
            weight_block_size=weight_block_size,
            packed_modules_mapping=packed_modules_mapping,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
            ):
                return UnquantizedLinearMethod()
            return OnlineBlockFp8LinearMethod(self)
        if isinstance(layer, FusedMoE):
            if is_layer_skipped(
                prefix, self.ignored_layers, fused_mapping=self.packed_modules_mapping
            ):
                return super().get_quant_method(layer, prefix)
            return OnlineBlockFp8MoEMethod(self)
        return None


def register_online_block_fp8() -> None:
    """Idempotently register ``online_block_fp8`` into SGLang's quantization registry."""
    from sglang.srt.arg_groups import choices as sglang_choices
    from sglang.srt.layers import quantization as sglang_quant

    name = OnlineBlockFp8Config.get_name()
    sglang_quant.BASE_QUANTIZATION_METHODS[name] = OnlineBlockFp8Config
    sglang_quant.QUANTIZATION_METHODS[name] = OnlineBlockFp8Config
    if name not in sglang_choices.QUANTIZATION_CHOICES:
        sglang_choices.add_quantization_method_choices([name])


__all__ = (
    "OnlineBlockFp8Config",
    "OnlineBlockFp8LinearMethod",
    "OnlineBlockFp8MoEMethod",
    "quantize_2d_block_fp8",
    "quantize_3d_block_fp8",
    "register_online_block_fp8",
)
