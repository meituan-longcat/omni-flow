"""Generic local multi-GPU sequence-parallel ring attention and batch dispatch for encoders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
import torch.nn.functional as F

from .fused_ops import (
    BlockFp8LinearWeight,
    Fp8LinearWeight,
    block_fp8_linear,
    fp8_scaled_linear,
    fp8_scaled_linear_from_quantized,
    fused_add_rmsnorm_fp8_quant,
    fused_qknorm_rope,
    fused_rmsnorm_fp8_quant,
    fused_swiglu_rmsnorm,
    fused_swiglu_rmsnorm_fp8_quant,
    has_deep_gemm_fp8,
    has_fp8_scaled_mm,
    has_fused_triton_ops,
    merge_attention_lse,
    merge_attention_lse_fp8_quant,
    quant_qkv_fp8,
    quantize_linear_weight_block_fp8,
    quantize_linear_weight_fp8,
)


def resolve_local_parallel_devices(
    primary_device: torch.device | str,
    sequence_parallel_size: int,
) -> tuple[torch.device, ...]:
    """Resolve local accelerator devices owned by one single-process encoder actor."""
    size = int(sequence_parallel_size)
    if size < 1:
        raise ValueError(f"sequence_parallel_size must be >= 1, got {size}")
    primary = torch.device(primary_device)
    if size == 1:
        return (primary,)
    if primary.type != "cuda":
        raise ValueError(
            f"sequence_parallel_size={size} requires CUDA devices, got {primary}"
        )
    available = torch.cuda.device_count()
    if available < size:
        raise ValueError(
            f"sequence_parallel_size={size} exceeds visible CUDA devices ({available})"
        )
    primary_index = primary.index if primary.index is not None else torch.cuda.current_device()
    ordered = [torch.device(f"cuda:{primary_index}")]
    for idx in range(available):
        if idx != primary_index and len(ordered) < size:
            ordered.append(torch.device(f"cuda:{idx}"))
    return tuple(ordered)


def plan_work_balanced_partition(
    sequence_lengths: Sequence[int],
    num_devices: int,
) -> list[list[int]]:
    """Assign packed sequences to devices by descending quadratic attention cost."""
    buckets: list[list[int]] = [[] for _ in range(num_devices)]
    loads = [0 for _ in range(num_devices)]
    ranked = sorted(
        range(len(sequence_lengths)),
        key=lambda idx: int(sequence_lengths[idx]) ** 2,
        reverse=True,
    )
    for idx in ranked:
        target = min(range(num_devices), key=lambda bucket: loads[bucket])
        buckets[target].append(idx)
        loads[target] += int(sequence_lengths[idx]) ** 2
    for bucket in buckets:
        bucket.sort()
    return buckets


@dataclass
class _PackedLayerWeights:
    fc13_weight: torch.Tensor
    fc13_bias: torch.Tensor | None
    qkv_fp8: Fp8LinearWeight | None
    proj_fp8: Fp8LinearWeight | None
    fc13_fp8: Fp8LinearWeight | None
    fc2_fp8: Fp8LinearWeight | None
    qkv_block_fp8: BlockFp8LinearWeight | None = None
    proj_block_fp8: BlockFp8LinearWeight | None = None
    fc13_block_fp8: BlockFp8LinearWeight | None = None
    fc2_block_fp8: BlockFp8LinearWeight | None = None


class _RankWorkspace:
    """Reusable per-device scratch buffers grown on demand."""

    def __init__(
        self,
        device: torch.device,
        *,
        dtype: torch.dtype,
        num_heads: int,
        head_dim: int,
        hidden_size: int,
        mlp_mid_size: int,
        fp8_attn: bool,
        fp8_linear: bool,
        is_ring: bool,
    ) -> None:
        self.device = device
        self.dtype = dtype
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.mlp_mid_size = mlp_mid_size
        self.fp8_attn = fp8_attn
        self.fp8_linear = fp8_linear
        self.is_ring = is_ring
        self.capacity = 0
        self.buffers: dict[str, torch.Tensor] = {}

    def ensure(self, max_tokens: int) -> dict[str, torch.Tensor]:
        if max_tokens <= self.capacity and self.buffers:
            return self.buffers
        cap = max(int(max_tokens), 1)
        dev = self.device
        H, D, C, M = self.num_heads, self.head_dim, self.hidden_size, self.mlp_mid_size
        with torch.cuda.device(dev):
            bufs: dict[str, torch.Tensor] = {
                "q": torch.empty((cap, H, D), device=dev, dtype=self.dtype),
                "k": torch.empty((cap, H, D), device=dev, dtype=self.dtype),
                "v": torch.empty((cap, H, D), device=dev, dtype=self.dtype),
                "gated": torch.empty((cap, M), device=dev, dtype=self.dtype),
            }
            if self.is_ring:
                bufs["ao"] = torch.empty((cap, H, D), device=dev, dtype=self.dtype)
                if self.fp8_attn:
                    bufs["kv8_send"] = torch.empty((2, cap, H, D), device=dev, dtype=torch.float8_e4m3fn)
                    bufs["kv8_recv"] = torch.empty((2, cap, H, D), device=dev, dtype=torch.float8_e4m3fn)
                    bufs["scales_recv"] = torch.empty((3 * H,), device=dev, dtype=torch.float32)
                else:
                    bufs["kv_bf16_send"] = torch.empty((2, cap, H, D), device=dev, dtype=self.dtype)
                    bufs["kv_bf16_recv"] = torch.empty((2, cap, H, D), device=dev, dtype=self.dtype)
            if self.fp8_attn:
                bufs["q8"] = torch.empty((cap, H, D), device=dev, dtype=torch.float8_e4m3fn)
                bufs["k8"] = torch.empty((cap, H, D), device=dev, dtype=torch.float8_e4m3fn)
                bufs["v8"] = torch.empty((cap, H, D), device=dev, dtype=torch.float8_e4m3fn)
                bufs["amax"] = torch.empty((cap, 3 * H), device=dev, dtype=torch.float32)
            if self.fp8_linear:
                bufs["x8_c"] = torch.empty((cap, C), device=dev, dtype=torch.float8_e4m3fn)
                bufs["x8_m"] = torch.empty((cap, M), device=dev, dtype=torch.float8_e4m3fn)
                bufs["sx"] = torch.empty((cap, 1), device=dev, dtype=torch.float32)
        self.capacity = cap
        self.buffers = bufs
        return bufs


def _import_fa3():
    try:
        from sgl_fa3 import flash_attn_varlen_func
    except ImportError:
        from sgl_kernel.flash_attn import flash_attn_varlen_func
    return flash_attn_varlen_func


class PackedTransformerMultiGpuExecutor:
    """Fused 1-GPU and 2-GPU NVLink P2P ring-attention executor for packed vision towers.

    Operates on any sequence of transformer layers exposing ``norm1``, ``norm2``,
    ``attn.{qkv, proj, q_norm, k_norm}``, and ``mlp.{fc1, fc3, fc2, norm}``.
    """

    def __init__(
        self,
        layer_replicas: Sequence[Sequence[Any]],
        devices: Sequence[torch.device],
        *,
        dtype: torch.dtype,
        num_heads: int,
        head_dim: int,
        hidden_size: int,
        mlp_mid_size: int,
        attention_backend: str = "fa3",
        linear_precision: str = "bf16",
        min_ring_tokens: int = 2048,
    ) -> None:
        if not devices or len(layer_replicas) != len(devices):
            raise ValueError("layer_replicas and devices must have matching non-empty length")
        if len(devices) not in (1, 2):
            raise ValueError(
                f"PackedTransformerMultiGpuExecutor currently supports 1 or 2 local GPUs, got {len(devices)}"
            )
        if not has_fused_triton_ops():
            raise RuntimeError("fused Triton ops require CUDA and Triton")
        attn_name = str(attention_backend).strip().lower()
        if attn_name not in ("fa3", "fa3_fp8"):
            raise ValueError(f"unsupported fast attention backend: {attention_backend!r}")
        lin_prec = str(linear_precision).strip().lower()
        if lin_prec not in ("bf16", "fp8", "block_fp8"):
            raise ValueError(f"unsupported linear_precision: {linear_precision!r}")
        if lin_prec == "fp8" and not has_fp8_scaled_mm():
            raise RuntimeError("linear_precision='fp8' requires sgl_kernel.fp8_scaled_mm")
        if lin_prec == "block_fp8" and not has_deep_gemm_fp8():
            raise RuntimeError("linear_precision='block_fp8' requires DeepGEMM FP8 support")
        if lin_prec == "block_fp8" and len(devices) > 1:
            raise ValueError(
                "linear_precision='block_fp8' (DeepGEMM) requires single-GPU per process; "
                "use linear_precision='fp8' or 'bf16' with sequence_parallel_size>1"
            )

        self.layer_replicas = [list(layers) for layers in layer_replicas]
        self.devices = tuple(torch.device(dev) for dev in devices)
        self.dtype = dtype
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.mlp_mid_size = int(mlp_mid_size)
        self.fp8_attn = attn_name == "fa3_fp8"
        self.fp8_linear = lin_prec == "fp8"
        self.block_fp8_linear = lin_prec == "block_fp8"
        self.min_ring_tokens = int(min_ring_tokens)
        self._fa3 = _import_fa3()

        self.comp_streams = [torch.cuda.Stream(device=dev) for dev in self.devices]
        self.comm_streams = (
            [torch.cuda.Stream(device=dev) for dev in self.devices]
            if len(self.devices) == 2
            else []
        )
        self._ev_kv_ready = (
            [torch.cuda.Event() for _ in self.devices] if len(self.devices) == 2 else []
        )
        self._ev_p2p_done_slots = (
            [[torch.cuda.Event() for _ in self.devices] for _ in range(2)]
            if len(self.devices) == 2
            else []
        )
        self._ev_recv_consumed = (
            [torch.cuda.Event() for _ in self.devices] if len(self.devices) == 2 else []
        )
        self.workspaces = [
            _RankWorkspace(
                dev,
                dtype=dtype,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                hidden_size=self.hidden_size,
                mlp_mid_size=self.mlp_mid_size,
                fp8_attn=self.fp8_attn,
                fp8_linear=self.fp8_linear,
                is_ring=len(self.devices) == 2,
            )
            for dev in self.devices
        ]
        self.packed_weights: list[list[_PackedLayerWeights]] = []
        self.refresh_weights()

    def refresh_weights(self) -> None:
        """Pre-pack fused fc13 weights and optional per-channel FP8 weights."""
        packed_all: list[list[_PackedLayerWeights]] = []
        for rank, dev in enumerate(self.devices):
            rank_weights: list[_PackedLayerWeights] = []
            with torch.cuda.device(dev):
                for layer in self.layer_replicas[rank]:
                    fc1_w = layer.mlp.fc1.weight.detach()
                    fc3_w = layer.mlp.fc3.weight.detach()
                    fc13_w = torch.cat((fc1_w, fc3_w), dim=0).contiguous()
                    if layer.mlp.fc1.bias is not None and layer.mlp.fc3.bias is not None:
                        fc13_b = torch.cat(
                            (layer.mlp.fc1.bias.detach(), layer.mlp.fc3.bias.detach()), dim=0
                        ).contiguous()
                    else:
                        fc13_b = None
                    if self.fp8_linear:
                        qkv_fp8 = quantize_linear_weight_fp8(
                            layer.attn.qkv.weight.detach(),
                            layer.attn.qkv.bias.detach() if layer.attn.qkv.bias is not None else None,
                        )
                        proj_fp8 = quantize_linear_weight_fp8(
                            layer.attn.proj.weight.detach(),
                            layer.attn.proj.bias.detach() if layer.attn.proj.bias is not None else None,
                        )
                        fc13_fp8 = quantize_linear_weight_fp8(fc13_w, fc13_b)
                        fc2_fp8 = quantize_linear_weight_fp8(
                            layer.mlp.fc2.weight.detach(),
                            layer.mlp.fc2.bias.detach() if layer.mlp.fc2.bias is not None else None,
                        )
                    else:
                        qkv_fp8 = proj_fp8 = fc13_fp8 = fc2_fp8 = None
                    if self.block_fp8_linear:
                        qkv_block_fp8 = quantize_linear_weight_block_fp8(
                            layer.attn.qkv.weight.detach(),
                            layer.attn.qkv.bias.detach() if layer.attn.qkv.bias is not None else None,
                        )
                        proj_block_fp8 = quantize_linear_weight_block_fp8(
                            layer.attn.proj.weight.detach(),
                            layer.attn.proj.bias.detach() if layer.attn.proj.bias is not None else None,
                        )
                        fc13_block_fp8 = quantize_linear_weight_block_fp8(fc13_w, fc13_b)
                        fc2_block_fp8 = quantize_linear_weight_block_fp8(
                            layer.mlp.fc2.weight.detach(),
                            layer.mlp.fc2.bias.detach() if layer.mlp.fc2.bias is not None else None,
                        )
                    else:
                        qkv_block_fp8 = proj_block_fp8 = fc13_block_fp8 = fc2_block_fp8 = None
                    rank_weights.append(
                        _PackedLayerWeights(
                            fc13_weight=fc13_w,
                            fc13_bias=fc13_b,
                            qkv_fp8=qkv_fp8,
                            proj_fp8=proj_fp8,
                            fc13_fp8=fc13_fp8,
                            fc2_fp8=fc2_fp8,
                            qkv_block_fp8=qkv_block_fp8,
                            proj_block_fp8=proj_block_fp8,
                            fc13_block_fp8=fc13_block_fp8,
                            fc2_block_fp8=fc2_block_fp8,
                        )
                    )
            packed_all.append(rank_weights)
        self.packed_weights = packed_all

    def _run_single_rank_layers(
        self,
        rank: int,
        hidden_states: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        """Run all transformer layers for packed sequences on one local GPU."""
        num_tokens = int(hidden_states.shape[0])
        bufs = self.workspaces[rank].ensure(num_tokens)
        H, D, M = self.num_heads, self.head_dim, self.mlp_mid_size
        q = bufs["q"][:num_tokens]
        k = bufs["k"][:num_tokens]
        v = bufs["v"][:num_tokens]
        gated = bufs["gated"][:num_tokens]
        amax = bufs["amax"][:num_tokens] if self.fp8_attn else None
        q8 = bufs["q8"][:num_tokens] if self.fp8_attn else None
        k8 = bufs["k8"][:num_tokens] if self.fp8_attn else None
        v8 = bufs["v8"][:num_tokens] if self.fp8_attn else None
        x8_c = bufs["x8_c"][:num_tokens] if self.fp8_linear else None
        x8_m = bufs["x8_m"][:num_tokens] if self.fp8_linear else None
        sx = bufs["sx"][:num_tokens] if self.fp8_linear else None

        layers = self.layer_replicas[rank]
        weights = self.packed_weights[rank]
        for layer, lw in zip(layers, weights):
            if self.fp8_linear and lw.qkv_fp8 is not None:
                fused_rmsnorm_fp8_quant(
                    hidden_states, layer.norm1.weight, layer.norm1.eps, x8_c, sx
                )
                qkv = fp8_scaled_linear_from_quantized(x8_c, sx, lw.qkv_fp8, self.dtype)
            elif self.block_fp8_linear and lw.qkv_block_fp8 is not None:
                qkv = block_fp8_linear(layer.norm1(hidden_states), lw.qkv_block_fp8)
            else:
                qkv = layer.attn.qkv(layer.norm1(hidden_states))

            q_w = layer.attn.q_norm.weight if layer.attn.q_norm is not None else None
            k_w = layer.attn.k_norm.weight if layer.attn.k_norm is not None else None
            qk_eps = layer.attn.q_norm.eps if layer.attn.q_norm is not None else 1e-6
            fused_qknorm_rope(
                qkv,
                q_w,
                k_w,
                cos_half,
                sin_half,
                q,
                k,
                v,
                eps=qk_eps,
                num_heads=H,
                head_dim=D,
                amax_out=amax,
            )
            if self.fp8_attn:
                scales = (amax.amax(dim=0).clamp(min=1e-6) / 448.0).contiguous()
                quant_qkv_fp8(q, k, v, scales, q8, k8, v8, num_heads=H, head_dim=D)
                batch_size = max(int(cu_seqlens.numel()) - 1, 1)
                attn_out = self._fa3(
                    q8,
                    k8,
                    v8,
                    cu_seqlens,
                    cu_seqlens,
                    max_seqlen,
                    max_seqlen,
                    causal=False,
                    q_descale=scales[:H].view(1, H).expand(batch_size, H).contiguous(),
                    k_descale=scales[H : 2 * H].view(1, H).expand(batch_size, H).contiguous(),
                    v_descale=scales[2 * H :].view(1, H).expand(batch_size, H).contiguous(),
                ).to(dtype=self.dtype)
            else:
                attn_out = self._fa3(
                    q,
                    k,
                    v,
                    cu_seqlens,
                    cu_seqlens,
                    max_seqlen,
                    max_seqlen,
                    causal=False,
                )
            ao_flat = attn_out.reshape(num_tokens, H * D)
            if self.fp8_linear and lw.proj_fp8 is not None:
                hidden_states = hidden_states + fp8_scaled_linear(ao_flat, lw.proj_fp8)
            elif self.block_fp8_linear and lw.proj_block_fp8 is not None:
                hidden_states = hidden_states + block_fp8_linear(ao_flat, lw.proj_block_fp8)
            else:
                hidden_states = hidden_states + layer.attn.proj(ao_flat)

            if self.fp8_linear and lw.fc13_fp8 is not None:
                fused_rmsnorm_fp8_quant(
                    hidden_states, layer.norm2.weight, layer.norm2.eps, x8_c, sx
                )
                g13 = fp8_scaled_linear_from_quantized(x8_c, sx, lw.fc13_fp8, self.dtype)
            elif self.block_fp8_linear and lw.fc13_block_fp8 is not None:
                g13 = block_fp8_linear(layer.norm2(hidden_states), lw.fc13_block_fp8)
            else:
                g13 = F.linear(layer.norm2(hidden_states), lw.fc13_weight, lw.fc13_bias)

            if self.fp8_linear and lw.fc2_fp8 is not None:
                fused_swiglu_rmsnorm_fp8_quant(
                    g13,
                    layer.mlp.norm.weight,
                    x8_m,
                    sx,
                    eps=layer.mlp.norm.eps,
                    mid_dim=M,
                )
                hidden_states = hidden_states + fp8_scaled_linear_from_quantized(
                    x8_m, sx, lw.fc2_fp8, self.dtype
                )
            else:
                fused_swiglu_rmsnorm(
                    g13,
                    layer.mlp.norm.weight,
                    gated,
                    eps=layer.mlp.norm.eps,
                    mid_dim=M,
                )
                if self.block_fp8_linear and lw.fc2_block_fp8 is not None:
                    hidden_states = hidden_states + block_fp8_linear(gated, lw.fc2_block_fp8)
                else:
                    hidden_states = hidden_states + layer.mlp.fc2(gated)
        return hidden_states

    def forward_single_device(
        self,
        hidden_states: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        with torch.cuda.device(self.devices[0]):
            return self._run_single_rank_layers(
                0, hidden_states, cos_half, sin_half, cu_seqlens, max_seqlen
            )

    def forward_ring_2gpu(
        self,
        hs_pair: list[torch.Tensor],
        cos_pair: list[torch.Tensor],
        sin_pair: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Run one sequence sharded across 2 local GPUs with overlapped NVLink P2P ring attention."""
        if len(self.devices) != 2:
            raise RuntimeError("forward_ring_2gpu requires exactly 2 local devices")
        n_lens = [int(hs_pair[0].shape[0]), int(hs_pair[1].shape[0])]
        max_n = max(n_lens)
        bufs_list = [self.workspaces[r].ensure(max_n) for r in range(2)]
        H, D, M = self.num_heads, self.head_dim, self.mlp_mid_size

        cu_local = []
        cu_remote = []
        for r, dev in enumerate(self.devices):
            peer = 1 - r
            with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[r]):
                cu_local.append(torch.tensor([0, n_lens[r]], device=dev, dtype=torch.int32))
                cu_remote.append(torch.tensor([0, n_lens[peer]], device=dev, dtype=torch.int32))

        hs = [hs_pair[0], hs_pair[1]]
        num_layers = len(self.layer_replicas[0])
        has_prev = False
        ev_kv_ready = self._ev_kv_ready
        ev_recv_consumed = self._ev_recv_consumed

        if self.fp8_linear:
            for r, dev in enumerate(self.devices):
                n_r = n_lens[r]
                layer0 = self.layer_replicas[r][0]
                lw0 = self.packed_weights[r][0]
                if lw0.qkv_fp8 is not None:
                    with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[r]):
                        b = bufs_list[r]
                        fused_rmsnorm_fp8_quant(
                            hs[r], layer0.norm1.weight, layer0.norm1.eps, b["x8_c"][:n_r], b["sx"][:n_r]
                        )

        for idx in range(num_layers):
            ev_p2p_done = self._ev_p2p_done_slots[idx & 1]
            ev_p2p_done_prev = self._ev_p2p_done_slots[(idx - 1) & 1]
            scales: list[torch.Tensor | None] = [None, None]
            res0: list[Any] = [None, None]

            # Phase 1: Norm1 + QKV + QK-Norm/RoPE (+ optional FP8 quant)
            for r, dev in enumerate(self.devices):
                peer = 1 - r
                n_r = n_lens[r]
                with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[r]):
                    # Ensure peer finished reading our kv_send from the previous layer before overwriting.
                    if has_prev:
                        self.comp_streams[r].wait_event(ev_p2p_done_prev[peer])
                    layer = self.layer_replicas[r][idx]
                    lw = self.packed_weights[r][idx]
                    b = bufs_list[r]
                    if self.fp8_linear and lw.qkv_fp8 is not None:
                        x8_c = b["x8_c"][:n_r]
                        sx = b["sx"][:n_r]
                        qkv = fp8_scaled_linear_from_quantized(x8_c, sx, lw.qkv_fp8, self.dtype)
                    elif self.block_fp8_linear and lw.qkv_block_fp8 is not None:
                        qkv = block_fp8_linear(layer.norm1(hs[r]), lw.qkv_block_fp8)
                    else:
                        qkv = layer.attn.qkv(layer.norm1(hs[r]))

                    q_w = layer.attn.q_norm.weight if layer.attn.q_norm is not None else None
                    k_w = layer.attn.k_norm.weight if layer.attn.k_norm is not None else None
                    qk_eps = layer.attn.q_norm.eps if layer.attn.q_norm is not None else 1e-6
                    q_buf = b["q"][:n_r]
                    if self.fp8_attn:
                        k_buf = b["k"][:n_r]
                        v_buf = b["v"][:n_r]
                        amax_buf = b["amax"][:n_r]
                        fused_qknorm_rope(
                            qkv,
                            q_w,
                            k_w,
                            cos_pair[r],
                            sin_pair[r],
                            q_buf,
                            k_buf,
                            v_buf,
                            eps=qk_eps,
                            num_heads=H,
                            head_dim=D,
                            amax_out=amax_buf,
                        )
                        scales[r] = (amax_buf.amax(dim=0).clamp(min=1e-6) / 448.0).contiguous()
                        quant_qkv_fp8(
                            q_buf,
                            k_buf,
                            v_buf,
                            scales[r],
                            b["q8"][:n_r],
                            b["kv8_send"][0, :n_r],
                            b["kv8_send"][1, :n_r],
                            num_heads=H,
                            head_dim=D,
                        )
                    else:
                        fused_qknorm_rope(
                            qkv,
                            q_w,
                            k_w,
                            cos_pair[r],
                            sin_pair[r],
                            q_buf,
                            b["kv_bf16_send"][0, :n_r],
                            b["kv_bf16_send"][1, :n_r],
                            eps=qk_eps,
                            num_heads=H,
                            head_dim=D,
                            amax_out=None,
                        )
                    ev_kv_ready[r].record(self.comp_streams[r])

            # Phase 2: Async NVLink P2P KV exchange overlapped with local FA3
            for r, dev in enumerate(self.devices):
                peer = 1 - r
                n_r = n_lens[r]
                n_p = n_lens[peer]
                with torch.cuda.device(dev), torch.cuda.stream(self.comm_streams[r]):
                    if has_prev:
                        self.comm_streams[r].wait_event(ev_recv_consumed[r])
                    self.comm_streams[r].wait_event(ev_kv_ready[peer])
                    if self.fp8_attn:
                        bufs_list[r]["kv8_recv"][0, :n_p].copy_(
                            bufs_list[peer]["kv8_send"][0, :n_p], non_blocking=True
                        )
                        bufs_list[r]["kv8_recv"][1, :n_p].copy_(
                            bufs_list[peer]["kv8_send"][1, :n_p], non_blocking=True
                        )
                        bufs_list[r]["scales_recv"].copy_(scales[peer], non_blocking=True)
                    else:
                        bufs_list[r]["kv_bf16_recv"][0, :n_p].copy_(
                            bufs_list[peer]["kv_bf16_send"][0, :n_p], non_blocking=True
                        )
                        bufs_list[r]["kv_bf16_recv"][1, :n_p].copy_(
                            bufs_list[peer]["kv_bf16_send"][1, :n_p], non_blocking=True
                        )
                    ev_p2p_done[r].record(self.comm_streams[r])

                with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[r]):
                    b = bufs_list[r]
                    if self.fp8_attn:
                        res0[r] = self._fa3(
                            b["q8"][:n_r],
                            b["kv8_send"][0, :n_r],
                            b["kv8_send"][1, :n_r],
                            cu_local[r],
                            cu_local[r],
                            n_r,
                            n_r,
                            causal=False,
                            return_softmax_lse=True,
                            q_descale=scales[r][:H].view(1, H),
                            k_descale=scales[r][H : 2 * H].view(1, H),
                            v_descale=scales[r][2 * H :].view(1, H),
                        )
                    else:
                        res0[r] = self._fa3(
                            b["q"][:n_r],
                            b["kv_bf16_send"][0, :n_r],
                            b["kv_bf16_send"][1, :n_r],
                            cu_local[r],
                            cu_local[r],
                            n_r,
                            n_r,
                            causal=False,
                            return_softmax_lse=True,
                        )

            # Phase 3: Remote FA3 + LSE merge + Proj + Norm2 + Fused SwiGLU-RMSNorm + FC2
            next_idx = idx + 1
            for r, dev in enumerate(self.devices):
                peer = 1 - r
                n_r = n_lens[r]
                n_p = n_lens[peer]
                with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[r]):
                    self.comp_streams[r].wait_event(ev_p2p_done[r])
                    b = bufs_list[r]
                    layer = self.layer_replicas[r][idx]
                    lw = self.packed_weights[r][idx]
                    if self.fp8_attn:
                        res1 = self._fa3(
                            b["q8"][:n_r],
                            b["kv8_recv"][0, :n_p],
                            b["kv8_recv"][1, :n_p],
                            cu_local[r],
                            cu_remote[r],
                            n_r,
                            n_p,
                            causal=False,
                            return_softmax_lse=True,
                            q_descale=scales[r][:H].view(1, H),
                            k_descale=b["scales_recv"][H : 2 * H].view(1, H),
                            v_descale=b["scales_recv"][2 * H :].view(1, H),
                        )
                    else:
                        res1 = self._fa3(
                            b["q"][:n_r],
                            b["kv_bf16_recv"][0, :n_p],
                            b["kv_bf16_recv"][1, :n_p],
                            cu_local[r],
                            cu_remote[r],
                            n_r,
                            n_p,
                            causal=False,
                            return_softmax_lse=True,
                        )
                    ev_recv_consumed[r].record(self.comp_streams[r])

                    if self.fp8_linear and lw.proj_fp8 is not None:
                        x8_c = b["x8_c"][:n_r]
                        sx = b["sx"][:n_r]
                        merge_attention_lse_fp8_quant(
                            res0[r][0], res0[r][1], res1[0], res1[1], x8_c, sx
                        )
                        attn_delta = fp8_scaled_linear_from_quantized(
                            x8_c, sx, lw.proj_fp8, self.dtype
                        )
                    else:
                        ao = b["ao"][:n_r]
                        merge_attention_lse(res0[r][0], res0[r][1], res1[0], res1[1], ao)
                        if self.block_fp8_linear and lw.proj_block_fp8 is not None:
                            attn_delta = block_fp8_linear(ao.reshape(n_r, H * D), lw.proj_block_fp8)
                        else:
                            attn_delta = layer.attn.proj(ao.reshape(n_r, H * D))

                    if self.fp8_linear and lw.fc13_fp8 is not None:
                        x8_c = b["x8_c"][:n_r]
                        sx = b["sx"][:n_r]
                        fused_add_rmsnorm_fp8_quant(
                            hs[r], attn_delta, layer.norm2.weight, layer.norm2.eps, x8_c, sx
                        )
                        g13 = fp8_scaled_linear_from_quantized(x8_c, sx, lw.fc13_fp8, self.dtype)
                    elif self.block_fp8_linear and lw.fc13_block_fp8 is not None:
                        hs[r] = hs[r] + attn_delta
                        g13 = block_fp8_linear(layer.norm2(hs[r]), lw.fc13_block_fp8)
                    else:
                        hs[r] = hs[r] + attn_delta
                        g13 = F.linear(layer.norm2(hs[r]), lw.fc13_weight, lw.fc13_bias)

                    if self.fp8_linear and lw.fc2_fp8 is not None:
                        x8_m = b["x8_m"][:n_r]
                        sx = b["sx"][:n_r]
                        fused_swiglu_rmsnorm_fp8_quant(
                            g13,
                            layer.mlp.norm.weight,
                            x8_m,
                            sx,
                            eps=layer.mlp.norm.eps,
                            mid_dim=M,
                        )
                        mlp_delta = fp8_scaled_linear_from_quantized(
                            x8_m, sx, lw.fc2_fp8, self.dtype
                        )
                    else:
                        gated = b["gated"][:n_r]
                        fused_swiglu_rmsnorm(
                            g13,
                            layer.mlp.norm.weight,
                            gated,
                            eps=layer.mlp.norm.eps,
                            mid_dim=M,
                        )
                        if self.block_fp8_linear and lw.fc2_block_fp8 is not None:
                            mlp_delta = block_fp8_linear(gated, lw.fc2_block_fp8)
                        else:
                            mlp_delta = layer.mlp.fc2(gated)

                    if (
                        next_idx < num_layers
                        and self.fp8_linear
                        and self.packed_weights[r][next_idx].qkv_fp8 is not None
                    ):
                        next_layer = self.layer_replicas[r][next_idx]
                        fused_add_rmsnorm_fp8_quant(
                            hs[r],
                            mlp_delta,
                            next_layer.norm1.weight,
                            next_layer.norm1.eps,
                            b["x8_c"][:n_r],
                            b["sx"][:n_r],
                        )
                    else:
                        hs[r] = hs[r] + mlp_delta
            has_prev = True

        return hs

    def run_multi_gpu_subsets(
        self,
        per_rank_runner: Callable[[int, torch.device], torch.Tensor | None],
    ) -> list[torch.Tensor | None]:
        """Execute independent per-device subsets concurrently on comp_streams."""
        caller_stream = torch.cuda.current_stream(self.devices[0])
        ev_caller = torch.cuda.Event()
        ev_caller.record(caller_stream)
        outputs: list[torch.Tensor | None] = [None] * len(self.devices)
        done_events: list[torch.cuda.Event] = []
        for rank, dev in enumerate(self.devices):
            with torch.cuda.device(dev), torch.cuda.stream(self.comp_streams[rank]):
                self.comp_streams[rank].wait_event(ev_caller)
                outputs[rank] = per_rank_runner(rank, dev)
                ev = torch.cuda.Event()
                ev.record(self.comp_streams[rank])
                done_events.append(ev)
        for ev in done_events:
            caller_stream.wait_event(ev)
        return outputs


__all__ = [
    "PackedTransformerMultiGpuExecutor",
    "plan_work_balanced_partition",
    "resolve_local_parallel_devices",
]
