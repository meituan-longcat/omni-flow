# SPDX-License-Identifier: Apache-2.0
"""Packed attention backends and per-batch sequence metadata for encoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import importlib.util
import math
from typing import (
    Callable,
    ClassVar,
    Dict,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    TypeAlias,
)

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import ColumnParallelLinear, RowParallelLinear
from .parallel import TensorParallelContext
from .backend import tensor_parallel_context

_FLASHINFER_WORKSPACES: Dict[tuple[str, int | None, int | None], torch.Tensor] = {}
_BOUND_PACKED_SEQUENCE_METADATA: ContextVar[PackedSequenceMetadata | None]


@dataclass(frozen=True)
class PackedSequenceMetadata:
    """Device metadata shared by every attention layer for one packed batch."""

    STARTS_KEY: ClassVar[str] = "__packed_sequence_starts"
    LENGTHS_KEY: ClassVar[str] = "__packed_sequence_lengths"
    CU_SEQLENS_KEY: ClassVar[str] = "__packed_sequence_cu_seqlens"

    sequence_lengths: tuple[int, ...]
    starts: torch.Tensor
    lengths: torch.Tensor
    cu_seqlens: torch.Tensor
    max_seqlen: int
    token_count: int

    GRAPH_KEYS: ClassVar[frozenset[str]] = frozenset(
        (STARTS_KEY, LENGTHS_KEY, CU_SEQLENS_KEY)
    )

    def to_graph_tensors(self) -> dict[str, torch.Tensor]:
        """Expose dynamic packed state as explicit CUDA Graph inputs."""

        return {
            self.STARTS_KEY: self.starts,
            self.LENGTHS_KEY: self.lengths,
            self.CU_SEQLENS_KEY: self.cu_seqlens,
        }

    @classmethod
    def from_graph_tensors(
        cls,
        sequence_lengths: Sequence[int],
        tensors: Mapping[str, torch.Tensor],
    ) -> "PackedSequenceMetadata":
        """Rebuild the lightweight batch view from captured graph inputs."""

        lengths = tuple(int(value) for value in sequence_lengths)
        if not lengths:
            raise ValueError("packed attention sequence lengths must not be empty")
        return cls(
            sequence_lengths=lengths,
            starts=tensors[cls.STARTS_KEY],
            lengths=tensors[cls.LENGTHS_KEY],
            cu_seqlens=tensors[cls.CU_SEQLENS_KEY],
            max_seqlen=max(lengths),
            token_count=sum(lengths),
        )


PackedSequenceInput: TypeAlias = Sequence[int] | PackedSequenceMetadata
_BOUND_PACKED_SEQUENCE_METADATA = ContextVar(
    "packed_sequence_metadata", default=None
)


@contextmanager
def use_packed_sequence_metadata(
    metadata: PackedSequenceMetadata,
) -> Iterator[None]:
    """Bind pre-materialized metadata while a static graph forward runs.

    Decoder graph runners use this scope to make explicit metadata tensors
    available to existing model code that still passes Python sequence
    lengths into ``PackedAttention``. Context-local binding keeps concurrent
    decoder workers isolated without requiring model-global caches.
    """

    token = _BOUND_PACKED_SEQUENCE_METADATA.set(metadata)
    try:
        yield
    finally:
        _BOUND_PACKED_SEQUENCE_METADATA.reset(token)


def _validate_packed_sequence_input(
    sequence_input: PackedSequenceInput,
    *,
    token_count: int,
    device: torch.device,
) -> PackedSequenceInput:
    """Validate lengths and explicit/bound batch metadata without device IO."""

    if isinstance(sequence_input, PackedSequenceMetadata):
        metadata = sequence_input
        if metadata.cu_seqlens.device != device:
            raise ValueError(
                "packed attention sequence metadata is on "
                f"{metadata.cu_seqlens.device}, expected {device}"
            )
        if metadata.token_count != token_count:
            raise ValueError(
                "packed attention sequence metadata covers "
                f"{metadata.token_count} tokens, expected {token_count}"
            )
        return metadata

    lengths = tuple(int(value) for value in sequence_input)
    if not lengths or any(value <= 0 for value in lengths):
        raise ValueError("packed attention sequence lengths must be positive")
    if sum(lengths) != token_count:
        raise ValueError(
            f"attention sequence lengths sum to {sum(lengths)}, "
            f"expected {token_count}"
        )

    bound = _BOUND_PACKED_SEQUENCE_METADATA.get()
    if bound is not None:
        if bound.sequence_lengths != lengths:
            raise ValueError(
                "bound packed attention sequence lengths are "
                f"{bound.sequence_lengths}, expected {lengths}"
            )
        return _validate_packed_sequence_input(
            bound, token_count=token_count, device=device
        )

    return lengths


def materialize_packed_sequence_metadata(
    sequence_input: PackedSequenceInput,
    *,
    token_count: int,
    device: torch.device,
) -> PackedSequenceMetadata:
    """Validate or materialize metadata owned by one packed batch."""
    validated = _validate_packed_sequence_input(
        sequence_input, token_count=token_count, device=device
    )
    if isinstance(validated, PackedSequenceMetadata):
        return validated
    lengths = validated

    from omni_flow.compute_flow.utils.device import is_current_stream_capturing
    if is_current_stream_capturing(device):
        raise RuntimeError(
            "packed attention sequence metadata must be materialized before "
            "device graph capture"
        )

    lengths_tensor = torch.tensor(lengths, dtype=torch.int32, device=device)
    cu_seqlens = torch.empty(len(lengths) + 1, dtype=torch.int32, device=device)
    cu_seqlens[0] = 0
    torch.cumsum(lengths_tensor, dim=0, out=cu_seqlens[1:])
    return PackedSequenceMetadata(
        sequence_lengths=lengths,
        starts=cu_seqlens[:-1],
        lengths=lengths_tensor,
        cu_seqlens=cu_seqlens,
        max_seqlen=max(lengths),
        token_count=token_count,
    )


def cumulative_sequence_lengths(
    sequence_lengths: PackedSequenceInput,
    *,
    token_count: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Validate a packed input and return starts, lengths and max length."""
    metadata = materialize_packed_sequence_metadata(
        sequence_lengths, token_count=token_count, device=device
    )
    return metadata.starts, metadata.lengths, metadata.max_seqlen


class PackedAttentionBackend(ABC):
    """Stateless backend contract over packed ``[tokens, heads, dim]`` QKV."""

    def prepare_sequence_input(
        self, sequence_input: PackedSequenceInput, *, token_count: int, device: torch.device
    ) -> PackedSequenceInput:
        """Default backends consume device-resident packed sequence metadata."""
        return materialize_packed_sequence_metadata(
            sequence_input, token_count=token_count, device=device
        )

    name = "unknown"

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        """Return packed output with the same shape as ``query``."""


def _expand_kv_heads(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if key.shape[1] == query.shape[1]:
        return key, value
    if query.shape[1] % key.shape[1]:
        raise ValueError("query heads must be divisible by KV heads")
    repeats = query.shape[1] // key.shape[1]
    return (
        key.repeat_interleave(repeats, dim=1),
        value.repeat_interleave(repeats, dim=1),
    )


def _packed_sdpa(query, key, value, *, causal: bool, scale: float):
    # Dynamic packed lengths otherwise incur a cuDNN execution-plan build for
    # each unseen shape. Select the shape-independent native Flash kernel only
    # when PyTorch confirms support. Do not change process-global SDP flags.
    # The direct ATen ABI expects aligned head dimensions; public SDPA owns
    # padding/fallback for other layouts.
    # Compilers own kernel lowering; the eager capability query is not traceable.
    if not torch.compiler.is_compiling() and query.is_cuda and query.shape[-1] % 8 == 0:
        params = torch.backends.cuda.SDPAParams(query, key, value, None, 0.0, causal, False)
        if torch.backends.cuda.can_use_flash_attention(params):
            return torch.ops.aten._scaled_dot_product_flash_attention(
                query, key, value, 0.0, causal, scale=scale
            )[0]
    return F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=causal, scale=scale
    )


class SdpaPackedAttentionBackend(PackedAttentionBackend):
    name = "sdpa"

    def prepare_sequence_input(
        self, sequence_input: PackedSequenceInput, *, token_count: int, device: torch.device
    ) -> PackedSequenceInput:
        # SDPA slices by host lengths; allocating device metadata here adds
        # copies/synchronization per layer without any device consumer.
        return _validate_packed_sequence_input(
            sequence_input, token_count=token_count, device=device
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        key, value = _expand_kv_heads(query, key, value)
        lengths = (
            sequence_lengths.sequence_lengths
            if isinstance(sequence_lengths, PackedSequenceMetadata)
            else tuple(int(value) for value in sequence_lengths)
        )
        if not lengths or any(value <= 0 for value in lengths):
            raise ValueError("packed attention sequence lengths must be positive")
        if sum(lengths) != int(query.shape[0]):
            raise ValueError("packed attention sequence lengths do not cover query")
        # Equal-length packed sequences already form a rectangular batch.
        # Preserve each sequence's attention boundary while submitting one SDPA
        # operation, instead of one launch and concatenation per sequence.
        if len(lengths) > 1 and all(length == lengths[0] for length in lengths):
            batch_shape = (len(lengths), lengths[0])
            output = _packed_sdpa(
                query.reshape(*batch_shape, *query.shape[1:]).transpose(1, 2),
                key.reshape(*batch_shape, *key.shape[1:]).transpose(1, 2),
                value.reshape(*batch_shape, *value.shape[1:]).transpose(1, 2),
                causal=causal, scale=scale,
            )
            return output.transpose(1, 2).reshape(query.shape[0], query.shape[1], value.shape[-1])
        outputs = []
        offset = 0
        for length in lengths:
            end = offset + int(length)
            q = query[offset:end].transpose(0, 1).unsqueeze(0)
            k = key[offset:end].transpose(0, 1).unsqueeze(0)
            v = value[offset:end].transpose(0, 1).unsqueeze(0)
            outputs.append(
                _packed_sdpa(q, k, v, causal=causal, scale=scale)
                .squeeze(0)
                .transpose(0, 1)
            )
            offset = end
        return torch.cat(outputs, dim=0)


class TritonPackedAttentionBackend(PackedAttentionBackend):
    """Isolated adapter over SGLang's Triton packed-prefill kernel."""

    name = "triton"

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        expected_scale = query.shape[-1] ** -0.5
        if not math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=0.0):
            raise ValueError("Triton packed attention currently requires default scale")
        if query.device.type != "cuda":
            raise ValueError("Triton packed attention requires CUDA tensors")
        if key.device != query.device or value.device != query.device:
            raise ValueError("packed attention Q/K/V must use one device")

        # Triton launches on torch's current CUDA device, which is not
        # necessarily the tensor device in a long-lived TP worker. Shared
        # weight registration and transport code can legitimately activate a
        # different device between model construction and the next request.
        # Guard every launch by the data device so rank-local cuda:1 pointers
        # are never interpreted from a stale cuda:0 context.
        with torch.cuda.device(query.device):
            starts, lengths, max_length = cumulative_sequence_lengths(
                sequence_lengths,
                token_count=int(query.shape[0]),
                device=query.device,
            )
            from .sglang import packed_prefill_attention

            return packed_prefill_attention(
                query, key, value, starts, lengths, max_length, causal=causal,
            )


class FlashAttentionPackedAttentionBackend(PackedAttentionBackend):
    """UniViTAR's flash-attn varlen QKV-packed inference path."""

    name = "flash_attn"

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        key, value = _expand_kv_heads(query, key, value)
        metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(query.shape[0]),
            device=query.device,
        )
        qkv = torch.stack((query, key, value), dim=1).contiguous()
        from flash_attn.flash_attn_interface import flash_attn_varlen_qkvpacked_func

        # Match Megatron FlashAttention exactly: its softmax_scale remains
        # None, and infer_config enables flash_attn_deterministic.
        return flash_attn_varlen_qkvpacked_func(
            qkv=qkv,
            cu_seqlens=metadata.cu_seqlens,
            max_seqlen=metadata.max_seqlen,
            dropout_p=0.0,
            softmax_scale=None,
            causal=causal,
            deterministic=True,
        )


class FlashInferPackedAttentionBackend(PackedAttentionBackend):
    """FlashInfer/cuDNN batch prefill for packed variable-length QKV."""

    name = "flashinfer"

    def __init__(self, workspace_bytes: int = 128 * 1024 * 1024) -> None:
        self.workspace_bytes = int(workspace_bytes)

    def _workspace_for(self, device: torch.device) -> torch.Tensor:
        stream_id = None
        if device.type != "cpu":
            from omni_flow.compute_flow.utils.device import resolve_stream_ptr
            stream_id = resolve_stream_ptr(device=device)
        key = (device.type, device.index, stream_id)
        workspace = _FLASHINFER_WORKSPACES.get(key)
        if workspace is None or workspace.numel() < self.workspace_bytes:
            workspace = torch.empty(
                self.workspace_bytes, dtype=torch.uint8, device=device
            )
            _FLASHINFER_WORKSPACES[key] = workspace
        return workspace

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        # FlashInfer's cuDNN entry point expects compact NHD tensors. Fused QKV
        # projections commonly yield split views whose token stride still spans
        # the full QKV row; normalize that backend-specific layout here.
        query = query.contiguous()
        key = key.contiguous()
        value = value.contiguous()
        metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(query.shape[0]),
            device=query.device,
        )
        from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache

        batch = len(metadata.sequence_lengths)
        token_offsets = metadata.cu_seqlens

        def element_offsets(tensor: torch.Tensor) -> torch.Tensor:
            return (token_offsets * int(tensor.shape[1] * tensor.shape[2])).view(
                batch + 1, 1, 1, 1
            )

        lengths_4d = metadata.lengths.view(batch, 1, 1, 1)
        output, _ = cudnn_batch_prefill_with_kv_cache(
            query,
            key,
            value,
            scale,
            self._workspace_for(query.device),
            max_token_per_sequence=metadata.max_seqlen,
            max_sequence_kv=metadata.max_seqlen,
            actual_seq_lens_q=lengths_4d,
            actual_seq_lens_kv=lengths_4d,
            causal=causal,
            return_lse=True,
            batch_offsets_q=element_offsets(query),
            batch_offsets_k=element_offsets(key),
            batch_offsets_v=element_offsets(value),
            batch_offsets_o=element_offsets(query),
            is_cuda_graph_compatible=True,
        )
        return output


class FlashAttention3PackedAttentionBackend(PackedAttentionBackend):
    """FlashAttention-3 over precomputed metadata owned by one packed batch."""

    name = "fa3"

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        expected_scale = query.shape[-1] ** -0.5
        if not math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=0.0):
            raise ValueError("FA3 packed attention currently requires default scale")
        metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(query.shape[0]),
            device=query.device,
        )
        try:
            from sgl_kernel.flash_attn import flash_attn_varlen_func
        except ImportError:
            try:
                from sgl_fa3 import flash_attn_varlen_func
            except ImportError:
                from sglang.kernels.ops.attention.flash_attention import (
                    flash_attn_varlen_func,
                )

        return flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=metadata.cu_seqlens,
            cu_seqlens_k=metadata.cu_seqlens,
            max_seqlen_q=metadata.max_seqlen,
            max_seqlen_k=metadata.max_seqlen,
            causal=causal,
        )


class FlashAttention3Fp8PackedAttentionBackend(PackedAttentionBackend):
    """FP8 FlashAttention-3 packed backend with per-head dynamic E4M3 quantization."""

    name = "fa3_fp8"

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        expected_scale = query.shape[-1] ** -0.5
        if not math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=0.0):
            raise ValueError("FA3 FP8 packed attention currently requires default scale")
        metadata = materialize_packed_sequence_metadata(
            sequence_lengths,
            token_count=int(query.shape[0]),
            device=query.device,
        )
        try:
            from sgl_kernel.flash_attn import flash_attn_varlen_func
        except ImportError:
            from sgl_fa3 import flash_attn_varlen_func

        num_q_heads = int(query.shape[1])
        num_kv_heads = int(key.shape[1])
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(
                f"FA3 FP8 packed attention requires num_q_heads ({num_q_heads}) "
                f"divisible by num_kv_heads ({num_kv_heads})"
            )
        group_size = num_q_heads // num_kv_heads
        q_amax = query.abs().amax(dim=(0, 2)).float().clamp(min=1e-6)
        if group_size > 1:
            q_amax = q_amax.view(num_kv_heads, group_size).amax(dim=1)
        q_scale = q_amax / 448.0
        k_scale = key.abs().amax(dim=(0, 2)).float().clamp(min=1e-6) / 448.0
        v_scale = value.abs().amax(dim=(0, 2)).float().clamp(min=1e-6) / 448.0
        q_elem_scale = (
            q_scale.repeat_interleave(group_size) if group_size > 1 else q_scale
        )
        q_fp8 = (query.float() / q_elem_scale.view(1, num_q_heads, 1)).to(torch.float8_e4m3fn)
        k_fp8 = (key.float() / k_scale.view(1, -1, 1)).to(torch.float8_e4m3fn)
        v_fp8 = (value.float() / v_scale.view(1, -1, 1)).to(torch.float8_e4m3fn)
        batch_size = max(int(metadata.cu_seqlens.numel()) - 1, 1)
        out = flash_attn_varlen_func(
            q_fp8,
            k_fp8,
            v_fp8,
            cu_seqlens_q=metadata.cu_seqlens,
            cu_seqlens_k=metadata.cu_seqlens,
            max_seqlen_q=metadata.max_seqlen,
            max_seqlen_k=metadata.max_seqlen,
            causal=causal,
            q_descale=q_scale.view(1, num_kv_heads).expand(batch_size, num_kv_heads).contiguous(),
            k_descale=k_scale.view(1, num_kv_heads).expand(batch_size, num_kv_heads).contiguous(),
            v_descale=v_scale.view(1, num_kv_heads).expand(batch_size, num_kv_heads).contiguous(),
        )
        return out.to(dtype=query.dtype)


@dataclass(frozen=True)
class _BackendRegistration:
    factory: Callable[[], PackedAttentionBackend]
    available: Callable[[torch.device], bool]


_BACKENDS: Dict[str, _BackendRegistration] = {}


def register_attention_backend(
    name: str,
    factory: Callable[[], PackedAttentionBackend],
    available: Callable[[torch.device], bool] = lambda _device: True,
    *,
    replace: bool = False,
) -> None:
    key = str(name).strip().lower()
    if not key:
        raise ValueError("attention backend name cannot be empty")
    if key in _BACKENDS and not replace:
        raise ValueError(f"attention backend {key!r} is already registered")
    _BACKENDS[key] = _BackendRegistration(factory, available)


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _npu_fusion_attention_available(device: torch.device) -> bool:
    if device.type != "npu":
        return False
    try:
        import torch_npu
    except ImportError:
        return False
    return callable(getattr(torch_npu, "npu_fusion_attention", None))


class NpuFusedPackedAttentionBackend(PackedAttentionBackend):
    """Ascend NPU packed varlen attention via ``torch_npu.npu_fusion_attention``."""

    name = "npu_fused"

    def __init__(self) -> None:
        self._fallback = SdpaPackedAttentionBackend()

    def prepare_sequence_input(
        self, sequence_input: PackedSequenceInput, *, token_count: int, device: torch.device
    ) -> PackedSequenceInput:
        return _validate_packed_sequence_input(
            sequence_input, token_count=token_count, device=device
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        causal: bool,
        scale: float,
    ) -> torch.Tensor:
        if query.device.type != "npu":
            return self._fallback.forward(
                query, key, value, sequence_lengths, causal=causal, scale=scale
            )
        try:
            import torch_npu
        except ImportError:
            return self._fallback.forward(
                query, key, value, sequence_lengths, causal=causal, scale=scale
            )
        fused = getattr(torch_npu, "npu_fusion_attention", None)
        if not callable(fused):
            return self._fallback.forward(
                query, key, value, sequence_lengths, causal=causal, scale=scale
            )
        validated = _validate_packed_sequence_input(
            sequence_lengths, token_count=int(query.shape[0]), device=query.device
        )
        lengths = (
            validated.lengths
            if isinstance(validated, PackedSequenceMetadata)
            else validated
        )
        if not lengths:
            return query.new_empty(query.shape)
        cum_lens: list[int] = []
        running = 0
        for length in lengths:
            running += int(length)
            cum_lens.append(running)
        head_num = int(query.shape[1])
        key_expanded, value_expanded = _expand_kv_heads(query, key, value)
        # Ascend npu_fusion_attention TND layout expects contiguous [T, N, D]
        # tensors and cumulative actual_seq_qlen / actual_seq_kvlen lists.
        result = fused(
            query.contiguous(),
            key_expanded.contiguous(),
            value_expanded.contiguous(),
            head_num,
            input_layout="TND",
            scale=float(scale),
            actual_seq_qlen=cum_lens,
            actual_seq_kvlen=cum_lens,
            sparse_mode=2 if causal else 0,
        )
        return result[0] if isinstance(result, tuple) else result


register_attention_backend("sdpa", SdpaPackedAttentionBackend)
register_attention_backend(
    "npu_fused",
    NpuFusedPackedAttentionBackend,
    _npu_fusion_attention_available,
)
from .sglang import packed_prefill_available


register_attention_backend(
    "triton",
    TritonPackedAttentionBackend,
    packed_prefill_available,
)
register_attention_backend(
    "flash_attn",
    FlashAttentionPackedAttentionBackend,
    lambda device: device.type == "cuda" and _has_module("flash_attn"),
)
register_attention_backend(
    "flashinfer",
    FlashInferPackedAttentionBackend,
    lambda device: device.type == "cuda" and _has_module("flashinfer"),
)
register_attention_backend(
    "fa3",
    FlashAttention3PackedAttentionBackend,
    lambda device: device.type == "cuda"
    and torch.cuda.get_device_capability(device)[0] == 9
    and (_has_module("sgl_fa3") or _has_module("sgl_kernel.flash_attn")),
)
register_attention_backend(
    "fa3_fp8",
    FlashAttention3Fp8PackedAttentionBackend,
    lambda device: device.type == "cuda"
    and torch.cuda.get_device_capability(device)[0] == 9
    and (_has_module("sgl_fa3") or _has_module("sgl_kernel.flash_attn")),
)


def create_attention_backend(
    name: str, *, device: torch.device
) -> PackedAttentionBackend:
    requested = str(name).strip().lower()
    candidates = (
        ("npu_fused", "triton", "flashinfer", "sdpa") if requested == "auto" else (requested,)
    )
    for candidate in candidates:
        registration = _BACKENDS.get(candidate)
        if registration is None:
            if requested != "auto":
                raise ValueError(
                    f"unknown attention backend {requested!r}; "
                    f"available={sorted(_BACKENDS)}"
                )
            continue
        if registration.available(device):
            return registration.factory()
    raise RuntimeError(
        f"attention backend {requested!r} is unavailable on device {device}"
    )


class PackedAttention(nn.Module):
    """Stable module facade used by encoder model definitions."""

    def __init__(
        self,
        head_dim: int,
        *,
        backend: str = "sdpa",
        device: torch.device | str = "cpu",
        causal: bool = False,
        scale: float | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.causal = bool(causal)
        self.scale = float(scale) if scale is not None else self.head_dim**-0.5
        self.backend = create_attention_backend(backend, device=torch.device(device))
        self.backend_name = self.backend.name

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
    ) -> torch.Tensor:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("packed attention Q/K/V must be [tokens, heads, dim]")
        if key.shape != value.shape:
            raise ValueError("packed attention key/value shapes differ")
        if query.shape[0] != key.shape[0] or query.shape[2] != key.shape[2]:
            raise ValueError("packed attention Q/K token/head dimensions differ")
        if query.shape[2] != self.head_dim:
            raise ValueError(
                f"attention head dim is {query.shape[2]}, expected {self.head_dim}"
            )
        metadata = self.backend.prepare_sequence_input(
            sequence_lengths,
            token_count=int(query.shape[0]),
            device=query.device,
        )
        return self.backend.forward(
            query,
            key,
            value,
            metadata,
            causal=self.causal,
            scale=self.scale,
        )


class ParallelPackedAttention(nn.Module):
    """TP QKV projections plus one selectable packed attention kernel.

    Position encoding and Q/K normalization remain model-owned and are applied
    through ``query_key_transform`` between projection and the backend call.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        *,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        context: Optional[TensorParallelContext] = None,
        attention_backend: str = "sdpa",
        attention_scale: float | None = None,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.context = tensor_parallel_context(context)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_dim = int(head_dim or hidden_size // num_heads)
        if self.num_heads * self.head_dim != self.hidden_size:
            raise ValueError("num_heads * head_dim must equal hidden_size")
        if self.num_heads % self.context.world_size:
            raise ValueError("query heads must be divisible by TP world size")
        if self.num_kv_heads % self.context.world_size:
            raise ValueError("KV heads must be divisible by TP world size")
        self.local_num_heads = self.num_heads // self.context.world_size
        self.local_num_kv_heads = self.num_kv_heads // self.context.world_size
        query_size = self.num_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        self.local_query_size = self.local_num_heads * self.head_dim
        self.local_kv_size = self.local_num_kv_heads * self.head_dim
        self.qkv = ColumnParallelLinear(
            self.hidden_size,
            query_size + 2 * kv_size,
            bias=qkv_bias,
            context=self.context,
            output_parts=(query_size, kv_size, kv_size),
            device=device,
            dtype=dtype,
        )
        self.proj = RowParallelLinear(
            query_size,
            self.hidden_size,
            bias=proj_bias,
            context=self.context,
            input_is_parallel=True,
            reduce_results=True,
            device=device,
            dtype=dtype,
        )
        self.attention = PackedAttention(
            self.head_dim,
            backend=attention_backend,
            device=device or "cpu",
            causal=False,
            scale=attention_scale,
        )

    def project_qkv(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        token_count = int(hidden_states.shape[0])
        query, key, value = self.qkv(hidden_states).split(
            (self.local_query_size, self.local_kv_size, self.local_kv_size),
            dim=-1,
        )
        query = query.reshape(token_count, self.local_num_heads, self.head_dim)
        key = key.reshape(token_count, self.local_num_kv_heads, self.head_dim)
        value = value.reshape(token_count, self.local_num_kv_heads, self.head_dim)
        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        sequence_lengths: PackedSequenceInput,
        *,
        query_key_transform: Optional[
            Callable[
                [torch.Tensor, torch.Tensor],
                tuple[torch.Tensor, torch.Tensor],
            ]
        ] = None,
    ) -> torch.Tensor:
        query, key, value = self.project_qkv(hidden_states)
        if query_key_transform is not None:
            query, key = query_key_transform(query, key)
        output = self.attention(query, key, value, sequence_lengths)
        return self.proj(output.flatten(-2))


__all__ = [
    "FlashAttention3PackedAttentionBackend",
    "FlashInferPackedAttentionBackend",
    "PackedAttention",
    "PackedAttentionBackend",
    "PackedSequenceInput",
    "PackedSequenceMetadata",
    "ParallelPackedAttention",
    "SdpaPackedAttentionBackend",
    "TritonPackedAttentionBackend",
    "create_attention_backend",
    "cumulative_sequence_lengths",
    "materialize_packed_sequence_metadata",
    "register_attention_backend",
    "use_packed_sequence_metadata",
]
