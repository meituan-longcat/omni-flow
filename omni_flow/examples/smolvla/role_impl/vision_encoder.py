"""SGLang SigLIP vision hook for SmolVLA with atomic multi-camera packing and GPU output."""

from __future__ import annotations

import concurrent.futures
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from omni_flow.compute_flow.encoder.output import declare_output
from omni_flow.compute_flow.encoder.vision_encoder.base import (
    VisionEncoderBatch,
    VisionEncoderHook,
    VisionEncoderResult,
)
from omni_flow.compute_flow.encoder.vision_encoder.image_io import load_image
from omni_flow.compute_flow.encoder.vision_encoder.registry import register_vision_encoder_hook
from omni_flow.compute_flow.utils.modeling import iter_safetensor_weights
from sglang.srt.layers.activation import get_act_fn
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.idefics2 import Idefics2VisionEmbeddings


_VISION_PREFIX = "model.vlm_with_expert.vlm.model."


class _Projection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(12288, 960, bias=False)


class _Connector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.modality_projection = _Projection()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = value.shape
        height = int(sequence**0.5)
        value = value.view(batch, height, height, width)
        value = value.view(batch, height, height // 4, width * 4)
        value = value.permute(0, 2, 1, 3).reshape(
            batch, height // 4, height // 4, width * 16
        )
        value = value.permute(0, 2, 1, 3).reshape(batch, sequence // 16, width * 16)
        return self.modality_projection.proj(value)


def _linear(module: ReplicatedLinear, value: torch.Tensor) -> torch.Tensor:
    return F.linear(value, module.weight, module.bias)


class _VisionMLP(nn.Module):
    """Idefics2 MLP using SGLang's explicit TP=1 linear primitive."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        self.fc1 = ReplicatedLinear(
            config.hidden_size, config.intermediate_size, bias=True,
            prefix=f"{prefix}.fc1",
        )
        self.fc2 = ReplicatedLinear(
            config.intermediate_size, config.hidden_size, bias=True,
            prefix=f"{prefix}.fc2",
        )
        self.activation_fn = (
            (lambda x: F.gelu(x, approximate="tanh"))
            if config.hidden_act == "gelu_pytorch_tanh"
            else get_act_fn(config.hidden_act)
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return _linear(self.fc2, self.activation_fn(_linear(self.fc1, value)))


class _VisionAttention(nn.Module):
    """SmolVLM SDPA attention using SGLang-owned linear primitives."""

    def __init__(self, config, prefix: str) -> None:
        super().__init__()
        width = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.head_dim = width // self.num_heads
        self.q_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.q_proj"
        )
        self.k_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.k_proj"
        )
        self.v_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.v_proj"
        )
        self.out_proj = ReplicatedLinear(
            width, width, bias=True, prefix=f"{prefix}.out_proj"
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, sequence, width = hidden.shape
        qkv_w = getattr(self, "_fused_qkv_w", None)
        qkv_b = getattr(self, "_fused_qkv_b", None)
        if qkv_w is None:
            qkv_w = torch.cat(
                (self.q_proj.weight, self.k_proj.weight, self.v_proj.weight),
                dim=0,
            )
            qkv_b = torch.cat(
                (self.q_proj.bias, self.k_proj.bias, self.v_proj.bias),
                dim=0,
            )
        qkv = F.linear(hidden, qkv_w, qkv_b).view(
            batch, sequence, 3, self.num_heads, self.head_dim
        )
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if query.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel(
                [
                    SDPBackend.CUDNN_ATTENTION,
                    SDPBackend.FLASH_ATTENTION,
                    SDPBackend.EFFICIENT_ATTENTION,
                    SDPBackend.MATH,
                ]
            ):
                output = F.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0, is_causal=False
                )
        else:
            output = F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=False
            )
        output = output.transpose(1, 2).reshape(batch, sequence, width)
        return _linear(self.out_proj, output)


class _VisionLayer(nn.Module):
    """SGLang Idefics2 layer without requiring a serving TP process group."""

    def __init__(self, config, index: int) -> None:
        super().__init__()
        prefix = f"vision_model.encoder.layers.{index}"
        self.self_attn = _VisionAttention(config, f"{prefix}.self_attn")
        self.layer_norm1 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.layer_norm2 = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.mlp = _VisionMLP(config, f"{prefix}.mlp")

    def forward(self, hidden: torch.Tensor):
        residual = hidden
        hidden = residual + self.self_attn(self.layer_norm1(hidden))
        return hidden + self.mlp(self.layer_norm2(hidden))


class _VisionTransformer(nn.Module):
    """Split-role form of SGLang's Idefics2VisionTransformer."""

    def __init__(self, config) -> None:
        super().__init__()
        self.embeddings = Idefics2VisionEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(
            _VisionLayer(config, index)
            for index in range(config.num_hidden_layers)
        )
        self.post_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.register_buffer(
            "_pos_ids_1024",
            torch.arange(1024, dtype=torch.long),
            persistent=False,
        )

    def forward(self, pixels: torch.Tensor, patch_mask: torch.Tensor | None):
        if patch_mask is None and pixels.shape[-2:] == (512, 512):
            pe = self.embeddings.patch_embedding
            if pixels.dtype != pe.weight.dtype:
                pixels = pixels.to(dtype=pe.weight.dtype)
            patch_embeds = F.conv2d(
                pixels, pe.weight, pe.bias, stride=pe.stride, padding=pe.padding
            )
            hidden = patch_embeds.flatten(2).transpose(1, 2)
            hidden = hidden + self.embeddings.position_embedding(self._pos_ids_1024)
        else:
            hidden = self.embeddings(pixels, patch_mask)
        for layer in self.encoder.layers:
            hidden = layer(hidden)
        return self.post_layernorm(hidden)


class _SmolVLAVisionModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        config = SimpleNamespace(
            hidden_size=768,
            intermediate_size=3072,
            num_hidden_layers=12,
            num_attention_heads=12,
            image_size=512,
            patch_size=16,
            num_channels=3,
            attention_dropout=0.0,
            layer_norm_eps=1e-6,
            hidden_act="gelu_pytorch_tanh",
        )
        self.vision_model = _VisionTransformer(config)
        self.connector = _Connector()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        if pixels.shape[-2:] == (512, 512):
            return self.connector(self.vision_model(pixels, None))
        patches = pixels.shape[-1] // 16
        patch_mask = torch.ones(
            (pixels.shape[0], patches, patches),
            dtype=torch.bool,
            device=pixels.device,
        )
        return self.connector(self.vision_model(pixels, patch_mask))

    def load_weights(self, checkpoint: str) -> None:
        params = dict(self.named_parameters())
        loaded = set()
        for raw_name, weight in iter_safetensor_weights(
            checkpoint, prefixes=_VISION_PREFIX, strip_prefix=True
        ):
            if not raw_name.startswith(("vision_model.", "connector.")):
                continue
            name = raw_name
            param = params.get(name)
            if param is None:
                raise KeyError(f"unmapped SmolVLA vision weight: {raw_name} -> {name}")
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, weight)
            loaded.add(name)
        missing = set(params) - loaded
        if missing:
            raise RuntimeError(f"missing SmolVLA vision weights: {sorted(missing)[:8]}")


@dataclass
class _PreparedImage:
    cameras: tuple[torch.Tensor, ...]


@register_vision_encoder_hook("smolvla")
class SmolVLAVisionEncoderHook(VisionEncoderHook):
    model_family = "smolvla"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        torch.set_float32_matmul_precision("high")
        self._output_device = str(
            self.config.get("output_device", self.device.type if self.device.type != "cpu" else "cpu")
        ).strip().lower()
        self._cam_decode_workers = max(2, int(self.config.get("camera_decode_workers", 24)))
        self._cam_decode_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._cam_decode_workers,
            thread_name_prefix="smolvla-cam-dec",
        )
        self._vision_stream = (
            self.device_adapter.create_stream()
            if self.device_adapter.supports_streams()
            else None
        )

        def build_model():
            return _SmolVLAVisionModule()

        def load_weights(model):
            model.load_weights(self.model_path)

        self._native_bf16 = bool(
            self.config.get("native_bf16", self.device.type != "cpu" and self.dtype == torch.bfloat16)
        )
        self._model_dtype = self.dtype if self._native_bf16 else torch.float32

        def prepare(model):
            model.to(device=self.device, dtype=self._model_dtype)
            model.eval()
            for layer in model.vision_model.encoder.layers:
                attn = layer.self_attn
                attn.register_buffer(
                    "_fused_qkv_w",
                    torch.cat(
                        (attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight),
                        dim=0,
                    ).detach().contiguous(),
                    persistent=False,
                )
                attn.register_buffer(
                    "_fused_qkv_b",
                    torch.cat(
                        (attn.q_proj.bias, attn.k_proj.bias, attn.v_proj.bias),
                        dim=0,
                    ).detach().contiguous(),
                    persistent=False,
                )

        self.model = self.load_managed_model(
            build_model=build_model,
            load_weights=load_weights,
            postprocess=prepare,
            weight_root=self.model_path,
            target_device=self.device,
        )
        self._bucketed_cg_enabled = bool(self.config.get("enable_bucketed_cuda_graph", False))
        self._bucketed_graphs: dict[int, tuple] = {}
        if bool(self.config.get("enable_torch_compile", False)) and self.device.type != "cpu":
            torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 64)
            compile_mode = str(self.config.get("torch_compile_mode", "default") or "default")
            if self._bucketed_cg_enabled and self.device_adapter.supports_graph_capture():
                from omni_flow.compute_flow.utils.cuda_graph import capture_device_graph

                compiled = torch.compile(self.model, mode=compile_mode, dynamic=True)
                self._vision_buckets = tuple(int(x) for x in self.config.get("vision_cg_buckets", (3, 6, 9, 12, 24)))
                # First compile ONE unified dynamic graph so all buckets execute the exact same numerical kernel
                w_dyn = torch.zeros((6, 3, 512, 512), device=self.device, dtype=self._model_dtype)
                torch._dynamo.mark_dynamic(w_dyn, 0, min=2, max=64)
                with torch.inference_mode(), self.accelerator_autocast(
                    dtype=self.dtype,
                    enabled=not self._native_bf16,
                ):
                    _ = compiled(w_dyn)
                self.device_adapter.synchronize()
                for warm_bs in self._vision_buckets:
                    gx = torch.zeros((warm_bs, 3, 512, 512), device=self.device, dtype=self._model_dtype)

                    def _run_bucket(tensor=gx):
                        with torch.inference_mode(), self.accelerator_autocast(
                            dtype=self.dtype,
                            enabled=not self._native_bf16,
                        ):
                            return compiled(tensor) * math.sqrt(960)

                    g, gy = capture_device_graph(self.device, _run_bucket, warmup_steps=3)
                    self._bucketed_graphs[warm_bs] = (g, gx, gy)
                self.model = compiled
            else:
                compiled = torch.compile(self.model, mode=compile_mode, dynamic=True)
                for warm_bs, mark_dyn in ((6, True), (12, False), (3, False), (24, False), (48, False), (1, False)):
                    dummy = torch.zeros(
                        (warm_bs, 3, 512, 512),
                        device=self.device,
                        dtype=self._model_dtype,
                    )
                    if mark_dyn:
                        torch._dynamo.mark_dynamic(dummy, 0, min=2, max=64)
                    with torch.inference_mode(), self.accelerator_autocast(
                        dtype=self.dtype,
                        enabled=not self._native_bf16,
                    ):
                        _ = compiled(dummy)
                self.device_adapter.synchronize()
                self.model = compiled
        import gc
        gc.collect()
        gc.freeze()

    def close(self) -> None:
        pool = getattr(self, "_cam_decode_pool", None)
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)

    @staticmethod
    def _decode_rgb_uint8_chw(payload: Any) -> torch.Tensor:
        import os
        import numpy as np
        from omni_flow.data_flow.client.media import is_media_uri

        source = payload
        while isinstance(source, dict):
            found = None
            for key in ("image", "image_url", "url", "path", "data", "bytes"):
                value = source.get(key)
                if isinstance(value, dict):
                    value = value.get("url")
                if value is not None:
                    found = value
                    break
            if found is None:
                break
            source = found

        if isinstance(source, (bytes, bytearray, memoryview)):
            try:
                from torchvision.io import ImageReadMode, decode_image
                buf = torch.frombuffer(bytearray(source), dtype=torch.uint8)
                return decode_image(buf, mode=ImageReadMode.RGB)
            except Exception:
                pass
        elif isinstance(source, str):
            stripped = source if is_media_uri(source) else source.strip()
            try:
                from torchvision.io import ImageReadMode, decode_image, read_image

                if is_media_uri(stripped):
                    pass
                local_path = stripped[7:] if stripped.startswith("file://") else stripped
                if (
                    not stripped.startswith(("data:", "http://", "https://"))
                    and os.path.exists(local_path)
                ):
                    return read_image(local_path, mode=ImageReadMode.RGB)
            except Exception:
                pass

        image = load_image(payload)
        arr = np.asarray(image, dtype=np.uint8)
        return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()

    def prepare(self, payload: Any, options: Mapping[str, Any]) -> _PreparedImage:
        del options
        if isinstance(payload, Mapping) and "cameras" in payload:
            cam_list = payload["cameras"]
            if not isinstance(cam_list, (list, tuple)) or not cam_list:
                raise ValueError("packed SmolVLA camera payload must be a non-empty list")
            if len(cam_list) == 1:
                return _PreparedImage((self._decode_rgb_uint8_chw(cam_list[0]),))
            # Decode cameras 1..N-1 in helper threads while decoding camera 0 on current thread.
            futs = [
                self._cam_decode_pool.submit(self._decode_rgb_uint8_chw, item)
                for item in cam_list[1:]
            ]
            first = self._decode_rgb_uint8_chw(cam_list[0])
            decoded = [first] + [fut.result() for fut in futs]
            return _PreparedImage(tuple(decoded))
        return _PreparedImage((self._decode_rgb_uint8_chw(payload),))

    def _resize_pad_gpu(self, pixels: torch.Tensor) -> torch.Tensor:
        current_height, current_width = pixels.shape[-2:]
        if current_height == 512 and current_width == 512:
            return pixels.mul_(2.0).sub_(1.0).contiguous()
        ratio = max(current_width / 512, current_height / 512)
        resized_height = int(current_height / ratio)
        resized_width = int(current_width / ratio)
        pixels = F.interpolate(
            pixels,
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        )
        return F.pad(
            pixels, (512 - resized_width, 0, 512 - resized_height, 0), value=0.0
        ).mul_(2.0).sub_(1.0).contiguous()

    def collate(self, prepared: Sequence[_PreparedImage]) -> VisionEncoderBatch:
        if not prepared:
            raise ValueError("SmolVLA vision batch cannot be empty")
        cam_counts = [len(item.cameras) for item in prepared]
        flat_imgs = [img for item in prepared for img in item.cameras]
        first_shape = flat_imgs[0].shape
        first_dtype = flat_imgs[0].dtype
        if all(
            img.shape == first_shape and img.dtype == first_dtype
            for img in flat_imgs
        ):
            total_n = len(flat_imgs)
            if self.device.type == "cuda" and first_dtype == torch.uint8:
                all_hwc_contig = all(
                    img.ndim == 3 and img.permute(1, 2, 0).is_contiguous()
                    for img in flat_imgs
                )
                if all_hwc_contig:
                    hwc_shape = (first_shape[1], first_shape[2], first_shape[0])
                    stage = getattr(self, "_pinned_hwc_stage", None)
                    if (
                        stage is None
                        or stage.shape[1:] != hwc_shape
                        or stage.shape[0] < total_n
                    ):
                        cap = max(total_n, 64)
                        stage = torch.empty(
                            (cap, *hwc_shape), dtype=torch.uint8, pin_memory=True
                        )
                        self._pinned_hwc_stage = stage
                    view = stage[:total_n]
                    view_np = view.numpy()
                    for idx, img in enumerate(flat_imgs):
                        view_np[idx] = img.permute(1, 2, 0).numpy()
                    pixels = (
                        view.to(device=self.device, non_blocking=True)
                        .permute(0, 3, 1, 2)
                        .to(dtype=torch.float32)
                        .div_(255.0)
                    )
                else:
                    stage = getattr(self, "_pinned_stage", None)
                    if (
                        stage is None
                        or stage.shape[1:] != first_shape
                        or stage.shape[0] < total_n
                    ):
                        cap = max(total_n, 64)
                        stage = torch.empty(
                            (cap, *first_shape), dtype=torch.uint8, pin_memory=True
                        )
                        self._pinned_stage = stage
                    view = stage[:total_n]
                    torch.stack(flat_imgs, dim=0, out=view)
                    pixels = view.to(device=self.device, non_blocking=True).to(
                        dtype=torch.float32
                    ).div_(255.0)
            else:
                stacked = torch.stack(flat_imgs, dim=0)
                pixels = stacked.to(device=self.device, non_blocking=True).to(
                    dtype=torch.float32
                )
                if first_dtype == torch.uint8:
                    pixels.div_(255.0)
            pixels = self._resize_pad_gpu(pixels)
        else:
            parts = []
            for img in flat_imgs:
                tensor = img.unsqueeze(0).to(
                    device=self.device, non_blocking=True
                ).to(dtype=torch.float32)
                if img.dtype == torch.uint8:
                    tensor.div_(255.0)
                parts.append(self._resize_pad_gpu(tensor))
            pixels = torch.cat(parts, dim=0)
        return VisionEncoderBatch(
            {"pixels": pixels},
            torch.tensor(cam_counts, dtype=torch.int32),
            metadata={"cam_counts": cam_counts},
        )

    def graph_key(self, batch: VisionEncoderBatch) -> tuple[Any, ...] | None:
        pixels = batch.tensors.get("pixels")
        if pixels is None or pixels.ndim != 4 or pixels.shape[-2:] != (512, 512):
            return None
        return (int(pixels.shape[0]), str(pixels.dtype))

    def graph_forward(self, tensors: Mapping[str, torch.Tensor]) -> torch.Tensor:
        pixels = tensors["pixels"]
        if self._native_bf16 and pixels.dtype != self._model_dtype:
            pixels = pixels.to(dtype=self._model_dtype)
        if self._bucketed_cg_enabled and self._bucketed_graphs and pixels.shape[-2:] == (512, 512):
            bs = int(pixels.shape[0])
            bucket = next((b for b in self._vision_buckets if b >= bs), None)
            if bucket is not None and bucket in self._bucketed_graphs:
                g, gx, gy = self._bucketed_graphs[bucket]
                gx[:bs].copy_(pixels)
                if bucket > bs:
                    gx[bs:].copy_(pixels[0:1])
                g.replay()
                return gy[:bs].clone()
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=(self.device.type == "cuda" and not self._native_bf16),
        ):
            return self.model(pixels) * math.sqrt(960)

    def forward(self, batch: VisionEncoderBatch) -> torch.Tensor:
        return self.graph_forward(batch.tensors)

    def split(self, output: torch.Tensor, batch: VisionEncoderBatch):
        cam_counts = batch.metadata.get("cam_counts")
        if cam_counts is None:
            cam_counts = [1] * batch.size
        total_cams = sum(cam_counts)
        if output.ndim != 3 or int(output.shape[0]) != total_cams:
            raise ValueError(
                f"SmolVLA vision output must be [total_cams={total_cams},T,H], got {tuple(output.shape)}"
            )
        tokens_per_cam = int(output.shape[1])
        hidden_dim = int(output.shape[2])
        detached = output.detach()
        uniform_cams = len(set(cam_counts)) == 1
        use_gpu_output = self._output_device != "cpu" and detached.device.type != "cpu"

        if use_gpu_output:
            if uniform_cams:
                n_cams = cam_counts[0]
                grouped = detached.reshape(len(cam_counts), n_cams * tokens_per_cam, hidden_dim)
                return [
                    VisionEncoderResult(
                        embedding=declare_output(item, device=self.device),
                        token_count=int(item.shape[0]),
                    )
                    for item in grouped.unbind(0)
                ]
            parts = detached.split(cam_counts, dim=0)
            return [
                VisionEncoderResult(
                    embedding=declare_output(
                        part.reshape(c * tokens_per_cam, hidden_dim),
                        device=self.device,
                    ),
                    token_count=c * tokens_per_cam,
                )
                for part, c in zip(parts, cam_counts)
            ]

        if detached.device.type != "cpu" and self.device_adapter.supports_pinned_memory():
            ring = getattr(self, "_pinned_out_ring", None)
            if ring is None:
                ring = [None] * 32
                self._pinned_out_ring = ring
                self._pinned_out_slot = 0
            slot = self._pinned_out_slot
            self._pinned_out_slot = (slot + 1) & 31
            buf = ring[slot]
            if (
                buf is None
                or buf.dtype != detached.dtype
                or buf.shape[0] < total_cams
                or buf.shape[1] != tokens_per_cam
                or buf.shape[2] != hidden_dim
            ):
                buf = torch.empty(
                    (max(total_cams, 64), tokens_per_cam, hidden_dim),
                    dtype=detached.dtype,
                    pin_memory=True,
                )
                ring[slot] = buf
            output_cpu = buf[:total_cams]
            output_cpu.copy_(detached, non_blocking=True)
            ev = self.device_adapter.record_event()
            if ev is not None:
                ev.synchronize()
        else:
            output_cpu = detached.to(device="cpu").contiguous()

        if uniform_cams:
            n_cams = cam_counts[0]
            grouped = output_cpu.reshape(len(cam_counts), n_cams * tokens_per_cam, hidden_dim)
            return [
                VisionEncoderResult(
                    embedding=declare_output(item, device="cpu"),
                    token_count=int(item.shape[0]),
                )
                for item in grouped.unbind(0)
            ]
        parts = output_cpu.split(cam_counts, dim=0)
        return [
            VisionEncoderResult(
                embedding=declare_output(
                    part.reshape(c * tokens_per_cam, hidden_dim),
                    device="cpu",
                ),
                token_count=c * tokens_per_cam,
            )
            for part, c in zip(parts, cam_counts)
        ]


from omni_flow.compute_flow.encoder.vision_encoder.role import BatchedVisionEncoderRole


class SmolVLAVisionEncoderRole(BatchedVisionEncoderRole):
    """Vision encoder role with FIFO request-order prepare scheduling."""

    def _initialize_execution_runtime(
        self, name: str, config: Mapping[str, Any]
    ) -> None:
        super()._initialize_execution_runtime(name, config)
        import heapq
        from collections import OrderedDict

        self._req_rank_map: OrderedDict[str, int] = OrderedDict()
        self._req_rank_counter = 0
        self._prep_seq = 0
        self._prep_limit = max(
            1, int(config.get("prepare_workers", 16))
        )
        self._prep_inflight = 0
        self._prep_waiters: list[tuple[int, int, Any]] = []
        self._heapq = heapq

    def _request_rank(self, gc_id: str) -> int:
        rank = self._req_rank_map.get(gc_id)
        if rank is None:
            rank = self._req_rank_counter
            self._req_rank_counter += 1
            self._req_rank_map[gc_id] = rank
            if len(self._req_rank_map) > 4096:
                self._req_rank_map.popitem(last=False)
        return rank

    async def _acquire_prepare_slot(self, gc_id: str) -> None:
        import asyncio

        if self._prep_inflight < self._prep_limit:
            self._prep_inflight += 1
            return
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        rank = self._request_rank(gc_id)
        seq = self._prep_seq
        self._prep_seq += 1
        self._heapq.heappush(self._prep_waiters, (rank, seq, fut))
        try:
            await fut
        except BaseException:
            if not fut.done():
                fut.cancel()
            elif not fut.cancelled() and fut.exception() is None:
                self._release_prepare_slot()
            raise

    def _release_prepare_slot(self) -> None:
        while self._prep_waiters:
            _, _, fut = self._heapq.heappop(self._prep_waiters)
            if not fut.done():
                fut.set_result(None)
                return
        self._prep_inflight = max(0, self._prep_inflight - 1)

    async def _prepare_dynamic_batch(
        self, interface_name: str, meta, input_params: Any
    ):
        import asyncio
        from omni_flow.control_flow.sdk.batching import DynamicBatchAdmission

        if interface_name != self.encode_interface_name:
            return None
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        gc_id = str(getattr(meta, "gc_id", "") or "")
        if gc_id:
            self._request_rank(gc_id)
        from omni_flow.compute_flow.encoder.vision_encoder.pipeline import VisionBatchMember
        from omni_flow.compute_flow.encoder.role import encode_cache_enabled
        if isinstance(input_params, Mapping) and "image" in input_params:
            raw_img = input_params.get("image")
            while isinstance(raw_img, list) and len(raw_img) == 1:
                raw_img = raw_img[0]
            if isinstance(raw_img, (dict, str, bytes, bytearray)):
                options = dict(input_params)
                options["modality"] = "image"
                cache_key = (
                    self._member_cache_key(raw_img, options)
                    if encode_cache_enabled(self.cache_env)
                    else None
                )
                member = VisionBatchMember(raw_img, options, cache_key)
            else:
                member = await self._resource_hook("_prepare_member", input_params)
        else:
            member = await self._resource_hook("_prepare_member", input_params)
        cached = (
            (await self._resource_hook("_query_cached_result", meta, member.cache_key))
            if member.cache_key is not None
            else None
        )
        if self._pipeline.stopping.is_set():
            raise asyncio.CancelledError("vision encoder is stopping")
        if cached is not None:
            return DynamicBatchAdmission.complete(
                (await self._resource_hook("_wrap_result", meta, cached, pool_backed=True))
            )
        prepared = await self._pipeline.prepare(member, self.hook.prepare, meta)
        return DynamicBatchAdmission.enqueue(prepared)


__all__ = ["SmolVLAVisionEncoderHook", "SmolVLAVisionEncoderRole"]
