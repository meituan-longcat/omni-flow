"""Model-independent image-decoder lifecycle and the VAE latent ABI."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import threading
import time
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence

from PIL import Image
import torch

from omni_flow.compute_flow.decoder.graph import create_decoder_graph_runner
from omni_flow.compute_flow.utils.device import create_device_adapter
from omni_flow.compute_flow.utils.modeling import ModelLoadMixin
from omni_flow.control_flow.roles.role import RequestMeta, RoleImpl

logger = logging.getLogger(__name__)


def _cuda_module_profile_enabled() -> bool:
    return os.environ.get("OMNI_FLOW_CUDA_MODULE_PROFILE", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _profile_print(message: str) -> None:
    """Emit profiler output even when a deployed role filters INFO logs."""

    print(message, flush=True)


def _unwrap_singleton(value: Any) -> Any:
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


@dataclass
class ImageDecoderOutput:
    """One decoded image and the graph field used to publish its path.

    A model implementation may return either ``image`` and let the common role
    persist it, or return an existing ``path``. ``filename`` is relative to the
    configured output directory unless it is absolute.
    """

    image: torch.Tensor | Image.Image | None = None
    path: str | None = None
    filename: str | None = None
    output_name: str | None = None


@dataclass(frozen=True)
class VaeDecoderRequest:
    """One normalized latent request admitted to a decoder batch."""

    latent: torch.Tensor
    metadata: Mapping[str, Any]


@dataclass
class VaeDecoderBatch:
    """One model batch and the request-order split metadata."""

    tensors: Dict[str, torch.Tensor]
    metadata: Dict[str, Any]


def save_image(
    image: torch.Tensor | Image.Image,
    path: str,
    *,
    png_compress_level: int = 1,
) -> None:
    """Persist a PIL image or CHW/NCHW float tensor as lossless PNG.

    Tensor inputs are quantized before the device-to-host transfer.  A decoded
    RGB image therefore transfers three bytes per pixel instead of twelve for
    the previous float32 CPU conversion.  PNG level 1 remains lossless while
    avoiding the disproportionately expensive default level 6 encoder path.
    """

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if isinstance(image, Image.Image):
        image.save(path, format="PNG", compress_level=png_compress_level)
        return
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"unsupported decoded image type: {type(image)!r}")

    tensor = image.detach()
    if tensor.dim() == 4:
        if int(tensor.shape[0]) != 1:
            raise ValueError(
                "VAE decoder can persist one image per result; "
                f"received batch shape {tuple(tensor.shape)}"
            )
        tensor = tensor[0]
    if tensor.dim() != 3:
        raise ValueError(
            f"decoded image must be CHW or 1xCHW, got {tuple(tensor.shape)}"
        )
    if tensor.shape[0] not in (1, 3, 4):
        raise ValueError(
            f"decoded image must have 1, 3 or 4 channels, got {tensor.shape[0]}"
        )
    if bool((tensor.min() < 0).item()):
        tensor = (tensor + 1.0) / 2.0
    # Keep normalization in the decoder output dtype for compatibility, then
    # quantize on its current device so only a compact uint8 image crosses to
    # the CPU. torch.round and NumPy round both use round-to-nearest-even.
    tensor = tensor.clamp(0, 1).to(torch.float32).mul_(255.0).round_().to(torch.uint8)
    array = tensor.permute(1, 2, 0).contiguous().cpu().numpy()
    if array.shape[-1] == 1:
        array = array[..., 0]
    Image.fromarray(array).save(
        path, format="PNG", compress_level=png_compress_level
    )


@dataclass(frozen=True)
class ImageDecoderRequest:
    """Protocol-neutral request admitted to an image decoder batch."""

    payload: Any
    metadata: Mapping[str, Any]


@dataclass
class ImageDecoderBatch:
    """Protocol-neutral tensor batch plus request-order metadata."""

    tensors: Dict[str, torch.Tensor]
    metadata: Dict[str, Any]


class ImageDecoderRole(ModelLoadMixin, RoleImpl):
    """Common actor shell for batched image decoders.

    This class owns actor/model lifecycle, shared-memory materialization,
    exact-contract bucketing, optional device-graph replay and image
    persistence. Subclasses own the input protocol and model math. In
    particular, discrete visual-token decoders do not need to pretend that
    their input is a VAE latent.
    """

    default_output_name = "image_b64"
    default_output_dir: str | None = None
    flatten_inputs = False

    def __init__(self, name: str, graph_path: str, config: Dict, **kwargs) -> None:
        for noisy in (
            "omni_flow.data_flow.memory_manager_client",
            "omni_flow.data_flow.global_params_memory_pool.meta_manager",
            "omni_flow.utils.zmq_server",
        ):
            logging.getLogger(noisy).setLevel(logging.WARNING)

        self.backend_params = dict((config or {}).get("backend_params", {}) or {})
        self.backend_params.pop("role_io", None)
        self._release_cuda_cache_after_decode = bool(
            self.backend_params.pop("release_cuda_cache_after_decode", False)
        )
        self._png_compress_level = int(
            self.backend_params.pop("png_compress_level", 1)
        )
        if not 0 <= self._png_compress_level <= 9:
            raise ValueError("png_compress_level must be in [0, 9]")
        self._cudnn_benchmark = bool(
            self.backend_params.pop("cudnn_benchmark", False)
        )
        self.model_path = str(
            self.backend_params.get("model_path")
            or os.environ.get("OMNI_FLOW_MODEL_ROOT")
            or ""
        )
        dtype_name = str(
            self.backend_params.get("dtype")
            or os.environ.get("IMAGE_DECODER_COMPUTE_DTYPE")
            or "bfloat16"
        ).lower()
        try:
            self.dtype = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }[dtype_name]
        except KeyError as exc:
            raise ValueError(
                f"unsupported image decoder dtype: {dtype_name!r}"
            ) from exc
        self.device_adapter = create_device_adapter(self.backend_params.get("device"))
        self.device = self.device_adapter.device
        self.graph_runner = create_decoder_graph_runner(
            self.device,
            enabled=bool(self.backend_params.get("enable_cuda_graph", False)),
            warmup_steps=int(
                self.backend_params.get("cuda_graph_warmup_steps", 2)
            ),
        )
        self.output_name = str(
            self.backend_params.get("output_name") or self.default_output_name
        )
        configured_output_dir = self.backend_params.get("output_dir")
        if configured_output_dir is None:
            configured_output_dir = self.default_output_dir
        if configured_output_dir is None:
            configured_output_dir = os.environ.get(
                "OMNI_FLOW_IMAGE_DECODER_OUTPUT_DIR",
                os.environ.get(
                    "OMNI_FLOW_VAE_DECODER_OUTPUT_DIR",
                    os.environ.get(
                        "OMNI_FLOW_DIFFUSION_OUTPUT_DIR",
                        "/tmp/omni_flow_diffusion_outputs",
                    ),
                ),
            )
        self.output_dir = str(configured_output_dir)
        self._decoder_lock = threading.Lock()
        self._decoder_initialized = False
        self._forward_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"{name}-image-decode"
        )

        super().__init__(
            name=name,
            graph_path=graph_path,
            config=config,
            only_master_serve=False,
            **kwargs,
        )
        self.initialize_model_loader(self.memory_manager)
        self.wait_lower_order_roles_ready()
        self.device_adapter.activate()
        if self.device.type == "cuda" and self._cudnn_benchmark:
            # Decoder actors are process-isolated, so this only affects the
            # model explicitly opting in. Static image/video buckets can then
            # reuse cuDNN's selected convolution algorithms after warmup.
            torch.backends.cudnn.benchmark = True
        self._ensure_decoder()
        self.start()

    def _ensure_decoder(self) -> None:
        if self._decoder_initialized:
            return
        with self._decoder_lock:
            if self._decoder_initialized:
                return
            self._initialize_decoder()
            self._decoder_initialized = True

    @abstractmethod
    def _initialize_decoder(self) -> None:
        """Load model-specific decoder components."""

    @abstractmethod
    def _normalize_decode_request(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> Any | None:
        """Normalize one graph input, or return ``None`` to skip decoding."""

    def _collate_decode_requests(
        self, requests: Sequence[Any]
    ) -> ImageDecoderBatch:
        """Collate one bucket. Model protocols must implement this hook."""

        del requests
        raise NotImplementedError(
            f"{type(self).__name__} must implement _collate_decode_requests"
        )

    def _decode_batch(self, batch: ImageDecoderBatch) -> Any:
        """Run one homogeneous image-decoder batch."""

        del batch
        raise NotImplementedError(
            f"{type(self).__name__} must implement _decode_batch"
        )

    def _decode_graph_key(self, batch: ImageDecoderBatch) -> tuple[Any, ...] | None:
        """Return a static decoder bucket, or ``None`` for eager execution."""

        del batch
        return None

    def _decode_graph_forward(
        self, tensors: Mapping[str, torch.Tensor]
    ) -> Any:
        """Pure tensor forward used by optional device graph runners."""

        raise NotImplementedError

    @abstractmethod
    def _decode_bucket_key(self, request: Any) -> tuple[Any, ...]:
        """Return the correctness bucket used by dynamic batching."""

    def _split_decode_batch(
        self,
        output: Any,
        batch: ImageDecoderBatch,
        metas: Sequence[RequestMeta],
    ) -> List[ImageDecoderOutput | None]:
        """Restore request order after one homogeneous model batch."""

        del batch
        if isinstance(output, (list, tuple)):
            values = list(output)
        elif (
            torch.is_tensor(output)
            and output.ndim > 0
            and output.shape[0] == len(metas)
        ):
            values = list(output.unbind(0))
        else:
            values = [output]
        normalized: List[ImageDecoderOutput | None] = []
        for value in values:
            if value is None or isinstance(value, ImageDecoderOutput):
                normalized.append(value)
            else:
                normalized.append(ImageDecoderOutput(image=value))
        return normalized

    def _decode_request_group(
        self,
        metas: Sequence[RequestMeta],
        requests: Sequence[Any],
    ) -> List[ImageDecoderOutput | None]:
        """Execute one exact-shape group on the actor's model thread."""

        profile = _cuda_module_profile_enabled()
        group_started = time.perf_counter()
        self.device_adapter.activate()
        batch = self._collate_decode_requests(requests)
        collate_finished = time.perf_counter()
        batch.metadata["metas"] = list(metas)
        context = self.device_adapter.autocast(
            dtype=self.dtype, enabled=self.device.type != "cpu"
        )
        cuda_profile = self.device.type == "cuda" and profile
        start_event = end_event = None
        if cuda_profile:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
        with torch.inference_mode(), context:
            if start_event is not None:
                start_event.record()
            graph_key = self._decode_graph_key(batch)
            if graph_key is None:
                output = self._decode_batch(batch)
            else:
                if not self.graph_runner.is_captured(graph_key):
                    self.graph_runner.capture(
                        graph_key, batch.tensors, self._decode_graph_forward
                    )
                output = self.graph_runner.run(
                    graph_key, batch.tensors, self._decode_graph_forward
                )
            if end_event is not None:
                end_event.record()
                end_event.synchronize()
                _profile_print(
                    "[vae_decoder.cuda_profile] "
                    f"role={type(self).__name__} batch={len(requests)} "
                    f"decode_ms={start_event.elapsed_time(end_event):.3f} "
                    "shapes="
                    f"{sorted(tuple(tensor.shape) for tensor in batch.tensors.values() if torch.is_tensor(tensor))}"
                )
        decode_finished = time.perf_counter()
        release_started = decode_finished
        if (
            self.device.type == "cuda"
            and getattr(self, "_release_cuda_cache_after_decode", False)
        ):
            # A decoder actor co-located with a backbone cannot lend PyTorch
            # allocator blocks to the other process. Release transient VAE
            # workspace after the kernels finish so the next backbone step
            # sees the physical memory instead of an idle private cache.
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        release_finished = time.perf_counter()
        results = self._split_decode_batch(output, batch, metas)
        split_finished = time.perf_counter()
        if profile:
            _profile_print(
                "[vae_decoder.profile] "
                f"role={type(self).__name__} batch={len(requests)} "
                f"collate_ms={(collate_finished - group_started) * 1000:.3f} "
                f"decode_wall_ms={(decode_finished - collate_finished) * 1000:.3f} "
                f"release_cache_ms={(release_finished - release_started) * 1000:.3f} "
                f"split_ms={(split_finished - release_finished) * 1000:.3f} "
                f"total_ms={(split_finished - group_started) * 1000:.3f}"
            )
        if len(results) != len(requests):
            raise RuntimeError(
                f"image decoder returned {len(results)} results for "
                f"{len(requests)} requests"
            )
        return results

    def _real_input_params(self, input_params: Dict[str, Any]) -> Mapping[str, Any]:
        try:
            return self.memory_manager.get_real_tensor(
                input_params, flatten=self.flatten_inputs
            )
        except TypeError:
            # Test adapters and older MemoryManager implementations do not
            # expose the optional flatten keyword.
            return self.memory_manager.get_real_tensor(input_params)

    @staticmethod
    def _default_filename(meta: RequestMeta) -> str:
        session_id = meta.session_id or "sess"
        rid = meta.gc_id or "request"
        return f"{session_id}_{rid[-8:]}.png"

    def _resolve_output_path(self, meta: RequestMeta, result: ImageDecoderOutput) -> str:
        if result.path:
            return result.path
        filename = result.filename or self._default_filename(meta)
        if not filename.lower().endswith(".png"):
            filename = f"{filename}.png"
        if os.path.isabs(filename) or not self.output_dir:
            return filename
        return os.path.join(self.output_dir, filename)

    def _publish_result(
        self, meta: RequestMeta, result: ImageDecoderOutput | None
    ) -> Dict[str, Any]:
        """Persist one decoded result and make its path graph-visible."""

        if result is None:
            return {}
        if not isinstance(result, ImageDecoderOutput):
            raise TypeError(
                "image decoder implementations must return "
                "ImageDecoderOutput or None, "
                f"got {type(result)!r}"
            )
        profile = _cuda_module_profile_enabled()
        publish_started = time.perf_counter()
        output_path = self._resolve_output_path(meta, result)
        if result.image is not None:
            save_image(
                result.image,
                output_path,
                png_compress_level=getattr(self, "_png_compress_level", 1),
            )
        elif not result.path:
            raise ValueError("ImageDecoderOutput must provide image or path")
        logger.info(
            "[%s] decoded rid=%s output=%s",
            type(self).__name__,
            meta.gc_id,
            output_path,
        )
        save_finished = time.perf_counter()
        wrapped = self.memory_manager.wrap_output_for_return(
            {result.output_name or self.output_name: output_path}
        )
        if profile:
            _profile_print(
                "[image_decoder.publish_profile] "
                f"role={type(self).__name__} rid={meta.gc_id} "
                f"save_ms={(save_finished - publish_started) * 1000:.3f} "
                f"wrap_ms={(time.perf_counter() - save_finished) * 1000:.3f}"
            )
        return wrapped

    async def _decode_dynamic_batch(
        self, batch: Mapping[Any, tuple[RequestMeta, Any]]
    ) -> Dict[Any, Dict[str, Any]]:
        """Decode admitted requests in protocol-defined correctness buckets."""

        profile = _cuda_module_profile_enabled()
        dynamic_started = time.perf_counter()
        self._ensure_decoder()
        dispatch_ids = list(batch)
        metas = [batch[dispatch_id][0] for dispatch_id in dispatch_ids]
        loop = asyncio.get_running_loop()

        def materialize_requests():
            values = [
                self._real_input_params(batch[dispatch_id][1])
                for dispatch_id in dispatch_ids
            ]
            return [
                self._normalize_decode_request(meta, item)
                for meta, item in zip(metas, values)
            ]

        requests = await loop.run_in_executor(
            self._forward_executor, materialize_requests
        )
        materialize_finished = time.perf_counter()
        results: List[ImageDecoderOutput | None] = [None] * len(dispatch_ids)
        groups: Dict[tuple[Any, ...], List[int]] = {}
        for index, request in enumerate(requests):
            if request is None:
                continue
            key = self._decode_bucket_key(request)
            groups.setdefault(key, []).append(index)
        for indices in groups.values():
            group_results = await loop.run_in_executor(
                self._forward_executor,
                self._decode_request_group,
                [metas[index] for index in indices],
                [requests[index] for index in indices],
            )
            for index, result in zip(indices, group_results):
                results[index] = result

        published = await loop.run_in_executor(
            self._forward_executor,
            lambda: [
                self._publish_result(meta, result)
                for meta, result in zip(metas, results)
            ],
        )
        if profile:
            _profile_print(
                "[image_decoder.dynamic_profile] "
                f"role={type(self).__name__} batch={len(dispatch_ids)} "
                f"materialize_ms={(materialize_finished - dynamic_started) * 1000:.3f} "
                f"decode_publish_ms={(time.perf_counter() - materialize_finished) * 1000:.3f} "
                f"total_ms={(time.perf_counter() - dynamic_started) * 1000:.3f}"
            )
        return dict(zip(dispatch_ids, published))

    async def decode(self, batch_or_meta, input_or_batch_rid=None):
        """Decode one request or one framework-managed dynamic batch."""

        is_single = isinstance(batch_or_meta, RequestMeta)
        batch = (
            {"single": (batch_or_meta, input_or_batch_rid)}
            if is_single
            else batch_or_meta
        )
        output = await self._decode_dynamic_batch(batch)
        return output["single"] if is_single else output

    def stop(self) -> None:
        self._decoder_initialized = False
        try:
            super().stop()
        finally:
            executor = getattr(self, "_forward_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)


class VaeDecoderRole(ImageDecoderRole):
    """Image decoder specialization for the latent + JSON metadata ABI."""

    latent_input_name = "latent"
    metadata_input_name = "decode_metadata_json"

    def _normalize_decode_request(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> VaeDecoderRequest:
        del meta
        latent = _unwrap_singleton(input_params.get(self.latent_input_name))
        if not torch.is_tensor(latent):
            raise ValueError(
                f"VAE decoder input is missing {self.latent_input_name!r}"
            )
        metadata = _unwrap_singleton(input_params.get(self.metadata_input_name))
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        elif metadata is None:
            metadata = {}
        if not isinstance(metadata, Mapping):
            raise TypeError("decode metadata must be a JSON object")
        return VaeDecoderRequest(latent=latent, metadata=dict(metadata))

    def _collate_decode_requests(
        self, requests: Sequence[VaeDecoderRequest]
    ) -> VaeDecoderBatch:
        """Stack a homogeneous latent bucket without spatial padding."""

        if not requests:
            raise ValueError("VAE decoder batch cannot be empty")
        shapes = {tuple(request.latent.shape) for request in requests}
        if len(shapes) != 1:
            raise ValueError(
                "default VAE decoder collation requires one latent shape, got "
                f"{sorted(shapes)}"
            )
        latents = torch.stack(
            [request.latent for request in requests], dim=0
        ).to(device=self.device, dtype=self.dtype, non_blocking=True)
        return VaeDecoderBatch(
            tensors={"latents": latents},
            metadata={"requests": list(requests)},
        )

    def _decode_bucket_key(self, request: VaeDecoderRequest) -> tuple[Any, ...]:
        return (tuple(request.latent.shape), str(request.latent.dtype))

    def _decode_to_output(
        self, meta: RequestMeta, input_params: Mapping[str, Any]
    ) -> ImageDecoderOutput | None:
        """Single-request convenience used by lightweight unit tests."""

        request = self._normalize_decode_request(meta, input_params)
        return self._decode_request_group([meta], [request])[0]


# Existing model implementations import this name. It is the same generic
# image result object; only the request/batch ABI is VAE-specific.
VaeDecoderOutput = ImageDecoderOutput


__all__ = [
    "ImageDecoderBatch",
    "ImageDecoderOutput",
    "ImageDecoderRequest",
    "ImageDecoderRole",
    "VaeDecoderOutput",
    "VaeDecoderBatch",
    "VaeDecoderRequest",
    "VaeDecoderRole",
    "save_image",
]
