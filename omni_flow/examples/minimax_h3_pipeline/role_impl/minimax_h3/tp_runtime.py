# SPDX-License-Identifier: Apache-2.0
"""Two-or-more-rank tensor-parallel H3 request runtime.

The parent OmniFlow Role owns admission and request lifecycle.  Long-lived
rank workers own one CUDA device, one checkpoint shard and one process-group
member.  Every rank executes the same request-local H3 loop; only rank zero
returns latents to the Role.  This keeps scheduler and graph semantics out of
the distributed model leaf while using the repository's generic TP layers and
MemoryManager shared-weight entry point.
"""

from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import multiprocessing
import os
from pathlib import Path
from queue import Empty
import tempfile
import time
import traceback
from typing import Any
from uuid import uuid4

import torch

from omni_flow.compute_flow.diffusion.config import (
    CacheDitConfig,
    CompileConfig,
    OffloadConfig,
    QuantizationConfig,
)
from omni_flow.compute_flow.diffusion.runtime.offload import OffloadReport
from omni_flow.compute_flow.diffusion.runtime.quantization import QuantizationReport
from omni_flow.compute_flow.diffusion.runtime.rendezvous import (
    BoundedBatchRendezvous,
)
from omni_flow.compute_flow.diffusion.runtime.abort import RequestAbortToken
from omni_flow.compute_flow.diffusion.runtime.distributed import (
    RankConvergentAbortVector,
    torch_max_reduce_abort_flags,
)

from .runtime import (
    H3GenerateSpec,
    H3GenerationRuntime,
    H3LatentResult,
    H3NativeModelDenoiser,
    H3ReferenceCondition,
    H3RuntimeError,
    H3TextCondition,
    H3VisualCondition,
)


class H3DistributedError(RuntimeError):
    """Raised when the TP worker group cannot prove a converged result."""


@dataclass(frozen=True, slots=True)
class H3DistributedMetrics:
    baseline_allocated_by_rank: tuple[int, ...]
    peak_allocated_by_rank: tuple[int, ...]
    local_weight_bytes_by_rank: tuple[int, ...]
    cuda_graph_captures_by_rank: tuple[int, ...] = ()
    cuda_graph_replays_by_rank: tuple[int, ...] = ()
    step_batches_by_rank: tuple[int, ...] = ()
    step_rows_by_rank: tuple[int, ...] = ()
    offload_prefetches_by_rank: tuple[int, ...] = ()
    offload_evictions_by_rank: tuple[int, ...] = ()

    @property
    def baseline_allocated_bytes(self) -> int:
        return max(self.baseline_allocated_by_rank, default=0)

    @property
    def peak_allocated_bytes(self) -> int:
        return max(self.peak_allocated_by_rank, default=0)


@dataclass(frozen=True, slots=True)
class _ParentRequest:
    spec: H3GenerateSpec
    text: H3TextCondition
    visual: H3VisualCondition | None
    reference: H3ReferenceCondition | None
    abort_token: RequestAbortToken | None


@dataclass(frozen=True, slots=True)
class _WorkerConfig:
    component_path: str
    world_size: int
    tensor_parallel_size: int
    sequence_parallel_size: int
    device_kind: str
    shared_weights: bool
    init_method: str
    attention_backend: str
    sequence_parallel: bool
    sequence_parallel_mode: str
    cache_dit: CacheDitConfig | None
    compile_mode: str
    compile_fallback_policy: str
    compile_config: CompileConfig
    quantization_config: QuantizationConfig
    offload_config: OffloadConfig
    max_batch_rows: int
    max_batch_total_tokens: int
    batch_wait_ms: float


class _BatchAbortFlag:
    def __init__(self, coordinator: RankConvergentAbortVector, index: int) -> None:
        self.coordinator = coordinator
        self.index = index

    @property
    def requested(self) -> bool:
        return self.coordinator.requested(self.index)


class _NoPrepareDenoiser:
    """Force request-static projections into the fused distributed forward."""

    def __init__(self, denoiser: Any) -> None:
        self.denoiser = denoiser

    @property
    def num_layers(self) -> int:
        return int(getattr(self.denoiser, "num_layers", 0))

    def __call__(self, packed: Any) -> Any:
        return self.denoiser(packed)


def _request_denoiser(
    request_count: int,
    *,
    exact: Any,
    batched: Any,
) -> Any:
    """Keep singleton commands on the checkpoint's exact numerical path.

    Hiding the static preparation methods is necessary while multiple request
    threads rendezvous inside one distributed command: otherwise TP ranks can
    enter projection collectives in a different thread order.  A singleton
    command has no such ordering hazard, and routing it through the fused path
    needlessly recomputes text/rotary projections on every denoise step.  That
    changed BF16 reduction order even though no physical fusion occurred.
    """

    if request_count <= 0:
        raise H3DistributedError("worker command must contain a request")
    return exact if request_count == 1 else batched


def _cpu_text(value: H3TextCondition) -> H3TextCondition:
    return H3TextCondition(
        value.embeddings.detach().cpu().contiguous().clone(),
        value.token_tags.detach().cpu().contiguous().clone(),
    )


def _cpu_visual(value: H3VisualCondition | None) -> H3VisualCondition | None:
    if value is None:
        return None
    return H3VisualCondition(
        value.rows.detach().cpu().contiguous().clone(), value.keyframe_indices
    )


def _cpu_reference(
    value: H3ReferenceCondition | None,
) -> H3ReferenceCondition | None:
    if value is None:
        return None
    return H3ReferenceCondition(
        value.blocks,
        value.visual_rows.detach().cpu().contiguous().clone(),
        value.audio_rows.detach().cpu().contiguous().clone(),
    )


def _tp_worker(
    rank: int,
    config: _WorkerConfig,
    command_queue: Any,
    result_queue: Any,
    abort_flags: Any,
) -> None:
    import torch.distributed as dist

    initialized = False
    try:
        from omni_flow.compute_flow.utils.device import (
            DeviceAdapter,
            get_device_backend,
        )

        try:
            device_backend = get_device_backend(config.device_kind)
        except ValueError as error:
            raise H3DistributedError(
                f"unsupported H3 TP device kind: {config.device_kind}"
            ) from error
        if config.device_kind == "cpu":
            device = torch.device("cpu")
        else:
            if (
                not device_backend.is_available()
                or device_backend.device_count() < config.world_size
            ):
                raise H3DistributedError(
                    f"visible {config.device_kind} devices are fewer than world_size"
                )
            device = torch.device(config.device_kind, rank)
        device_adapter = DeviceAdapter(device)
        device_adapter.activate()
        backend = device_adapter.distributed_backend()
        dist.init_process_group(
            backend,
            init_method=config.init_method,
            rank=rank,
            world_size=config.world_size,
        )
        initialized = True

        from omni_flow.compute_flow.diffusion.parallel.contracts import (
            ParallelTopology,
        )
        from omni_flow.compute_flow.diffusion.parallel.torch_mesh import (
            materialize_torch_mesh,
        )
        from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext

        from .loading import load_managed_h3_transformer
        from .native import configure_h3_compile

        manager: object
        if config.shared_weights:
            from omni_flow.data_flow.client import manager_class

            manager = manager_class()()
        else:
            manager = object()
        mesh = materialize_torch_mesh(
            ParallelTopology(
                tp_size=config.tensor_parallel_size,
                sp_size=config.sequence_parallel_size,
            ),
            global_rank=rank,
        )
        tp_group = mesh.axis("tp")
        sp_group = mesh.axis("sp")
        context = TensorParallelContext(
            tp_group.world_size,
            tp_group.local_rank,
            tp_group.process_group,
        )
        sequence_context = TensorParallelContext(
            sp_group.world_size,
            sp_group.local_rank,
            sp_group.process_group,
        )
        model = load_managed_h3_transformer(
            config.component_path,
            device=device,
            memory_manager=manager,
            shared_weights=config.shared_weights,
            quantization_config=config.quantization_config,
            tp_context=context,
            attention_backend=config.attention_backend,
            sequence_parallel=config.sequence_parallel,
            sequence_parallel_context=(
                sequence_context if config.sequence_parallel else None
            ),
            sequence_parallel_mode=config.sequence_parallel_mode,
        )
        from .optimization import configure_h3_offload

        quantization_report = model._omni_flow_quantization_report
        model = configure_h3_compile(
            model,
            mode=("regional" if config.compile_mode == "regional" else "eager"),
            fallback_policy=config.compile_fallback_policy,
        )
        offload_report = configure_h3_offload(
            model, config.offload_config, device=device
        )
        denoiser: Any = H3NativeModelDenoiser(model)
        if config.compile_mode == "cuda_graph":
            from .optimization import H3CUDAGraphDenoiser

            denoiser = H3CUDAGraphDenoiser(denoiser, config.compile_config)
        step_batcher = None
        batched_denoiser = denoiser
        if config.max_batch_rows > 1:
            from .batching import H3StepBatchingDenoiser

            step_batcher = H3StepBatchingDenoiser(
                denoiser,
                max_batch_rows=config.max_batch_rows,
                max_batch_total_tokens=config.max_batch_total_tokens,
                batch_wait_ms=config.batch_wait_ms,
            )
            batched_denoiser = _NoPrepareDenoiser(step_batcher)
        local_weight_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        )
        result_queue.put(
            (
                "ready",
                rank,
                local_weight_bytes,
                model.resolved_attention_backend,
                quantization_report,
                offload_report,
            )
        )

        while True:
            command = command_queue.get()
            if not isinstance(command, tuple) or not command:
                raise H3DistributedError("TP worker received an invalid command")
            if command[0] == "close":
                break
            if command[0] != "generate_batch" or len(command) != 2:
                raise H3DistributedError("TP worker received an unknown command")
            requests = tuple(command[1])
            request_ids = tuple(str(item[0]) for item in requests)
            coordinator = RankConvergentAbortVector(
                request_ids,
                read_flag=lambda request_id: bool(abort_flags.get(request_id, False)),
                reduce_flags=lambda values: torch_max_reduce_abort_flags(
                    values, device=device
                ),
            )
            try:
                if device_adapter.is_accelerator:
                    device_adapter.synchronize()
                    baseline = device_adapter.memory_allocated()
                    device_adapter.reset_peak_memory_stats()
                else:
                    baseline = 0

                def generate(index: int) -> H3LatentResult:
                    request_id, spec, text, visual, reference, _generation = requests[
                        index
                    ]
                    runtime = H3GenerationRuntime(
                        _request_denoiser(
                            len(requests), exact=denoiser, batched=batched_denoiser
                        ),
                        device=device,
                        cache_dit=config.cache_dit,
                    )
                    return runtime.generate_latents(
                        spec,
                        text,
                        visual=visual,
                        reference=reference,
                        abort_token=_BatchAbortFlag(coordinator, index),
                    )

                with ThreadPoolExecutor(max_workers=len(requests)) as pool:
                    futures = tuple(
                        pool.submit(generate, index) for index in range(len(requests))
                    )
                    outcomes: tuple[H3LatentResult | BaseException, ...] = tuple(
                        (
                            future.result()
                            if future.exception() is None
                            else future.exception()
                        )
                        for future in futures
                    )
                if device_adapter.is_accelerator:
                    device_adapter.synchronize()
                    peak = device_adapter.max_memory_allocated()
                else:
                    peak = 0
                for request_id, outcome in zip(request_ids, outcomes):
                    if isinstance(outcome, BaseException):
                        kind = (
                            "aborted"
                            if bool(abort_flags.get(request_id, False))
                            and isinstance(outcome, H3RuntimeError)
                            else "error"
                        )
                        result_queue.put(
                            (
                                kind,
                                request_id,
                                rank,
                                repr(outcome),
                                "worker batch error",
                            )
                        )
                        continue
                    video_check = outcome.video_latent.double()
                    audio_check = outcome.audio_latent.double()
                    checksum = (
                        float(video_check.sum().item()),
                        float(video_check.square().sum().item()),
                        float(audio_check.sum().item()),
                        float(audio_check.square().sum().item()),
                    )
                    payload = None
                    if rank == 0:
                        payload = replace(
                            outcome,
                            video_latent=outcome.video_latent.detach()
                            .cpu()
                            .contiguous(),
                            audio_latent=outcome.audio_latent.detach()
                            .cpu()
                            .contiguous(),
                        )
                    result_queue.put(
                        (
                            "result",
                            request_id,
                            rank,
                            payload,
                            baseline,
                            peak,
                            checksum,
                            {
                                "cuda_graph_captures": int(
                                    getattr(
                                        getattr(denoiser, "runner", None),
                                        "capture_count",
                                        0,
                                    )
                                ),
                                "cuda_graph_replays": int(
                                    getattr(
                                        getattr(denoiser, "runner", None),
                                        "replay_count",
                                        0,
                                    )
                                ),
                                "step_batches": int(
                                    getattr(step_batcher, "dispatched_batches", 0)
                                ),
                                "step_rows": int(
                                    getattr(step_batcher, "dispatched_rows", 0)
                                ),
                                "offload_prefetches": int(
                                    getattr(
                                        getattr(
                                            model, "layer_offload_controller", None
                                        ),
                                        "prefetch_count",
                                        0,
                                    )
                                ),
                                "offload_evictions": int(
                                    getattr(
                                        getattr(
                                            model, "layer_offload_controller", None
                                        ),
                                        "evict_count",
                                        0,
                                    )
                                ),
                            },
                        )
                    )
            except BaseException as exc:
                for request_id in request_ids:
                    result_queue.put(
                        ("error", request_id, rank, repr(exc), traceback.format_exc())
                    )
        if step_batcher is not None:
            step_batcher.close()
    except BaseException as exc:
        result_queue.put(("startup_error", rank, repr(exc), traceback.format_exc()))
    finally:
        if initialized:
            try:
                dist.destroy_process_group()
            except BaseException:
                pass


class H3DistributedRuntime:
    """Parent-side owner for a long-lived H3 tensor-parallel worker group."""

    def __init__(
        self,
        component_path: str | Path,
        *,
        tensor_parallel_size: int,
        sequence_parallel_size: int = 1,
        shared_weights: bool,
        device_kind: str = "cuda",
        startup_timeout_seconds: float = 1800.0,
        request_timeout_seconds: float = 1800.0,
        attention_backend: str = "sdpa",
        sequence_parallel: bool = False,
        sequence_parallel_mode: str = "ulysses",
        cache_dit: CacheDitConfig | None = None,
        compile_mode: str = "eager",
        compile_fallback_policy: str = "error",
        compile_config: CompileConfig | None = None,
        quantization_config: QuantizationConfig | None = None,
        offload_config: OffloadConfig | None = None,
        max_batch_rows: int = 1,
        max_batch_total_tokens: int = 70_000,
        batch_wait_ms: float = 2.0,
    ) -> None:
        for name, value in (
            ("tensor_parallel_size", tensor_parallel_size),
            ("sequence_parallel_size", sequence_parallel_size),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise H3DistributedError(f"{name} must be positive")
        world_size = tensor_parallel_size * sequence_parallel_size
        if world_size < 2:
            raise H3DistributedError(
                "distributed H3 runtime requires TP or SP size greater than one"
            )
        from omni_flow.compute_flow.utils.device import registered_device_types

        if device_kind not in registered_device_types():
            raise H3DistributedError(
                f"device_kind must be one of {registered_device_types()}"
            )
        if startup_timeout_seconds <= 0 or request_timeout_seconds <= 0:
            raise H3DistributedError("TP timeouts must be positive")
        if sequence_parallel != (sequence_parallel_size > 1):
            raise H3DistributedError(
                "sequence_parallel flag and sequence_parallel_size disagree"
            )
        from omni_flow.compute_flow.diffusion.parallel.sp import normalize_sp_mode

        sequence_parallel_mode = normalize_sp_mode(sequence_parallel_mode).value
        if cache_dit is not None and not isinstance(cache_dit, CacheDitConfig):
            raise H3DistributedError("cache_dit must be CacheDitConfig")
        if compile_config is None:
            compile_config = CompileConfig.from_mapping(
                {
                    "mode": compile_mode,
                    "fallback_policy": compile_fallback_policy,
                    "max_capture_buckets": 8,
                }
            )
        if not isinstance(compile_config, CompileConfig):
            raise H3DistributedError("compile_config must be CompileConfig")
        quantization_config = quantization_config or QuantizationConfig()
        offload_config = offload_config or OffloadConfig()
        if not isinstance(quantization_config, QuantizationConfig):
            raise H3DistributedError("quantization_config must be QuantizationConfig")
        if not isinstance(offload_config, OffloadConfig):
            raise H3DistributedError("offload_config must be OffloadConfig")
        if max_batch_rows <= 0 or max_batch_total_tokens <= 0 or batch_wait_ms < 0:
            raise H3DistributedError("distributed batch limits are invalid")
        component = Path(component_path).expanduser().resolve(strict=True)
        if not component.is_dir():
            raise H3DistributedError("component_path must be a directory")

        self.world_size = world_size
        self.cache_dit = cache_dit
        self._cache_dit_enabled = cache_dit is not None
        self.request_timeout_seconds = float(request_timeout_seconds)
        self._context = multiprocessing.get_context("spawn")
        self._manager = self._context.Manager()
        self._abort_flags = self._manager.dict()
        self._result_queue = self._context.Queue()
        self._command_queues = tuple(
            self._context.Queue() for _ in range(self.world_size)
        )
        init_path = Path(tempfile.gettempdir()) / f"omni-flow-h3-tp-{uuid4().hex}"
        self._init_path = init_path
        config = _WorkerConfig(
            component_path=str(component),
            world_size=self.world_size,
            tensor_parallel_size=tensor_parallel_size,
            sequence_parallel_size=sequence_parallel_size,
            device_kind=device_kind,
            shared_weights=bool(shared_weights),
            init_method=f"file://{init_path}",
            attention_backend=str(attention_backend),
            sequence_parallel=bool(sequence_parallel),
            sequence_parallel_mode=sequence_parallel_mode,
            cache_dit=cache_dit,
            compile_mode=str(compile_mode),
            compile_fallback_policy=str(compile_fallback_policy),
            compile_config=compile_config,
            quantization_config=quantization_config,
            offload_config=offload_config,
            max_batch_rows=int(max_batch_rows),
            max_batch_total_tokens=int(max_batch_total_tokens),
            batch_wait_ms=float(batch_wait_ms),
        )
        self._processes = tuple(
            self._context.Process(
                target=_tp_worker,
                args=(
                    rank,
                    config,
                    self._command_queues[rank],
                    self._result_queue,
                    self._abort_flags,
                ),
                name=f"h3-tp-rank-{rank}",
            )
            for rank in range(self.world_size)
        )
        self._closed = False
        self._poisoned = False
        self._generation = 0
        self.last_metrics = H3DistributedMetrics((), (), ())
        try:
            for process in self._processes:
                process.start()
            local_weights, resolved_backends, quant_reports, offload_reports = (
                self._await_ready(float(startup_timeout_seconds))
            )
        except BaseException:
            self._terminate()
            try:
                self._manager.shutdown()
            except BaseException:
                pass
            try:
                self._init_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        self.last_metrics = H3DistributedMetrics(
            tuple(0 for _ in range(self.world_size)),
            tuple(0 for _ in range(self.world_size)),
            local_weights,
        )
        self.resolved_attention_backend = resolved_backends[0]
        if len({item.profile for item in quant_reports}) != 1:
            raise H3DistributedError(
                "H3 ranks installed different quantization profiles"
            )
        self.quantization_report = quant_reports[0]
        if len({item.mode for item in offload_reports}) != 1:
            raise H3DistributedError("H3 ranks installed different offload modes")
        self.offload_report = offload_reports[0]
        self._rendezvous = BoundedBatchRendezvous(
            self._execute_batch,
            max_rows=int(max_batch_rows),
            max_total_tokens=int(max_batch_total_tokens),
            wait_ms=float(batch_wait_ms),
            name="h3-distributed-request-rendezvous",
        )
        atexit.register(self.close)

    def _await_ready(self, timeout: float) -> tuple[
        tuple[int, ...],
        tuple[str, ...],
        tuple[QuantizationReport, ...],
        tuple[OffloadReport, ...],
    ]:
        deadline = time.monotonic() + timeout
        weights: dict[int, int] = {}
        backends: dict[int, str] = {}
        quantization: dict[int, QuantizationReport] = {}
        offload: dict[int, OffloadReport] = {}
        while len(weights) != self.world_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise H3DistributedError("timed out waiting for H3 TP workers")
            try:
                message = self._result_queue.get(timeout=min(1.0, remaining))
            except Empty:
                failed = [
                    process
                    for process in self._processes
                    if process.exitcode is not None
                ]
                if failed:
                    raise H3DistributedError(
                        f"H3 TP worker exited during startup: "
                        f"{[(item.name, item.exitcode) for item in failed]}"
                    )
                continue
            if message[0] == "ready":
                (
                    _,
                    rank,
                    local_weight_bytes,
                    resolved_backend,
                    quantization_report,
                    offload_report,
                ) = message
                weights[int(rank)] = int(local_weight_bytes)
                backends[int(rank)] = str(resolved_backend)
                quantization[int(rank)] = quantization_report
                offload[int(rank)] = offload_report
                continue
            if message[0] == "startup_error":
                _, rank, error, details = message
                raise H3DistributedError(
                    f"H3 TP rank {rank} failed startup: {error}\n{details}"
                )
            raise H3DistributedError(
                f"unexpected H3 TP startup message: {message[0]!r}"
            )
        ordered_backends = tuple(backends[rank] for rank in range(self.world_size))
        if len(set(ordered_backends)) != 1:
            raise H3DistributedError(
                f"H3 ranks resolved different attention backends: {ordered_backends}"
            )
        return (
            tuple(weights[rank] for rank in range(self.world_size)),
            ordered_backends,
            tuple(quantization[rank] for rank in range(self.world_size)),
            tuple(offload[rank] for rank in range(self.world_size)),
        )

    def generate_latents(
        self,
        spec: H3GenerateSpec,
        text: H3TextCondition,
        *,
        visual: H3VisualCondition | None = None,
        reference: H3ReferenceCondition | None = None,
        abort_token: RequestAbortToken | None = None,
    ) -> H3LatentResult:
        if self._closed or self._poisoned:
            raise H3DistributedError("H3 TP runtime is not available")
        from .math import H3ShapePlan

        shape = H3ShapePlan.build(spec.duration_seconds, spec.height, spec.width)
        condition_tokens = (
            int(visual.rows.shape[0])
            if visual is not None
            else (
                0
                if reference is None
                else int(reference.visual_rows.shape[0] + reference.audio_rows.shape[0])
            )
        )
        current_tokens = shape.current_tokens(
            text_tokens=int(text.embeddings.shape[0]),
            reference_tokens=condition_tokens,
        )
        # Schedule length is row-local metadata.  Group requests by the model
        # ABI only so different-step requests can enter the same worker batch.
        compatibility = f"h3:{spec.task}"
        return self._rendezvous.submit(
            row_key=spec.output_id,
            compatibility=compatibility,
            current_tokens=current_tokens,
            value=_ParentRequest(spec, text, visual, reference, abort_token),
        )

    def _execute_batch(
        self, requests: tuple[_ParentRequest, ...]
    ) -> tuple[H3LatentResult | BaseException, ...]:
        entries = []
        request_ids = []
        for request in requests:
            self._generation += 1
            request_id = f"{os.getpid()}-{self._generation}-{uuid4().hex}"
            request_ids.append(request_id)
            self._abort_flags[request_id] = False
            entries.append(
                (
                    request_id,
                    request.spec,
                    _cpu_text(request.text),
                    _cpu_visual(request.visual),
                    _cpu_reference(request.reference),
                    self._generation,
                )
            )
        command = ("generate_batch", tuple(entries))
        for queue in self._command_queues:
            queue.put(command)

        deadline = time.monotonic() + self.request_timeout_seconds
        by_request: dict[str, dict[int, tuple[Any, ...]]] = {
            request_id: {} for request_id in request_ids
        }
        try:
            while any(len(values) != self.world_size for values in by_request.values()):
                for request_id, request in zip(request_ids, requests):
                    if (
                        request.abort_token is not None
                        and request.abort_token.requested
                    ):
                        self._abort_flags[request_id] = True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    for request_id in request_ids:
                        self._abort_flags[request_id] = True
                    self._poisoned = True
                    self._terminate()
                    error = H3DistributedError("H3 distributed batch timed out")
                    return tuple(error for _ in requests)
                try:
                    message = self._result_queue.get(timeout=min(0.1, remaining))
                except Empty:
                    failed = [
                        process
                        for process in self._processes
                        if process.exitcode is not None
                    ]
                    if failed:
                        self._poisoned = True
                        self._terminate()
                        raise H3DistributedError(
                            f"H3 TP worker exited during request: "
                            f"{[(item.name, item.exitcode) for item in failed]}"
                        )
                    continue
                kind = message[0]
                if kind in {"result", "aborted", "error"} and message[1] in by_request:
                    by_request[message[1]][int(message[2])] = message
                    if kind == "error":
                        self._poisoned = True
                        self._terminate()
                        error = H3DistributedError(
                            f"H3 TP rank {message[2]} failed: {message[3]}\n{message[4]}"
                        )
                        return tuple(error for _ in requests)
                    continue
                self._poisoned = True
                self._terminate()
                error = H3DistributedError(
                    f"unexpected H3 TP request message: {kind!r}"
                )
                return tuple(error for _ in requests)

            outputs: list[H3LatentResult | BaseException] = []
            metric_rows = []
            for request_id in request_ids:
                values = by_request[request_id]
                if all(message[0] == "aborted" for message in values.values()):
                    outputs.append(
                        H3RuntimeError("H3 request aborted at distributed safe point")
                    )
                    continue
                if any(message[0] != "result" for message in values.values()):
                    self._poisoned = True
                    self._terminate()
                    outputs.append(
                        H3DistributedError(
                            "H3 ranks did not converge on terminal state"
                        )
                    )
                    continue
                ordered = tuple(values[rank] for rank in range(self.world_size))
                result = ordered[0][3]
                if not isinstance(result, H3LatentResult):
                    outputs.append(H3DistributedError("rank zero returned no latents"))
                    continue
                checksums = tuple(message[6] for message in ordered)
                divergent = any(
                    abs(actual - expected) > 1e-5 * max(1.0, abs(expected))
                    for checksum in checksums[1:]
                    for expected, actual in zip(checksums[0], checksum)
                )
                if divergent:
                    self._poisoned = True
                    self._terminate()
                    outputs.append(H3DistributedError("rank checksums diverged"))
                    continue
                metric_rows.append(ordered)
                outputs.append(result)
            if metric_rows:
                ordered = metric_rows[-1]
                self.last_metrics = H3DistributedMetrics(
                    tuple(int(message[4]) for message in ordered),
                    tuple(int(message[5]) for message in ordered),
                    self.last_metrics.local_weight_bytes_by_rank,
                    tuple(
                        int(message[7]["cuda_graph_captures"]) for message in ordered
                    ),
                    tuple(int(message[7]["cuda_graph_replays"]) for message in ordered),
                    tuple(int(message[7]["step_batches"]) for message in ordered),
                    tuple(int(message[7]["step_rows"]) for message in ordered),
                    tuple(int(message[7]["offload_prefetches"]) for message in ordered),
                    tuple(int(message[7]["offload_evictions"]) for message in ordered),
                )
            return tuple(outputs)
        finally:
            for request_id in request_ids:
                self._abort_flags.pop(request_id, None)

    def generate_semantic_chunks(self, *args: Any, **kwargs: Any):
        """Reuse the model-neutral H3 chunk planner over distributed forwards."""

        proxy = object.__new__(H3GenerationRuntime)
        proxy.cache_dit = self.cache_dit
        proxy.generate_latents = self.generate_latents
        return H3GenerationRuntime.generate_semantic_chunks(proxy, *args, **kwargs)

    def _terminate(self) -> None:
        for process in getattr(self, "_processes", ()):
            if process.pid is not None and process.is_alive():
                process.terminate()
        for process in getattr(self, "_processes", ()):
            if process.pid is not None:
                process.join(timeout=5)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        rendezvous = getattr(self, "_rendezvous", None)
        if rendezvous is not None:
            rendezvous.close()
        if not self._poisoned:
            for queue in self._command_queues:
                queue.put(("close",))
            for process in self._processes:
                process.join(timeout=10)
        self._terminate()
        try:
            self._manager.shutdown()
        except BaseException:
            pass
        for queue in (*self._command_queues, self._result_queue):
            try:
                queue.close()
            except (OSError, ValueError):
                pass
        try:
            self._init_path.unlink(missing_ok=True)
        except OSError:
            pass


__all__ = (
    "H3DistributedError",
    "H3DistributedMetrics",
    "H3DistributedRuntime",
)
