# SPDX-License-Identifier: Apache-2.0
"""Construction of a production stage-free model runtime."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from ..artifacts import FenceRef
from ..config import CacheAccelerationConfig
from ..backends.sglang import (
    BatchForward,
    SglangPagedKVPlanner,
    ResidentSglangEndpoint,
    SglangExecutionBackend,
)
from ..components import ComponentHandle
from ..identity import FrozenParams, stable_digest
from ..migration import (
    ModelMigrationSpec,
    build_migration_execution_domain,
    compile_migration_program,
)
from .admission import AdmissionBudget, AdmissionController
from .migration_adapter import StageFreeMigrationAdapter, StageFreeModelNumerics
from .orchestrator import DiffusionOrchestrator, ExecutionBinding
from .scheduler import DiffusionScheduler, SchedulerConfig
from .tensor_store import RuntimeTensorStore


# Give graph/IPC peers one bounded rendezvous window before dispatching a
# partially filled physical batch.  This is especially important when a
# first-step CFG prefix forward is long enough to block later actor ingress.
_CROSS_REQUEST_BATCH_WAIT_NS = 100_000_000
# Process startup, prompt tokenization and graph ingress can differ by more
# than the steady-state window. Only step zero receives this larger rendezvous;
# later denoise steps keep the low-latency steady-state wait above.
_INITIAL_CROSS_REQUEST_BATCH_WAIT_NS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class StageFreeRuntimeBundle:
    orchestrator: DiffusionOrchestrator
    adapter: StageFreeMigrationAdapter
    tensor_store: RuntimeTensorStore
    runtime: Any


def _reserve_physical_request_rows(
    backend_params: dict[str, Any], max_model_batch_rows: int
) -> None:
    """Size SGLang's req-to-token pool for expanded CFG/model rows.

    Diffusion admission counts logical requests, while a physical model batch
    may expand every request into multiple guidance branches. SGLang indexes
    its request pool by those physical rows, so logical C4 alone is too small
    for a C4, three-branch batch even when token/KV admission has succeeded.
    """

    configured = int(backend_params.get("max_running_requests", 0) or 0)
    backend_params["max_running_requests"] = max(configured, int(max_model_batch_rows))


def _extract_cache_acceleration(
    params: dict[str, Any], spec: ModelMigrationSpec
) -> CacheAccelerationConfig:
    """Remove OmniFlow-only cache policy before SGLang parses ServerArgs."""

    raw = params.pop("cache_acceleration", None)
    mode = os.environ.get("OMNI_FLOW_CACHE_DIT_MODE", "config").strip().lower()
    if mode not in {"config", "off"}:
        raise ValueError("OMNI_FLOW_CACHE_DIT_MODE must be 'config' or 'off'")
    if mode == "off":
        raw = None
    threshold_override = os.environ.get("OMNI_FLOW_CACHE_DIT_THRESHOLD")
    skips_override = os.environ.get("OMNI_FLOW_CACHE_DIT_MAX_CONTINUOUS_SKIPS")
    if mode != "off" and (threshold_override is not None or skips_override is not None):
        if raw is None:
            raise ValueError(
                "Cache-DiT tuning overrides require an enabled "
                "cache_acceleration config"
            )
        raw = dict(raw)
        cache_dit = dict(raw.get("cache_dit") or {})
        if threshold_override is not None:
            cache_dit["threshold"] = float(threshold_override)
        if skips_override is not None:
            cache_dit["max_continuous_skips"] = int(skips_override)
        raw["cache_dit"] = cache_dit
    config = (
        CacheAccelerationConfig()
        if raw is None
        else CacheAccelerationConfig.from_mapping(raw)
    )
    if config.backend != "none" and not spec.cache_dit:
        raise ValueError(
            f"{spec.model_id} does not bind Cache-DiT in its numerical forward"
        )
    return config


def build_stage_free_runtime(
    *,
    spec: ModelMigrationSpec,
    numerics: StageFreeModelNumerics,
    runtime: Any,
    batch_forward: BatchForward,
    weight_identity: str,
    model_path: str,
    max_running_requests: int = 8,
    max_inflight_requests: int | None = None,
    max_total_tokens: int = 65_536,
    max_model_batch_rows: int = 128,
    max_request_batch_size: int = 0,
    max_batched_kv_pages: int = 0,
    max_output_frames: int = 8,
    max_output_bytes: int = 1 << 30,
    sp_size: int = 1,
    enable_cross_request_batch_wait: bool = True,
    cooperative_window_seconds: float = 0.01,
    max_singleton_step_burst: int = 1,
) -> StageFreeRuntimeBundle:
    """Load one resident component and bind it to the common V2 engine."""

    runtime.load_model()
    inflight_requests = (
        max_running_requests
        if max_inflight_requests is None
        else int(max_inflight_requests)
    )
    tp_size = int(getattr(runtime, "tp_size", 1) or 1)
    domain = build_migration_execution_domain(
        spec,
        weight_identity=weight_identity,
        max_request_batch_size=(
            max_running_requests
            if max_request_batch_size == 0
            else max_request_batch_size
        ),
        max_model_batch_rows=max_model_batch_rows,
        max_total_tokens=max_total_tokens,
        max_inflight_requests=inflight_requests,
        tp_size=tp_size,
        sp_size=sp_size,
    )
    program = compile_migration_program(spec, domain)
    store = RuntimeTensorStore(producer=f"{spec.model_id}.diffusion-v2")
    adapter = StageFreeMigrationAdapter(
        bound_program=program,
        numerics=numerics,
        tensor_store=store,
    )
    component_ref = domain.component_refs[0]
    handle = ComponentHandle(
        f"resident:{spec.model_id}:{stable_digest('model-path', model_path)}",
        component_ref,
        domain.backend_ref.backend_id,
        str(runtime.device),
        stable_digest(
            "diffusion-v2/resident-component-load",
            model_path,
            component_ref.weight_identity,
            tp_size,
            sp_size,
        ),
        ready_fence=FenceRef(
            f"resident-ready:{spec.model_id}", producer="sglang.external_forward"
        ),
        metadata=FrozenParams(
            {
                "model_path": model_path,
                "weight_sharing": True,
                "tp_size": tp_size,
                "sp_size": sp_size,
            }
        ),
    )
    endpoint = ResidentSglangEndpoint(runtime, batch_forward)
    executor = SglangExecutionBackend(domain, (handle,), endpoint)
    admission = AdmissionController(
        AdmissionBudget(
            max_running_requests=max_running_requests,
            max_total_tokens=max_total_tokens,
            max_request_batch_size=max_request_batch_size,
            max_model_batch_rows=max_model_batch_rows,
            max_batched_kv_pages=max_batched_kv_pages,
            max_inflight_materializations=max_running_requests,
        )
    )
    scheduler = DiffusionScheduler(
        admission,
        config=SchedulerConfig(
            max_queue_size=max_running_requests * 8,
            batch_wait_ns=(
                _CROSS_REQUEST_BATCH_WAIT_NS if enable_cross_request_batch_wait else 0
            ),
            initial_batch_wait_ns=(
                _INITIAL_CROSS_REQUEST_BATCH_WAIT_NS
                if enable_cross_request_batch_wait
                else 0
            ),
        ),
    )
    orchestrator = DiffusionOrchestrator(
        adapter=adapter,
        scheduler=scheduler,
        bindings={domain.domain_id: ExecutionBinding(domain, (handle,), executor)},
        output_release_sink=store,
        max_inflight_requests=inflight_requests,
        max_output_frames=max_output_frames,
        max_output_bytes=max_output_bytes,
        cooperative_window_seconds=cooperative_window_seconds,
        max_singleton_step_burst=max_singleton_step_burst,
        # Whole-request gating happens before local prepare/KV allocation.
        # Scheduler admission alone is too late for models whose local planner
        # materializes private pages before the first leaf is enqueued.
        max_active_requests=max_running_requests,
    )
    return StageFreeRuntimeBundle(orchestrator, adapter, store, runtime)


def build_paged_sglang_runtime(
    *,
    spec: ModelMigrationSpec,
    backend_params: dict[str, Any],
    memory_manager: Any,
    numerics_factory: Callable[[Any, SglangPagedKVPlanner], StageFreeModelNumerics],
    weight_identity: str,
    model_path: str,
    model_class: str = "",
    max_running_requests: int = 8,
    max_inflight_requests: int | None = None,
    max_total_tokens: int = 65_536,
    max_model_batch_rows: int = 128,
    max_request_batch_size: int = 0,
    max_output_frames: int = 8,
    max_output_bytes: int = 1 << 30,
    enable_cross_request_batch_wait: bool | None = None,
    cooperative_window_seconds: float = 0.01,
    max_singleton_step_burst: int = 1,
) -> StageFreeRuntimeBundle:
    """Build the shared resident-SGLang + MM-paged-KV V2 runtime.

    Model code supplies only its numerical adapter. Load ordering, shared KV
    activation, page-capacity discovery and scheduler binding remain common so
    every migrated model follows the same co-location barrier contract.
    """

    params = dict(backend_params or {})
    cache_acceleration = _extract_cache_acceleration(params, spec)
    sp_size = int(params.get("sequence_parallel_size", 1) or 1)
    if sp_size != 1:
        raise NotImplementedError(
            "resident SGLang external-forward has no physical SP lowering; "
            "use sequence_parallel_size=1 until the endpoint binds SP shards"
        )
    if bool(params.get("enable_cuda_graph", False)) or not bool(
        params.get("disable_cuda_graph", True)
    ):
        raise NotImplementedError(
            "resident external-forward bypasses SGLang scheduler CUDA Graph; "
            "set disable_cuda_graph=true"
        )
    params["disable_cuda_graph"] = True
    params.setdefault("model_path", model_path)
    params["enable_omni_kv_cache"] = 1
    params["enable_request_cache"] = 0
    _reserve_physical_request_rows(params, max_model_batch_rows)
    if model_class:
        override = dict(params.get("json_model_override_args") or {})
        override.setdefault("omni_architectures", [model_class.rsplit(".", 1)[-1]])
        params["json_model_override_args"] = override

    # This flag is an opt-in of the model packages used by migrated diffusion
    # roles, not a property of the generic external-forward transport.
    os.environ.setdefault("OMNI_FLOW_DIFFUSION_USE_LLM_BACKBONE", "1")
    from omni_flow.compute_flow.utils.sglang_external_forward import (
        SglangExternalForwardRuntime,
    )

    runtime = SglangExternalForwardRuntime(backend_params=params)
    runtime.cache_acceleration_config = cache_acceleration
    runtime.load_model()
    page_size = int(params.get("page_size", 64) or 64)
    planner = SglangPagedKVPlanner(
        memory_manager,
        param_name="kv_cache",
        page_size=page_size,
        page_capacity=int(memory_manager.get_page_count("kv_cache")),
        device=runtime.device,
    )
    numerics = numerics_factory(runtime, planner)
    batch_forward = getattr(numerics, "batch_forward", None)
    if not callable(batch_forward):
        raise TypeError("SGLang model numerics must define batch_forward()")
    return build_stage_free_runtime(
        spec=spec,
        numerics=numerics,
        runtime=runtime,
        batch_forward=batch_forward,
        weight_identity=weight_identity,
        model_path=model_path,
        max_running_requests=max_running_requests,
        max_inflight_requests=max_inflight_requests,
        max_total_tokens=max_total_tokens,
        max_model_batch_rows=max_model_batch_rows,
        max_request_batch_size=max_request_batch_size,
        # The memory manager is the source of truth for the resident paged-KV
        # pool.  Binding its discovered capacity into admission prevents the
        # scheduler from batching more private pages than can be resident.
        max_batched_kv_pages=planner.page_capacity,
        max_output_frames=max_output_frames,
        max_output_bytes=max_output_bytes,
        sp_size=sp_size,
        # A rendezvous delay only improves throughput when the numerical
        # adapter can lower multiple logical requests into one model call.
        # Serial adapters must dispatch immediately instead of paying the
        # cross-request wait before executing the same per-request loop.
        enable_cross_request_batch_wait=(
            spec.supports_physical_batching
            if enable_cross_request_batch_wait is None
            else enable_cross_request_batch_wait
        ),
        cooperative_window_seconds=cooperative_window_seconds,
        max_singleton_step_burst=max_singleton_step_burst,
    )


__all__ = (
    "StageFreeRuntimeBundle",
    "build_paged_sglang_runtime",
    "build_stage_free_runtime",
)
