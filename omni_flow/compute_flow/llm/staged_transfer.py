"""Shared direction-gated staged (layer-wise) preload orchestration for LLM engines.

Engine-agnostic Compute Flow adapter used by both SGLang and TokenSpeed:
  - Builds a Data Flow ``ProductionStageSchedule`` from ordered per-layer
    components (SGLang ``external_pool`` registrations or TokenSpeed
    ``CacheProducerSchedule.fields_by_step``) using a generic configurable
    ``layer_stride`` (layers grouped per transfer stage).
  - Enforces subscription direction gating via Data Flow Rust contracts:
    only ``forward`` + ``highest`` graph subscribers activate staged preload;
    ``reverse`` (upstream feedback / ``below_l1``) and ``peer`` subscriptions
    always stay on whole-batch post-publish preload.
  - Provides a CUDA-Graph-friendly monotonic ``StageProgressEmitter`` that
    maps engine-level layer completion ticks (SGLang ``set_kv_buffer`` hook or
    TokenSpeed ``StepCounter.record_cache``) to stage completion callbacks
    without introducing a second allocator, thread pool, or publication owner.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _parse_env_positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return val if val > 0 else default
    except ValueError:
        return default


@dataclass(frozen=True)
class StagedTransferPolicy:
    """Generic capability config for direction-gated staged preload.

    Enabled by default (`layer_stride=4`); Data Flow's subscription direction
    gate ensures only `forward + highest` graph edges stream incrementally
    while non-PD and reverse-feedback roles incur zero overhead.
    """

    enabled: bool = True
    layer_stride: int = 4

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("staged preload enabled flag must be bool")
        if type(self.layer_stride) is not int or self.layer_stride <= 0:
            raise ValueError(f"staged preload layer_stride must be positive int, got {self.layer_stride!r}")

    @classmethod
    def from_config(cls, config: Optional[Mapping[str, Any]]) -> "StagedTransferPolicy":
        default_enabled = _parse_env_bool("OMNI_FLOW_ENABLE_STAGED_PRELOAD", True)
        default_stride = _parse_env_positive_int("OMNI_FLOW_STAGED_PRELOAD_LAYER_STRIDE", 4)
        if not isinstance(config, Mapping):
            return cls(enabled=default_enabled, layer_stride=default_stride)
        raw_stride = config.get("staged_preload_layer_stride")
        raw_enabled = config.get("enable_staged_preload")
        if raw_enabled is None and raw_stride is not None:
            enabled = True
        else:
            enabled = bool(raw_enabled) if raw_enabled is not None else default_enabled
        stride = int(raw_stride) if raw_stride is not None else default_stride
        return cls(enabled=enabled, layer_stride=stride)


def build_stage_schedule_from_sglang_layers(
    *,
    parameter: str,
    revision: str,
    layer_ids: Sequence[int],
    field_names: Sequence[str],
    terminal_only_components: Sequence[str] = (),
    layer_stride: int = 1,
) -> Dict[str, Any]:
    """Build a Data Flow ``ProductionStageSchedule`` for SGLang per-layer KV pools.

    SGLang registers each ``(field, layer_id)`` as a separate component named
    ``json.dumps([field, str(layer_id)])``. Full-attention layers form ordered
    streaming steps; in-place overwritten state/window components are placed in
    a trailing ``terminal_chunk_only=True`` stage so intermediate chunked-prefill
    passes never stream overwritten state early.
    """
    if not layer_ids:
        raise ValueError("SGLang stage schedule requires at least one layer_id")
    if not field_names:
        raise ValueError("SGLang stage schedule requires at least one KV field name")
    steps: List[Dict[str, Any]] = []
    for layer_id in sorted(set(int(lid) for lid in layer_ids)):
        components = [
            json.dumps([str(field), str(layer_id)], separators=(",", ":"))
            for field in field_names
        ]
        steps.append({"components": components, "terminal_chunk_only": False})
    if terminal_only_components:
        steps.append(
            {
                "components": [str(comp) for comp in terminal_only_components],
                "terminal_chunk_only": True,
            }
        )
    return _build_stage_schedule_native(parameter, revision, steps, layer_stride)


def build_stage_schedule_from_tokenspeed_steps(
    *,
    parameter: str,
    revision: str,
    producer_fields_by_step: Sequence[Sequence[str]],
    terminal_only_fields: Iterable[str] = (),
    layer_stride: int = 1,
) -> Dict[str, Any]:
    """Build a Data Flow ``ProductionStageSchedule`` from TokenSpeed ``CacheProducerSchedule``.

    Directly consumes TokenSpeed's ``producer_fields_by_step`` tuple (already
    derived by TokenSpeed's cache recipe for MHA/MLA/DSA/Hybrid/SWA models) and
    marks any field belonging to an in-place overwritten state/window group as
    ``terminal_chunk_only=True``.
    """
    if not producer_fields_by_step:
        raise ValueError("TokenSpeed stage schedule requires at least one producer step")
    terminal_set = {str(name) for name in terminal_only_fields}
    steps: List[Dict[str, Any]] = []
    for raw_step in producer_fields_by_step:
        streaming = [str(fid) for fid in raw_step if str(fid) not in terminal_set]
        terminal = [str(fid) for fid in raw_step if str(fid) in terminal_set]
        if streaming:
            steps.append({"components": streaming, "terminal_chunk_only": False})
        if terminal:
            steps.append({"components": terminal, "terminal_chunk_only": True})
    if not steps:
        raise ValueError("TokenSpeed producer_fields_by_step contained no fields")
    return _build_stage_schedule_native(parameter, revision, steps, layer_stride)


def _build_stage_schedule_native(
    parameter: str,
    revision: str,
    steps: Sequence[Mapping[str, Any]],
    layer_stride: int,
) -> Dict[str, Any]:
    if type(layer_stride) is not int or layer_stride <= 0:
        raise ValueError(f"layer_stride must be a positive integer, got {layer_stride!r}")
    import omni_flow_data_flow_v2_native as _df_native

    raw = _df_native.build_production_stage_schedule(
        str(parameter),
        str(revision),
        json.dumps(list(steps), separators=(",", ":")),
        int(layer_stride),
    )
    return json.loads(raw)


def target_eligible_for_staged_preload(
    target: Mapping[str, Any],
    schedule: Optional[Mapping[str, Any]],
) -> bool:
    """Return True iff the subscription target is forward + highest and schedule has >1 stage."""
    import omni_flow_data_flow_v2_native as _df_native

    return bool(
        _df_native.target_uses_staged_preload(
            json.dumps(dict(target), separators=(",", ":")),
            None if schedule is None else json.dumps(dict(schedule), separators=(",", ":")),
        )
    )


class StageProgressEmitter:
    """Lightweight per-engine adapter turning layer completion ticks into stage notifications.

    Works identically with:
      - SGLang ``KVCache.register_layer_ready_hook(emitter.on_layer_written)``
      - TokenSpeed ``attn_backend.register_step_counter(emitter)`` via ``record_cache()``

    In steady-state decode (when no active forward staged-preload batch is armed),
    both entry points return immediately on a single boolean check with zero
    allocation or CUDA sync.
    """

    def __init__(
        self,
        *,
        total_steps: int,
        layer_stride: int = 1,
        layer_to_step: Optional[Mapping[int, int]] = None,
        on_stage_ready: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        if total_steps <= 0:
            raise ValueError("total_steps must be positive")
        if layer_stride <= 0:
            raise ValueError("layer_stride must be positive")
        self.total_steps = int(total_steps)
        self.layer_stride = int(layer_stride)
        self.total_stages = (self.total_steps + self.layer_stride - 1) // self.layer_stride
        self._layer_to_step = None if layer_to_step is None else {int(k): int(v) for k, v in layer_to_step.items()}
        self._step_to_stage: Optional[List[int]] = None
        self._on_stage_ready = on_stage_ready
        self._armed = False
        self._current_step = 0
        self._completed_stages = 0
        self._d_step = None
        self._h_step = None

    def attach_pinned_counter(self, *, device_tensor: Any, host_pinned_tensor: Any) -> None:
        """Optionally bind a fixed-address GPU/pinned-host counter pair for CUDA Graph replay."""
        self._d_step = device_tensor
        self._h_step = host_pinned_tensor

    def arm(self, on_stage_ready: Optional[Callable[[int, int], None]] = None) -> None:
        if on_stage_ready is not None:
            self._on_stage_ready = on_stage_ready
        self._current_step = 0
        self._completed_stages = 0
        self._armed = True

    def disarm(self) -> None:
        self._armed = False

    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def completed_stages(self) -> int:
        return self._completed_stages

    def _advance_to_step(self, completed_step_count: int) -> None:
        if completed_step_count <= self._current_step:
            return
        self._current_step = min(completed_step_count, self.total_steps)
        if self._d_step is not None and self._h_step is not None:
            self._d_step.add_(1)
            self._h_step.copy_(self._d_step, non_blocking=True)
        if self._step_to_stage is not None:
            if self._current_step >= self.total_steps:
                ready_stages = self.total_stages
            else:
                # Trigger stage `s` only after its last step completes.
                last_completed_idx = self._current_step - 1
                cur_stage = self._step_to_stage[last_completed_idx]
                next_stage = self._step_to_stage[last_completed_idx + 1]
                ready_stages = cur_stage + 1 if next_stage > cur_stage else cur_stage
        elif self._current_step == self.total_steps:
            ready_stages = self.total_stages
        else:
            ready_stages = self._current_step // self.layer_stride
        while self._completed_stages < ready_stages:
            stage_id = self._completed_stages
            self._completed_stages += 1
            if self._on_stage_ready is not None:
                self._on_stage_ready(stage_id, self.total_stages)

    def on_layer_written(self, layer_id: int) -> None:
        """SGLang hook invoked after ``set_kv_buffer`` / ``set_mla_kv_buffer`` writes a layer."""
        if not self._armed:
            return
        if self._layer_to_step is not None:
            step_idx = self._layer_to_step.get(int(layer_id))
            if step_idx is None:
                return
            self._advance_to_step(step_idx + 1)
        else:
            self._advance_to_step(self._current_step + 1)

    def record_cache(self) -> None:
        """TokenSpeed ``StepCounter``-compatible method ticked after each attention step."""
        if not self._armed:
            return
        self._advance_to_step(self._current_step + 1)


class StagedPrefillSession:
    """Generic per-forward-chunk session arming a shared ``StageProgressEmitter``.

    Engine-agnostic helper used by both SGLang and TokenSpeed prefill paths:
      - Filters ``schedule`` stages by ``is_terminal_chunk`` (suppressing
        in-place overwritten ``terminal_chunk_only`` state/window stages on
        intermediate chunked-prefill passes).
      - Maps each stage tick to a structured wave payload
        ``(stream_id, stage_id, total_stages, pages, sources, commit, abort)``
        and forwards it through a caller-supplied dispatcher (e.g., native
        ``Client.notify_staged_preload_wave_async``).
      - Guarantees clean disarm + abort emission on exception or cancellation.
    """

    def __init__(
        self,
        *,
        emitter: StageProgressEmitter,
        schedule: Mapping[str, Any],
        stream_id: int,
        pages_by_component: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None,
        sources_by_page_key: Optional[Mapping[Tuple[str, int], Sequence[Mapping[str, Any]]]] = None,
        page_ids: Optional[Sequence[int]] = None,
        page_offset: Optional[int] = None,
        page_valid_tokens: Optional[Sequence[Tuple[int, int, int]]] = None,
        parameter: Optional[str] = None,
        revision: Optional[str] = None,
        schema: str = "native-paged-v2",
        is_terminal_chunk: bool = True,
        commit_on_complete: Optional[bool] = None,
        dispatch_wave: Callable[[Dict[str, Any]], Any],
    ) -> None:
        if int(stream_id) <= 0:
            raise ValueError("staged prefill stream_id must be positive")
        self._emitter = emitter
        self._stream_id = int(stream_id)
        self._dispatch_wave = dispatch_wave
        all_stages = [dict(stage) for stage in schedule.get("stages", ())]
        self._is_terminal_chunk = bool(is_terminal_chunk)
        self._commit_on_complete = (
            bool(commit_on_complete) if commit_on_complete is not None else self._is_terminal_chunk
        )
        self._active_stages: List[Dict[str, Any]] = [
            stage
            for stage in all_stages
            if is_terminal_chunk or not bool(stage.get("terminal_chunk_only", False))
        ]
        self._stage_by_id: Dict[int, Dict[str, Any]] = {
            int(stage.get("stage_id", idx)): stage
            for idx, stage in enumerate(self._active_stages)
        }
        self._total_schedule_stages: int = len(all_stages)
        self._pages_by_component = {
            str(comp): list(pages) for comp, pages in (pages_by_component or {}).items()
        }
        self._sources_by_page_key = dict(sources_by_page_key or {})
        self._compact_page_ids: Optional[Tuple[int, ...]] = (
            tuple(int(pid) for pid in page_ids) if page_ids is not None else None
        )
        self._page_offset: Optional[int] = None if page_offset is None else int(page_offset)
        self._page_valid_tokens: Tuple[Tuple[int, int, int], ...] = tuple(
            (int(pid), int(vt), int(ps))
            for pid, vt, ps in (page_valid_tokens or ())
            if int(ps) > 0 and 0 < int(vt) < int(ps)
        )
        self._parameter = str(parameter or schedule.get("parameter") or "kv_cache")
        self._revision = str(revision or schedule.get("revision") or "default")
        self._schema = str(schema)
        self._emitted_stage_ids: List[int] = []
        self._committed = False
        self._aborted = False

    @property
    def active_stage_count(self) -> int:
        return len(self._active_stages)

    @property
    def committed(self) -> bool:
        return self._committed

    @property
    def aborted(self) -> bool:
        return self._aborted

    def _on_stage_tick(self, stage_id: int, _declared_total: int, *, commit: bool = False) -> None:
        if self._aborted or self._committed:
            return
        stage = self._stage_by_id.get(int(stage_id))
        if stage is None:
            return
        if stage_id in self._emitted_stage_ids:
            return
        if self._compact_page_ids is not None and not self._pages_by_component:
            self._emitted_stage_ids.append(stage_id)
            payload: Dict[str, Any] = {
                "stream_id": self._stream_id,
                "stage_id": stage_id,
                "total_stages": self._total_schedule_stages,
                "parameter": self._parameter,
                "revision": self._revision,
                "schema": self._schema,
                "components": [str(comp) for comp in stage.get("components", ())],
                "page_ids": list(self._compact_page_ids),
                "pages": [],
                "sources": [],
                "commit": bool(commit),
                "abort": False,
            }
            if self._page_offset is not None:
                payload["page_offset"] = self._page_offset
            if self._page_valid_tokens:
                payload["page_valid_tokens"] = list(self._page_valid_tokens)
            self._dispatch_wave(payload)
            return
        pages: List[Dict[str, Any]] = []
        sources: List[List[Dict[str, Any]]] = []
        for comp in stage.get("components", ()):
            for page in self._pages_by_component.get(str(comp), ()):
                pages.append(dict(page))
                key = (str(page["component"]), int(page["page_id"]))
                if key in self._sources_by_page_key:
                    sources.append([dict(row) for row in self._sources_by_page_key[key]])
                else:
                    sources.append([])
        self._emitted_stage_ids.append(stage_id)
        self._dispatch_wave(
            {
                "stream_id": self._stream_id,
                "stage_id": stage_id,
                "total_stages": self._total_schedule_stages,
                "pages": pages,
                "sources": sources,
                "commit": bool(commit),
                "abort": False,
            }
        )

    def __enter__(self) -> "StagedPrefillSession":
        if self._active_stages:
            self._emitter.arm(self._on_stage_tick)
        return self

    def commit(self) -> None:
        """Emit the one-shot terminal commit strictly after the terminal forward fence."""
        if self._aborted or self._committed or not self._active_stages:
            return
        self._emitter.disarm()
        if not self._commit_on_complete:
            return
        # Flush any active non-terminal streaming stage that has not yet been
        # emitted by layer hooks (e.g. architectures whose upper layers share
        # earlier KV planes and never invoke `set_kv_buffer`, or a final partial
        # bucket whose last layer was KV-shared).
        emitted_commit = False
        if self._emitted_stage_ids:
            pending_stage_ids = [
                int(stage.get("stage_id", 0))
                for stage in self._active_stages
                if not bool(stage.get("terminal_chunk_only", False))
                and int(stage.get("stage_id", 0)) not in self._emitted_stage_ids
            ]
            for idx, stage_id in enumerate(pending_stage_ids):
                is_last = idx == len(pending_stage_ids) - 1
                self._on_stage_tick(stage_id, self._total_schedule_stages, commit=is_last)
                if is_last:
                    emitted_commit = True
        if not emitted_commit:
            last_stage = max(0, self._total_schedule_stages - 1)
            self._dispatch_wave(
                {
                    "stream_id": self._stream_id,
                    "stage_id": last_stage,
                    "total_stages": self._total_schedule_stages,
                    "pages": [],
                    "sources": [],
                    "commit": True,
                    "abort": False,
                }
            )
        self._committed = True

    def abort(self) -> None:
        """Disarm the emitter and tell forward receivers to drop uncommitted slots."""
        self._emitter.disarm()
        if self._aborted or self._committed or not self._active_stages:
            return
        self._aborted = True
        self._dispatch_wave(
            {
                "stream_id": self._stream_id,
                "stage_id": 0,
                "total_stages": self._total_schedule_stages,
                "pages": [],
                "sources": [],
                "commit": False,
                "abort": True,
            }
        )

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self._emitter.disarm()


class MultiStagedPrefillSession:
    """Fan-out per-layer stage ticks to multiple concurrent extend requests in one forward batch.

    Engine-agnostic companion to ``StagedPrefillSession``: when continuous batching
    groups multiple prefill/extend requests into a single forward pass, every request's
    KV rows for layer ``L`` finish together when the shared ``StageProgressEmitter``
    ticks. Each request keeps its own ``stream_id``, ``page_ids``, ``is_terminal_chunk``,
    and request-scoped dispatcher, while arming/disarming the emitter exactly once.
    """

    def __init__(
        self,
        *,
        emitter: StageProgressEmitter,
        sessions: Sequence[StagedPrefillSession],
    ) -> None:
        self._emitter = emitter
        self._sessions: Tuple[StagedPrefillSession, ...] = tuple(
            session for session in sessions if session.active_stage_count > 0
        )

    @property
    def active_stage_count(self) -> int:
        return max((session.active_stage_count for session in self._sessions), default=0)

    def _on_stage_tick(self, stage_id: int, declared_total: int) -> None:
        for session in self._sessions:
            session._on_stage_tick(stage_id, declared_total)

    def __enter__(self) -> "MultiStagedPrefillSession":
        if self._sessions:
            self._emitter.arm(self._on_stage_tick)
        return self

    def commit(self) -> None:
        self._emitter.disarm()
        for session in self._sessions:
            session.commit()

    def abort(self) -> None:
        self._emitter.disarm()
        for session in self._sessions:
            session.abort()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None:
            self.abort()
        else:
            self._emitter.disarm()
