#!/usr/bin/env python3
"""Run OFFLOAD, UPLOAD and REMOTE_COPY_TO scheduler lanes concurrently.

This is a local orchestration benchmark.  The three primary lanes share one
production :class:`TransferScheduler`, but their copy callbacks intentionally
simulate bounded local work rather than claiming to exercise RDMA.  Semantic
TP permutation and fixed staging are delegated to ``remote_tp_stress``, whose
default transport is the full two-phase CPU loopback path.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import statistics
import threading
import time
from typing import Any, Dict, Optional, Sequence

from omni_flow.data_flow.global_params_memory_pool.transfer_scheduler import (
    TransferDeadlineExceeded,
    TransferKey,
    TransferKind,
    TransferReason,
    TransferScheduler,
    TransferState,
    TransferTask,
)
from omni_flow.data_flow.global_params_memory_pool.benchmarks.remote_tp_stress.benchmark import (
    FULL_TRANSPORT as REMOTE_TP_FULL_TRANSPORT,
    TRANSPORT_NAMES as REMOTE_TP_TRANSPORT_NAMES,
    BenchmarkConfig as RemoteTPBenchmarkConfig,
    run_benchmark as run_remote_tp_benchmark,
)


SCHEMA_VERSION = 1
BENCHMARK_NAME = "global_params_three_lane_transfer"
TRANSPORT_NAME = "local_synthetic_copy_no_rdma"
_TP_MODE_TO_CASE = {
    "1:1": "tp1_to_1",
    "1:2": "tp1_to_2",
    "2:1": "tp2_to_1",
    "2:2-reorder": "tp2_reorder",
    "2:4": "tp2_to_4",
    "4:2": "tp4_to_2",
}
_LANE_NAMES = {
    TransferKind.OFFLOAD: "stress:offload",
    TransferKind.UPLOAD: "stress:upload",
    TransferKind.REMOTE_COPY_TO: "stress:remote",
}


@dataclass(frozen=True)
class BenchmarkConfig:
    iterations_per_lane: int = 200
    workers_per_lane: int = 2
    page_bytes: int = 1024 * 1024
    copy_delay_ms: float = 0.25
    offload_batch_window_ms: float = 2.0
    upload_batch_window_ms: float = 2.0
    remote_copy_batch_window_ms: float = 2.0
    offload_timeout_s: float = 0.05
    run_remote_tp: bool = True
    tp_modes: tuple[str, ...] = tuple(_TP_MODE_TO_CASE)
    remote_tp_iterations: int = 20
    remote_tp_concurrency: int = 4
    remote_tp_transport: str = REMOTE_TP_FULL_TRANSPORT
    device: str = "auto"
    staging_bytes: int = 64 * 1024 * 1024
    staging_chunk_bytes: int = 1024 * 1024
    seed: int = 20260815

    def validate(self) -> None:
        if self.iterations_per_lane <= 0:
            raise ValueError("iterations-per-lane must be positive")
        if self.workers_per_lane <= 0:
            raise ValueError("workers-per-lane must be positive")
        if self.page_bytes <= 0:
            raise ValueError("page-bytes must be positive")
        if self.copy_delay_ms < 0:
            raise ValueError("copy-delay-ms must be non-negative")
        for name, value in (
            ("offload-batch-window-ms", self.offload_batch_window_ms),
            ("upload-batch-window-ms", self.upload_batch_window_ms),
            ("remote-copy-batch-window-ms", self.remote_copy_batch_window_ms),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.offload_timeout_s <= 0:
            raise ValueError("offload-timeout-s must be positive")
        if self.remote_tp_iterations <= 0 or self.remote_tp_concurrency <= 0:
            raise ValueError("remote TP iterations/concurrency must be positive")
        if self.remote_tp_transport not in REMOTE_TP_TRANSPORT_NAMES:
            raise ValueError(
                "remote-tp-transport must be one of "
                f"{list(REMOTE_TP_TRANSPORT_NAMES)}"
            )
        unknown = sorted(set(self.tp_modes) - set(_TP_MODE_TO_CASE))
        if unknown:
            raise ValueError(f"unknown tp modes={unknown}")
        if self.run_remote_tp and not self.tp_modes:
            raise ValueError("at least one TP mode is required")
        if self.staging_bytes <= 0 or self.staging_chunk_bytes <= 0:
            raise ValueError("staging sizes must be positive")
        if self.staging_bytes < self.staging_chunk_bytes:
            raise ValueError("staging-bytes must contain at least one chunk")


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[min(index, len(ordered) - 1)]


def _distribution(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {
            key: 0.0 for key in ("avg", "p50", "p95", "p99", "max")
        }
    return {
        "avg": float(statistics.fmean(values)),
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "p99": _percentile(values, 0.99),
        "max": float(max(values)),
    }


class _LaneMetrics:
    def __init__(self, kind: TransferKind, page_bytes: int) -> None:
        self.kind = kind
        self.page_bytes = int(page_bytes)
        self.lock = threading.Lock()
        self.submitted_at: Dict[int, float] = {}
        self.ready_at: Dict[int, float] = {}
        self.started_at: Dict[int, float] = {}
        self.finished_at: Dict[int, float] = {}
        self.reasons: Dict[str, int] = {}
        self.completed = 0
        self.failed = 0
        self.expired = 0
        self.completed_after_deadline = 0
        self.active = 0
        self.max_inflight = 0
        self.errors: list[Dict[str, Any]] = []

    def submitted(
        self,
        operation_id: int,
        submitted_at: float,
        ready_at: float,
        reason: TransferReason,
    ) -> None:
        with self.lock:
            self.submitted_at[operation_id] = submitted_at
            self.ready_at[operation_id] = ready_at
            self.reasons[reason.value] = self.reasons.get(reason.value, 0) + 1

    def admitted(self, operation_id: int) -> float:
        started = time.monotonic()
        with self.lock:
            self.started_at[operation_id] = started
            self.active += 1
            self.max_inflight = max(self.max_inflight, self.active)
        return started

    def finished(self, operation_id: int) -> None:
        with self.lock:
            self.finished_at[operation_id] = time.monotonic()
            self.active -= 1
            if self.active < 0:
                raise RuntimeError(f"negative {self.kind.value} in-flight count")

    def record_result(self, future) -> None:
        try:
            future.result(timeout=30)
            with self.lock:
                self.completed += 1
                self.completed_after_deadline += int(
                    future.completed_after_deadline
                )
        except TransferDeadlineExceeded as exc:
            with self.lock:
                self.expired += 1
                self.errors.append({
                    "type": type(exc).__name__, "message": str(exc),
                })
        except BaseException as exc:
            with self.lock:
                self.failed += 1
                self.errors.append({
                    "type": type(exc).__name__, "message": str(exc),
                })

    def summary(self, elapsed_s: float, window_s: float) -> Dict[str, Any]:
        with self.lock:
            admitted_ids = sorted(self.started_at)
            queue_ms = [
                (self.started_at[index] - self.submitted_at[index]) * 1000.0
                for index in admitted_ids
            ]
            total_ms = [
                (self.finished_at[index] - self.submitted_at[index]) * 1000.0
                for index in admitted_ids if index in self.finished_at
            ]
            copy_ms = [
                (self.finished_at[index] - self.started_at[index]) * 1000.0
                for index in admitted_ids if index in self.finished_at
            ]
            ready = list(self.ready_at.values())
            wave_sizes: Dict[float, int] = {}
            for value in ready:
                key = round(float(value), 9)
                wave_sizes[key] = wave_sizes.get(key, 0) + 1
            aligned = (
                True if window_s <= 0 else all(
                    abs(value / window_s - round(value / window_s)) < 1e-5
                    for value in ready
                )
            )
            admitted = len(admitted_ids)
            return {
                "kind": self.kind.value,
                "resource_lane": _LANE_NAMES[self.kind],
                "submitted": len(self.submitted_at),
                "admitted": admitted,
                "completed": self.completed,
                "failed": self.failed,
                "expired": self.expired,
                "completed_after_deadline": self.completed_after_deadline,
                "bytes": self.completed * self.page_bytes,
                "ops_s": self.completed / elapsed_s if elapsed_s > 0 else 0.0,
                "bytes_s": (
                    self.completed * self.page_bytes / elapsed_s
                    if elapsed_s > 0 else 0.0
                ),
                "max_inflight": self.max_inflight,
                "reasons": dict(sorted(self.reasons.items())),
                "queue_latency_ms": _distribution(queue_ms),
                "copy_latency_ms": _distribution(copy_ms),
                "total_latency_ms": _distribution(total_ms),
                "fixed_wave": {
                    "window_ms": window_s * 1000.0,
                    "wave_count": len(wave_sizes),
                    "tasks_per_wave": _distribution(list(wave_sizes.values())),
                    "all_ready_at_aligned": aligned,
                },
                "errors": self.errors[:20],
            }


def _reason(kind: TransferKind, operation_id: int) -> TransferReason:
    if kind is TransferKind.OFFLOAD:
        return (
            TransferReason.REQUEST
            if operation_id % 2 == 0 else TransferReason.WATERMARK
        )
    if kind is TransferKind.UPLOAD:
        return (
            TransferReason.DEMAND
            if operation_id % 2 == 0 else TransferReason.PRELOAD
        )
    return TransferReason.DEMAND


def _task(
    *,
    kind: TransferKind,
    operation_id: int,
    reason: TransferReason,
    execute,
    deadline: Optional[float] = None,
    batch_window_s: Optional[float] = None,
) -> TransferTask:
    tiers = {
        TransferKind.OFFLOAD: ("l1", "l2"),
        TransferKind.UPLOAD: ("l2", "l1"),
        TransferKind.REMOTE_COPY_TO: ("l1", "remote"),
    }
    source, destination = tiers[kind]
    return TransferTask(
        key=TransferKey(
            namespace="benchmark",
            name=BENCHMARK_NAME,
            page_id=operation_id,
            src_tier=source,
            dst_tier=destination,
            resource_lane=_LANE_NAMES[kind],
        ),
        kind=kind,
        reason=reason,
        execute=execute,
        deadline=deadline,
        batch_window_s=batch_window_s,
    )


def _run_deadline_probes(
    scheduler: TransferScheduler,
    *,
    workers: int,
    timeout_s: float,
) -> Dict[str, Any]:
    """Exercise queue-expiry and in-copy late completion on OFFLOAD."""

    release_blockers = threading.Event()
    blocker_condition = threading.Condition()
    blocker_count = 0

    def block_lane():
        nonlocal blocker_count
        with blocker_condition:
            blocker_count += 1
            blocker_condition.notify_all()
        if not release_blockers.wait(timeout=5):
            raise TimeoutError("deadline probe blocker was not released")

    blockers = [
        scheduler.submit(_task(
            kind=TransferKind.OFFLOAD,
            operation_id=-1000 - index,
            reason=TransferReason.REQUEST,
            execute=block_lane,
            batch_window_s=0.0,
        ))
        for index in range(workers)
    ]
    with blocker_condition:
        ready_deadline = time.monotonic() + 5
        while blocker_count < workers:
            remaining = ready_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("OFFLOAD workers did not enter deadline probe")
            blocker_condition.wait(timeout=remaining)

    queued_copy_started = threading.Event()
    queued = scheduler.submit(_task(
        kind=TransferKind.OFFLOAD,
        operation_id=-2000,
        reason=TransferReason.REQUEST,
        execute=queued_copy_started.set,
        deadline=time.monotonic() + timeout_s,
        batch_window_s=0.0,
    ))
    time.sleep(timeout_s + min(0.02, timeout_s))
    release_blockers.set()
    for blocker in blockers:
        blocker.result(timeout=5)
    queued_expired = False
    try:
        queued.result(timeout=5)
    except TransferDeadlineExceeded:
        queued_expired = True

    running_started = threading.Event()
    release_running = threading.Event()

    def running_copy(context):
        context.transition(TransferState.COPYING)
        running_started.set()
        if not release_running.wait(timeout=5):
            raise TimeoutError("running deadline probe was not released")
        context.transition(TransferState.FENCING)
        return "fenced"

    running = scheduler.submit(_task(
        kind=TransferKind.OFFLOAD,
        operation_id=-3000,
        reason=TransferReason.REQUEST,
        execute=running_copy,
        deadline=time.monotonic() + timeout_s,
        batch_window_s=0.0,
    ))
    if not running_started.wait(timeout=5):
        release_running.set()
        raise TimeoutError("running deadline probe never entered copy")
    running_waiter_expired = False
    try:
        running.result(timeout=timeout_s + min(0.05, timeout_s))
    except TransferDeadlineExceeded:
        running_waiter_expired = True
    finally:
        release_running.set()
    drained = running.drain(timeout=5) == "fenced"

    result = {
        "timeout_s": timeout_s,
        "queued_before_admission": {
            "waiter_expired": queued_expired,
            "copy_launched": queued_copy_started.is_set(),
        },
        "running_copy": {
            "waiter_expired": running_waiter_expired,
            "drained_and_fenced": drained,
            "completed_after_deadline": running.completed_after_deadline,
        },
    }
    result["passed"] = bool(
        queued_expired
        and not queued_copy_started.is_set()
        and running_waiter_expired
        and drained
        and running.completed_after_deadline
    )
    return result


def _scheduler_cleanup(scheduler: TransferScheduler) -> Dict[str, Any]:
    scheduler.shutdown(wait=True)
    snapshot = scheduler.snapshot()
    # Configured worker/heap counts in snapshot are not liveness counts.  Read
    # the scheduler-owned lane objects after shutdown for an exact leak gate.
    lanes = list(scheduler._lanes.values())
    running = sum(int(lane.running_count) for lane in lanes)
    alive_workers = sum(
        int(worker.is_alive()) for lane in lanes for worker in lane.workers
    )
    passed = bool(
        snapshot["accepting"] is False
        and snapshot["flights"] == 0
        and snapshot["states"] == {}
        and running == 0
        and alive_workers == 0
    )
    return {
        "passed": passed,
        "accepting": snapshot["accepting"],
        "flights": snapshot["flights"],
        "states": snapshot["states"],
        "running": running,
        "alive_workers": alive_workers,
        # The primary workload intentionally has no SlotRef or staging
        # allocator.  Lease cleanup is therefore not a meaningful primary
        # metric; the nested remote_tp result owns the real fixed-staging
        # lease/quarantine gate.
        "physical_lease_check": "not_applicable_synthetic_primary",
    }


def run_benchmark(config: BenchmarkConfig) -> Dict[str, Any]:
    config.validate()
    windows = {
        TransferKind.OFFLOAD: config.offload_batch_window_ms / 1000.0,
        TransferKind.UPLOAD: config.upload_batch_window_ms / 1000.0,
        TransferKind.REMOTE_COPY_TO:
            config.remote_copy_batch_window_ms / 1000.0,
    }
    scheduler = TransferScheduler(
        worker_counts={
            lane: config.workers_per_lane for lane in _LANE_NAMES.values()
        },
        batch_windows=windows,
        thread_name_prefix="global-params-stress",
    )
    metrics = {
        kind: _LaneMetrics(kind, config.page_bytes) for kind in TransferKind
    }
    first_lock = threading.Lock()
    first_pending = set(TransferKind)
    overlap_barrier = threading.Barrier(len(TransferKind))
    producer_barrier = threading.Barrier(len(TransferKind))
    first_intervals: Dict[TransferKind, list[float]] = {}
    workload_errors: list[Dict[str, Any]] = []

    deadline_probes: Dict[str, Any] = {}
    cleanup: Dict[str, Any] = {"passed": False}
    workload_started = time.monotonic()
    try:
        deadline_probes = _run_deadline_probes(
            scheduler,
            workers=config.workers_per_lane,
            timeout_s=config.offload_timeout_s,
        )

        def execute(kind: TransferKind, operation_id: int):
            def callback(context):
                context.transition(TransferState.PLANNING)
                context.transition(TransferState.RESERVED)
                started = metrics[kind].admitted(operation_id)
                is_first = False
                with first_lock:
                    if kind in first_pending:
                        first_pending.remove(kind)
                        is_first = True
                        first_intervals[kind] = [started, started]
                context.transition(TransferState.COPYING)
                try:
                    if is_first:
                        overlap_barrier.wait(timeout=10)
                    if config.copy_delay_ms:
                        time.sleep(config.copy_delay_ms / 1000.0)
                    context.transition(TransferState.FENCING)
                    context.transition(TransferState.COMMITTING)
                    return operation_id
                finally:
                    metrics[kind].finished(operation_id)
                    if is_first:
                        first_intervals[kind][1] = time.monotonic()

            return callback

        def produce(kind: TransferKind) -> None:
            futures = []
            try:
                producer_barrier.wait(timeout=10)
                for operation_id in range(config.iterations_per_lane):
                    reason = _reason(kind, operation_id)
                    submitted_at = time.monotonic()
                    future = scheduler.submit(_task(
                        kind=kind,
                        operation_id=operation_id,
                        reason=reason,
                        execute=execute(kind, operation_id),
                    ))
                    metrics[kind].submitted(
                        operation_id,
                        submitted_at,
                        future._flight.ready_at,
                        reason,
                    )
                    futures.append(future)
                for future in futures:
                    metrics[kind].record_result(future)
            except BaseException as exc:
                with first_lock:
                    workload_errors.append({
                        "lane": kind.value,
                        "type": type(exc).__name__,
                        "message": str(exc),
                    })

        workload_started = time.monotonic()
        producer_threads = [
            threading.Thread(
                target=produce,
                args=(kind,),
                name=f"stress-producer-{kind.value}",
            )
            for kind in TransferKind
        ]
        for thread in producer_threads:
            thread.start()
        for thread in producer_threads:
            thread.join(timeout=60)
        for thread in producer_threads:
            if thread.is_alive():
                workload_errors.append({
                    "lane": thread.name,
                    "type": "ProducerLeak",
                    "message": "producer did not terminate within 60 seconds",
                })
        elapsed_s = time.monotonic() - workload_started
    finally:
        try:
            overlap_barrier.abort()
        except threading.BrokenBarrierError:
            pass
        cleanup = _scheduler_cleanup(scheduler)

    lane_summaries = {
        kind.value: metrics[kind].summary(elapsed_s, windows[kind])
        for kind in TransferKind
    }
    overlap = bool(
        len(first_intervals) == len(TransferKind)
        and max(interval[0] for interval in first_intervals.values())
        <= min(interval[1] for interval in first_intervals.values())
    )
    fixed_waves = all(
        summary["fixed_wave"]["all_ready_at_aligned"]
        for summary in lane_summaries.values()
    )
    primary_completed = sum(
        int(summary["completed"]) for summary in lane_summaries.values()
    )
    primary_failed = sum(
        int(summary["failed"] + summary["expired"])
        for summary in lane_summaries.values()
    ) + len(workload_errors)

    remote_tp: Dict[str, Any]
    if config.run_remote_tp:
        remote_tp = run_remote_tp_benchmark(RemoteTPBenchmarkConfig(
            iterations=config.remote_tp_iterations,
            concurrency=config.remote_tp_concurrency,
            device=config.device,
            transport=config.remote_tp_transport,
            cases=tuple(_TP_MODE_TO_CASE[mode] for mode in config.tp_modes),
            staging_bytes=config.staging_bytes,
            chunk_bytes=config.staging_chunk_bytes,
            reserve_timeout_s=10.0,
            page_size=4,
            head_dim=4,
            seed=config.seed,
        ))
    else:
        remote_tp = {
            "status": "skipped",
            "transport": "not_run",
            "cases": [],
            "totals": {},
        }

    invariants = {
        "three_lane_overlap": overlap,
        "fixed_wave_alignment": fixed_waves,
        "deadline_probes": bool(deadline_probes.get("passed")),
        "all_primary_operations_completed": (
            primary_completed == config.iterations_per_lane * 3
        ),
        "transport_disclosure": TRANSPORT_NAME,
    }
    remote_ok = remote_tp["status"] in {"passed", "skipped"}
    status = "passed" if (
        all(invariants[key] for key in (
            "three_lane_overlap",
            "fixed_wave_alignment",
            "deadline_probes",
            "all_primary_operations_completed",
        ))
        and primary_failed == 0
        and cleanup["passed"]
        and remote_ok
    ) else "failed"
    wire_config = asdict(config)
    wire_config["tp_modes"] = list(config.tp_modes)
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_NAME,
        "status": status,
        "transport": TRANSPORT_NAME,
        "config": wire_config,
        "environment": {
            "local_only": True,
            "real_rdma": False,
        },
        "lanes": lane_summaries,
        "remote_tp": remote_tp,
        "totals": {
            "primary_operations": config.iterations_per_lane * 3,
            "primary_completed": primary_completed,
            "primary_failed": primary_failed,
            "elapsed_s": elapsed_s,
            "ops_s": primary_completed / elapsed_s if elapsed_s > 0 else 0.0,
            "bytes_s": (
                primary_completed * config.page_bytes / elapsed_s
                if elapsed_s > 0 else 0.0
            ),
        },
        "deadline_probes": deadline_probes,
        "invariants": invariants,
        "cleanup": cleanup,
        "errors": workload_errors,
    }


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _tp_modes(value: str) -> tuple[str, ...]:
    modes = tuple(item.strip() for item in value.split(",") if item.strip())
    unknown = sorted(set(modes) - set(_TP_MODE_TO_CASE))
    if not modes:
        raise argparse.ArgumentTypeError("at least one TP mode is required")
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown TP modes={unknown}; supported={list(_TP_MODE_TO_CASE)}"
        )
    return tuple(dict.fromkeys(modes))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stress three global-parameter transfer lanes locally"
    )
    parser.add_argument(
        "--iterations-per-lane", type=_positive_int, default=200
    )
    parser.add_argument("--workers-per-lane", type=_positive_int, default=2)
    parser.add_argument("--page-bytes", type=_positive_int, default=1024 * 1024)
    parser.add_argument(
        "--copy-delay-ms", type=_non_negative_float, default=0.25
    )
    parser.add_argument(
        "--offload-batch-window-ms", type=_non_negative_float, default=2.0
    )
    parser.add_argument(
        "--upload-batch-window-ms", type=_non_negative_float, default=2.0
    )
    parser.add_argument(
        "--remote-copy-batch-window-ms", type=_non_negative_float, default=2.0
    )
    parser.add_argument(
        "--offload-timeout-s", type=_positive_float, default=0.05
    )
    parser.add_argument(
        "--tp-modes",
        type=_tp_modes,
        default=tuple(_TP_MODE_TO_CASE),
        metavar=",".join(_TP_MODE_TO_CASE),
    )
    parser.add_argument("--remote-tp-iterations", type=_positive_int, default=20)
    parser.add_argument("--remote-tp-concurrency", type=_positive_int, default=4)
    parser.add_argument(
        "--remote-tp-transport",
        choices=REMOTE_TP_TRANSPORT_NAMES,
        default=REMOTE_TP_FULL_TRANSPORT,
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--staging-bytes", type=_positive_int, default=64 * 1024 * 1024
    )
    parser.add_argument(
        "--staging-chunk-bytes", type=_positive_int, default=1024 * 1024
    )
    parser.add_argument("--seed", type=int, default=20260815)
    parser.add_argument(
        "--skip-remote-tp", action="store_true",
        help="run only the shared-scheduler three-lane phase",
    )
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    config = BenchmarkConfig(
        iterations_per_lane=args.iterations_per_lane,
        workers_per_lane=args.workers_per_lane,
        page_bytes=args.page_bytes,
        copy_delay_ms=args.copy_delay_ms,
        offload_batch_window_ms=args.offload_batch_window_ms,
        upload_batch_window_ms=args.upload_batch_window_ms,
        remote_copy_batch_window_ms=args.remote_copy_batch_window_ms,
        offload_timeout_s=args.offload_timeout_s,
        run_remote_tp=not args.skip_remote_tp,
        tp_modes=args.tp_modes,
        remote_tp_iterations=args.remote_tp_iterations,
        remote_tp_concurrency=args.remote_tp_concurrency,
        remote_tp_transport=args.remote_tp_transport,
        device=args.device,
        staging_bytes=args.staging_bytes,
        staging_chunk_bytes=args.staging_chunk_bytes,
        seed=args.seed,
    )
    try:
        summary = run_benchmark(config)
    except Exception as exc:
        summary = {
            "schema_version": SCHEMA_VERSION,
            "benchmark": BENCHMARK_NAME,
            "status": "failed",
            "transport": TRANSPORT_NAME,
            "config": {**asdict(config), "tp_modes": list(config.tp_modes)},
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(f".{args.output.name}.tmp")
        temporary.write_text(rendered + "\n", encoding="utf-8")
        temporary.replace(args.output)
    print(rendered)
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
