"""Deterministic run-level mixing for benchmarks sharing one deployment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping

from .planner import RunInstance, SuitePlan


MODALITY_ORDER = ("image", "audio", "text", "video", "action")


@dataclass(frozen=True)
class ScheduledBenchmark:
    ordinal: int
    modality: str
    plan: SuitePlan
    instance: RunInstance
    declared_samples: int
    pairwise_samples: int
    min_duration_s: float | None = None

    def as_dict(self) -> dict:
        result = {
            "ordinal": self.ordinal,
            "suite_id": self.plan.suite.id,
            "run_id": self.instance.run_id,
            "run_instance_id": self.instance.id,
            "modality": self.modality,
            "declared_samples": self.declared_samples,
            "pairwise_samples": self.pairwise_samples,
        }
        if self.min_duration_s is not None:
            result["min_duration_s"] = self.min_duration_s
        return result


def build_schedule(
    plans: Iterable[SuitePlan],
    *,
    mode: str,
    modality_weights: Mapping[str, int],
) -> list[ScheduledBenchmark]:
    """Return a stable FIFO or smooth modality-weighted run order.

    A run command remains the atomic scheduling unit.  Concurrent commands
    send their internally ordered request IDs to the shared deployment at the
    same time; canonical reports sort those IDs again after completion.
    """
    flattened = [
        (plan, instance)
        for plan in plans
        for instance in plan.run_instances
    ]
    if mode == "ordered":
        selected = flattened
    elif mode == "mixed":
        buckets: dict[str, list[tuple[SuitePlan, RunInstance]]] = {}
        for plan, instance in flattened:
            buckets.setdefault(primary_modality(instance), []).append(
                (plan, instance)
            )
        cycle = [
            modality
            for modality in MODALITY_ORDER
            for _ in range(int(modality_weights.get(modality, 0)))
        ]
        cycle.extend(
            modality
            for modality in sorted(set(buckets) - set(MODALITY_ORDER))
            for _ in range(int(modality_weights.get(modality, 1)))
        )
        if not cycle:
            raise ValueError("mixed benchmark schedule has no positive weights")
        selected = []
        while any(buckets.values()):
            progressed = False
            for modality in cycle:
                bucket = buckets.get(modality)
                if bucket:
                    selected.append(bucket.pop(0))
                    progressed = True
            if not progressed:
                raise ValueError("mixed benchmark schedule cannot drain its buckets")
    else:
        raise ValueError(f"unsupported benchmark schedule: {mode!r}")

    return [
        ScheduledBenchmark(
            ordinal=index,
            modality=primary_modality(instance),
            plan=plan,
            instance=instance,
            declared_samples=declared_samples(instance),
            pairwise_samples=pairwise_samples(instance),
            min_duration_s=declared_min_duration_s(instance),
        )
        for index, (plan, instance) in enumerate(selected, start=1)
    ]


def primary_modality(instance: RunInstance) -> str:
    modalities = set(instance.output_modalities) | set(instance.input_modalities)
    for modality in ("video", "image", "audio", "action", "text"):
        if modality in modalities:
            return modality
    return "text"


def pairwise_samples(instance: RunInstance) -> int:
    return max(
        (
            evaluator.pairwise_sample_count
            for evaluator in instance.assertions.evaluators
            if evaluator.kind
            in {"vision_pairwise_judge", "asr_pairwise_judge"}
        ),
        default=0,
    )


def declared_min_duration_s(instance: RunInstance) -> float | None:
    command = instance.command or ""
    match = re.search(
        r"(?<!\S)--min-duration-s\s+[\"']?"
        r"(?:\$\{[A-Za-z_][A-Za-z0-9_]*:-([0-9.]+)\}|([0-9.]+))[\"']?",
        command,
    )
    if match:
        return float(match.group(1) or match.group(2))
    return None


def declared_samples(instance: RunInstance) -> int:
    if instance.concurrency is not None:
        return int(instance.concurrency.requests)
    command = instance.command or ""
    for flag in ("requests", "num-requests", "limit", "sessions", "cycles"):
        match = re.search(
            rf"(?<!\S)--{flag}\s+[\"']?"
            rf"(?:\$\{{[A-Za-z_][A-Za-z0-9_]*:-(\d+)\}}|(\d+))",
            command,
        )
        if match:
            return int(match.group(1) or match.group(2))
    match = re.search(
        r"(?<![A-Za-z0-9_])measured_requests\s*=\s*[\"']?"
        r"(?:\$\{[A-Za-z_][A-Za-z0-9_]*:-(\d+)\}|(\d+))",
        command,
    )
    if match:
        return int(match.group(1) or match.group(2))
    return 1
