"""CPU affinity discovery, planning and application helpers.

The automatic planner follows the same basic idea as SGLang's
``SGLANG_SET_CPU_AFFINITY``: divide physical cores between GPU workers.  It
additionally honours the effective cgroup cpuset, keeps SMT siblings together,
uses GPU-local NUMA nodes, and reserves disjoint cores for non-GPU roles and the
MemoryManager.
"""

from __future__ import annotations

import glob
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


logger = logging.getLogger(__name__)
CPU_AFFINITY_ENV = "OMNI_FLOW_CPU_AFFINITY"


@dataclass(frozen=True)
class PhysicalCore:
    """One physical core and all of its allowed SMT logical CPUs."""

    socket: int
    core: int
    numa_node: int
    logical_cpus: Tuple[int, ...]


@dataclass(frozen=True)
class CpuConsumer:
    """A process/module participating in a node-local CPU partition."""

    key: str
    weight: float
    gpu_ids: Tuple[int, ...] = ()


def parse_cpu_list(spec: str) -> Set[int]:
    """Parse Linux CPU-list syntax such as ``"4-7,12,100-103"``."""
    if spec is None:
        raise ValueError("CPU affinity must not be None")
    cpus: Set[int] = set()
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"invalid empty item in CPU affinity {spec!r}")
        if "-" in part:
            if part.count("-") != 1:
                raise ValueError(f"invalid CPU range {part!r}")
            start_text, end_text = part.split("-", 1)
            try:
                start, end = int(start_text), int(end_text)
            except ValueError as exc:
                raise ValueError(f"invalid CPU range {part!r}") from exc
            if start < 0 or end < start:
                raise ValueError(f"invalid CPU range {part!r}")
            cpus.update(range(start, end + 1))
        else:
            try:
                cpu = int(part)
            except ValueError as exc:
                raise ValueError(f"invalid CPU id {part!r}") from exc
            if cpu < 0:
                raise ValueError(f"invalid CPU id {part!r}")
            cpus.add(cpu)
    if not cpus:
        raise ValueError("CPU affinity must contain at least one CPU")
    return cpus


def format_cpu_list(cpus: Iterable[int]) -> str:
    """Format CPU IDs using compact Linux CPU-list syntax."""
    values = sorted(set(cpus))
    if not values:
        return ""
    ranges = []
    start = previous = values[0]
    for cpu in values[1:]:
        if cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = cpu
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _read_text(path: Path) -> Optional[str]:
    try:
        value = path.read_text().strip()
        return value or None
    except OSError:
        return None


def _effective_cpuset() -> Set[int]:
    """Return the cgroup-effective cpuset without using Ray's task mask."""
    candidates: List[Path] = []
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            hierarchy, controllers, relative = line.split(":", 2)
            if hierarchy == "0" and not controllers:  # cgroup v2
                base = Path("/sys/fs/cgroup") / relative.lstrip("/")
                candidates.extend((base / "cpuset.cpus.effective", base / "cpuset.cpus"))
            elif "cpuset" in controllers.split(","):  # cgroup v1
                candidates.append(
                    Path("/sys/fs/cgroup/cpuset") / relative.lstrip("/") / "cpuset.cpus"
                )
    except (OSError, ValueError):
        pass
    candidates.extend(
        (Path("/sys/fs/cgroup/cpuset.cpus.effective"),
         Path("/sys/fs/cgroup/cpuset/cpuset.cpus"))
    )
    for path in candidates:
        value = _read_text(path)
        if value:
            return parse_cpu_list(value)
    if hasattr(os, "sched_getaffinity"):
        return set(os.sched_getaffinity(0))
    count = os.cpu_count() or 1
    return set(range(count))


def discover_cpu_topology() -> List[PhysicalCore]:
    """Discover allowed physical cores from Linux sysfs.

    Logical siblings are never split between consumers.  Offline and
    cgroup-disallowed CPUs are removed before physical cores are formed.
    """
    allowed = _effective_cpuset()
    grouped: Dict[Tuple[int, int], Set[int]] = {}
    numa_by_cpu: Dict[int, int] = {}
    for cpu in sorted(allowed):
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        socket_text = _read_text(root / "topology/physical_package_id")
        core_text = _read_text(root / "topology/core_id")
        try:
            socket = int(socket_text) if socket_text is not None else 0
            core = int(core_text) if core_text is not None else cpu
        except ValueError:
            socket, core = 0, cpu
        node = -1
        for node_path in glob.glob(str(root / "node[0-9]*")):
            try:
                node = int(Path(node_path).name[4:])
                break
            except ValueError:
                continue
        grouped.setdefault((socket, core), set()).add(cpu)
        numa_by_cpu[cpu] = node

    result = []
    for (socket, core), logical in sorted(grouped.items()):
        first = min(logical)
        result.append(PhysicalCore(socket, core, numa_by_cpu.get(first, -1), tuple(sorted(logical))))
    if not result:
        raise RuntimeError("no CPU is available in the effective cpuset")
    return result


def discover_gpu_numa_nodes(gpu_ids: Iterable[int]) -> Dict[int, int]:
    """Map NVIDIA physical GPU IDs to NUMA nodes using procfs/sysfs."""
    requested = set(int(gpu) for gpu in gpu_ids)
    result: Dict[int, int] = {}
    for info_path in glob.glob("/proc/driver/nvidia/gpus/*/information"):
        info: Dict[str, str] = {}
        try:
            for line in Path(info_path).read_text().splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    info[key.strip()] = value.strip()
            gpu_id = int(info.get("Device Minor", "-1"))
        except (OSError, ValueError):
            continue
        if gpu_id not in requested:
            continue
        bus = info.get("Bus Location", Path(info_path).parent.name).lower()
        if bus.count(":") == 1:
            bus = "0000:" + bus
        numa_text = _read_text(Path("/sys/bus/pci/devices") / bus / "numa_node")
        try:
            result[gpu_id] = int(numa_text) if numa_text is not None else -1
        except ValueError:
            result[gpu_id] = -1
    return result


def _apportion(total: int, consumers: Sequence[CpuConsumer]) -> Dict[str, int]:
    weights = [max(0.0, float(item.weight)) for item in consumers]
    weight_sum = sum(weights)
    if total <= 0 or weight_sum <= 0:
        return {item.key: 0 for item in consumers}
    raw = [total * weight / weight_sum for weight in weights]
    counts = [int(math.floor(value)) for value in raw]
    # Give every active module a core when the cpuset is large enough.
    if total >= sum(weight > 0 for weight in weights):
        for idx, weight in enumerate(weights):
            if weight > 0 and counts[idx] == 0:
                counts[idx] = 1
    while sum(counts) > total:
        candidates = [i for i, count in enumerate(counts) if count > 1]
        if not candidates:
            candidates = [i for i, count in enumerate(counts) if count > 0]
        idx = min(candidates, key=lambda i: (raw[i] - counts[i], -counts[i], i))
        counts[idx] -= 1
    remainder_order = sorted(
        range(len(consumers)), key=lambda i: (raw[i] - math.floor(raw[i]), weights[i], -i), reverse=True
    )
    cursor = 0
    while sum(counts) < total:
        idx = remainder_order[cursor % len(remainder_order)]
        if weights[idx] > 0:
            counts[idx] += 1
        cursor += 1
    return {item.key: counts[i] for i, item in enumerate(consumers)}


def plan_cpu_affinities(
    cores: Sequence[PhysicalCore],
    consumers: Sequence[CpuConsumer],
    gpu_numa_nodes: Mapping[int, int],
    *,
    reserve_ratio: float = 1.0 / 6.0,
    reserve_cores: Optional[int] = None,
) -> Dict[str, str]:
    """Partition physical cores by quota weight, NUMA locality and GPU affinity."""
    if not 0 <= reserve_ratio < 1:
        raise ValueError("reserve_ratio must be in [0, 1)")
    unique_keys = [item.key for item in consumers]
    if len(unique_keys) != len(set(unique_keys)):
        raise ValueError("CPU affinity consumer keys must be unique")
    available = list(cores)
    reserve = (
        max(0, int(reserve_cores))
        if reserve_cores is not None
        else int(math.ceil(len(available) * reserve_ratio))
    )
    budget = max(0, len(available) - min(reserve, len(available)))
    counts = _apportion(budget, consumers)
    remaining = list(available)
    result: Dict[str, str] = {}

    # GPU consumers first, matching SGLang's GPU-local partitioning; CPU-only
    # consumers then use the remaining cores without stealing a GPU-local core.
    ordered = sorted(enumerate(consumers), key=lambda pair: (not pair[1].gpu_ids, pair[0]))
    for _, consumer in ordered:
        count = min(counts[consumer.key], len(remaining))
        preferred_nodes = {
            gpu_numa_nodes[gpu]
            for gpu in consumer.gpu_ids
            if gpu in gpu_numa_nodes and gpu_numa_nodes[gpu] >= 0
        }
        local = [core for core in remaining if core.numa_node in preferred_nodes]
        remote = [core for core in remaining if core.numa_node not in preferred_nodes]
        selected = (local + remote)[:count]
        selected_set = set(selected)
        remaining = [core for core in remaining if core not in selected_set]
        logical = [cpu for core in selected for cpu in core.logical_cpus]
        result[consumer.key] = format_cpu_list(logical)
    return result


def apply_cpu_affinity(
    spec: str,
    *,
    component: str = "process",
    strict: bool = True,
) -> Set[int]:
    """Apply an affinity mask to every existing task and return the effective set."""
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("CPU affinity is not supported on this platform")

    requested = parse_cpu_list(spec)
    previous = set(os.sched_getaffinity(0))
    try:
        task_ids = [int(tid) for tid in os.listdir("/proc/self/task")]
    except (OSError, ValueError):
        task_ids = [0]

    applied = 0
    for task_id in task_ids:
        try:
            os.sched_setaffinity(task_id, requested)
            applied += 1
        except ProcessLookupError:
            continue
        except OSError as exc:
            raise ValueError(
                f"{component} cannot apply CPU affinity {format_cpu_list(requested)} "
                f"to task {task_id}; current={format_cpu_list(previous)}: {exc}"
            ) from exc
    if applied == 0:
        raise RuntimeError(f"{component} did not find a live task to bind")

    actual = set(os.sched_getaffinity(0))
    if not actual:
        raise RuntimeError(f"{component} CPU affinity became empty")
    if strict and actual != requested:
        raise RuntimeError(
            f"{component} CPU affinity was clamped by the kernel/cgroup: requested "
            f"{format_cpu_list(requested)}, actual {format_cpu_list(actual)}, "
            f"previous={format_cpu_list(previous)}"
        )
    logger.info(
        "%s CPU affinity applied to %d task(s): requested=%s previous=%s effective=%s",
        component, applied, format_cpu_list(requested), format_cpu_list(previous),
        format_cpu_list(actual),
    )
    return actual


def apply_cpu_affinity_from_env(
    *,
    component: str = "process",
    env_var: str = CPU_AFFINITY_ENV,
) -> Optional[Set[int]]:
    """Apply affinity from ``env_var``; return ``None`` when it is unset."""
    spec = os.environ.get(env_var, "").strip()
    if not spec:
        return None
    return apply_cpu_affinity(spec, component=component)
