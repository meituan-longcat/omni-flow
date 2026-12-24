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
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


logger = logging.getLogger(__name__)
CPU_AFFINITY_ENV = "OMNI_FLOW_CPU_AFFINITY"


class GpuLocalityError(RuntimeError):
    """The allowed CPU pool cannot satisfy a GPU-local partition."""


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
    priority: int = 0
    require_local_gpu_cores: bool = False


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


def _pci_bus_to_numa(bus_text: str) -> int:
    bus_parts = bus_text.lower().strip().split(":")
    if len(bus_parts) != 3:
        return -1
    domain = f"{int(bus_parts[0], 16):04x}"
    bus = f"{domain}:{bus_parts[1]}:{bus_parts[2]}"
    numa_text = _read_text(Path("/sys/bus/pci/devices") / bus / "numa_node")
    return int(numa_text) if numa_text is not None else -1


def discover_accelerator_numa_nodes(
    device_ids: Iterable[int],
    accelerator_kind: str = "GPU",
) -> Dict[int, int]:
    """Map local accelerator ordinals (GPU / Ascend NPU) to host NUMA nodes via PCI bus IDs."""
    requested = set(int(dev) for dev in device_ids)
    result: Dict[int, int] = {}
    if not requested:
        return result
    kind = str(accelerator_kind or "GPU").upper()
    if kind == "NPU":
        for npu_id in sorted(requested):
            try:
                output = subprocess.run(
                    ["npu-smi", "info", "-t", "board", "-i", str(npu_id)],
                    check=True, capture_output=True, text=True, timeout=10,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            for line in output.splitlines():
                if "PCIe Bus Info" in line and ":" in line:
                    bus_text = line.split(":", 1)[1].strip()
                    try:
                        result[npu_id] = _pci_bus_to_numa(bus_text)
                    except (ValueError, TypeError):
                        pass
                    break
        return result
    if kind != "GPU":
        return result
    try:
        env = os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES", None)
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
            check=True, capture_output=True, text=True, timeout=10, env=env,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return result
    for line in output.splitlines():
        try:
            index_text, bus_text = (part.strip() for part in line.split(",", 1))
            gpu_id = int(index_text)
            if gpu_id not in requested:
                continue
            result[gpu_id] = _pci_bus_to_numa(bus_text)
        except (ValueError, TypeError):
            continue
    return result


def discover_gpu_numa_nodes(gpu_ids: Iterable[int]) -> Dict[int, int]:
    """Map NVIDIA GPU ordinals to NUMA nodes through PCI bus IDs."""
    return discover_accelerator_numa_nodes(gpu_ids, accelerator_kind="GPU")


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
    # Floor quotas leave a few cores. Give these to the smallest current
    # allocations; fractional entitlement breaks ties.
    while sum(counts) < total:
        candidates = [i for i, weight in enumerate(weights) if weight > 0]
        idx = min(candidates, key=lambda i: (
            counts[i], -(raw[i] - counts[i]), -weights[i], i))
        counts[idx] += 1
    return {item.key: counts[i] for i, item in enumerate(consumers)}


def _is_strict_local(consumer: CpuConsumer, allow_remote_gpu_cores: bool) -> bool:
    return not allow_remote_gpu_cores and (
        bool(consumer.priority) or bool(consumer.require_local_gpu_cores)
    )


def plan_cpu_affinities(
    cores: Sequence[PhysicalCore],
    consumers: Sequence[CpuConsumer],
    gpu_numa_nodes: Mapping[int, int],
    *,
    reserve_ratio: float = 1.0 / 6.0,
    reserve_cores: Optional[int] = None,
    reuse_factor: int = 1,
    allow_remote_gpu_cores: bool = False,
) -> Dict[str, str]:
    """Allocate physical cores by weight and NUMA, with bounded sharing.

    Automatic launch may retry with ``allow_remote_gpu_cores`` when a container
    excludes GPU-local cores. This retains locality preference and cpuset bounds;
    explicit strict callers keep the default failure on infeasible locality.
    """
    if not 0 <= reserve_ratio < 1:
        raise ValueError("reserve_ratio must be in [0, 1)")
    if isinstance(reuse_factor, bool) or not isinstance(reuse_factor, int) or reuse_factor < 1:
        raise ValueError("reuse_factor must be a positive integer")
    unique_keys = [item.key for item in consumers]
    if len(unique_keys) != len(set(unique_keys)):
        raise ValueError("CPU affinity consumer keys must be unique")
    available = list(cores)
    available_numa = {core.numa_node for core in available if core.numa_node >= 0}
    effective_gpu_numa = dict(gpu_numa_nodes)
    # A Ray probe can miss the PCI topology even when the worker cpuset only
    # exposes one NUMA node. In that case the sole usable node is unambiguous.
    if len(available_numa) == 1:
        sole_numa = next(iter(available_numa))
        missing = {
            gpu for consumer in consumers for gpu in consumer.gpu_ids
            if effective_gpu_numa.get(gpu, -1) < 0
        }
        if missing:
            logger.warning(
                "GPU NUMA discovery missing for %s; effective CPU cpuset "
                "only has NUMA node %s", sorted(missing), sole_numa,
            )
            effective_gpu_numa.update({gpu: sole_numa for gpu in missing})
    reserve = (
        max(0, int(reserve_cores))
        if reserve_cores is not None
        else int(math.ceil(len(available) * reserve_ratio))
    )
    budget = max(0, len(available) - min(reserve, len(available)))
    counts = _apportion(budget, consumers)
    minimums = {
        item.key: (max(1, len(set(item.gpu_ids)))
                   if item.weight > 0 and (item.priority or item.require_local_gpu_cores)
                   else int(item.weight > 0))
        for item in consumers
    }
    if not available and any(minimums.values()):
        raise RuntimeError("CPU affinity has no physical core available")
    if budget == 0 and any(minimums.values()):
        # A reserve larger than the effective cpuset cannot leave every role
        # unbound. Borrow one physical core and share it when necessary.
        budget = 1
        counts = _apportion(budget, consumers)
        logger.warning("CPU affinity reserve exhausted the cpuset; borrowing one core")
    shortage = sum(minimums.values()) > budget
    weight_sum = sum(max(0.0, item.weight) for item in consumers)
    raw = {item.key: budget * max(0.0, item.weight) / weight_sum
           for item in consumers} if weight_sum else {}
    if shortage:
        counts = dict(minimums)
        logger.warning(
            "CPU affinity has %d physical cores for %d minimum assignments; "
            "some cores will be shared", budget, sum(minimums.values()),
        )
    else:
        for item in consumers:
            while counts[item.key] < minimums[item.key]:
                donors = [other for other in consumers
                          if counts[other.key] > minimums[other.key]]
                donor = max(donors, key=lambda other: (
                    counts[other.key] - raw[other.key], counts[other.key]))
                counts[donor.key] -= 1
                counts[item.key] += 1
    usable = list(available)
    node_floors: Dict[int, int] = {}
    for item in consumers:
        if not item.weight or not (item.priority or item.require_local_gpu_cores):
            continue
        gpu_nodes = [effective_gpu_numa.get(gpu, -1) for gpu in item.gpu_ids]
        gpu_nodes = [node for node in gpu_nodes if node >= 0]
        if not gpu_nodes:
            continue
        per_node = _apportion(
            max(counts[item.key], len(gpu_nodes)),
            [CpuConsumer(str(node), gpu_nodes.count(node)) for node in sorted(set(gpu_nodes))],
        )
        for node, required in per_node.items():
            node_floors[int(node)] = max(node_floors.get(int(node), 0), required)
    # Reserve cores across NUMA nodes instead of cutting the sorted list at
    # one end, which could remove every usable core from a GPU's NUMA node.
    while len(usable) > budget:
        node_counts = {
            node: sum(core.numa_node == node for core in usable)
            for node in {core.numa_node for core in usable}
        }
        reserve_node = max(node_counts, key=lambda node: (
            node_counts[node] > node_floors.get(node, 0),
            node_counts[node] - node_floors.get(node, 0), node_counts[node], node))
        usable.pop(max(i for i, core in enumerate(usable)
                       if core.numa_node == reserve_node))
    usage = {core: 0 for core in usable}
    result: Dict[str, str] = {}
    assigned: Dict[str, Set[PhysicalCore]] = {}

    # GPU consumers first, matching SGLang's GPU-local partitioning; CPU-only
    # consumers then use the remaining cores without stealing a GPU-local core.
    ordered = sorted(enumerate(consumers), key=lambda pair: (
        -pair[1].priority, not pair[1].gpu_ids, pair[0]))
    for _, consumer in ordered:
        count = counts[consumer.key]
        if consumer.weight <= 0:
            assigned[consumer.key] = set()
            result[consumer.key] = ""
            continue
        gpu_nodes = [
            effective_gpu_numa[gpu]
            for gpu in consumer.gpu_ids
            if gpu in effective_gpu_numa and effective_gpu_numa[gpu] >= 0
        ]
        preferred_nodes = set(gpu_nodes)
        gpu_count = len(set(consumer.gpu_ids))
        strict_local = _is_strict_local(consumer, allow_remote_gpu_cores)
        if strict_local and consumer.require_local_gpu_cores and len(gpu_nodes) != len(consumer.gpu_ids):
            raise GpuLocalityError(f"{consumer.key} has no NUMA topology for every GPU")
        if strict_local and count < gpu_count:
            raise RuntimeError(
                f"{consumer.key} needs at least one CPU core per GPU "
                f"({gpu_count} GPUs), but was allocated only {count}"
            )
        if strict_local and preferred_nodes and count < len(preferred_nodes):
            raise GpuLocalityError(
                f"{consumer.key} needs CPU cores on {len(preferred_nodes)} GPU NUMA nodes "
                f"but was allocated only {count}"
            )
        selected = []
        if len(preferred_nodes) > 1:
            node_consumers = [CpuConsumer(str(node), gpu_nodes.count(node))
                              for node in sorted(preferred_nodes)]
            node_counts = _apportion(count, node_consumers)
            for node in sorted(preferred_nodes):
                local = [core for core in usable
                         if core.numa_node == node and core not in selected]
                if strict_local and len(local) < node_counts[str(node)]:
                    raise GpuLocalityError(
                        f"{consumer.key} cannot find {node_counts[str(node)]} "
                        f"CPU cores on GPU NUMA node {node}"
                    )
                selected.extend(sorted(local, key=lambda core: usage[core])[:node_counts[str(node)]])
        elif strict_local and preferred_nodes:
            node = next(iter(preferred_nodes))
            local_count = sum(core.numa_node == node for core in usable)
            if local_count < count:
                raise GpuLocalityError(
                    f"{consumer.key} cannot find {count} CPU cores on GPU NUMA node {node}"
                )
        local = [core for core in usable
                 if core.numa_node in preferred_nodes and core not in selected]
        remote = [core for core in usable
                  if core.numa_node not in preferred_nodes and core not in selected]
        selected.extend(sorted(local, key=lambda core: usage[core])[:count - len(selected)])
        if len(selected) < count and not strict_local:
            selected.extend(sorted(remote, key=lambda core: usage[core])[:count - len(selected)])
        # Locality fallback may borrow remote cores, but cannot satisfy a
        # per-consumer physical-core budget by counting SMT siblings or by
        # sharing the same core with itself. Keep real capacity failure out of
        # the GpuLocalityError retry path used by automatic launch.
        if allow_remote_gpu_cores and len(selected) < count:
            raise RuntimeError(
                f"{consumer.key} needs {count} distinct physical CPU cores, "
                f"but the effective cpuset after reserve provides only {len(usable)}"
            )
        for core in selected:
            usage[core] += 1
        assigned[consumer.key] = set(selected)
        logical = [cpu for core in selected for cpu in core.logical_cpus]
        result[consumer.key] = format_cpu_list(logical)
    # NUMA constraints can leave otherwise usable cores idle. Give those cores
    # to the consumers with the fewest assigned cores, preserving locality.
    for core in usable:
        if usage[core]:
            continue
        eligible = [item for item in consumers
                    if item.weight > 0 and (
                        not _is_strict_local(item, allow_remote_gpu_cores)
                        or not item.gpu_ids
                        or core.numa_node in {
                            effective_gpu_numa.get(gpu, -1) for gpu in item.gpu_ids
                        })]
        if not eligible:
            continue
        recipient = min(eligible, key=lambda item: (
            len(assigned[item.key]), -item.weight, item.key))
        assigned[recipient.key].add(core)
        existing = parse_cpu_list(result[recipient.key]) if result[recipient.key] else set()
        result[recipient.key] = format_cpu_list(existing | set(core.logical_cpus))
        usage[core] += 1
    # Extend masks within the unreserved pool so an idle role does not strand
    # its CPUs. Spread second owners across cores before adding third owners.
    # Existing minimum assignments can exceed this limit on a tiny cpuset.
    if reuse_factor > 1 and usable:
        targets = _apportion(len(usable) * reuse_factor, consumers)
        for item in consumers:
            targets[item.key] = max(targets[item.key], len(assigned[item.key]))
        while True:
            progress = False
            pending = sorted(
                (item for item in consumers
                 if item.weight > 0 and len(assigned[item.key]) < targets[item.key]),
                key=lambda item: (
                    len(assigned[item.key]) / targets[item.key],
                    len(assigned[item.key]), -item.weight, item.key),
            )
            if not pending:
                break
            for item in pending:
                preferred = {effective_gpu_numa.get(gpu, -1) for gpu in item.gpu_ids}
                preferred.discard(-1)
                strict = _is_strict_local(item, allow_remote_gpu_cores)
                candidates = [core for core in usable
                              if core not in assigned[item.key]
                              and usage[core] < reuse_factor
                              and (not strict or core.numa_node in preferred)]
                if not candidates:
                    continue
                if preferred:
                    local = [core for core in candidates if core.numa_node in preferred]
                    if local:
                        candidates = local
                gpu_nodes = [effective_gpu_numa.get(gpu, -1) for gpu in item.gpu_ids]
                gpu_nodes = [node for node in gpu_nodes if node >= 0]
                node_targets = _apportion(
                    targets[item.key],
                    [CpuConsumer(str(node), gpu_nodes.count(node))
                     for node in sorted(set(gpu_nodes))],
                ) if gpu_nodes else {}
                node_counts = {int(node): sum(c.numa_node == int(node)
                                              for c in assigned[item.key])
                               for node in node_targets}
                core = min(candidates, key=lambda c: (
                    node_counts.get(c.numa_node, 0) >= node_targets.get(str(c.numa_node), 0)
                    if node_targets else False,
                    usage[c], node_counts.get(c.numa_node, 0), c.logical_cpus[0]))
                assigned[item.key].add(core)
                usage[core] += 1
                progress = True
            if not progress:
                break
        for item in consumers:
            result[item.key] = format_cpu_list(
                cpu for core in assigned[item.key] for cpu in core.logical_cpus)
    shared = sum(count > 1 for count in usage.values())
    if shared:
        logger.warning("CPU affinity reuses %d physical core(s) across consumers", shared)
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
