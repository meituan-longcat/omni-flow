"""Observe native role ownership and physical placement; own no deployment state."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time

# These represent live physical/request owners, rather than retained transport
# tombstones or cached data. Missing counters fail qualification.
TOP_COUNTERS = ('active_requests', 'active_graph_calls', 'quarantined_resources',
                'physical_resource_releases', 'admission_contexts', 'admission_pending')
CLEANUP_COUNTERS = ('resource_generations', 'global_parameter_leases',
                    'global_parameter_physical_leases', 'active_cancel_interfaces',
                    'active_cancel_members', 'admission_control_owners',
                    'opaque_payload_requests', 'opaque_payload_objects', 'media_scopes')


def lifecycle_issues(rows):
    issues = []
    if not rows:
        return ['no owned role snapshots']
    for row in rows:
        name = row['name']
        snapshot = row['snapshot']
        for section, keys in ((snapshot, TOP_COUNTERS),
                              (snapshot.get('cleanup_indexes', {}), CLEANUP_COUNTERS)):
            for key in keys:
                value = section.get(key)
                if type(value) is not int or value != 0:
                    issues.append(f'{name}:{key}={value!r}')
        try:
            if role_compute_active(row):
                issues.append(f'{name}:active_native_activations')
        except RuntimeError as error:
            issues.append(f'{name}:{error}')
    return issues


def select_actors(items, groups, expected_roles):
    """Require exact owned role membership, including Entry, excluding MM actors."""
    selected = []
    counts = {role: 0 for role in expected_roles}
    seen = set()
    for item in items:
        name = str(item.get('name') or '')
        if not any(name.startswith(f'group_{group}_') for group in groups):
            continue
        role_part = name.partition('_role_')[2]
        role, separator, _ = role_part.partition('_ip_')
        if not separator or role not in counts:
            raise ValueError(f'unexpected owned role actor: {name}')
        identity = (str(item.get('namespace') or ''), name)
        if identity in seen:
            raise ValueError(f'duplicate owned role actor: {name}')
        seen.add(identity)
        counts[role] += 1
        selected.append(dict(name=name, namespace=identity[0], role=role))
    if counts != expected_roles:
        raise ValueError(f'incomplete owned roles: expected {expected_roles}, got {counts}')
    return selected


@dataclass(frozen=True)
class PhasePlacement:
    role: str
    actor_count: int
    host_count: int
    devices_per_actor: int


def placement_issues(rows, phases):
    """Validate declared physical capacity, independent of role/model names."""
    issues = []
    occupied = set()
    roles = [phase.role for phase in phases]
    if len(set(roles)) != len(roles) or any(row['role'] not in roles for row in rows):
        return ['unexpected or repeated phase role declaration']
    for phase in phases:
        if not phase.role or any(type(value) is not int or value < 1 for value in
                (phase.actor_count, phase.host_count, phase.devices_per_actor)):
            raise ValueError('phase placement requires positive physical dimensions')
        selected = [row for row in rows if row['role'] == phase.role]
        if len(selected) != phase.actor_count or len({row['node_id'] for row in selected}) != phase.host_count:
            issues.append(f'{phase.role}: actor/host placement differs from declaration')
        for row in selected:
            visible = row['devices']
            if not row['node_id'] or len(set(visible)) != phase.devices_per_actor or len(visible) != phase.devices_per_actor:
                issues.append(f'{phase.role}: device count differs from declaration')
            for device in visible:
                key = (row['node_id'], device)
                if key in occupied:
                    issues.append(f'{phase.role}: physical device overlaps another actor')
                occupied.add(key)
    return issues


def observe_placement(actors):
    """Read only owned worker placement, without adding a runtime business API."""
    if actors and all(isinstance(actor.get('placement'), dict) for actor in actors):
        return [dict(actor['placement']) for actor in actors]
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    @ray.remote(num_cpus=0)
    def read_processes(items):
        result = []
        for item in items:
            fields = Path(f'/proc/{item["pid"]}/environ').read_bytes().split(b'\0')
            visible = next((field.split(b'=', 1)[1].decode() for field in fields
                            if field.startswith(b'CUDA_VISIBLE_DEVICES=')), '')
            result.append(dict(name=item['name'], role=item['role'], pid=item['pid'],
                               node_id=ray.get_runtime_context().get_node_id(),
                               devices=[device.strip() for device in visible.split(',') if device.strip()]))
        return result

    table = ray._private.state.actors()
    by_name = {row['Name']: row for row in table.values() if row['State'] == 'ALIVE'}
    nodes = {}
    for actor in actors:
        row = by_name[actor['name']]
        node_id = row['Address']['NodeID']
        nodes.setdefault(node_id, []).append(dict(name=actor['name'], role=actor['role'], pid=row['Pid']))
    futures = [read_processes.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node, soft=False))
               .remote(items) for node, items in nodes.items()]
    return [row for group in ray.get(futures, timeout=30) for row in group]


class ZmqSnapshotHandle:
    """Direct ZMQ diagnostic handle for native Ray-free Role processes."""

    def __init__(self, ip: str, port: int, timeout_s: float = 5.0):
        self.ip = str(ip)
        self.port = int(port)
        self.timeout_s = float(timeout_s)

    def fetch_snapshot(self):
        import zmq
        from omni_flow.control_flow.sdk.transport import ROUTE_NATIVE_SNAPSHOT

        context = zmq.Context()
        dealer = context.socket(zmq.DEALER)
        try:
            dealer.setsockopt(zmq.LINGER, 0)
            dealer.connect(f"tcp://{self.ip}:{self.port}")
            frame = {
                "__path__": ROUTE_NATIVE_SNAPSHOT,
                "data": {},
                "__ts__": time.time(),
                "__timeout_ms__": float(self.timeout_s) * 1000,
            }
            dealer.send_multipart([b"", json.dumps(frame).encode("utf-8")])
            poller = zmq.Poller()
            poller.register(dealer, zmq.POLLIN)
            if dealer not in dict(poller.poll(timeout=max(1, int(self.timeout_s * 1000)))):
                raise TimeoutError(f"native_snapshot timed out for {self.ip}:{self.port}")
            parts = dealer.recv_multipart()
            payload = json.loads(parts[-1].decode("utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError(f"invalid native_snapshot payload from {self.ip}:{self.port}")
            return payload
        finally:
            dealer.close(linger=0)
            context.term()


def discover_native_actors(
    redis_host: str,
    redis_port: int,
    redis_password: str | None,
    groups,
    expected_roles,
    *,
    timeout_s: float = 5.0,
):
    """Discover owned native Role processes from Redis role_ready metadata."""
    from omni_flow.ci.pd.readiness import _resolve_probe_service_version
    from omni_flow.deploy.launch.role_runner import ROLE_READY_REDIS_PREFIX
    from omni_flow.deploy.launch.versioning import role_ready_redis_key
    from omni_flow.utils.redis_management.deployment import connect_primary_client

    client = connect_primary_client(
        None,
        host=redis_host,
        port=int(redis_port),
        db=0,
        password=redis_password,
        socket_timeout=5.0,
        socket_connect_timeout=5.0,
    )
    raw_items = {}
    active_ver = _resolve_probe_service_version(redis_host, int(redis_port), redis_password)
    prefixes = []
    if active_ver is not None:
        prefixes.append(role_ready_redis_key("", active_ver))
    prefixes.append(ROLE_READY_REDIS_PREFIX)
    try:
        for prefix in prefixes:
            for key in client.scan_iter(match=f"{prefix}group_*", count=100):
                key_str = key.decode("utf-8") if isinstance(key, bytes) else str(key)
                name = key_str[len(prefix):]
                if not any(name.startswith(f"group_{group}_") for group in groups):
                    continue
                raw = client.get(key)
                if not raw:
                    continue
                info = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                if info.get("ready") is True:
                    raw_items[name] = info
            if raw_items:
                break
    finally:
        client.close()
    if not raw_items:
        return None
    items = [dict(name=name, namespace="native") for name in sorted(raw_items)]
    actors = select_actors(items, groups, expected_roles)
    for actor in actors:
        info = raw_items[actor["name"]]
        ep = info.get("status_endpoint")
        if not (isinstance(ep, (list, tuple)) and len(ep) == 2 and ep[0] and ep[1]):
            raise RuntimeError(f"native role {actor['name']} missing status_endpoint in Redis")
        actor["handle"] = ZmqSnapshotHandle(str(ep[0]), int(ep[1]), timeout_s=timeout_s)
        actor["placement"] = dict(
            name=actor["name"],
            role=actor["role"],
            pid=int(info.get("pid") or 0),
            node_id=str(info.get("node_id") or ""),
            devices=[str(d).strip() for d in (info.get("devices") or []) if str(d).strip()],
        )
    return actors


def role_compute_active(row):
    """Use native execution owners; admission may precede predecessor inputs."""
    engines = row['snapshot'].get('native_engines')
    if not isinstance(engines, dict) or not engines:
        raise RuntimeError('phase observation requires native engine execution counters')
    counts = [engine.get('active_activations') for engine in engines.values()]
    if any(type(count) is not int or count < 0 for count in counts):
        raise RuntimeError('invalid native active activation counter')
    return any(count > 0 for count in counts)


class Probe:
    def __init__(self, actors, *, timeout_s, poll_s):
        self.actors = actors
        self.timeout_s = timeout_s
        self.poll_s = poll_s
        self.observations = []

    async def snapshot(self):
        async def read(actor):
            handle = actor['handle']
            if hasattr(handle, 'fetch_snapshot'):
                snapshot = await asyncio.to_thread(handle.fetch_snapshot)
            else:
                snapshot = await handle.native_snapshot.remote()
            return {key: actor[key] for key in ('name', 'namespace', 'role')} | {'snapshot': snapshot}
        rows = await asyncio.wait_for(asyncio.gather(*(read(actor) for actor in self.actors)),
                                      timeout=self.timeout_s)
        self.observations.append(dict(monotonic_s=time.monotonic(), actors=rows))
        return rows

    async def drained(self):
        deadline = time.monotonic() + self.timeout_s
        while True:
            rows = await self.snapshot()
            issues = lifecycle_issues(rows)
            if not issues:
                return rows
            if time.monotonic() >= deadline:
                raise RuntimeError('physical lifecycle did not drain: ' + '; '.join(issues))
            await asyncio.sleep(self.poll_s)

    async def phase_active(self, role, request_task, *, exclude_roles=()):
        deadline = time.monotonic() + self.timeout_s
        while True:
            if request_task.done():
                # Preserve an actual HTTP failure instead of calling it phase coverage.
                await request_task
                raise RuntimeError(f'request completed before observing {role} activity')
            rows = await self.snapshot()
            active = [row for row in rows if row['role'] == role and role_compute_active(row)]
            downstream_active = any(
                row['role'] in exclude_roles and role_compute_active(row)
                for row in rows)
            if active and not downstream_active:
                return active
            if time.monotonic() >= deadline:
                raise RuntimeError(f'no actual {role} activity observed before cancellation')
            await asyncio.sleep(self.poll_s)
