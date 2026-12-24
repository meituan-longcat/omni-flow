"""Deployment ownership only; request-time Redis discovery lives in Rust.

A service name identifies one application-wide topology across independent Ray
clusters. Each launch contributes its own nodes; no global network scan occurs.
"""
import ipaddress
import json
import logging
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from urllib.parse import quote, unquote, urlsplit

logger = logging.getLogger(__name__)
LOOPBACK = {"localhost", "127.0.0.1", "::1"}
_GPAGE_BASE_BYTES = 258
_GPAGE_PER_REPLICA_BYTES = 32
_GBUCKET_BASE_BYTES = 16
_GBUCKET_PER_REPLICA_BYTES = 8
_MAX_GPAGE_BUCKETS = 1 << 24
_SIZE_MULTIPLIERS = {
    "": 1,
    "b": 1,
    "k": 1000,
    "kb": 1000,
    "kib": 1024,
    "m": 1000**2,
    "mb": 1000**2,
    "mib": 1024**2,
    "g": 1000**3,
    "gb": 1000**3,
    "gib": 1024**3,
    "t": 1000**4,
    "tb": 1000**4,
    "tib": 1024**4,
}


def parse_redis_memory_bytes(value: str | int | None) -> int | None:
    """Parse a Redis `maxmemory` specification (int bytes or human string like `4gb`, `512mib`)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("redis max_memory must be an integer byte count or size string")
    if isinstance(value, int):
        if value < 0:
            raise ValueError("redis max_memory must be non-negative")
        return value if value > 0 else None
    raw = str(value).strip()
    if not raw or raw == "0":
        return None
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)", raw)
    if not match:
        raise ValueError(f"Invalid redis max_memory specification: {value!r}")
    amount = float(match.group(1))
    unit = match.group(2).lower()
    if unit not in _SIZE_MULTIPLIERS:
        raise ValueError(f"Unsupported redis max_memory unit: {value!r}")
    parsed = int(amount * _SIZE_MULTIPLIERS[unit])
    if parsed <= 0:
        raise ValueError(f"redis max_memory must be positive when specified: {value!r}")
    return parsed


def parse_gpage_buckets(value: str | int | None) -> int:
    """Parse a `:gb:` hash bucket count (`0` for legacy `:gpage:`, or power of two <= 2^24)."""
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError("redis gpage_buckets must be an integer (0 or power of two)")
    parsed = int(value) if isinstance(value, int) else int(str(value).strip() or "0")
    if parsed < 0 or (parsed != 0 and (parsed & (parsed - 1) != 0 or parsed > _MAX_GPAGE_BUCKETS)):
        raise ValueError(
            f"redis gpage_buckets must be 0 or a power of two <= {_MAX_GPAGE_BUCKETS}, got {value!r}"
        )
    return parsed


def _infer_sentinel_port(sentinels, explicit_port: int | None) -> int:
    """Resolve Sentinel port from explicit arg, first Sentinel seed URL/host:port, or default 26379."""
    if explicit_port is not None:
        return int(explicit_port)
    for item in sentinels or ():
        text = str(item).strip()
        if not text:
            continue
        if "://" in text:
            parsed = urlsplit(text)
            if parsed.port:
                return int(parsed.port)
        else:
            m = re.search(r":([0-9]+)$", text)
            if m:
                return int(m.group(1))
    return 26379


def parse_redis_appendonly(value: str | bool | None) -> bool:
    """Parse Redis AOF persistence toggle (defaults to True for backward compatibility)."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    raw = str(value).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid redis appendonly value: {value!r}")


def recommend_gpage_buckets(expected_logical_pages: int, *, target_pages_per_bucket: int = 192) -> int:
    """Recommend a power-of-two `:gb:` bucket count keeping every bucket well inside listpack (<=512)."""
    if expected_logical_pages <= 0:
        return 0
    if target_pages_per_bucket < 16 or target_pages_per_bucket > 384:
        raise ValueError("target_pages_per_bucket must be in [16, 384]")
    needed = max(1, (expected_logical_pages + target_pages_per_bucket - 1) // target_pages_per_bucket)
    buckets = 1 << (needed - 1).bit_length()
    return min(buckets, _MAX_GPAGE_BUCKETS)


def estimate_safe_gpage_capacity(
    max_memory_bytes: int,
    *,
    avg_replicas: int = 4,
    headroom_ratio: float | None = None,
    bucketed: bool = False,
    appendonly: bool = True,
) -> dict:
    """Estimate safe logical-page capacity for a Redis `maxmemory` budget.

    Supports both legacy per-page `:gpage:` (`258 + 32 * avg_replicas` B/page)
    and bucketed listpack `:gb:` (`16 + 8 * avg_replicas` B/page). When
    `headroom_ratio` is omitted, uses 0.65 with AOF enabled (reserving fork CoW
    + control/repl buffers) and 0.80 when AOF is disabled for volatile KV directories.
    """
    if max_memory_bytes <= 0:
        raise ValueError("max_memory_bytes must be positive")
    if avg_replicas < 1:
        raise ValueError("avg_replicas must be >= 1")
    if headroom_ratio is None:
        headroom_ratio = 0.65 if appendonly else 0.80
    if not (0.0 < headroom_ratio <= 1.0):
        raise ValueError("headroom_ratio must be in (0, 1]")
    if bucketed:
        bytes_per_page = _GBUCKET_BASE_BYTES + _GBUCKET_PER_REPLICA_BYTES * avg_replicas
    else:
        bytes_per_page = _GPAGE_BASE_BYTES + _GPAGE_PER_REPLICA_BYTES * avg_replicas
    usable_bytes = int(max_memory_bytes * headroom_ratio)
    safe_logical_pages = usable_bytes // bytes_per_page
    return {
        "max_memory_bytes": int(max_memory_bytes),
        "headroom_ratio": float(headroom_ratio),
        "avg_replicas": int(avg_replicas),
        "bucketed": bool(bucketed),
        "appendonly": bool(appendonly),
        "bytes_per_page": int(bytes_per_page),
        "usable_bytes": int(usable_bytes),
        "safe_logical_pages": int(safe_logical_pages),
    }


def check_cluster_kv_budget(
    max_memory_bytes: int | None,
    *,
    declared_cluster_kv_pages: int | None = None,
    avg_replicas: int = 4,
    headroom_ratio: float | None = None,
    bucketed: bool = False,
    appendonly: bool = True,
) -> dict | None:
    """Evaluate Redis `maxmemory` against declared cluster KV pages and log warnings on overflow."""
    if not max_memory_bytes:
        return None
    budget = estimate_safe_gpage_capacity(
        max_memory_bytes,
        avg_replicas=avg_replicas,
        headroom_ratio=headroom_ratio,
        bucketed=bucketed,
        appendonly=appendonly,
    )
    budget["declared_cluster_kv_pages"] = declared_cluster_kv_pages
    budget["within_budget"] = (
        declared_cluster_kv_pages is None
        or declared_cluster_kv_pages <= budget["safe_logical_pages"]
    )
    mode_label = ":gb:" if bucketed else ":gpage:"
    if declared_cluster_kv_pages is not None and declared_cluster_kv_pages > budget["safe_logical_pages"]:
        logger.warning(
            "Redis maxmemory=%d B supports ~%d safe %s logical pages "
            "(avg_replicas=%d, headroom=%.0f%%), but declared cluster KV pages=%d exceeds budget; "
            "increase --redis-max-memory to avoid noeviction OOM.",
            budget["max_memory_bytes"],
            budget["safe_logical_pages"],
            mode_label,
            budget["avg_replicas"],
            budget["headroom_ratio"] * 100.0,
            declared_cluster_kv_pages,
        )
    else:
        logger.info(
            "Redis maxmemory=%d B -> safe %s budget=%d logical pages "
            "(avg_replicas=%d, bytes_per_page=%d B, headroom=%.0f%%, appendonly=%s)",
            budget["max_memory_bytes"],
            mode_label,
            budget["safe_logical_pages"],
            budget["avg_replicas"],
            budget["bytes_per_page"],
            budget["headroom_ratio"] * 100.0,
            "yes" if appendonly else "no",
        )
    return budget


def mode_for(mode, host, sentinels=()):
    if host in {"0.0.0.0", "::"}:
        raise ValueError("Redis connection host cannot be a wildcard bind address")
    value = mode or ("remote" if sentinels else "local" if host in LOOPBACK else "remote")
    if value not in {"remote", "resource", "local"}:
        raise ValueError("redis-mode must be remote, resource or local")
    if value == "local" and (host not in LOOPBACK or sentinels):
        raise ValueError("local mode requires a loopback address and no Sentinel endpoints")
    return value


def connection_config(host, port, db, password, sentinels=(), service=None):
    auth = f":{quote(password, safe='')}@" if password else ""
    if sentinels:
        if not service or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", service):
            raise ValueError("Sentinel requires an application-wide --redis-service name")
        endpoints = []
        for item in sentinels:
            # Endpoint URLs can carry Sentinel credentials independent of Redis.
            endpoints.append(item if "://" in item else f"redis://{auth}{item}/0")
        return json.dumps(dict(topology="sentinel", endpoints=endpoints,
                              service=service, db=db, password=password), separators=(",", ":"))
    address = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"redis://{auth}{address}:{port}/{db}"


def resolve_connection_config(env=None, *, host="127.0.0.1", port=6379, db=0, password=None,
                              override_key=None):
    """Resolve a shared Redis connection config (direct URL or Sentinel JSON)."""
    mapping = os.environ if env is None else env
    if override_key and override_key in mapping:
        value = str(mapping[override_key]).strip()
        if not value:
            raise ValueError(f"{override_key} must not be empty when configured")
        return value
    if mapping.get("OMNI_FLOW_REDIS_CONNECTION"):
        return mapping["OMNI_FLOW_REDIS_CONNECTION"]
    return connection_config(host, port, db, password)


def connect_primary_client(
    connection: str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 6379,
    db: int = 0,
    password: str | None = None,
    socket_timeout: float = 5.0,
    socket_connect_timeout: float = 5.0,
    decode_responses: bool = False,
):
    """Return a writable Python `redis.Redis` client supporting both Direct URLs and Sentinel JSON."""
    import redis

    resolved = (connection or "").strip() or resolve_connection_config(
        host=host, port=port, db=db, password=password
    )
    if resolved.startswith("{"):
        parsed = json.loads(resolved)
        if parsed.get("topology") == "sentinel":
            endpoints = list(parsed.get("endpoints") or ())
            service = parsed.get("service")
            target_db = int(parsed.get("db", db))
            target_password = parsed.get("password") if parsed.get("password") is not None else password
            primary = _discover(endpoints, service, target_password)
            if primary is None:
                raise redis.ConnectionError(
                    f"Sentinel service {service!r} has no reachable writable primary"
                )
            return redis.Redis(
                host=primary[0],
                port=primary[1],
                db=target_db,
                password=target_password,
                socket_timeout=socket_timeout,
                socket_connect_timeout=socket_connect_timeout,
                decode_responses=decode_responses,
            )
        if parsed.get("topology") == "direct" and parsed.get("url"):
            return redis.Redis.from_url(
                parsed["url"],
                socket_timeout=socket_timeout,
                socket_connect_timeout=socket_connect_timeout,
                decode_responses=decode_responses,
            )
    if "://" in resolved:
        return redis.Redis.from_url(
            resolved,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_connect_timeout,
            decode_responses=decode_responses,
        )
    return redis.Redis(
        host=host,
        port=int(port),
        db=int(db),
        password=password,
        socket_timeout=socket_timeout,
        socket_connect_timeout=socket_connect_timeout,
        decode_responses=decode_responses,
    )


def _binary(name):
    from omni_flow.utils.redis_management.owned import discover_redis_server
    if name == "redis-server":
        found = discover_redis_server()
    else:
        found = shutil.which(name)
    if not found:
        raise RuntimeError(f"{name} is not installed on the participating node")
    return found


def _quote(value):
    # Redis configuration uses quoted strings with backslash escapes.
    return json.dumps(str(value), ensure_ascii=True)


def _client(host, port, password):
    import redis
    return redis.Redis(host=host, port=port, password=password,
                       socket_connect_timeout=2, socket_timeout=2, decode_responses=True,
                       retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0))


def _discover(endpoints, service, node_password=None):
    import redis
    for endpoint in endpoints:
        client = redis.Redis.from_url(endpoint, socket_connect_timeout=2,
                                     socket_timeout=2, decode_responses=True,
                                     retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0))
        try:
            result = client.execute_command("SENTINEL", "get-master-addr-by-name", service)
            if result:
                address = (str(result[0]), int(result[1]))
                secret = node_password if node_password is not None else unquote(urlsplit(endpoint).password or "") or None
                node = _client(*address, secret)
                try:
                    if node.role()[0] == "master":
                        return address
                finally:
                    node.close()
        except redis.RedisError:
            pass
        finally:
            client.close()
    return None


def parse_peer_hosts(raw) -> list[str]:
    """Parse a peer IP/host list from a string (comma/whitespace separated) or iterable.

    Accepts bare IPs/hostnames, ``host:port``, or URLs (``http://host:port``, ``redis://...``),
    extracting concrete host addresses in deduplicated order.
    """
    if raw is None:
        return []
    items = [raw] if isinstance(raw, str) else list(raw)
    out: list[str] = []
    for item in items:
        if item is None:
            continue
        for token in re.split(r"[\s,]+", str(item).strip()):
            tok = token.strip()
            if not tok:
                continue
            if "://" in tok:
                parsed = urlsplit(tok)
                host = (parsed.hostname or "").strip()
            elif tok.startswith("["):
                host = tok.split("]", 1)[0].lstrip("[").strip()
            elif tok.count(":") == 1:
                host = tok.rsplit(":", 1)[0].strip()
            else:
                host = tok
            if host and host not in out:
                out.append(host)
    return out


def discover_cluster_from_peers(
    peers,
    *,
    service: str | None = None,
    redis_port: int = 6379,
    sentinel_port: int = 26379,
    password: str | None = None,
    db: int = 0,
) -> dict:
    """Discover a live Redis Master + Sentinel topology from a list of available machine IPs.

    Iterates through all candidate hosts, skipping unreachable/dead nodes (e.g. a failed
    initial master) and non-Redis/non-Sentinel nodes until any surviving Sentinel or Redis
    replica/primary reveals the current cluster topology and active master.
    """
    candidates = parse_peer_hosts(peers)
    if not candidates:
        raise ValueError("peers must contain at least one concrete IP address or hostname")
    errors: list[str] = []
    direct_fallback: dict | None = None
    for host in candidates:
        try:
            addr = ipaddress.ip_address(host)
            if addr.is_unspecified:
                errors.append(f"{host}: unspecified address")
                continue
        except ValueError:
            pass
        try:
            found = _discover_cluster_from_single_peer(
                host,
                service=service,
                redis_port=redis_port,
                sentinel_port=sentinel_port,
                password=password,
                db=db,
            )
            found["discovered_via"] = host
            if found.get("topology") == "sentinel":
                return found
            if direct_fallback is None:
                direct_fallback = found
        except Exception as exc:
            errors.append(f"{host}: {exc}")
    if direct_fallback is not None:
        return direct_fallback
    raise RuntimeError(
        f"Failed to discover live Redis cluster from any peer in {candidates}: "
        + "; ".join(errors)
    )


def discover_cluster_from_peer(
    peer_ip: str,
    *,
    service: str | None = None,
    redis_port: int = 6379,
    sentinel_port: int = 26379,
    password: str | None = None,
    db: int = 0,
) -> dict:
    """Discover a live Redis/Sentinel topology given ONLY any surviving node IP.

    Works even if the original initial master died and failed over:
    1. Probes `peer_ip:sentinel_port` via `SENTINEL masters` / `SENTINEL sentinels`
       to discover the service name (when omitted), current primary, and all
       peer Sentinels.
    2. Falls back to probing `peer_ip:redis_port` via `ROLE`: if `peer_ip` is a
       replica, follows its `master_host:master_port` and checks
       `master_host:sentinel_port` for the Sentinel topology.
    """
    candidates = parse_peer_hosts(peer_ip)
    if len(candidates) > 1:
        return discover_cluster_from_peers(
            candidates,
            service=service,
            redis_port=redis_port,
            sentinel_port=sentinel_port,
            password=password,
            db=db,
        )
    single = candidates[0] if candidates else str(peer_ip or "").strip()
    return _discover_cluster_from_single_peer(
        single,
        service=service,
        redis_port=redis_port,
        sentinel_port=sentinel_port,
        password=password,
        db=db,
    )


def _discover_cluster_from_single_peer(
    peer_ip: str,
    *,
    service: str | None = None,
    redis_port: int = 6379,
    sentinel_port: int = 26379,
    password: str | None = None,
    db: int = 0,
) -> dict:
    import redis

    if not peer_ip or ipaddress.ip_address(peer_ip).is_unspecified:
        raise ValueError("peer_ip must be a concrete IP address of a live cluster node")

    def _probe_sentinel(host: str, port: int, svc: str | None):
        cli = _client(host, port, password)
        try:
            resolved_service = svc
            if not resolved_service:
                masters = cli.execute_command("SENTINEL", "masters")
                if not masters:
                    return None
                names = []
                for entry in masters:
                    if isinstance(entry, dict) and entry.get("name"):
                        names.append(str(entry["name"]))
                    elif isinstance(entry, (list, tuple)):
                        it = iter(entry)
                        kv = dict(zip(it, it))
                        if kv.get("name"):
                            names.append(str(kv["name"]))
                if len(names) != 1:
                    return None
                resolved_service = names[0]
            addr = cli.execute_command("SENTINEL", "get-master-addr-by-name", resolved_service)
            if not addr:
                return None
            primary = (str(addr[0]), int(addr[1]))
            endpoints = [connection_config(host, port, 0, password)]
            try:
                for peer in cli.sentinel_sentinels(resolved_service):
                    if peer.get("ip") and peer.get("port"):
                        endpoints.append(connection_config(str(peer["ip"]), int(peer["port"]), 0, password))
            except redis.RedisError:
                pass
            endpoints = list(dict.fromkeys(endpoints))
            return {
                "topology": "sentinel",
                "service": resolved_service,
                "primary": primary,
                "endpoints": endpoints,
                "connection": connection_config(primary[0], primary[1], db, password, endpoints, resolved_service),
            }
        except redis.RedisError:
            return None
        finally:
            cli.close()

    found = _probe_sentinel(peer_ip, sentinel_port, service)
    if found is not None:
        return found

    cli = _client(peer_ip, redis_port, password)
    try:
        role_info = cli.role()
        role = role_info[0] if role_info else None
        if role == "master":
            primary = (peer_ip, int(redis_port))
        elif role == "slave" and len(role_info) >= 3:
            primary = (str(role_info[1]), int(role_info[2]))
            found = _probe_sentinel(primary[0], sentinel_port, service)
            if found is not None:
                return found
        else:
            raise RuntimeError(f"Unsupported Redis role on {peer_ip}:{redis_port}: {role!r}")
        return {
            "topology": "direct",
            "service": service,
            "primary": primary,
            "endpoints": [],
            "connection": connection_config(primary[0], primary[1], db, password),
        }
    except redis.RedisError as exc:
        raise RuntimeError(
            f"Failed to discover live Redis cluster from peer {peer_ip} "
            f"(tried sentinel:{sentinel_port} and redis:{redis_port}): {exc}"
        ) from exc
    finally:
        cli.close()


def _write_private(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as output:
        output.write(text)


def _ensure_replicaof_in_config(config_path, primary):
    """Reconcile persisted redis.conf to follow `primary` before starting a stopped node."""
    lines = config_path.read_text(encoding="utf-8").splitlines()
    filtered = [
        line for line in lines
        if not re.match(r"^\s*(?:replicaof|slaveof)\s+", line, re.IGNORECASE)
    ]
    filtered.append(f"replicaof {primary[0]} {primary[1]}")
    tmp = config_path.with_suffix(".conf.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as output:
        output.write("\n".join(filtered) + "\n")
    os.replace(tmp, config_path)


def _start(config, sentinel=False):
    command = [_binary("redis-server"), str(config)]
    if sentinel:
        command.append("--sentinel")
    # Passwords live in private config files, never argv or error output.
    result = subprocess.run(command, capture_output=True, timeout=15)
    if result.returncode:
        logfile = "sentinel.log" if sentinel else "server.log"
        raise RuntimeError(f"Redis startup failed; inspect {config.parent / logfile}")


def _start_redis(config, client):
    import redis
    _start(config)
    deadline = time.monotonic() + 10
    while True:
        try:
            if client.ping():
                return
        except redis.ConnectionError:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError("Redis did not become ready")
        time.sleep(.1)


def ensure_node(*, mode, host, port, password, service, master_ip=None,
                sentinel_port=26379, sentinels=(), state_dir=None, bootstrap=False,
                max_memory=None, appendonly=None):
    """Idempotently start node-owned daemons. Never kill or reconfigure an unrelated Redis instance.

    Saved Redis/Sentinel configs are authoritative after the initial bootstrap.
    Daemons outlive the invoking resource group and are not killed on shutdown.
    """
    import fcntl
    import redis
    if mode == "remote":
        return
    if not 1 <= port <= 65535 or not 1 <= sentinel_port <= 65535:
        raise ValueError("Redis and Sentinel ports must be in 1..65535")
    if not service or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", service):
        raise ValueError("invalid Redis service name")
    resolved_max_memory = parse_redis_memory_bytes(
        max_memory if max_memory is not None else os.environ.get("OMNI_FLOW_REDIS_MAX_MEMORY")
    )
    resolved_appendonly = parse_redis_appendonly(
        appendonly if appendonly is not None else os.environ.get("OMNI_FLOW_REDIS_APPENDONLY")
    )
    if mode == "resource":
        if not password:
            raise ValueError("resource Redis requires a shared password")
        if master_ip:
            if ipaddress.ip_address(master_ip).is_unspecified:
                raise ValueError("--redis-master-ip cannot be an unspecified address")
        elif bootstrap or not sentinels:
            raise ValueError("resource mode requires --redis-master-ip or live --redis-sentinel seeds")
    root = Path(state_dir).expanduser() if state_dir else Path.home() / ".local/state/omni-flow/redis"
    root = (root / service / str(port)).resolve()
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "startup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = root / "redis.conf"
        sentinel_config = root / "sentinel.conf"
        marker = root / "owner.json"
        identity = dict(service=service, host=host, port=port, mode=mode, sentinel_port=sentinel_port)
        if marker.exists() and json.loads(marker.read_text()) != identity:
            raise RuntimeError("Redis state directory belongs to a different node/topology")
        client = _client(host, port, password)
        running = False
        try:
            running = client.ping()
        except redis.AuthenticationError as exc:
            raise RuntimeError("Redis endpoint exists but authentication failed") from exc
        except redis.ConnectionError:
            pass
        if running:
            if mode == "local" and not marker.exists():
                if client.role()[0] != "master":
                    client.close()
                    raise RuntimeError("local Redis endpoint must be a writable primary")
                if client.config_get("maxmemory-policy").get("maxmemory-policy") != "noeviction":
                    client.close()
                    raise RuntimeError("local Redis metadata requires noeviction")
                client.close()
                return
            if not marker.exists() or client.config_get("dir").get("dir") != str(root):
                raise RuntimeError("Redis port belongs to an unmanaged instance; use remote mode")
        current = None
        if mode == "resource":
            initialized = marker.exists() and config.exists() and (root / "initialized").exists()
            current = _discover(sentinels, service, password)
            if not running and initialized:
                if current is not None and current != (host, port):
                    # A live primary already exists elsewhere (e.g., failover happened
                    # while this former primary was down). Reconcile replicaof before
                    # starting so this node never briefly boots as a second master.
                    _ensure_replicaof_in_config(config, current)
                _start_redis(config, client)
                running = True
            if current is None and sentinel_config.exists():
                # The local persisted Sentinel knows peers even if the original seed died.
                local_sentinel = _client(host, sentinel_port, password)
                try:
                    local_sentinel.ping()
                except redis.ConnectionError:
                    _start(sentinel_config, sentinel=True)
                finally:
                    local_sentinel.close()
                deadline = time.monotonic() + 15
                local_url = connection_config(host, sentinel_port, 0, password)
                while current is None and time.monotonic() < deadline:
                    current = _discover([local_url, *sentinels], service, password)
                    if current is None:
                        time.sleep(.2)
            may_bootstrap = bootstrap and host == master_ip and not (root / "initialized").exists()
            if current is None and not may_bootstrap and not sentinel_config.exists():
                # Independently launched groups may arrive before the initial
                # Sentinel has started. Wait without creating a second primary.
                deadline = time.monotonic() + 15
                while current is None and time.monotonic() < deadline:
                    time.sleep(.2)
                    current = _discover(sentinels, service, password)
            if current is None:
                if not may_bootstrap:
                    raise RuntimeError("No Sentinel seed available; supply a live seed. Only the initial master may --redis-bootstrap a new service")
                current = (master_ip, port)
            if initialized and current != (host, port):
                # If discovery succeeded via local persisted Sentinel after startup,
                # ensure the running Redis is not stranded as an isolated master.
                if client.role()[0] == "master":
                    client.replicaof(current[0], current[1])
        if not marker.exists():
            # Record ownership before daemon creation; failed starts remain diagnosable.
            _write_private(marker, json.dumps(identity))
        if not config.exists():
            aof_directive = "appendonly yes" if resolved_appendonly else "appendonly no"
            lines = [f"bind {host}", f"port {port}", "daemonize yes", "protected-mode yes",
                     f"dir {_quote(root)}", f"pidfile {_quote(root / 'redis.pid')}",
                     f"logfile {_quote(root / 'server.log')}", aof_directive,
                     "maxmemory-policy noeviction"]
            if not resolved_appendonly:
                lines.append('save ""')
            if resolved_max_memory is not None:
                lines.append(f"maxmemory {resolved_max_memory}")
            if password:
                lines += [f"requirepass {_quote(password)}", f"masterauth {_quote(password)}"]
            if mode == "resource":
                lines += [f"replica-announce-ip {host}", f"replica-announce-port {port}",
                          "min-replicas-to-write 1", "min-replicas-max-lag 5"]
                if current != (host, port):
                    lines += [f"replicaof {current[0]} {current[1]}"]
            _write_private(config, "\n".join(lines) + "\n")
        if not running:
            _start_redis(config, client)
        if mode == "resource":
            if not sentinel_config.exists():
                lines = [f"bind {host}", f"port {sentinel_port}", "daemonize yes",
                         f"dir {_quote(root)}", f"pidfile {_quote(root / 'sentinel.pid')}",
                         f"logfile {_quote(root / 'sentinel.log')}",
                         f"requirepass {_quote(password)}",
                         f"sentinel monitor {service} {current[0]} {current[1]} 2",
                         f"sentinel auth-pass {service} {_quote(password)}",
                         f"sentinel sentinel-pass {_quote(password)}",
                         f"sentinel announce-ip {host}", f"sentinel announce-port {sentinel_port}",
                         f"sentinel down-after-milliseconds {service} 5000",
                         f"sentinel failover-timeout {service} 30000"]
                _write_private(sentinel_config, "\n".join(lines) + "\n")
            sentinel = _client(host, sentinel_port, password)
            try:
                sentinel.ping()
                if sentinel.info("server").get("config_file") != str(sentinel_config):
                    raise RuntimeError("Sentinel port belongs to an unmanaged instance")
                if not sentinel.execute_command("SENTINEL", "get-master-addr-by-name", service):
                    raise RuntimeError("Sentinel port belongs to another service")
            except redis.ConnectionError:
                _start(sentinel_config, sentinel=True)
            finally:
                sentinel.close()
            if not (root / "initialized").exists():
                _write_private(root / "initialized", "initialized\n")
        client.close()


def _interface_ip_addresses() -> set[str]:
    addrs: set[str] = set()
    try:
        import fcntl
        import struct

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            for _, ifname in socket.if_nameindex():
                try:
                    req = struct.pack("256s", ifname[:15].encode("utf-8"))
                    packed = fcntl.ioctl(sock.fileno(), 0x8915, req)
                    addrs.add(socket.inet_ntoa(packed[20:24]))
                except OSError:
                    continue
    except (AttributeError, ImportError, OSError):
        pass
    try:
        result = subprocess.run(
            ["ip", "-o", "addr", "show"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                parts = line.split()
                for idx, token in enumerate(parts[:-1]):
                    if token in ("inet", "inet6"):
                        addr = parts[idx + 1].split("/", 1)[0].split("%", 1)[0]
                        if addr:
                            addrs.add(addr)
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        pass
    return addrs


def _local_ip_addresses() -> set[str]:
    addrs = {"127.0.0.1", "localhost", "::1"}
    env_host = os.environ.get("OMNI_FLOW_HOST_IP", "").strip()
    if env_host:
        addrs.add(env_host)
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None):
            addrs.add(info[4][0])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            addrs.add(sock.getsockname()[0])
    except OSError:
        pass
    addrs.update(_interface_ip_addresses())
    return addrs


def _ensure_node_remote_via_ssh(target_host: str, kwargs: dict) -> None:
    import base64
    import sys

    payload = base64.b64encode(json.dumps(kwargs).encode("utf-8")).decode("ascii")
    remote_py = (
        "import base64, json; "
        "from omni_flow.utils.redis_management.deployment import ensure_node; "
        f"ensure_node(**json.loads(base64.b64decode({payload!r}).decode('utf-8')))"
    )
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        target_host,
        sys.executable,
        "-c",
        remote_py,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise RuntimeError(
            f"Remote ensure_node on {target_host} failed (rc={result.returncode}): "
            f"{(result.stderr or result.stdout).strip()}"
        )


def prepare(instances, *, mode, host, port, db, password, master_ip=None,
            service=None, sentinels=(), sentinel_port=None, state_dir=None, bootstrap=False,
            node_hosts=None, remote_executor=None, max_memory=None,
            declared_cluster_kv_pages=None, appendonly=None, gpage_buckets=None):
    """Prepare Redis in local/resource/remote mode without Ray."""
    expanded_sentinels = [
        item.strip()
        for raw in (sentinels or ())
        for item in str(raw).split(",")
        if item.strip()
    ]
    resolved_sentinel_port = _infer_sentinel_port(expanded_sentinels, sentinel_port)
    mode = mode_for(mode, host, expanded_sentinels)
    # In resource mode, `--redis-host` (when non-loopback) acts as the initial
    # master/peer IP if `--redis-master-ip` is omitted, avoiding duplicate flags.
    if mode == "resource" and not master_ip and host not in LOOPBACK:
        master_ip = host
    resolved_max_memory = parse_redis_memory_bytes(
        max_memory if max_memory is not None else os.environ.get("OMNI_FLOW_REDIS_MAX_MEMORY")
    )
    resolved_appendonly = parse_redis_appendonly(
        appendonly if appendonly is not None else os.environ.get("OMNI_FLOW_REDIS_APPENDONLY")
    )
    resolved_buckets = parse_gpage_buckets(
        gpage_buckets if gpage_buckets is not None else os.environ.get("OMNI_FLOW_REDIS_GPAGE_BUCKETS")
    )
    if gpage_buckets is not None:
        os.environ["OMNI_FLOW_REDIS_GPAGE_BUCKETS"] = str(resolved_buckets)
    check_cluster_kv_budget(
        resolved_max_memory,
        declared_cluster_kv_pages=declared_cluster_kv_pages,
        bucketed=resolved_buckets > 0,
        appendonly=resolved_appendonly,
    )
    service = service or ("local" if mode == "local" else None)
    nodes = dict(node_hosts or {})
    selected = {b.node_id for _, pg, _ in instances for b in getattr(pg, "bundles", ())}
    for _, pg, _ in instances:
        pg_hosts = getattr(pg, "node_hosts", None)
        if isinstance(pg_hosts, dict):
            for nid, ip in pg_hosts.items():
                nodes.setdefault(nid, ip)
    if not nodes and selected:
        nodes = {nid: host for nid in selected}
    if not selected and mode == "local":
        selected = {"local"}
        nodes = {"local": host}
    if not selected or any(n not in nodes for n in selected):
        raise ValueError("Redis deployment requires resolved physical resource nodes")
    if mode == "local" and len(selected) != 1:
        raise ValueError("local Redis cannot back a deployment spanning multiple machines; use resource or remote")
    seeds = list(expanded_sentinels)
    probe_candidates: list[str] = []
    for raw_cand in (master_ip, host):
        for parsed_host in parse_peer_hosts(raw_cand):
            if parsed_host not in LOOPBACK and parsed_host not in probe_candidates:
                probe_candidates.append(parsed_host)
    if mode == "resource" and not seeds and probe_candidates:
        try:
            discovered = discover_cluster_from_peers(
                probe_candidates,
                service=service,
                redis_port=port,
                sentinel_port=resolved_sentinel_port,
                password=password,
                db=db,
            )
            if not service and discovered.get("service"):
                service = discovered["service"]
            if discovered.get("primary"):
                host, port = discovered["primary"]
            for ep in discovered.get("endpoints") or ():
                if ep not in seeds:
                    seeds.append(ep)
        except Exception:
            pass
    elif mode == "remote" and not seeds and probe_candidates:
            try:
                discovered = discover_cluster_from_peers(
                    probe_candidates,
                    service=service,
                    redis_port=port,
                    sentinel_port=resolved_sentinel_port,
                    password=password,
                    db=db,
                )
                if discovered.get("topology") == "sentinel" and discovered.get("endpoints"):
                    service = discovered["service"]
                    seeds = list(discovered["endpoints"])
                    if discovered.get("primary"):
                        host, port = discovered["primary"]
                elif discovered.get("primary"):
                    host, port = discovered["primary"]
            except Exception:
                pass
    host_list = parse_peer_hosts(host)
    if len(host_list) > 1:
        host = host_list[0]
    master_list = parse_peer_hosts(master_ip)
    if len(master_list) > 1:
        master_ip = master_list[0]
    if mode == "resource":
        if not service:
            raise ValueError("resource mode requires a shared --redis-service")
        if master_ip:
            seed = connection_config(master_ip, resolved_sentinel_port, 0, password)
            if seed not in seeds:
                seeds.append(seed)
        elif not seeds and host not in LOOPBACK:
            seeds.append(connection_config(host, resolved_sentinel_port, 0, password))
        elif bootstrap or not seeds:
            raise ValueError("resource mode requires --redis-master-ip, --redis-host, or live --redis-sentinel seeds")
    # Bare host:port seeds use the shared password; URLs may override Sentinel auth.
    connection = connection_config(host, port, db, password, seeds, service)
    if seeds:
        seeds = json.loads(connection)["endpoints"]
    if mode != "remote":
        ordered = sorted(selected, key=lambda node: nodes[node] != master_ip)
        local_ips = _local_ip_addresses()
        for node in ordered:
            target_host = host if mode == "local" else nodes[node]
            node_kwargs = dict(
                mode=mode,
                host=target_host,
                port=port,
                password=password,
                service=service,
                master_ip=master_ip,
                sentinel_port=resolved_sentinel_port,
                sentinels=list(seeds),
                state_dir=str(state_dir) if state_dir is not None else None,
                bootstrap=bootstrap,
                max_memory=resolved_max_memory,
                appendonly=resolved_appendonly,
            )
            is_local = (
                mode == "local"
                or target_host in local_ips
                or target_host.startswith("127.")
            )
            if is_local:
                ensure_node(**node_kwargs)
            elif remote_executor is not None:
                remote_executor(target_host, node_kwargs)
            else:
                _ensure_node_remote_via_ssh(target_host, node_kwargs)
        if mode == "resource":
            # Clients retain seeds contributed by this launch as well as cross-group seeds.
            seeds = list(dict.fromkeys(seeds + [connection_config(nodes[n], resolved_sentinel_port, 0, password) for n in ordered]))
            connection = connection_config(host, port, db, password, seeds, service)
            seeds = wait_for_members(seeds, service, password,
                                     [(nodes[n], port) for n in ordered], db=db)
            if len(seeds) < 3:
                logger.warning(
                    "Redis resource service %r currently has %d Sentinel seed(s); "
                    "at least 3 independent hosts are required for automatic failover "
                    "and continued writes after a host loss (quorum=2, min-replicas-to-write=1)",
                    service, len(seeds),
                )
            connection = connection_config(host, port, db, password, seeds, service)
    return connection


def evaluate_ha_topology(connection: str) -> dict:
    """Inspect a Redis connection config and report automatic failover readiness."""
    raw = (connection or "").strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if parsed.get("topology") == "sentinel":
            endpoints = list(dict.fromkeys(parsed.get("endpoints") or []))
            count = len(endpoints)
            if count >= 3:
                return {
                    "topology": "sentinel",
                    "sentinel_count": count,
                    "auto_failover_ready": True,
                    "status": "ha_ready",
                    "reason": f"{count} Sentinel nodes satisfy quorum=2 and write availability on single-host loss",
                }
            return {
                "topology": "sentinel",
                "sentinel_count": count,
                "auto_failover_ready": False,
                "status": "degraded_insufficient_quorum",
                "reason": (
                    f"Only {count} Sentinel node(s) configured; quorum=2 and min-replicas-to-write=1 "
                    "require >= 3 independent hosts for automatic failover"
                ),
            }
    return {
        "topology": "direct",
        "sentinel_count": 0,
        "auto_failover_ready": False,
        "status": "single_point",
        "reason": "Direct/standalone Redis has no Sentinel automatic failover",
    }


def wait_for_members(endpoints, service, password, members, timeout=60, db=0):
    """Startup readiness for assigned members, not a failure-domain HA claim.

    Independent launches may contribute additional replicas. Keep quorum and
    single-replica write protection even when this launch contributes one node.
    """
    import redis
    import uuid
    endpoints = list(dict.fromkeys(endpoints))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            primaries = set()
            observers = set()
            discovered = []
            for endpoint in endpoints:
                try:
                    with redis.Redis.from_url(endpoint, socket_connect_timeout=1,
                            socket_timeout=1, decode_responses=True,
                            retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0)) as client:
                        for peer in client.sentinel_sentinels(service):
                            discovered.append(connection_config(peer["ip"], int(peer["port"]),
                                                                0, password))
                        client.execute_command("SENTINEL", "CKQUORUM", service)
                        address = client.sentinel_get_master_addr_by_name(service)
                        if address is not None:
                            primaries.add((address[0], int(address[1])))
                            observers.add(client.info("server")["run_id"])
                except redis.RedisError:
                    # An old seed may be unavailable after failover. Assigned
                    # Redis members are checked independently below.
                    continue
            endpoints = list(dict.fromkeys(endpoints + discovered))[:64]
            if len(observers) < 2 or len(primaries) != 1:
                raise redis.ConnectionError("Sentinel quorum has not converged on one primary")
            primary = primaries.pop()
            for host, port in members:
                with _client(host, port, password) as client:
                    info = client.info("replication")
                    if (host, port) == primary:
                        ready = info.get("role") == "master"
                    else:
                        ready = (info.get("role") == "slave"
                                 and info.get("master_host") == primary[0]
                                 and int(info.get("master_port", 0)) == primary[1]
                                 and info.get("master_link_status") == "up"
                                 and not info.get("master_sync_in_progress"))
                    if not ready:
                        raise redis.ConnectionError("Assigned Redis member is not synchronized")
            with _client(*primary, password) as client:
                if client.info("replication").get("role") != "master":
                    raise redis.ConnectionError("Redis primary changed")
                # Bind SET and WAIT to one connection: WAIT acknowledges writes
                # from that connection only. TTL bounds the private probe's life.
                with client.client() as connection:
                    if db:
                        connection.select(db)
                    connection.set("omni:startup:" + uuid.uuid4().hex, "ready", ex=60)
                    if connection.wait(1, 1000) < 1:
                        raise redis.ConnectionError("No replica acknowledged startup write")
            return endpoints
        except redis.RedisError:
            time.sleep(.2)
    raise RuntimeError("Redis members are not ready: need converged Sentinel quorum, "
                       "synchronized assigned nodes and one writable replicated primary; "
                       "node daemons remain running for other resource groups to join")


def wait_for_ha(endpoints, service, password, timeout=60):
    """Readiness is stronger than PING: three Sentinels and two healthy replicas.

    Independently launched groups can join while this launch waits. Daemons are
    deliberately left running on timeout so later groups can complete formation.
    """
    import redis
    endpoints = list(dict.fromkeys(endpoints))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready = 0
        discovered = []
        for endpoint in endpoints:
            client = redis.Redis.from_url(endpoint, socket_connect_timeout=1, socket_timeout=1,
                decode_responses=True, retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0))
            try:
                client.execute_command("SENTINEL", "CKQUORUM", service)
                peers = client.sentinel_sentinels(service)
                replicas = client.sentinel_slaves(service)
                for peer in peers:
                    discovered.append(connection_config(peer["ip"], int(peer["port"]), 0, password))
                healthy = lambda row: not any(flag in row.get("flags", "") for flag in ("s_down", "o_down", "disconnected"))
                if sum(healthy(row) for row in peers) >= 2 and sum(healthy(row) and row.get("master-link-status") == "ok" for row in replicas) >= 2:
                    ready += 1
            except redis.RedisError:
                pass
            finally:
                client.close()
        endpoints = list(dict.fromkeys(endpoints + discovered))[:64]
        if ready >= 2:
            return endpoints
        time.sleep(.2)
    raise RuntimeError("Redis HA membership has not converged: need three independent nodes, three Sentinels and two synchronized replicas; node daemons remain running for other resource groups to join")
