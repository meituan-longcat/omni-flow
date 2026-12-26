"""Deployment only: configure and supervise the Rust MM executable.

No tensors, allocator, Redis client or transfer workers live in this actor.
Roles receive the native socket/config; all resource operations go to Rust.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.parse import quote

GIB = 1024**3

_ACCELERATOR_POOL_SPECS = {
    "GPU": ("cuda", "gpu", None, ("CUDA_VISIBLE_DEVICES",)),
    "NPU": ("npu", "npu", "npu", ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")),
}
_SUPPORTED_ACCELERATOR_KINDS = ("GPU", "NPU", "TPU", "CPU")


def get_mm_name(group_name):
    return f"data_flow_v2_{group_name}"


def _port(host):
    with socket.socket() as candidate:
        candidate.bind((host, 0))
        return candidate.getsockname()[1]


def _checkpoint_bytes(model):
    """Estimate flat or component-directory checkpoints once at deployment.

    An index covers its subtree, so its shards must not be counted again.
    Unindexed pipeline roots aggregate components; empty metadata/tokenizer
    directories do not each introduce a fallback allocation. Directory aliases
    and cycles are visited once. Explicit deployment capacity still wins.
    """
    visited = set()

    def directory_bytes(root):
        resolved = root.resolve()
        if resolved in visited or not root.is_dir():
            return 0
        visited.add(resolved)
        indexes = sorted(root.glob("*.safetensors.index.json"))
        indexes.append(root / "pytorch_model.bin.index.json")
        for path in indexes:
            if path.is_file():
                size = json.loads(path.read_text()).get("metadata", {}).get("total_size", 0)
                if size > 0:
                    return int(size)
        return sum(path.stat().st_size for path in root.glob("*.safetensors")) + sum(
            directory_bytes(path) for path in root.iterdir() if path.is_dir()
        )

    return directory_bytes(Path(model)) or GIB


def _route_source_address(destination):
    """Inspect the kernel route without sending a packet or requiring a peer listener."""
    address = ipaddress.ip_address(destination)
    family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
    with socket.socket(family, socket.SOCK_DGRAM) as probe:
        probe.connect((str(address), 9))
        return str(ipaddress.ip_address(probe.getsockname()[0]))


def discover_remote_peers(cluster_nodes, destination):
    """Startup-only peer inventory from ClusterScheduler live nodes (no Ray)."""
    addresses = []
    if destination:
        addresses.append(destination)
        routed = _route_source_address(destination)
        if routed:
            addresses.append(routed)
    if isinstance(cluster_nodes, (list, tuple)):
        for node in cluster_nodes:
            if isinstance(node, dict) and node.get("host_ip"):
                addresses.append(str(node["host_ip"]).strip("[]"))
            elif isinstance(node, str) and node.strip():
                addresses.append(node.strip("[]"))
    return sorted({str(ipaddress.ip_address(address)) for address in addresses if address})


def build_native_config(mm, *, directory, name, host, peers, visible_devices):
    """Translate deployment capacities once, never in the resource hot path."""
    template = Path(__file__).resolve().parent / "config/service.example.json"
    config = json.loads(template.read_text())
    # The standalone example declares a small, self-contained Host budget.
    # Deployments use the daemon defaults unless capacities are configured below.
    config.pop("sessions", None)
    model = str(mm.get("global_params_model_path") or mm["global_params_namespace"])
    explicit_cache_fp = mm.get("_cache_fingerprint")
    if explicit_cache_fp:
        namespace = str(explicit_cache_fp).strip()
    else:
        namespace = mm.get("global_params_namespace") or "dfv2-" + hashlib.sha256(model.encode()).hexdigest()[:32]
    revision = mm["_native_revision"]
    service_version = mm.get("_service_version")
    session_scope = str(int(service_version)) if service_version is not None and int(service_version) >= 1 else None
    library = mm.get("native_transfer_library") or os.environ.get("OMNI_FLOW_V2_TRANSFER_LIBRARY")
    if not library or not Path(library).is_file():
        raise RuntimeError("native TransferEngine SDK library missing; set OMNI_FLOW_V2_TRANSFER_LIBRARY")
    protocol = mm.get("native_transfer_protocol", "rdma")
    extra_peers = list(mm.get("native_remote_peer_ips", []))
    env_peers = os.environ.get("OMNI_FLOW_V2_REMOTE_PEER_IPS", "")
    if env_peers:
        extra_peers.extend(p.strip() for p in env_peers.split(",") if p.strip())
    if not isinstance(extra_peers, list) or not all(isinstance(peer, str) for peer in extra_peers):
        raise ValueError("native_remote_peer_ips must be a list of exact IP addresses")
    try:
        allowed_peers = sorted({str(ipaddress.ip_address(peer))
                                for peer in [*peers, host, *extra_peers]})
    except ValueError as error:
        raise ValueError("native_remote_peer_ips and discovered peers require exact IP addresses") from error
    preload_metadata = int(float(mm.get("native_preload_metadata_mb", 32))*1024**2)
    if not 0 <= preload_metadata <= 64*1024**2:
        raise ValueError("native_preload_metadata_mb must be within 0..64")
    feedback_tier = mm.get("preload_feedback_tier", "l2")
    if feedback_tier not in ("l2", "l3"):
        raise ValueError("preload_feedback_tier must be l2 or l3")
    configured_watermark = mm.get("watermark_offload_enabled")
    watermark_enabled = True if configured_watermark is None else configured_watermark
    watermark_batch_pages = mm.get("watermark_max_slots_per_task", 32)
    if not isinstance(watermark_enabled, bool):
        raise ValueError("watermark_offload_enabled must be boolean")
    if isinstance(watermark_batch_pages, bool) or not isinstance(watermark_batch_pages, int) or not 1 <= watermark_batch_pages <= 128:
        raise ValueError("watermark_max_slots_per_task must be within 1..128")
    metadata_mode = mm.get("metadata_mode", "auto")
    if metadata_mode not in ("auto", "local", "redis"):
        raise ValueError("metadata_mode must be auto, local or redis")
    remote_max_connections = mm.get("native_remote_max_connections", 512)
    if isinstance(remote_max_connections, bool) or not isinstance(remote_max_connections, int) or not 1 <= remote_max_connections <= 1024:
        raise ValueError("native_remote_max_connections must be within 1..1024")
    offload_timeout_ms = mm.get("offload_timeout_ms")
    if offload_timeout_ms is not None:
        if isinstance(offload_timeout_ms, bool) or not isinstance(offload_timeout_ms, int) or not 0 <= offload_timeout_ms <= 600_000:
            raise ValueError("offload_timeout_ms must be an integer within 0..600000")
    remote_port = _port(host)
    config.update(socket=str(Path(directory) / "mm.sock"), endpoint=f"{host}:{remote_port}", namespace=namespace,
                  metadata_domain=namespace, metadata_mode=metadata_mode, preload_feedback_tier=feedback_tier,
                  **({} if session_scope is None else dict(session_scope=session_scope)),
                  transport=dict(kind="mooncake", library=str(Path(library).resolve()), host=host, port=0,
                                 protocol=protocol, timeout_ms=30000),
                  redis_url_env="OMNI_FLOW_V2_REDIS_URL", redis_timeout_ms=5000, heartbeat_ms=1000,
                  matching=mm.get("native_matching", {}),
                  provider_ttl_ms=120000, workers=32, control_workers=8, max_connections=512,
                  max_control_connections=64, max_owner_connections=512, max_frame_bytes=32*1024**2,
                  io_timeout_ms=5000, resources=[], pools=[], pool_domains={},
                  global_reference_limit=1_048_576,
                  remote=dict(bind=f"{host}:{remote_port}", namespace=namespace, token_env="OMNI_FLOW_V2_PEER_TOKEN",
                              allowed_peers=allowed_peers, max_connections=remote_max_connections, handshake_ms=5000,
                              staging_pool="cpu-tmp", preload_max_metadata_bytes=preload_metadata),
                  registration=dict(max_resources=64, max_pools=4096, max_slots=16_777_216,
                                    max_device_bytes=2*1024*GIB, max_file_bytes=16*1024*GIB),
                  transfers=dict(workers=32, capacity=2048, reserved_demand=256, max_records=65536,
                                 max_active_bytes=64*GIB, aging_ms=100),
                  tiering=dict(
                      interval_ms=max(100, int(mm.get("watermark_interval_s", .1)*1000)),
                      routes=[],
                      **({} if offload_timeout_ms is None else dict(offload_timeout_ms=offload_timeout_ms)),
                  ))
    quantum = 1024**2
    cpu_tmp = max(quantum, int(mm.get("cpu_capacity_gb", 4)*GIB))
    cpu_weight = max(quantum, int(mm.get("native_cpu_weight_gb", 1)*GIB))
    weight_bytes = int(float(mm.get("native_weight_capacity_gb") or 0)*GIB)
    if not weight_bytes:
        weight_bytes = math.ceil((_checkpoint_bytes(model)*1.1 + 256*1024**2)/quantum)*quantum
    tmp_gb = float(mm.get("native_device_tmp_gb", 1))
    if not math.isfinite(tmp_gb) or tmp_gb < 0:
        raise ValueError("native_device_tmp_gb must be finite and nonnegative")
    accelerator_kind = str(mm.get("accelerator_kind") or "GPU").strip().upper()
    if accelerator_kind not in _SUPPORTED_ACCELERATOR_KINDS:
        raise ValueError(f"unsupported accelerator_kind: {accelerator_kind!r}")
    enable_npu_device_pools = bool(mm.get("enable_npu_device_pools", False))
    pool_spec = _ACCELERATOR_POOL_SPECS.get(accelerator_kind)
    pools_enabled = pool_spec is not None and (accelerator_kind != "NPU" or enable_npu_device_pools)
    if pools_enabled:
        active_devices = list(visible_devices)
        device_prefix, pool_prefix, device_kind_wire, _ = pool_spec
        if device_kind_wire is not None:
            config["device_kind"] = device_kind_wire
    else:
        active_devices = []
        device_prefix, pool_prefix, device_kind_wire = "cuda", "gpu", None
    tmp_device = max(quantum, int(tmp_gb*GIB)) if tmp_gb else 0
    devices = {}

    def pool(name, domain, capacity, storage):
        config["pools"].append(dict(name=name, slots=math.ceil(capacity/quantum), page_bytes=quantum, storage=storage))
        config["pool_domains"][name] = domain
        return name

    devices["cpu"] = dict(tmp=pool("cpu-tmp", "tmp", cpu_tmp, dict(medium="host")),
                          weight=pool("cpu-weight", "weight", cpu_weight, dict(medium="host")))
    ssd_tmp_gb = float(mm.get("native_tmp_ssd_gb", 0) or 0)
    if not math.isfinite(ssd_tmp_gb) or ssd_tmp_gb < 0:
        raise ValueError("native_tmp_ssd_gb must be finite and nonnegative")
    ssd_tmp = 0
    tmp_cache_tiers = ["cpu-tmp"] if bool(mm.get("native_tmp_tiering_enabled", True)) else []
    if ssd_tmp_gb > 0:
        ssd_tmp_path = mm.get("native_tmp_ssd_path") or mm.get("global_params_ssd_path")
        if not ssd_tmp_path or not Path(ssd_tmp_path).is_absolute():
            raise ValueError("native_tmp_ssd_gb > 0 requires explicit absolute native_tmp_ssd_path (or global_params_ssd_path)")
        Path(ssd_tmp_path).mkdir(parents=True, exist_ok=True)
        ssd_tmp_durability = str(mm.get("native_tmp_ssd_durability", "buffered"))
        if ssd_tmp_durability not in ("buffered", "sync_data"):
            raise ValueError("native_tmp_ssd_durability must be 'buffered' or 'sync_data'")
        ssd_tmp = max(quantum, int(ssd_tmp_gb * GIB))
        pool("ssd-tmp", "tmp", ssd_tmp,
             dict(medium="file", directory=ssd_tmp_path, volume=f"{namespace}-tmp-ssd", durability=ssd_tmp_durability))
        if bool(mm.get("native_tmp_tiering_enabled", True)):
            tmp_cache_tiers.append("ssd-tmp")
    for ordinal, physical in enumerate(active_devices):
        device_storage = dict(medium="device", ordinal=ordinal)
        if device_kind_wire is not None:
            device_storage["kind"] = device_kind_wire
        devices[f"{device_prefix}:{ordinal}"] = dict(
            tmp=(pool(f"{pool_prefix}-{physical}-tmp", "tmp", tmp_device, dict(device_storage))
                 if tmp_device else ""),
            weight=pool(f"{pool_prefix}-{physical}-weight", "weight", weight_bytes, dict(device_storage)))
    total_weight = cpu_weight + len(active_devices)*weight_bytes
    total_tmp_ram = cpu_tmp + len(active_devices)*tmp_device
    total_tmp = total_tmp_ram + ssd_tmp
    output_limit = mm.get("native_max_outputs_per_owner", 4096)
    if isinstance(output_limit, bool) or not isinstance(output_limit, int) or not 1 <= output_limit <= 65536:
        raise ValueError("native_max_outputs_per_owner must be within 1..65536")
    config["tmp"] = dict(capacity_bytes=total_tmp, max_owners=65536, max_outputs_per_owner=output_limit,
                         max_output_bytes=max(total_tmp_ram, quantum),
                         max_cache_entries=int(mm.get("native_tmp_cache_entries", 4096)))
    if tmp_cache_tiers:
        config["tmp_cache_tiers"] = tmp_cache_tiers
    config["weights"] = dict(capacity_bytes=total_weight, max_weights=65536, max_weight_bytes=total_weight)
    config["max_host_bytes"] = int(mm.get("native_max_host_gb", 1024)*GIB) + total_weight + total_tmp_ram
    retained_mb = mm.get("native_session_retained_mb")
    retained_pages = mm.get("native_session_retained_pages")
    session_pages = mm.get("native_session_max_pages")
    if retained_mb is not None or retained_pages is not None or session_pages is not None:
        retained_mb = int(retained_mb if retained_mb is not None else 1024)
        if not 8 <= retained_mb <= 4096:
            raise ValueError("native_session_retained_mb must be within 8..4096")
        retained_pages = int(retained_pages if retained_pages is not None else 262144)
        if not 65536 <= retained_pages <= 16777216:
            raise ValueError("native_session_retained_pages must be within 65536..16777216")
        max_session_pages = int(session_pages if session_pages is not None else 65536)
        if not 1 <= max_session_pages <= 1048576 or max_session_pages > retained_pages:
            raise ValueError("native_session_max_pages must be within 1..1048576 and fit retained pages")
        config["sessions"] = dict(max_sessions=1024, max_streams=320,
                                  max_pages_per_session=max_session_pages, max_retained_pages=retained_pages,
                                  max_publication_pages=retained_pages if session_pages is not None else 65536,
                                  max_retained_bytes=retained_mb*1024**2)
    tiers = []
    for kind in ("cpu", "ssd"):
        ratio_key = f"global_params_{kind}_ratio"
        radio_key = f"global_params_{kind}_radio"
        raw_ratio = mm.get(ratio_key)
        raw_radio = mm.get(radio_key)
        parsed_ratio = None
        parsed_radio = None
        if raw_ratio is not None:
            if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, (int, float)):
                raise ValueError(f"{ratio_key} must be a finite number")
            parsed_ratio = float(raw_ratio)
            if not math.isfinite(parsed_ratio) or parsed_ratio < 0:
                raise ValueError(f"{ratio_key} must be finite and nonnegative")
        if raw_radio is not None:
            if isinstance(raw_radio, bool) or not isinstance(raw_radio, (int, float)):
                raise ValueError(f"{radio_key} must be a finite number")
            parsed_radio = float(raw_radio)
            if not math.isfinite(parsed_radio) or parsed_radio < 0:
                raise ValueError(f"{radio_key} must be finite and nonnegative")
        if parsed_ratio is not None and parsed_radio is not None and parsed_ratio != parsed_radio:
            raise ValueError(f"cannot set conflicting {ratio_key} and {radio_key}")
        ratio = parsed_ratio if parsed_ratio is not None else (parsed_radio if parsed_radio is not None else 0.0)
        raw_capacity_gb = mm.get(f"global_params_{kind}_capacity_gb")
        capacity_gb = None
        if raw_capacity_gb is not None:
            if isinstance(raw_capacity_gb, bool) or not isinstance(raw_capacity_gb, (int, float)):
                raise ValueError(f"global_params_{kind}_capacity_gb must be a finite number")
            capacity_gb = float(raw_capacity_gb)
            if not math.isfinite(capacity_gb) or capacity_gb < 0:
                raise ValueError(f"global_params_{kind}_capacity_gb must be finite and nonnegative")
        if ratio > 0 and (capacity_gb or 0) > 0:
            active_ratio_key = ratio_key if parsed_ratio is not None else radio_key
            raise ValueError(f"cannot set both {active_ratio_key} and global_params_{kind}_capacity_gb")
        if not ratio and not (capacity_gb or 0):
            continue
        storage = dict(medium="host")
        if kind == "ssd":
            path = mm.get("global_params_ssd_path")
            if not path or not Path(path).is_absolute():
                raise ValueError("SSD tier requires explicit absolute global_params_ssd_path")
            Path(path).mkdir(parents=True, exist_ok=True)
            durability = mm.get("global_params_ssd_durability", "buffered")
            if durability not in ("buffered", "sync_data"):
                raise ValueError("global_params_ssd_durability must be 'buffered' or 'sync_data'")
            storage = dict(medium="file", directory=path, volume=namespace, durability=durability)
        tier_entry = dict(
            storage=storage,
            high_percent=round(100*(1-mm.get("watermark_trigger_free_ratio", .1))),
            low_percent=round(100*(1-mm.get("watermark_target_free_ratio", .2))),
        )
        if (capacity_gb or 0) > 0:
            capacity_bytes = int(round(capacity_gb * GIB))
            if capacity_bytes <= 0:
                raise ValueError(f"global_params_{kind}_capacity_gb must resolve to at least 1 byte")
            tier_entry["capacity_bytes"] = capacity_bytes
        else:
            if ratio > 64:
                raise ValueError(f"global_params_{kind}_radio must be within (0, 64]")
            tier_entry["ratio"] = ratio
        tiers.append(tier_entry)
    parameter_tiers = mm.get("global_param_tiers", {})
    if not isinstance(parameter_tiers, dict):
        raise ValueError("global_param_tiers requires a parameter mapping")
    normalized_parameter_tiers = {}
    for parameter, entries in parameter_tiers.items():
        if not isinstance(parameter, str) or not parameter or not isinstance(entries, list) or len(entries) > 8:
            raise ValueError("global_param_tiers requires named, bounded tier lists")
        normalized_entries = []
        for tier in entries:
            if not isinstance(tier, dict) or set(tier) - {"storage", "ratio", "capacity_gb", "capacity_bytes", "high_percent", "low_percent"}:
                raise ValueError("invalid parameter tier declaration")
            ratio = tier.get("ratio")
            capacity_gb = tier.get("capacity_gb")
            capacity_bytes = tier.get("capacity_bytes")
            specified = sum(value is not None for value in (ratio, capacity_gb, capacity_bytes))
            if specified != 1:
                raise ValueError("parameter tier requires exactly one of ratio, capacity_gb, or capacity_bytes")
            normalized_tier = dict(storage=tier.get("storage", {}))
            if ratio is not None:
                if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 < ratio <= 64:
                    raise ValueError("parameter tier ratio must be within (0, 64]")
                normalized_tier["ratio"] = ratio
            elif capacity_gb is not None:
                if isinstance(capacity_gb, bool) or not isinstance(capacity_gb, (int, float)) or not math.isfinite(capacity_gb) or capacity_gb <= 0:
                    raise ValueError("parameter tier capacity_gb must be finite and positive")
                resolved_bytes = int(round(float(capacity_gb) * GIB))
                if resolved_bytes <= 0:
                    raise ValueError("parameter tier capacity_gb must resolve to at least 1 byte")
                normalized_tier["capacity_bytes"] = resolved_bytes
            else:
                if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes <= 0:
                    raise ValueError("parameter tier capacity_bytes must be a positive integer")
                normalized_tier["capacity_bytes"] = capacity_bytes
            high, low = tier.get("high_percent", 90), tier.get("low_percent", 80)
            if any(isinstance(x, bool) or not isinstance(x, int) for x in (high, low)) or not 0 <= low < high <= 100:
                raise ValueError("invalid parameter tier watermarks")
            if "high_percent" in tier:
                normalized_tier["high_percent"] = high
            if "low_percent" in tier:
                normalized_tier["low_percent"] = low
            storage = tier.get("storage", {})
            if not isinstance(storage, dict) or storage.get("medium") not in ("host", "file"):
                raise ValueError("parameter cold tiers require host/file storage")
            if storage["medium"] == "file":
                path = storage.get("directory")
                if not isinstance(path, str) or not Path(path).is_absolute():
                    raise ValueError("parameter SSD tier requires an absolute directory")
                Path(path).mkdir(parents=True, exist_ok=True)
            normalized_entries.append(normalized_tier)
        normalized_parameter_tiers[parameter] = normalized_entries
    parameter_tiers = normalized_parameter_tiers
    external_kv_cfg = mm.get("global_params_external_kv")
    if external_kv_cfg is not None:
        if not isinstance(external_kv_cfg, dict):
            raise ValueError("global_params_external_kv must be a mapping")
        root_path = external_kv_cfg.get("root_path")
        if not isinstance(root_path, str) or not Path(root_path).is_absolute():
            raise ValueError("global_params_external_kv.root_path must be an absolute directory")
        sub_path = external_kv_cfg.get("sub_path")
        if sub_path is None:
            sub_path = namespace
        else:
            if not isinstance(sub_path, str) or not sub_path or len(sub_path) > 256 or "\0" in sub_path:
                raise ValueError("global_params_external_kv.sub_path must be a non-empty relative path")
            sub = Path(sub_path)
            if sub.is_absolute() or any(part in ("..", ".", "") for part in sub.parts):
                raise ValueError("global_params_external_kv.sub_path must not be absolute or contain traversal")
        driver = external_kv_cfg.get("driver", "three_fs")
        if driver not in ("three_fs", "three_fs_kvcache", "posix"):
            raise ValueError("global_params_external_kv.driver must be three_fs, three_fs_kvcache, or posix")
        usrbio_library = external_kv_cfg.get("usrbio_library")
        if usrbio_library is not None:
            if not isinstance(usrbio_library, str) or not Path(usrbio_library).is_absolute():
                raise ValueError("global_params_external_kv.usrbio_library must be an absolute path")
        usrbio_entries = int(external_kv_cfg.get("usrbio_entries", 64))
        usrbio_buffer_bytes = external_kv_cfg.get("usrbio_buffer_bytes")
        if usrbio_buffer_bytes is None:
            usrbio_buffer_bytes = int(external_kv_cfg.get("usrbio_buffer_mb", 64)) * 1024**2
        usrbio_timeout_ms = int(external_kv_cfg.get("usrbio_timeout_ms", 10_000))
        write_policy = external_kv_cfg.get("write_policy", "on_publish")
        if write_policy == "on_decode_finish":
            write_policy = "on_request_finish"
        if write_policy not in ("on_publish", "on_evict", "on_request_finish"):
            raise ValueError("global_params_external_kv.write_policy must be on_publish, on_evict, or on_request_finish")
        write_workers = int(external_kv_cfg.get("write_workers", 4))
        write_queue_capacity = int(external_kv_cfg.get("write_queue_capacity", 4096))
        storage_mode = external_kv_cfg.get("storage_mode", "object")
        if storage_mode not in ("object", "segment"):
            raise ValueError("global_params_external_kv.storage_mode must be object or segment")
        segment_bytes = external_kv_cfg.get("segment_bytes")
        if segment_bytes is None:
            segment_bytes = int(external_kv_cfg.get("segment_mb", 256)) * 1024**2
        direct_device_passthrough = bool(external_kv_cfg.get("direct_device_passthrough", False))
        passthrough_slab_bytes = external_kv_cfg.get("passthrough_slab_bytes")
        if passthrough_slab_bytes is None:
            passthrough_slab_bytes = int(external_kv_cfg.get("passthrough_slab_mb", 64)) * 1024**2
        passthrough_slab_count = int(external_kv_cfg.get("passthrough_slab_count", 2))
        kvcache_library = external_kv_cfg.get("kvcache_library")
        if driver == "three_fs_kvcache" and not kvcache_library:
            raise ValueError("global_params_external_kv.kvcache_library is required when driver is three_fs_kvcache")
        if kvcache_library is not None:
            if not isinstance(kvcache_library, str) or not Path(kvcache_library).is_absolute():
                raise ValueError("global_params_external_kv.kvcache_library must be an absolute path")
        kvcache_launcher_config = external_kv_cfg.get("kvcache_launcher_config")
        if kvcache_launcher_config is not None:
            if not isinstance(kvcache_launcher_config, str) or not Path(kvcache_launcher_config).is_absolute():
                raise ValueError("global_params_external_kv.kvcache_launcher_config must be an absolute path")
        kvcache_table = external_kv_cfg.get("kvcache_table", "kvcache")
        if not isinstance(kvcache_table, str) or not kvcache_table or len(kvcache_table) > 256 or "\0" in kvcache_table:
            raise ValueError("global_params_external_kv.kvcache_table must be a non-empty string")
        touch_on_read = bool(external_kv_cfg.get("touch_on_read", True))
        dedup_cache_entries = int(external_kv_cfg.get("dedup_cache_entries", 262_144))
        if (
            not 1 <= usrbio_entries <= 1024
            or not 4096 <= usrbio_buffer_bytes <= 2 * GIB
            or not 100 <= usrbio_timeout_ms <= 300_000
            or not 1 <= write_workers <= 64
            or not 1 <= write_queue_capacity <= 1_048_576
            or not 65536 <= segment_bytes <= 16 * GIB
            or not 65536 <= passthrough_slab_bytes <= 2 * GIB
            or not 1 <= passthrough_slab_count <= 16
            or not 0 <= dedup_cache_entries <= 16_777_216
        ):
            raise ValueError("global_params_external_kv driver/writer bounds are invalid")
        ttl_secs = external_kv_cfg.get("ttl_secs")
        if ttl_secs is not None and (isinstance(ttl_secs, bool) or not isinstance(ttl_secs, int) or ttl_secs <= 0):
            raise ValueError("global_params_external_kv.ttl_secs must be a positive integer")
        max_capacity_bytes = external_kv_cfg.get("max_capacity_bytes")
        if max_capacity_bytes is None and external_kv_cfg.get("max_capacity_gb") is not None:
            max_gb = float(external_kv_cfg["max_capacity_gb"])
            if not math.isfinite(max_gb) or max_gb <= 0:
                raise ValueError("global_params_external_kv.max_capacity_gb must be positive")
            max_capacity_bytes = int(max_gb * GIB)
        elif max_capacity_bytes is not None:
            if isinstance(max_capacity_bytes, bool) or not isinstance(max_capacity_bytes, int) or max_capacity_bytes <= 0:
                raise ValueError("global_params_external_kv.max_capacity_bytes must be a positive integer")
        high = external_kv_cfg.get("high_percent", 85)
        low = external_kv_cfg.get("low_percent", 75)
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (high, low)) or not 0 <= low < high <= 100:
            raise ValueError("global_params_external_kv watermarks require 0 <= low_percent < high_percent <= 100")
        gc_interval_s = float(external_kv_cfg.get("gc_interval_s", 60.0))
        if not math.isfinite(gc_interval_s) or gc_interval_s < 0:
            raise ValueError("global_params_external_kv.gc_interval_s must be nonnegative")
        gc_interval_ms = 0 if gc_interval_s == 0 else max(100, int(gc_interval_s * 1000))
        tmp_grace_secs = int(external_kv_cfg.get("tmp_grace_secs", 300))
        touch_interval_secs = int(external_kv_cfg.get("touch_interval_secs", 300))
        sync_data = bool(external_kv_cfg.get("sync_data", False))
        if tmp_grace_secs <= 0 or touch_interval_secs < 0:
            raise ValueError("global_params_external_kv bounds are invalid")
        effective_dir = Path(root_path) / sub_path
        effective_dir.mkdir(parents=True, exist_ok=True)
        config["external_kv"] = dict(
            root_path=root_path,
            sub_path=sub_path,
            driver=driver,
            usrbio_library=usrbio_library,
            usrbio_entries=usrbio_entries,
            usrbio_buffer_bytes=usrbio_buffer_bytes,
            usrbio_timeout_ms=usrbio_timeout_ms,
            write_policy=write_policy,
            write_workers=write_workers,
            write_queue_capacity=write_queue_capacity,
            ttl_secs=ttl_secs,
            max_capacity_bytes=max_capacity_bytes,
            high_percent=high,
            low_percent=low,
            gc_interval_ms=gc_interval_ms,
            tmp_grace_secs=tmp_grace_secs,
            touch_interval_secs=touch_interval_secs,
            sync_data=sync_data,
            storage_mode=storage_mode,
            segment_bytes=segment_bytes,
            direct_device_passthrough=direct_device_passthrough,
            passthrough_slab_bytes=passthrough_slab_bytes,
            passthrough_slab_count=passthrough_slab_count,
            kvcache_library=kvcache_library,
            kvcache_launcher_config=kvcache_launcher_config,
            kvcache_table=kvcache_table,
            touch_on_read=touch_on_read,
            dedup_cache_entries=dedup_cache_entries,
        )
    client = dict(socket=config["socket"], endpoint=config["endpoint"], remote_port=remote_port, model=model, revision=revision,
                  namespace=namespace,
                  metadata_mode=metadata_mode, preload_enabled=(preload_metadata > 0),
                  devices=devices, visible_devices=active_devices, tiers=tiers, global_param_tiers=parameter_tiers,
                  watermark_enabled=watermark_enabled, watermark_batch_pages=watermark_batch_pages,
                  global_resources={"kv_cache":dict(name="kv_cache", parameter=f"{model}:kv_cache", revision=revision,
                                                       schema="native-paged-v2", layout="native-kv", components=[])})
    if session_scope is not None:
        client["service_version"] = int(service_version)
    if accelerator_kind != "GPU":
        client["accelerator_kind"] = accelerator_kind
    return config, client


def metadata_redis_url(env, host, port, db, password):
    """Choose the daemon's shared metadata endpoint, independently of discovery."""
    from omni_flow.utils.redis_management.deployment import resolve_connection_config
    return resolve_connection_config(
        env,
        host=host,
        port=port,
        db=db,
        password=password,
        override_key="OMNI_FLOW_V2_METADATA_REDIS_URL",
    )


class NativeMemoryManagerActor:
    def __init__(self, mm_config, mm_name, redis_host, redis_port, redis_db, redis_password):
        self._proc = None
        self._ready_observed = False
        self._last_ping_ok_ts = 0.0
        self._ping_cache_ttl_s = 2.0
        self._directory = tempfile.TemporaryDirectory(prefix="omni-dfv2-mm-")
        import socket
        host = str(mm_config.get("_host_ip") or os.environ.get("OMNI_FLOW_HOST_IP") or "").strip("[]")
        if not host:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                    sock.connect(("8.8.8.8", 80))
                    host = sock.getsockname()[0]
            except OSError:
                host = "127.0.0.1"
        visible = [int(v) for v in str(mm_config.get("accelerator_visible_devices", "")).split(",") if v]
        peers = discover_remote_peers(mm_config.get("_cluster_nodes") or [], host)
        config, self._client_config = build_native_config(mm_config, directory=self._directory.name,
            name=mm_name, host=host, peers=peers, visible_devices=visible)
        binary = mm_config.get("native_binary") or os.environ.get("OMNI_FLOW_V2_DAEMON") or shutil.which("omni-data-flow-v2")
        if not binary or not Path(binary).is_file():
            raise RuntimeError("Rust MM binary missing; install omni-data-flow-v2 or set OMNI_FLOW_V2_DAEMON")
        env = os.environ.copy()
        # Register temporary deployment files with the same native process
        # owner; removal happens only after its retained pidfds report exit.
        if owner := env.get("OMNI_FLOW_DEPLOY_PROCESS_OWNER"):
            Path(self._directory.name, ".omni-deploy-owner").write_text(owner)
            env["OMNI_FLOW_DEPLOY_PROCESS_DIRECTORY"] = self._directory.name
        env["OMNI_FLOW_V2_REDIS_URL"] = metadata_redis_url(
            env, redis_host, redis_port, redis_db, redis_password)
        env["OMNI_FLOW_V2_PEER_TOKEN"] = mm_config["_native_peer_token"]
        accelerator_kind = str(mm_config.get("accelerator_kind") or "GPU").strip().upper()
        visible_str = ",".join(map(str, visible))
        pool_spec = _ACCELERATOR_POOL_SPECS.get(accelerator_kind)
        if pool_spec is not None:
            for env_var in pool_spec[3]:
                env[env_var] = visible_str
        if mm_config.get("disaggregation_gid_index") is not None:
            env["MC_GID_INDEX"] = str(mm_config["disaggregation_gid_index"])
        if config["transport"]["protocol"] == "rdma":
            env.pop("MC_FORCE_TCP", None)
        if mm_config.get("native_libstdcxx_preload"):
            env["LD_PRELOAD"] = mm_config["native_libstdcxx_preload"]
        path = Path(self._directory.name) / "service.json"
        path.write_text(json.dumps(config))
        cmd = [str(binary), str(path)]
        if mm_config.get("cpu_affinity"):
            cmd = ["taskset", "-c", str(mm_config["cpu_affinity"]), *cmd]
        self._proc = subprocess.Popen(cmd, env=env)

    def ping(self):
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("native MM subprocess is not running")
        if not getattr(self, "_ready_observed", False):
            return True
        now = time.monotonic()
        cache_ttl = float(getattr(self, "_ping_cache_ttl_s", 2.0))
        if cache_ttl > 0.0 and (now - float(getattr(self, "_last_ping_ok_ts", 0.0))) < cache_ttl:
            return True
        socket_path = (getattr(self, "_client_config", None) or {}).get("socket")
        if not socket_path:
            return True
        from omni_flow.deploy.launch.node_agent import probe_mm_socket_liveness
        ok, _detail = probe_mm_socket_liveness(socket_path, timeout_s=2.0)
        if ok:
            self._last_ping_ok_ts = time.monotonic()
            return True
        return False

    def is_alive(self):
        return self._proc is not None and self._proc.poll() is None

    def shutdown(self, timeout=10.0):
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=float(timeout))
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        if self._directory is not None:
            try:
                self._directory.cleanup()
            except OSError:
                pass
            self._directory = None

    def get_pid(self):
        return self._proc.pid if self._proc else -1

    def get_mm_info(self, timeout=120.0):
        import omni_flow_data_flow_v2_native as native
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.ping()
            try:
                client = native.Client(self._client_config["socket"])
                try:
                    if json.loads(client.call_json('{"method":"health"}'))["ready"]:
                        self._ready_observed = True
                        self._last_ping_ok_ts = time.monotonic()
                        return self._client_config["remote_port"], self._client_config["socket"]
                finally:
                    client.close()
            except (OSError, RuntimeError):
                pass
            time.sleep(.05)
        raise TimeoutError("native MM startup readiness deadline")

    def get_client_config(self):
        return self._client_config

    # Deployment termination belongs to the shared native process fence.
    # No per-actor Python TERM/KILL/wait loop or destructor is a drain receipt.
