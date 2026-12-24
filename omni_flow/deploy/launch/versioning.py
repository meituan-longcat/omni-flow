"""Declarative multi-version identity and compact Redis key helpers for launch.

Zero checkpoint disk IO: data/cache versioning is declared explicitly via
`resources.version.model_version` in `resource.yaml` (or CLI `--model-version` /
`OMNI_FLOW_MODEL_VERSION`), falling back cleanly to `global_params_namespace` or
a compact hash of `global_params_model_path` so all existing CI configs keep working.
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from omni_flow.deploy.launch.defaults import (
    ENV_CACHE_FINGERPRINT,
    ENV_CLUSTER_ID,
    ENV_MODEL_VERSION,
    ENV_SERVICE_VERSION,
    MM_INFO_REDIS_PREFIX,
    ROLE_READY_REDIS_PREFIX,
)

_COMPACT_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def sanitize_compact_tag(value: str) -> str:
    """Validate a compact Redis-safe version/cache tag."""
    cleaned = str(value or "").strip()
    if not cleaned or not _COMPACT_TAG_RE.match(cleaned):
        raise ValueError(
            f"invalid version/model tag {value!r}: must match {_COMPACT_TAG_RE.pattern}"
        )
    return cleaned


def mm_info_redis_key(mm_name: str, service_version: Optional[int] = None) -> str:
    if service_version is not None and int(service_version) >= 1:
        return f"omni:v{int(service_version)}:launch:mm_info:{mm_name}"
    return f"{MM_INFO_REDIS_PREFIX}{mm_name}"


def role_ready_redis_key(role_token: str, service_version: Optional[int] = None) -> str:
    if service_version is not None and int(service_version) >= 1:
        return f"omni:v{int(service_version)}:launch:role_ready:{role_token}"
    return f"{ROLE_READY_REDIS_PREFIX}{role_token}"


def scheduling_config_redis_key(
    deployment_id: Optional[str] = None,
    service_version: Optional[int] = None,
) -> str:
    if service_version is not None and int(service_version) >= 1:
        return f"omni:v{int(service_version)}:scheduling:config"
    trimmed = str(deployment_id or "").strip()
    if trimmed and trimmed != "default":
        return f"omni:scheduling:config:{trimmed}"
    return "omni:scheduling:config"


def default_model_path_namespace(model_path: str) -> str:
    """Match `data_flow/deployment.py` default namespace exactly (zero disk IO)."""
    digest = hashlib.sha256(str(model_path).encode("utf-8")).hexdigest()[:32]
    return f"dfv2-{digest}"


@dataclass(frozen=True)
class VersioningPlan:
    enabled: bool
    cluster_id: str
    cache_fingerprint: str
    explicit_model_version: bool
    explicit_service_version: Optional[int]
    min_role_instances: Dict[str, int] = field(default_factory=dict)
    model_paths: Dict[str, str] = field(default_factory=dict)
    auto_purge_retired: bool = True
    stale_version_retire_seconds: int = 600


def derive_min_role_instances(
    groups: Sequence[Mapping[str, Any]],
    overrides: Optional[Mapping[str, int]] = None,
) -> Dict[str, int]:
    """Derive per-role minimum healthy instance counts from `min_group_count * replicas`."""
    counts: Dict[str, int] = {}
    for group in groups or ():
        min_groups = max(0, int(group.get("min_group_count", 0) or 0))
        if min_groups <= 0:
            continue
        for role in group.get("roles") or ():
            rname = str(role.get("name") or "").strip()
            if not rname:
                continue
            rspec = role.get("resource") or {}
            replicas = max(1, int(rspec.get("replicas", 1) or 1))
            counts[rname] = counts.get(rname, 0) + min_groups * replicas
    for role_name, required in (overrides or {}).items():
        rname = str(role_name).strip()
        if not rname:
            continue
        counts[rname] = max(0, int(required))
    return counts


def resolve_versioning_plan(
    raw_config: Mapping[str, Any],
    *,
    active_groups: Optional[Sequence[Mapping[str, Any]]] = None,
    deployment_id: Optional[str] = None,
    model_version_override: Optional[str] = None,
    service_version_override: Optional[int] = None,
) -> VersioningPlan:
    """Build the canonical `VersioningPlan` from `resource.yaml` + CLI/env overrides."""
    resources = raw_config.get("resources") if isinstance(raw_config, Mapping) else {}
    resources = resources if isinstance(resources, Mapping) else {}
    version_cfg = resources.get("version")
    version_cfg = version_cfg if isinstance(version_cfg, Mapping) else {}

    enabled = bool(version_cfg.get("enabled", True))
    auto_purge = bool(version_cfg.get("auto_purge_retired", True))
    stale_retire_s = max(0, int(version_cfg.get("stale_version_retire_seconds", 600)))
    cluster_id = str(
        deployment_id
        or os.environ.get(ENV_CLUSTER_ID)
        or os.environ.get("OMNI_DEPLOYMENT_ID")
        or "default"
    ).strip() or "default"

    groups = (
        list(active_groups)
        if active_groups is not None
        else list(resources.get("resource_groups") or ())
    )

    explicit_sv: Optional[int] = None
    if service_version_override is not None:
        explicit_sv = int(service_version_override)
    elif version_cfg.get("service_version") is not None:
        explicit_sv = int(version_cfg["service_version"])
    elif os.environ.get(ENV_SERVICE_VERSION, "").strip():
        explicit_sv = int(os.environ[ENV_SERVICE_VERSION].strip())
    if explicit_sv is not None and explicit_sv < 1:
        raise ValueError(f"service_version must be >= 1, got {explicit_sv}")

    model_paths: Dict[str, str] = {}
    first_explicit_ns: Optional[str] = None
    first_model_path: Optional[str] = None
    for group in groups:
        gname = str(group.get("name") or "default")
        mm = group.get("memory_manager")
        if not isinstance(mm, Mapping):
            continue
        mpath = mm.get("global_params_model_path")
        if mpath:
            mpath_str = str(mpath).strip()
            if mpath_str:
                model_paths[gname] = mpath_str
                if first_model_path is None:
                    first_model_path = mpath_str
        ns = mm.get("global_params_namespace")
        if ns and first_explicit_ns is None:
            first_explicit_ns = str(ns).strip()

    raw_model_ver = (
        model_version_override
        or os.environ.get(ENV_MODEL_VERSION)
        or os.environ.get(ENV_CACHE_FINGERPRINT)
        or version_cfg.get("model_version")
    )
    explicit_model_version = bool(raw_model_ver and str(raw_model_ver).strip())
    if explicit_model_version:
        cache_fp = sanitize_compact_tag(str(raw_model_ver))
    elif first_explicit_ns:
        cache_fp = first_explicit_ns
    elif first_model_path:
        cache_fp = default_model_path_namespace(first_model_path)
    else:
        cache_fp = "default"

    min_role_instances = derive_min_role_instances(
        groups,
        version_cfg.get("min_role_instances")
        if isinstance(version_cfg.get("min_role_instances"), Mapping)
        else None,
    )
    return VersioningPlan(
        enabled=enabled,
        cluster_id=cluster_id,
        cache_fingerprint=cache_fp,
        explicit_model_version=explicit_model_version,
        explicit_service_version=explicit_sv,
        min_role_instances=min_role_instances,
        model_paths=model_paths,
        auto_purge_retired=auto_purge,
        stale_version_retire_seconds=stale_retire_s,
    )


def register_or_join_service_version(
    vreg: Any,
    plan: VersioningPlan,
) -> Tuple[Dict[str, Any], bool]:
    """Register a new service version or join an already-registered explicit version.

    Returns `(record, owns_version)` where `owns_version` is True if this caller
    created the version record and False if it joined an existing multi-node
    explicit service version.
    """
    spec: Dict[str, Any] = {
        "cache_fingerprint": plan.cache_fingerprint,
        "model_paths": dict(plan.model_paths),
        "min_role_instances": dict(plan.min_role_instances),
    }
    if plan.explicit_service_version is not None:
        spec["explicit_version"] = int(plan.explicit_service_version)
    try:
        return vreg.register_version(spec), True
    except Exception as exc:
        if plan.explicit_service_version is None or "already registered" not in str(exc):
            raise
        explicit_ver = int(plan.explicit_service_version)
        existing = vreg.get_version(explicit_ver)
        if not existing:
            raise
        if str(existing.get("state") or "") == "retired":
            raise RuntimeError(f"cannot join retired service_version={explicit_ver}") from exc
        existing_fp = str(existing.get("cache_fingerprint") or "")
        if existing_fp and plan.cache_fingerprint and existing_fp != plan.cache_fingerprint:
            raise RuntimeError(
                f"cannot join service_version={explicit_ver}: cache_fingerprint mismatch "
                f"({existing_fp!r} != {plan.cache_fingerprint!r})"
            ) from exc
        return existing, False
