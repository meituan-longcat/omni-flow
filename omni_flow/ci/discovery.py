"""Deterministic discovery and selection of example CI suite stages."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Iterable

from .manifest import load_manifest


DEFAULT_EXCLUDED_DIRECTORIES = {
    "output",
    "outputs",
    "vendor",
    "vendors",
    "third_party",
    "third-party",
    "artifacts",
    "runs",
    "__pycache__",
}

# Scheduled tiers match the suite's manifest trigger exactly.  ``manual`` is
# the explicit all-suite tier.  This keeps suite.trigger as the sole source of
# cadence truth instead of rebuilding a second tier list in pipeline config.
TIER_TRIGGERS: dict[str, frozenset[str]] = {
    "pr": frozenset({"pr"}),
    "merge": frozenset({"merge"}),
    "nightly": frozenset({"nightly"}),
    "weekly": frozenset({"weekly"}),
    "release": frozenset({"release"}),
    "manual": frozenset({"pr", "merge", "nightly", "weekly", "release"}),
}

_OVERRIDE_KEYS = {
    "manifest",
    "suite",
    "enabled",
    "reason",
    "model_revision",
    "model_ready_checks",
}


class DiscoveryError(ValueError):
    pass


def discover_example_stages(
    repository_root: Path,
    config: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Load every eligible ``ci.yaml`` and expand each suite into one stage."""
    root = repository_root.resolve()
    options = config or {}
    discovery_root = _resolve(root, options.get("root", "omni_flow/examples"))
    pattern = str(options.get("pattern", "**/ci.yaml"))
    if not discovery_root.is_dir():
        raise DiscoveryError(f"CI discovery root does not exist: {discovery_root}")
    excluded = {value.casefold() for value in DEFAULT_EXCLUDED_DIRECTORIES}
    excluded.update(str(value).casefold() for value in options.get("exclude_dirs", []))
    candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in sorted(
        discovery_root.glob(pattern), key=lambda item: item.as_posix()
    ):
        if not candidate.is_file():
            continue
        relative_to_discovery = candidate.relative_to(discovery_root)
        if any(
            part.casefold() in excluded for part in relative_to_discovery.parts[:-1]
        ):
            continue
        resolved = candidate.resolve()
        try:
            resolved.relative_to(discovery_root.resolve())
        except ValueError as error:
            raise DiscoveryError(
                f"discovered ci.yaml resolves outside discovery root: {candidate}"
            ) from error
        if resolved in seen:
            continue
        seen.add(resolved)
        candidates.append(resolved)

    if not candidates:
        raise DiscoveryError(
            f"CI discovery found no manifests below {discovery_root} matching {pattern!r}"
        )

    overrides = _load_overrides(root, options.get("overrides", []))
    used_overrides: set[tuple[Path, str]] = set()
    stages: list[dict[str, Any]] = []
    for manifest_path in candidates:
        try:
            manifest = load_manifest(manifest_path)
        except Exception as error:
            raise DiscoveryError(
                f"failed to load discovered manifest {_relative_label(root, manifest_path)}: "
                f"{error}"
            ) from error
        manifest_label = _relative_label(root, manifest_path)
        for suite in sorted(manifest.suites, key=lambda item: item.id):
            deployment = manifest.deployments[suite.deployment]
            model_evaluation = any(
                run.case_type != "functional" for run in suite.runs
            )
            key = (manifest_path, suite.id)
            override = overrides.get(key, {})
            if override:
                used_overrides.add(key)
            enabled = bool(override.get("enabled", True))
            reason = override.get("reason")
            if not enabled and not reason:
                raise DiscoveryError(
                    f"disabled discovery override requires a reason: "
                    f"{manifest_label}::{suite.id}"
                )
            identity = f"{manifest_label}::{suite.id}"
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
            stage = {
                "stage_id": f"model.{manifest.name}.{suite.id}.{digest}",
                "name": manifest.name,
                "manifest": manifest_label,
                "suite": suite.id,
                "suites": [suite.id],
                "level": suite.level,
                "variant": suite.deployment,
                "deployment_strategy": deployment.strategy,
                "trigger": suite.trigger,
                "execution_mode": suite.execution_mode,
                "execution_reason": suite.reason,
                "enabled": enabled,
                "reason": reason,
                # Use the declared model/example name rather than the manifest's
                # immediate directory.  The canonical layout is
                # ``<example>/ci/ci.yaml``, so ``parent.name`` would collapse
                # every human-readable artifact prefix to ``ci``.
                "artifact_key": f"{_safe_token(manifest.name)}-{digest}",
                "profile_enabled": {
                    profile_name: (
                        model_evaluation
                        if getattr(
                            manifest.profiles, profile_name
                        ).include_suites is None
                        else suite.id
                        in getattr(manifest.profiles, profile_name).include_suites
                    )
                    for profile_name in ("quick", "release")
                }
                if manifest.profiles is not None
                else {},
            }
            for field in ("model_revision", "model_ready_checks"):
                if field in override:
                    stage[field] = override[field]
            stages.append(stage)

    unused = sorted(
        set(overrides) - used_overrides, key=lambda item: (str(item[0]), item[1])
    )
    if unused:
        labels = [f"{_relative_label(root, path)}::{suite}" for path, suite in unused]
        raise DiscoveryError(
            "discovery overrides matched no manifest suite: " + ", ".join(labels)
        )
    return stages


def select_discovered_stages(
    stages: Iterable[dict[str, Any]],
    *,
    model_names: Iterable[str] | None = None,
    suite_ids: Iterable[str] | None = None,
    skip_model_names: Iterable[str] | None = None,
    skip_suite_ids: Iterable[str] | None = None,
    tier: str | None = None,
    deployment_strategies: Iterable[str] | None = None,
    workload_profile: str = "standard",
    run_by_default: bool = False,
    static_only: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Select discovered stages and explain every non-selection."""
    discovered = list(stages)
    requested_order = list(dict.fromkeys(model_names or ()))
    requested = set(requested_order)
    requested_suites = set(suite_ids or ())
    skipped_models = set(skip_model_names or ())
    skipped_suites = set(skip_suite_ids or ())
    requested_strategies = set(deployment_strategies or ())
    known_models = {str(stage["name"]) for stage in discovered}
    unknown = sorted(requested - known_models)
    if unknown:
        raise DiscoveryError(f"unknown discovered models requested: {unknown}")
    known_suites = {str(stage["suite"]) for stage in discovered}
    unknown_suites = sorted(requested_suites - known_suites)
    if unknown_suites:
        raise DiscoveryError(f"unknown discovered suites requested: {unknown_suites}")
    unknown_skipped_models = sorted(skipped_models - known_models)
    if unknown_skipped_models:
        raise DiscoveryError(
            f"unknown discovered models requested by --skip-model: "
            f"{unknown_skipped_models}"
        )
    unknown_skipped_suites = sorted(skipped_suites - known_suites)
    if unknown_skipped_suites:
        raise DiscoveryError(
            f"unknown discovered suites requested by --skip-suite: "
            f"{unknown_skipped_suites}"
        )
    known_strategies = {str(stage["deployment_strategy"]) for stage in discovered}
    unknown_strategies = sorted(requested_strategies - known_strategies)
    if unknown_strategies:
        raise DiscoveryError(
            "unknown discovered deployment strategies requested: "
            f"{unknown_strategies}; discovered={sorted(known_strategies)}"
        )
    if tier is not None and tier not in TIER_TRIGGERS:
        raise DiscoveryError(
            f"unknown tier {tier!r}; expected one of {sorted(TIER_TRIGGERS)}"
        )
    if workload_profile not in {"standard", "quick", "release"}:
        raise DiscoveryError(f"unknown workload profile {workload_profile!r}")

    explicit = bool(
        requested
        or requested_suites
        or skipped_models
        or skipped_suites
        or requested_strategies
        or tier
    )
    if static_only:
        mode = "static_only"
    elif explicit:
        mode = "explicit_filter"
    elif run_by_default:
        mode = "run_by_default"
    else:
        mode = "default_static_only"

    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for stage in discovered:
        reason = None
        skip_source = None
        if mode == "static_only":
            reason = "--static-only disables model stages"
            skip_source = "selector"
        elif mode == "default_static_only":
            reason = (
                "discovery.run_by_default=false and no explicit model/suite/"
                "tier/deployment-strategy filter was provided"
            )
            skip_source = "selector"
        elif requested and stage["name"] not in requested:
            reason = "not selected by --model"
            skip_source = "selector"
        elif requested_suites and stage["suite"] not in requested_suites:
            reason = "not selected by --suite"
            skip_source = "selector"
        elif (
            workload_profile in {"quick", "release"}
            and stage.get("profile_enabled", {}).get(workload_profile) is False
        ):
            reason = f"not included by the {workload_profile} workload profile"
            skip_source = "workload_profile"
        elif (
            requested_strategies
            and stage["deployment_strategy"] not in requested_strategies
        ):
            reason = "not selected by --deployment-strategy"
            skip_source = "selector"
        elif tier and stage["trigger"] not in TIER_TRIGGERS[tier]:
            reason = f"suite trigger {stage['trigger']!r} is not compatible with tier {tier!r}"
            skip_source = "selector"
        elif not stage.get("enabled", True):
            reason = str(stage.get("reason") or "disabled by exact discovery override")
            skip_source = "config_override"
        elif stage["name"] in skipped_models and stage["suite"] in skipped_suites:
            reason = "explicitly skipped by --skip-model and --skip-suite"
            skip_source = "cli_model_and_suite"
        elif stage["name"] in skipped_models:
            reason = "explicitly skipped by --skip-model"
            skip_source = "cli_model"
        elif stage["suite"] in skipped_suites:
            reason = "explicitly skipped by --skip-suite"
            skip_source = "cli_suite"

        if reason is None:
            selected.append(stage)
        else:
            skipped.append(
                {
                    **_stage_report(stage),
                    "verdict": "skipped",
                    "skip_source": skip_source,
                    "reason": reason,
                }
            )

    # Repeated --model flags are also an execution-order contract.  Stable
    # sorting groups the requested models in user order while retaining the
    # deterministic discovery order of every model's suites and manifests.
    if requested_order:
        model_rank = {name: index for index, name in enumerate(requested_order)}
        selected.sort(key=lambda stage: model_rank[str(stage["name"])])

    if explicit and not selected:
        filters = []
        if requested:
            filters.append(f"models={sorted(requested)}")
        if requested_suites:
            filters.append(f"suites={sorted(requested_suites)}")
        if skipped_models:
            filters.append(f"skip_models={sorted(skipped_models)}")
        if skipped_suites:
            filters.append(f"skip_suites={sorted(skipped_suites)}")
        if requested_strategies:
            filters.append(f"deployment_strategies={sorted(requested_strategies)}")
        if tier:
            filters.append(f"tier={tier}")
        raise DiscoveryError(
            "explicit discovery selection matched no enabled suite stages: "
            + " ".join(filters)
        )
    return selected, skipped, mode


def discovery_report(stages: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_stage_report(stage) for stage in stages]


def _stage_report(stage: dict[str, Any]) -> dict[str, Any]:
    return {
        key: stage.get(key)
        for key in (
            "stage_id",
            "name",
            "manifest",
            "suite",
            "level",
            "variant",
            "deployment_strategy",
            "trigger",
            "execution_mode",
            "execution_reason",
            "enabled",
            "reason",
            "profile_enabled",
        )
    }


def _load_overrides(root: Path, values: Any) -> dict[tuple[Path, str], dict[str, Any]]:
    if not isinstance(values, list):
        raise DiscoveryError("discovery.overrides must be a list")
    result: dict[tuple[Path, str], dict[str, Any]] = {}
    for index, value in enumerate(values):
        if not isinstance(value, dict):
            raise DiscoveryError(f"discovery override {index} must be a mapping")
        unknown = set(value) - _OVERRIDE_KEYS
        if unknown:
            raise DiscoveryError(
                f"discovery override {index} has unsupported fields: {sorted(unknown)}"
            )
        if not value.get("manifest") or not value.get("suite"):
            raise DiscoveryError(
                f"discovery override {index} requires exact manifest and suite"
            )
        if "enabled" in value and not isinstance(value["enabled"], bool):
            raise DiscoveryError(f"discovery override {index} enabled must be boolean")
        if "reason" in value and not isinstance(value["reason"], str):
            raise DiscoveryError(f"discovery override {index} reason must be a string")
        path = _resolve(root, value["manifest"])
        key = (path, str(value["suite"]))
        if key in result:
            raise DiscoveryError(
                f"duplicate discovery override: {_relative_label(root, path)}::{key[1]}"
            )
        result[key] = dict(value)
    return result


def _relative_label(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _safe_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "-", value) or "example"
