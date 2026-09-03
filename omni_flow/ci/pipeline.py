"""Resumable local CI orchestration for example suites and repository tests."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import html
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from .artifacts import ArtifactStore
from .comparisons.consistency import evaluate_accuracy_consistency
from .baseline import current_git_sha, finalize_prepared_updates
from .deferred_finalize import (
    finalize_deferred_models,
    refresh_finalized_model_review,
    synchronize_finalized_cases,
)
from .cleanup import cleanup_runtime, wait_for_local_ports_released
from .context import RunContext, validate_id
from .coverage import build_coverage_report
from .discovery import (
    TIER_TRIGGERS,
    DiscoveryError,
    discover_example_stages,
    discovery_report,
    select_discovered_stages,
)
from .examples_report import (
    build_examples_report,
    failed_examples_report,
    persist_examples_report,
    render_examples_markdown,
    render_examples_terminal,
)
from .manifest import apply_pipeline_overrides, load_manifest
from .manual_review import merge_manual_reviews
from .managed_redis import ManagedRedis
from .owned_ray_tmp import OwnedRayTempDirectory
from .owned_shm import OwnedSharedMemory
from .preflight import run_preflight
from .resources import load_resource_inventory
from .runner import SuiteRunner, load_inventory
from .workload_profile import WORKLOAD_PROFILES, apply_workload_profile


PIPELINE_COMMANDS = ("examples", "tests")
LEGACY_PIPELINE_COMMAND = "pipeline"


def _default_pipeline_run_id(command: str) -> str:
    prefix = command if command in PIPELINE_COMMANDS else "ci"
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{prefix}-{timestamp}-{os.getpid()}-{secrets.token_hex(4)}"


def _extract_pipeline_command(argv: list[str]) -> tuple[str, bool]:
    """Remove and return an optional leading pipeline subcommand.

    Flags-only invocations retain the historical combined pipeline.  Requiring
    the command to be the first token keeps option parsing unambiguous and
    makes shell/Python entry points behave identically.
    """

    if argv and argv[0] in PIPELINE_COMMANDS:
        return argv.pop(0), True
    return LEGACY_PIPELINE_COMMAND, False


def main(argv: list[str] | None = None) -> int:
    """Acquire an exact run-root lock before any pipeline artifact mutation."""

    normalized = list(sys.argv[1:] if argv is None else argv)
    command, command_explicit = _extract_pipeline_command(normalized)
    # Help is read-only CLI introspection. Parse it before creating a run id,
    # artifact directory, or lock so concurrent help calls cannot contend.
    if any(argument in {"-h", "--help"} for argument in normalized):
        return _main_impl(
            normalized,
            command=command,
            command_explicit=command_explicit,
        )
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", default="omni_flow/ci/pipeline.yaml")
    pre_parser.add_argument("--run-id")
    pre_parser.add_argument("--resume")
    preliminary, _unknown = pre_parser.parse_known_args(normalized)
    root = _git_root(Path.cwd())
    config_path = _resolve(root, preliminary.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    run_id = preliminary.resume or preliminary.run_id
    if run_id is None:
        run_id = _default_pipeline_run_id(command)
        normalized.extend(["--run-id", run_id])
    try:
        validate_id(run_id, "pipeline run_id")
    except ValueError as error:
        pre_parser.error(str(error))
    artifact_base = _resolve(root, config.get("artifact_root", "artifacts/ci"))
    run_root = artifact_base / run_id
    try:
        run_lock = _acquire_pipeline_run_lock(run_root, run_id)
    except RuntimeError as error:
        print(
            json.dumps(
                {
                    "run_id": run_id,
                    "verdict": "refused",
                    "failure": str(error),
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
            flush=True,
        )
        return 75
    try:
        return _main_impl(
            normalized,
            command=command,
            command_explicit=command_explicit,
        )
    finally:
        _release_pipeline_run_lock(run_lock)


def _main_impl(
    argv: list[str] | None = None,
    *,
    command: str = LEGACY_PIPELINE_COMMAND,
    command_explicit: bool = False,
) -> int:
    program = "python3 -m omni_flow.ci.pipeline"
    if command_explicit:
        program += f" {command}"
    parser = argparse.ArgumentParser(
        prog=program,
        description=(
            "run every discovered example CI suite without static tests"
            if command == "examples"
            else (
                "run the isolated repository-wide static/test stage"
                if command == "tests"
                else "run the legacy static-first local CI pipeline"
            )
        ),
    )
    parser.add_argument("--config", default="omni_flow/ci/pipeline.yaml")
    parser.add_argument(
        "--resource-inventory",
        help=(
            "override the shared pipeline's physical-machine inventory; "
            "distributed examples keep this file beside their manifest"
        ),
    )
    parser.add_argument("--run-id")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.set_defaults(
        static_only=command == "tests",
        model=None,
        suite=None,
        skip_model=None,
        skip_suite=None,
        tier=None,
        deployment_strategy=None,
        baseline_mode=None,
        update_baselines=False,
        commit_baselines=False,
        tests_run_id=None,
        dry_run=False,
        allow_dirty_capture=False,
        dry_run_models=False,
        preflight_only=False,
        continue_on_failure=False,
        continue_after_group_failure=False,
        workload_profile="standard",
        defer_judges=False,
        finalize_deferred_judges=False,
        judge_tag=None,
    )
    if command != "tests":
        if command == LEGACY_PIPELINE_COMMAND:
            parser.add_argument("--static-only", action="store_true")
        parser.add_argument("--model", action="append")
        parser.add_argument("--suite", action="append")
        parser.add_argument(
            "--skip-model",
            action="append",
            help=(
                "skip every otherwise-selected suite for this discovered model; "
                "repeatable and reported as skipped, never passed"
            ),
        )
        parser.add_argument(
            "--skip-suite",
            action="append",
            help=(
                "skip an otherwise-selected suite id; repeatable and reported "
                "as skipped, never passed"
            ),
        )
        parser.add_argument("--tier", choices=tuple(TIER_TRIGGERS))
        parser.add_argument(
            "--deployment-strategy",
            action="append",
            help=(
                "select suites by their manifest deployment.strategy; repeatable "
                "and intersected with --model/--suite/--tier"
            ),
        )
        parser.add_argument(
            "--baseline-mode",
            choices=(
                ("compare", "capture", "update")
                if command == "examples"
                else ("compare", "capture")
            ),
        )
        parser.add_argument(
            "--allow-dirty-capture",
            action="store_true",
            help="create an explicitly non-master candidate keyed by the worktree digest",
        )
        parser.add_argument("--dry-run-models", action="store_true")
        parser.add_argument("--preflight-only", action="store_true")
        parser.add_argument(
            "--workload-profile",
            choices=WORKLOAD_PROFILES,
            default="standard",
            help=(
                "bound request counts and generated-media cost; quick is the "
                "smallest coverage profile and release is a bounded full profile"
            ),
        )
        parser.add_argument(
            "--continue-on-failure",
            action="store_true",
            help=(
                "continue remaining selected stages after a failure so the final "
                "report is complete; the pipeline verdict remains failed"
            ),
        )
        parser.add_argument(
            "--continue-after-group-failure",
            action="store_true",
            help=(
                "keep fail-fast behavior inside each deployment group but "
                "continue with later groups; intended for full-fleet audits"
            ),
        )
        parser.add_argument(
            "--defer-judges",
            action="store_true",
            help=(
                "retain candidate media and defer blocking ASR/VL judges until "
                "candidate resources are released; reports planned, never passed"
            ),
        )
    if command == "examples":
        parser.add_argument(
            "--finalize-deferred-judges",
            action="store_true",
            help=(
                "attach authenticated external judge reports to --resume RUN_ID, "
                "finish model summaries, and only then finalize eligible baselines"
            ),
        )
        parser.add_argument(
            "--judge-tag",
            action="append",
            help=(
                "result tag written by run_deferred_judges.py; repeat when vision "
                "and ASR judges used different tags"
            ),
        )
        parser.add_argument(
            "--update-baselines",
            action="store_true",
            help=(
                "prepare and, only after every selected example passes, replace "
                "strictly improved per-example authoritative baselines"
            ),
        )
        parser.add_argument(
            "--commit-baselines",
            action="store_true",
            help=(
                "commit already-finalized improvements from --resume RUN_ID; "
                "never pushes and requires a protected clean bot run"
            ),
        )
        parser.add_argument(
            "--tests-run-id",
            metavar="RUN_ID",
            help=(
                "required with --commit-baselines; identifies the completed "
                "tests run for the finalized candidate worktree"
            ),
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help=(
                "with --commit-baselines, validate and report without staging "
                "or committing"
            ),
        )
    args = parser.parse_args(argv)
    args.command = command

    if args.update_baselines:
        if args.baseline_mode not in (None, "update"):
            parser.error(
                "--update-baselines conflicts with a non-update --baseline-mode"
            )
        args.baseline_mode = "update"
    if args.commit_baselines and not args.resume:
        parser.error(
            "--commit-baselines requires --resume RUN_ID from a completed update"
        )
    if args.commit_baselines and not args.tests_run_id:
        parser.error("--commit-baselines requires --tests-run-id RUN_ID")
    if args.tests_run_id and not args.commit_baselines:
        parser.error("--tests-run-id is valid only with --commit-baselines")
    if args.dry_run and not args.commit_baselines:
        parser.error("--dry-run is valid only with --commit-baselines")
    if args.finalize_deferred_judges and not args.resume:
        parser.error("--finalize-deferred-judges requires --resume RUN_ID")
    if args.finalize_deferred_judges and not args.judge_tag:
        parser.error("--finalize-deferred-judges requires at least one --judge-tag")
    if args.judge_tag and not args.finalize_deferred_judges:
        parser.error("--judge-tag is valid only with --finalize-deferred-judges")

    root = _git_root(Path.cwd())
    # Keep the direct Python entry point equivalent to run_ci.sh.  Local
    # resource inventories use this variable for their machine workdir, and
    # leaving it unset makes every selected example fail preflight even though
    # the repository root has already been resolved here.
    os.environ.setdefault("OMNI_CI_REPO_ROOT", str(root))
    config_path = _resolve(root, args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if args.resource_inventory:
        config["resource_inventory"] = args.resource_inventory
    continue_on_failure = bool(
        args.continue_on_failure or config.get("continue_on_failure", False)
    )
    continue_after_group_failure = bool(args.continue_after_group_failure)
    # The one-click config is authoritative.  Export its external dataset root
    # before discovery expands manifests so preflight, benchmark commands,
    # resume fingerprints, and baseline identities cannot disagree.
    configured_dataset_root = _resolve(root, config.get("dataset_root", ""))
    if config.get("dataset_root"):
        os.environ["OMNI_FLOW_BENCHMARK_DATA_ROOT"] = str(configured_dataset_root)
    # Git provenance is resolved only for baseline capture/update. Ordinary
    # compare and tests runs neither need nor retain a repository SHA.
    git_sha: str | None = None
    run_id = args.resume or args.run_id or _default_pipeline_run_id(command)
    try:
        validate_id(run_id, "pipeline run_id")
    except ValueError as error:
        parser.error(str(error))
    if args.tests_run_id:
        try:
            validate_id(args.tests_run_id, "tests pipeline run_id")
        except ValueError as error:
            parser.error(str(error))
    artifact_base = _resolve(root, config.get("artifact_root", "artifacts/ci"))
    run_root = artifact_base / run_id
    if args.commit_baselines:
        try:
            report = _commit_completed_baseline_updates(
                root,
                run_root,
                tests_run_root=artifact_base / args.tests_run_id,
                dry_run=bool(args.dry_run),
            )
        except BaseException as error:
            report = {
                "schema_version": "1.0",
                "run_id": run_id,
                "tests_run_id": args.tests_run_id,
                "status": "refused",
                "committed": False,
                "error": str(error),
            }
            _atomic_json(run_root / "baseline-commit.json", report)
            print(json.dumps(report, ensure_ascii=False), file=sys.stderr, flush=True)
            return 1
        _atomic_json(run_root / "baseline-commit.json", report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
        return 0
    run_root.mkdir(parents=True, exist_ok=True)
    preserve_resume_artifacts = bool(
        args.resume and (run_root / "summary.json").is_file()
    )
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "config": str(config_path),
        "fingerprint": None,
        "command": command,
        "continue_on_failure": continue_on_failure,
        "continue_after_group_failure": continue_after_group_failure,
        "workload_profile": str(getattr(args, "workload_profile", "standard")),
        "defer_judges": bool(getattr(args, "defer_judges", False)),
        "verdict": "failed",
        "stages": [],
        "models": [],
    }
    started = time.time()
    if not preserve_resume_artifacts:
        _write_pipeline_progress(run_root, summary, current_stage="initializing")

    if command == "tests":
        # The tests command deliberately has no model-manifest dependency.
        # static.py discovers every test-like tracked source file itself.
        discovered = []
    else:
        try:
            discovered = discover_example_stages(root, config.get("discovery"))
        except Exception as error:
            summary["stages"].append({"name": "discovery", "verdict": "failed"})
            summary["failure"] = str(error)
            return _finish_initialization_failure(
                run_root, summary, started, preserve_resume_artifacts
            )
    summary["discovery"] = {
        "root": str(
            _resolve(
                root, config.get("discovery", {}).get("root", "omni_flow/examples")
            )
        ),
        "manifest_count": len({stage["manifest"] for stage in discovered}),
        "stage_count": len(discovered),
        "selection_mode": "pending",
        "discovered": discovery_report(discovered),
        "selected": [],
        "skipped": [],
    }
    if command != "tests":
        summary["stages"].append(
            {
                "name": "discovery",
                "verdict": "passed",
                "manifests": summary["discovery"]["manifest_count"],
                "suite_stages": summary["discovery"]["stage_count"],
            }
        )
    if not preserve_resume_artifacts:
        _atomic_json(run_root / "discovery.json", summary["discovery"])

    coverage_config = config.get("coverage", {})
    if command != "tests" and coverage_config.get("enabled", True):
        try:
            coverage = build_coverage_report(
                root,
                discovered,
                require_declared=bool(coverage_config.get("require_declared", False)),
                fail_on_status=coverage_config.get("fail_on_status", []),
            )
        except Exception as error:
            summary["stages"].append({"name": "coverage", "verdict": "failed"})
            summary["failure"] = f"coverage audit failed: {error}"
            return _finish_initialization_failure(
                run_root, summary, started, preserve_resume_artifacts
            )
        summary["coverage"] = coverage
        if not preserve_resume_artifacts:
            _atomic_json(run_root / "coverage.json", coverage)
        summary["stages"].append(
            {
                "name": "coverage",
                "verdict": "passed" if coverage["valid"] else "failed",
                "models": coverage["model_count"],
                "tasks": coverage["task_count"],
                "gaps": len(coverage["gaps"]),
            }
        )
        if not coverage["valid"]:
            summary["failure"] = "coverage contract failed: " + "; ".join(
                coverage["errors"]
            )
            return _finish_initialization_failure(
                run_root, summary, started, preserve_resume_artifacts
            )
    try:
        if args.finalize_deferred_judges and args.resume:
            # Judge finalization does not restart candidate services or reload
            # their effective manifests. Authenticate the completed candidate
            # from its immutable checkpoint instead of requiring the caller to
            # recreate every expansion-only environment variable from the
            # original service process.
            fingerprint = _deferred_finalize_resume_fingerprint(
                root, run_root, config_path, git_sha
            )
        else:
            fingerprint = _pipeline_fingerprint(
                root,
                config_path,
                config,
                git_sha,
                discovered,
                lightweight=args.workload_profile in {"quick", "release"},
            )
    except Exception as error:
        summary["stages"].append({"name": "source-snapshot", "verdict": "failed"})
        summary["failure"] = f"source snapshot preflight failed: {error}"
        return _finish_initialization_failure(
            run_root, summary, started, preserve_resume_artifacts
        )
    summary["fingerprint"] = fingerprint
    checkpoint_path = run_root / "checkpoint.json"
    try:
        checkpoint = _checkpoint(checkpoint_path, fingerprint, bool(args.resume))
    except ValueError as error:
        summary["stages"].append({"name": "resume-fingerprint", "verdict": "failed"})
        summary["failure"] = str(error)
        return _finish_initialization_failure(
            run_root, summary, started, preserve_resume_artifacts
        )

    if args.resume and checkpoint.get("invocation"):
        saved_invocation = checkpoint["invocation"]
        explicit_resume_options = any(
            (
                args.model,
                args.suite,
                args.skip_model,
                args.skip_suite,
                args.tier,
                args.deployment_strategy,
                args.baseline_mode,
                args.allow_dirty_capture,
                args.static_only,
                args.dry_run_models,
                args.preflight_only,
                args.continue_on_failure,
                args.continue_after_group_failure,
                args.resource_inventory,
                args.defer_judges,
                args.workload_profile != "standard",
            )
        )
        if not explicit_resume_options:
            _restore_invocation(args, saved_invocation)

    # A flag restored from the checkpoint must affect the resumed execution,
    # while a config-level policy remains covered by the source fingerprint.
    continue_on_failure = bool(
        args.continue_on_failure or config.get("continue_on_failure", False)
    )
    continue_after_group_failure = bool(args.continue_after_group_failure)
    summary["continue_on_failure"] = continue_on_failure
    summary["continue_after_group_failure"] = continue_after_group_failure
    summary["workload_profile"] = args.workload_profile
    if args.workload_profile in {"quick", "release"}:
        profile_preflight = config.setdefault("preflight", {})
        # Quick/release assume immutable mounted datasets during one CI run.
        # Validate revisions, receipts, paths and byte sizes without streaming
        # multi-gigabyte payloads through SHA-256 on every invocation.
        profile_preflight["verify_content_hashes"] = False
    summary["discovery"]["filters"] = _selection_filters(args)
    if not preserve_resume_artifacts:
        _atomic_json(run_root / "discovery.json", summary["discovery"])

    try:
        selected, skipped, selection_mode = select_discovered_stages(
            discovered,
            model_names=args.model,
            suite_ids=args.suite,
            skip_model_names=args.skip_model,
            skip_suite_ids=args.skip_suite,
            tier=args.tier,
            deployment_strategies=args.deployment_strategy,
            workload_profile=args.workload_profile,
            run_by_default=(
                True
                if command == "examples"
                else bool(config.get("discovery", {}).get("run_by_default", False))
            ),
            static_only=args.static_only,
        )
    except DiscoveryError as error:
        summary["stages"].append({"name": "discovery-selection", "verdict": "failed"})
        summary["failure"] = str(error)
        return _finish_initialization_failure(
            run_root, summary, started, preserve_resume_artifacts
        )
    if (
        args.workload_profile in {"quick", "release"}
        and _selected_stages_require_ffmpeg(root, selected)
    ):
        required_commands = config.setdefault("preflight", {}).setdefault(
            "required_commands", []
        )
        if "ffmpeg" not in required_commands:
            required_commands.append("ffmpeg")
    invocation = _invocation(args, selected)
    if args.resume and checkpoint.get("invocation"):
        if invocation != checkpoint["invocation"]:
            summary["stages"].append({"name": "resume-selection", "verdict": "failed"})
            summary["failure"] = (
                "resume discovery/model/tier/mode selection differs from the original run"
            )
            return _finish_initialization_failure(
                run_root, summary, started, preserve_resume_artifacts
            )
    checkpoint["invocation"] = invocation
    _atomic_json(checkpoint_path, checkpoint)
    summary["discovery"].update(
        {
            "selection_mode": selection_mode,
            "filters": _selection_filters(args),
            "selection_fingerprint": invocation["fingerprint"],
            "selected": discovery_report(selected),
            "skipped": skipped,
        }
    )
    _atomic_json(run_root / "discovery.json", summary["discovery"])
    _write_pipeline_progress(
        run_root,
        summary,
        current_stage="static" if command == "tests" else "preflight",
        current_index=0,
        total=len(selected) if command != "tests" else None,
    )

    baseline = config.get("baseline", {})
    baseline_mode = "compare"
    baseline_revision: str | None = None
    if command != "tests":
        baseline_mode = args.baseline_mode or baseline.get("mode", "compare")
        if baseline_mode not in {"compare", "capture", "update"}:
            summary["stages"].append({"name": "baseline-config", "verdict": "failed"})
            summary["failure"] = f"unsupported baseline mode: {baseline_mode!r}"
            return _finish(run_root, summary, started)
        if (
            command != "examples"
            and baseline_mode == "capture"
            and not baseline.get("root")
        ):
            summary["stages"].append({"name": "baseline-config", "verdict": "failed"})
            summary["failure"] = "baseline capture requires baseline.root"
            return _finish(run_root, summary, started)
        if baseline_mode in {"capture", "update"}:
            git_sha = current_git_sha(root)
            baseline_revision = git_sha
        lightweight_identity = args.workload_profile in {"quick", "release"}
        source_state = (
            _source_state(root, lightweight=True)
            if lightweight_identity
            else _source_state(root)
        )
        if baseline_mode == "update" and source_state["dirty"]:
            summary["stages"].append({"name": "baseline-source", "verdict": "failed"})
            summary["failure"] = (
                "baseline update requires a clean worktree before any example starts"
            )
            summary["baseline"] = {
                "mode": baseline_mode,
                "root": None,
                "root_policy": "per_manifest_ci",
                "candidate_only": False,
                "git_sha": git_sha,
                "automatic_promotion": False,
                "deferred_update": True,
                "protected_master_eligible": False,
            }
            return _finish(run_root, summary, started)
        if (
            baseline_mode == "capture"
            and source_state["dirty"]
            and not args.allow_dirty_capture
        ):
            summary["stages"].append({"name": "baseline-source", "verdict": "failed"})
            summary["failure"] = (
                "baseline capture requires a clean worktree; commit/stash the implementation "
                "or use --allow-dirty-capture for an explicitly non-master candidate"
            )
            summary["baseline"] = {
                "mode": baseline_mode,
                "root": str(_resolve(root, baseline["root"])),
                "candidate_only": True,
                "automatic_promotion": False,
                "git_sha": git_sha,
                "protected_master_eligible": False,
            }
            return _finish(run_root, summary, started)
        summary["baseline"] = {
            "mode": baseline_mode,
            "root": (
                None
                if command == "examples"
                else (
                    str(_resolve(root, baseline["root"]))
                    if baseline.get("root")
                    else None
                )
            ),
            "root_policy": (
                "per_manifest_ci" if command == "examples" else "configured"
            ),
            "roots": (
                sorted(
                    {
                        str(_example_baseline_root(root, model["manifest"]))
                        for model in selected
                    }
                )
                if command == "examples"
                else []
            ),
            "candidate_only": baseline_mode == "capture",
            "automatic_promotion": False,
            "deferred_update": baseline_mode == "update",
            "protected_master_eligible": not source_state["dirty"],
        }
        if baseline_revision is not None:
            summary["baseline"]["git_sha"] = baseline_revision

    if args.finalize_deferred_judges:
        summary_path = run_root / "summary.json"
        try:
            original = json.loads(summary_path.read_text(encoding="utf-8"))
            if original.get("fingerprint") != fingerprint:
                raise ValueError("deferred finalize source/config fingerprint changed")
            if original.get("run_id") != run_id:
                raise ValueError("deferred finalize run identity changed")
            # Selection is re-derived from the checkpoint before entering this
            # branch.  Use that validated accounting for the rebuilt report;
            # the newly initialized resume summary still has the only current
            # discovery inventory, filters, and skip records.
            resume_discovery = summary.get("discovery")
            if not isinstance(resume_discovery, dict) or not resume_discovery.get(
                "selected"
            ):
                raise ValueError(
                    "deferred finalize could not restore selected stage accounting"
                )
            original["discovery"] = resume_discovery
            summary = finalize_deferred_models(
                run_root,
                original,
                judge_tags=list(args.judge_tag),
            )
            _ensure_pipeline_manual_review(run_root, summary)
            _ensure_examples_report(run_root, summary)
            if summary["verdict"] == "passed" and baseline_mode == "update":
                baseline_update = _finalize_pipeline_baseline_updates(summary, run_root)
                summary["baseline"].update(baseline_update)
                summary["stages"].append(
                    {
                        "name": "baseline-update",
                        "verdict": "passed",
                        "updated": baseline_update["updated_count"],
                    }
                )
            elif baseline_mode == "update":
                summary["baseline"]["update_status"] = "skipped"
                summary["baseline"]["update_reason"] = (
                    "one or more deferred judges failed"
                )
        except Exception as error:
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
            summary["verdict"] = "failed"
            summary["failure"] = f"deferred judge finalize failed: {error}"
            summary.setdefault("stages", []).append(
                {"name": "judge-finalize", "verdict": "failed"}
            )
        return _finish(run_root, summary, started)

    if args.resume and selected:
        try:
            reclaim = _resume_reclaim_local_stages(
                root, run_root, run_id, _group_selected_stages(selected)
            )
            summary["resume_reclaim"] = reclaim
            _atomic_json(run_root / "resume_reclaim.json", reclaim)
            if reclaim.get("passed", True) is False:
                raise RuntimeError(reclaim.get("error") or "resume cleanup failed")
            summary["stages"].append({"name": "resume-reclaim", "verdict": "passed"})
        except Exception as error:
            summary["stages"].append({"name": "resume-reclaim", "verdict": "failed"})
            summary["failure"] = f"exact-run resume cleanup failed: {error}"
            return _finish(run_root, summary, started)

    if command != "tests":
        print(
            "[pipeline][preflight] validating config, assets, resources and hosts",
            flush=True,
        )
        preflight = run_preflight(
            config,
            root=root,
            discovered_models=discovered,
            selected_models=selected,
            check_model_resources=not args.dry_run_models,
            defer_judges=bool(args.defer_judges),
        )
        quarantined_groups: list[dict[str, Any]] = []
        if not preflight["passed"] and continue_after_group_failure:
            remaining, quarantined, quarantined_groups = (
                _quarantine_failed_preflight_groups(selected, preflight)
            )
            if quarantined:
                _atomic_json(run_root / "preflight.initial.json", preflight)
                selected = remaining
                skipped.extend(quarantined)
                summary["discovery"].update(
                    {
                        "selected": discovery_report(selected),
                        "skipped": skipped,
                    }
                )
                _atomic_json(run_root / "discovery.json", summary["discovery"])
                summary["stages"].append(
                    {
                        "name": "preflight-quarantine",
                        "verdict": "failed",
                        "deployment_groups": len(quarantined_groups),
                        "suite_stages": len(quarantined),
                    }
                )
                print(
                    "[pipeline][preflight] quarantined failed deployment groups: "
                    + ", ".join(item["stage_id"] for item in quarantined_groups),
                    flush=True,
                )
                preflight = run_preflight(
                    config,
                    root=root,
                    discovered_models=discovered,
                    selected_models=selected,
                    check_model_resources=not args.dry_run_models,
                    defer_judges=bool(args.defer_judges),
                )
                preflight["quarantined_groups"] = quarantined_groups
        _atomic_json(run_root / "preflight.json", preflight)
        summary["stages"].append(
            {
                "name": "preflight",
                "verdict": "passed" if preflight["passed"] else "failed",
            }
        )
        previous_machine = checkpoint.get("machine_fingerprint")
        if args.resume and previous_machine != preflight["machine_fingerprint"]:
            summary["failure"] = "resume machine fingerprint changed"
            return _finish(run_root, summary, started)
        checkpoint["machine_fingerprint"] = preflight["machine_fingerprint"]
        _atomic_json(checkpoint_path, checkpoint)
        if not preflight["passed"]:
            summary["failure"] = "preflight failed"
            return _finish(run_root, summary, started)
        if args.preflight_only:
            summary["verdict"] = "failed" if quarantined_groups else "passed"
            if quarantined_groups:
                summary["failure"] = (
                    "preflight completed after quarantining failed deployment groups"
                )
            return _finish(run_root, summary, started)

    static_config = config.get("static", {})
    if command != "examples" and (
        command == "tests" or static_config.get("enabled", True)
    ):
        _write_pipeline_progress(
            run_root, summary, current_stage="static", current_index=0, total=1
        )
        print("[pipeline][static] collecting every tracked test file", flush=True)
        static_stage = checkpoint.get("stages", {}).get("static")
        static_summary_path = run_root / "static" / "stage" / "summary.json"
        if not (
            args.resume
            and static_stage
            and static_stage.get("verdict") == "passed"
            and _static_artifacts_complete(static_summary_path)
        ):
            static_command = [
                sys.executable,
                "-m",
                "omni_flow.ci.static",
                "--root",
                str(root),
                "--artifact-root",
                str(run_root / "static"),
                "--run-id",
                "stage",
                "--profile",
                str(static_config.get("profile", "all")),
                "--timeout",
                str(static_config.get("timeout_s", 1800)),
                "--collection-timeout",
                str(static_config.get("collection_timeout_s", 300)),
            ]
            if static_config.get("shm_root"):
                static_command.extend(["--shm-root", str(static_config["shm_root"])])
            if args.resume:
                static_command.append("--resume")
            try:
                completed = _execute_static(static_command, root)
            except _PipelineStaticSignal as error:
                summary["interrupted"] = True
                summary["interrupt_signal"] = error.signum
                summary["stages"].append({"name": "static", "verdict": "interrupted"})
                summary["failure"] = (
                    f"static stage interrupted; resume with --resume {run_id}"
                )
                _finish(run_root, summary, started)
                return 128 + error.signum
            except KeyboardInterrupt:
                # Do not checkpoint an interrupted child as failed or passed:
                # its own per-file checkpoint is the resume boundary.  The
                # child receives the same terminal signal and unwinds its
                # run-owned resources; a later --resume also authenticates and
                # reclaims anything left by an uncatchable termination.
                summary["interrupted"] = True
                summary["stages"].append({"name": "static", "verdict": "interrupted"})
                summary["failure"] = (
                    f"static stage interrupted; resume with --resume {run_id}"
                )
                _finish(run_root, summary, started)
                return 130
            if completed.returncode == 75:
                summary["stages"].append({"name": "static", "verdict": "refused"})
                summary["failure"] = (
                    "static stage is already active for this run id; wait for it "
                    f"to finish, then use --resume {run_id}"
                )
                return _finish(run_root, summary, started)
            if not static_summary_path.is_file():
                summary["stages"].append({"name": "static", "verdict": "failed"})
                summary["failure"] = (
                    "static child exited without a summary "
                    f"(returncode={completed.returncode})"
                )
                return _finish(run_root, summary, started)
            try:
                static_summary = json.loads(
                    static_summary_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                summary["stages"].append({"name": "static", "verdict": "failed"})
                summary["failure"] = f"invalid static child summary: {error}"
                return _finish(run_root, summary, started)
            static_verdict = static_summary["verdict"]
            if completed.returncode != 0:
                static_verdict = "failed"
            checkpoint.setdefault("stages", {})["static"] = {
                "verdict": static_verdict,
                "summary": str(static_summary_path),
            }
            _atomic_json(checkpoint_path, checkpoint)
        else:
            static_summary = json.loads(static_summary_path.read_text(encoding="utf-8"))
            static_verdict = static_summary["verdict"]
        summary["static"] = static_summary
        summary["stages"].append({"name": "static", "verdict": static_verdict})
        if static_verdict != "passed" and not continue_on_failure:
            summary["failure"] = "blocking static stage failed"
            return _finish(run_root, summary, started)

    if command != "tests" and not args.static_only:
        execution_groups = _group_selected_stages(selected)
        if args.workload_profile in {"quick", "release"}:
            execution_groups = _video_generation_groups_last(root, execution_groups)
        for index, model in enumerate(execution_groups, 1):
            name = model["name"]
            stage_id = model["stage_id"]
            _write_pipeline_progress(
                run_root,
                summary,
                current_stage=stage_id,
                current_index=index,
                total=len(execution_groups),
            )
            print(
                f"[pipeline][models][{index}/{len(execution_groups)}] {stage_id} "
                f"suites={','.join(model['suites'])}",
                flush=True,
            )
            if model.get("execution_mode") == "preflight_only":
                model_summary = {
                    "schema_version": "1.0",
                    "model": name,
                    "suites": model["suites"],
                    "verdict": "planned",
                    "execution_mode": "preflight_only",
                    "reason": model.get("execution_reason"),
                }
                for member in model["members"]:
                    checkpoint.setdefault("stages", {})[member["stage_id"]] = {
                        "verdict": "planned",
                        "reason": member.get("execution_reason"),
                    }
                _atomic_json(checkpoint_path, checkpoint)
                summary["models"].extend(
                    {
                        "name": name,
                        "manifest": model["manifest"],
                        "suite": member["suite"],
                        "deployment_group": stage_id,
                        "stage": member["stage_id"],
                        "artifact_root": None,
                        "summary": model_summary,
                    }
                    for member in model["members"]
                )
                summary["stages"].extend(
                    {"name": member["stage_id"], "verdict": "planned"}
                    for member in model["members"]
                )
                continue
            member_stages = [
                checkpoint.get("stages", {}).get(member["stage_id"])
                for member in model["members"]
            ]
            stage_parent = run_root / "models" / name / model["artifact_key"]
            stage_run_id = _stage_run_id(run_id, model)
            # ArtifactStore always appends context.run_id to artifact_root.
            # Derive every checkpoint/report path from that same contract so a
            # completed stage is actually resumable and its JUnit is aggregated.
            stage_run_root = stage_parent / stage_run_id
            summary_path = stage_run_root / "summary.json"
            if (
                args.resume
                and all(
                    stage and stage.get("verdict") == "passed"
                    for stage in member_stages
                )
                and _model_artifacts_complete(summary_path)
            ):
                model_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            else:
                manifest = apply_workload_profile(
                    apply_pipeline_overrides(
                        load_manifest(_resolve(root, model["manifest"])), model
                    ),
                    args.workload_profile,
                    suite_ids=model["suites"],
                )
                context = RunContext(
                    stage_run_id,
                    stage_parent,
                    manifest.name,
                    model.get("variant", "default"),
                    model["level"],
                )
                runner = SuiteRunner(
                    manifest,
                    context,
                    inventory=load_inventory(
                        _resolve(root, config["inventory"])
                        if config.get("inventory")
                        else None
                    ),
                    resource_inventory=(
                        load_resource_inventory(
                            _resolve(root, config["resource_inventory"])
                        )
                        if config.get("resource_inventory")
                        else None
                    ),
                    baseline_root=(
                        _example_baseline_root(root, model["manifest"])
                        if command == "examples"
                        else (
                            _resolve(root, baseline["root"])
                            if baseline.get("root")
                            else None
                        )
                    ),
                    record_baselines=baseline_mode == "capture",
                    baseline_mode=baseline_mode,
                    defer_baseline_updates=baseline_mode == "update",
                    defer_model_judges=bool(args.defer_judges),
                    defer_accuracy_consistency=True,
                    baseline_source_state=(
                        source_state if baseline_mode == "update" else None
                    ),
                    workload_profile=args.workload_profile,
                    git_sha=(
                        baseline_revision if baseline_mode == "capture" else git_sha
                    ),
                )
                try:
                    model_summary = runner.run(
                        model["level"],
                        trigger=(
                            model["members"][0].get("trigger")
                            if len(model["members"]) == 1
                            else None
                        ),
                        dry_run=args.dry_run_models,
                        suite_ids=model["suites"],
                        reuse_deployments=True,
                        fail_fast=not continue_on_failure,
                    )
                except KeyboardInterrupt:
                    model_summary = {
                        "schema_version": "1.0",
                        "model": name,
                        "verdict": "failed",
                        "failure": "deployment group interrupted by SIGINT",
                        "suites": [
                            {
                                "suite_id": member["suite"],
                                "verdict": "not_run",
                                "failure": "pipeline interrupted",
                                "runs": [],
                            }
                            for member in model["members"]
                        ],
                    }
                    summary["interrupted"] = True
                    summary["failure"] = (
                        f"deployment group interrupted; resume with --resume {run_id}"
                    )
                suite_verdicts = {
                    item.get("suite_id"): item.get("verdict", "failed")
                    for item in model_summary.get("suites", [])
                }
                if len(model["members"]) == 1 and not suite_verdicts:
                    suite_verdicts[model["suite"]] = model_summary.get(
                        "verdict", "failed"
                    )
                for member in model["members"]:
                    checkpoint.setdefault("stages", {})[member["stage_id"]] = {
                        "verdict": suite_verdicts.get(member["suite"], "failed"),
                        "summary": str(summary_path),
                        "deployment_group": stage_id,
                    }
                _atomic_json(checkpoint_path, checkpoint)
            summary["models"].extend(
                {
                    "name": name,
                    "manifest": model["manifest"],
                    "suite": member["suite"],
                    "deployment_group": stage_id,
                    "stage": member["stage_id"],
                    "artifact_root": str(summary_path.parent),
                    "summary": model_summary,
                }
                for member in model["members"]
            )
            suite_verdicts = {
                item.get("suite_id"): item.get("verdict", "failed")
                for item in model_summary.get("suites", [])
            }
            if len(model["members"]) == 1 and not suite_verdicts:
                suite_verdicts[model["suite"]] = model_summary.get(
                    "verdict", "failed"
                )
            summary["stages"].extend(
                {
                    "name": member["stage_id"],
                    "verdict": suite_verdicts.get(member["suite"], "failed"),
                    "deployment_group": stage_id,
                }
                for member in model["members"]
            )
            if summary.get("interrupted"):
                return _finish(run_root, summary, started)
            if (
                model_summary["verdict"] not in {"passed", "planned"}
                and not continue_on_failure
                and not continue_after_group_failure
            ):
                summary["failure"] = f"blocking deployment group failed: {stage_id}"
                return _finish(run_root, summary, started)

    if command == "examples":
        _ensure_pipeline_accuracy_consistency(root, run_root, summary)
        _ensure_pipeline_manual_review(run_root, summary)

    if all(item["verdict"] in {"passed", "planned"} for item in summary["stages"]):
        summary["verdict"] = (
            "planned"
            if any(item["verdict"] == "planned" for item in summary["stages"])
            else "passed"
        )
    else:
        summary["verdict"] = "failed"
    if baseline_mode == "update":
        if summary["verdict"] != "passed":
            summary["baseline"]["update_status"] = "skipped"
            summary["baseline"][
                "update_reason"
            ] = "not every selected example stage passed"
        else:
            try:
                baseline_update = _finalize_pipeline_baseline_updates(summary, run_root)
            except Exception as error:
                summary["stages"].append(
                    {"name": "baseline-update", "verdict": "failed"}
                )
                summary["verdict"] = "failed"
                summary["failure"] = f"deferred baseline update failed: {error}"
                summary["baseline"]["update_status"] = "failed"
            else:
                summary["baseline"].update(baseline_update)
                summary["stages"].append(
                    {
                        "name": "baseline-update",
                        "verdict": "passed",
                        "updated": baseline_update["updated_count"],
                    }
                )
    return _finish(run_root, summary, started)


class _PipelineStaticSignal(KeyboardInterrupt):
    def __init__(self, signum: int):
        super().__init__(f"static child interrupted by signal {signum}")
        self.signum = signum


def _acquire_pipeline_run_lock(run_root: Path, run_id: str):
    lock_key = hashlib.sha256(
        f"{run_root.resolve()}\0{run_id}".encode("utf-8")
    ).hexdigest()
    # /tmp is shared by every account on a CI host.  A single conventional
    # lock directory can be created first by another account with mode 0775,
    # making otherwise unique lock files impossible to create.  Keep the
    # namespace per effective UID and private, matching the ownership scope
    # of the process whose PID is written into the lock.
    lock_dir = (
        Path(tempfile.gettempdir()).resolve()
        / f"omni-ci-pipeline-locks-{os.geteuid()}"
    )
    lock_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if lock_dir.stat().st_uid != os.geteuid():
        raise RuntimeError(
            f"pipeline run lock directory is not owned by uid "
            f"{os.geteuid()}: {lock_dir}"
        )
    lock_dir.chmod(0o700)
    path = lock_dir / f"{lock_key}.lock"
    handle = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.seek(0)
        owner = handle.read().strip() or "unknown owner"
        handle.close()
        raise RuntimeError(
            f"pipeline run {run_id!r} is already active for {run_root}: {owner}"
        ) from error
    except OSError as error:
        handle.close()
        raise RuntimeError(
            f"pipeline run lock is unavailable at {path}: {error}"
        ) from error
    handle.seek(0)
    handle.truncate()
    json.dump(
        {
            "schema_version": "1.0",
            "run_id": run_id,
            "run_root": str(run_root.resolve()),
            "pid": os.getpid(),
        },
        handle,
        ensure_ascii=False,
        sort_keys=True,
    )
    handle.write("\n")
    handle.flush()
    os.fsync(handle.fileno())
    return handle


def _release_pipeline_run_lock(handle: Any) -> None:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def _execute_static(command: list[str], root: Path) -> subprocess.CompletedProcess[str]:
    """Run static in its own process group and allow graceful signal cleanup."""

    process = subprocess.Popen(command, cwd=root, text=True, start_new_session=True)
    previous: dict[int, Any] = {}

    def interrupted(signum: int, _frame: Any) -> None:
        raise _PipelineStaticSignal(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.getsignal(signum)
            signal.signal(signum, interrupted)
        try:
            returncode = process.wait()
        except _PipelineStaticSignal as error:
            # The child group contains only this run's static process and its
            # test/Redis descendants. Give static.py time to run marker-checked
            # cleanup before escalating within that same owned process group.
            _stop_static_process_group(process, error.signum)
            raise
        except KeyboardInterrupt:
            _stop_static_process_group(process, signal.SIGINT)
            raise
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return subprocess.CompletedProcess(command, returncode)


def _stop_static_process_group(process: subprocess.Popen[Any], signum: int) -> None:
    ignored: dict[int, Any] = {}
    try:
        # A second terminal signal must not interrupt the owned-child cleanup
        # state machine halfway through and strand descendants.
        for value in (signal.SIGINT, signal.SIGTERM):
            ignored[value] = signal.getsignal(value)
            signal.signal(value, signal.SIG_IGN)
        if process.poll() is not None:
            return
        try:
            process_group = os.getpgid(process.pid)
        except ProcessLookupError:
            return
        if process_group != process.pid:
            raise RuntimeError(
                f"refusing to signal unexpected static process group {process_group}"
            )
        try:
            os.killpg(process_group, signum)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=30)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process_group, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process_group, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait(timeout=5)
    finally:
        for value, handler in ignored.items():
            signal.signal(value, handler)


def _finish(root: Path, summary: dict[str, Any], started: float) -> int:
    if summary.get("command") == "examples":
        _ensure_pipeline_manual_review(root, summary)
        _ensure_examples_report(root, summary)
    summary["duration_ms"] = (time.time() - started) * 1000
    _write_pipeline_progress(
        root,
        summary,
        current_stage=(
            "complete" if summary["verdict"] in {"passed", "planned"} else "failed"
        ),
        status=(
            "completed" if summary["verdict"] in {"passed", "planned"} else "failed"
        ),
    )
    if summary["verdict"] not in {"passed", "planned"}:
        _persist_failure_snapshot(root, summary)
    _atomic_json(root / "summary.json", summary)
    lines = [
        "# Omni-Flow local CI",
        "",
        f"- Verdict: **{summary['verdict']}**",
        f"- Run: `{summary['run_id']}`",
        "",
        "| Stage | Verdict |",
        "|---|---:|",
    ]
    lines.extend(
        f"| {stage['name']} | {stage['verdict']} |" for stage in summary["stages"]
    )
    if summary.get("failure"):
        lines.extend(["", "## Failure", "", summary["failure"]])
    if summary.get("baseline"):
        baseline = summary["baseline"]
        lines.extend(
            [
                "",
                "## Baseline",
                "",
                f"- Mode: `{baseline['mode']}`",
                f"- Root: `{baseline.get('root')}`",
                f"- Candidate only: `{baseline.get('candidate_only', False)}`",
                "- Promotion: `manual only`",
            ]
        )
    discovery = summary.get("discovery")
    if discovery:
        lines.extend(
            [
                "",
                "## Discovery",
                "",
                f"- Manifests: `{discovery['manifest_count']}`",
                f"- Suite stages: `{discovery['stage_count']}`",
                f"- Selected: `{len(discovery['selected'])}`",
                f"- Mode: `{discovery['selection_mode']}`",
                "- Filters: `"
                + json.dumps(
                    discovery.get("filters", {}), ensure_ascii=False, sort_keys=True
                )
                + "`",
            ]
        )
    if discovery and discovery.get("skipped"):
        lines.extend(
            [
                "",
                "## Skipped model stages",
                "",
                "| Model | Suite | Trigger | Reason |",
                "|---|---|---|---|",
            ]
        )
        for item in discovery["skipped"]:
            reason = str(item["reason"]).replace("|", "\\|")
            lines.append(
                f"| {item['name']} | {item['suite']} | {item['trigger']} | {reason} |"
            )
    coverage = summary.get("coverage")
    if coverage:
        lines.extend(
            [
                "",
                "## Coverage",
                "",
                f"- Declared models: `{coverage['model_count']}`",
                f"- Tasks: `{coverage['task_count']}`",
                f"- Covered: `{coverage['totals']['covered']}`",
                f"- Visible gaps: `{len(coverage['gaps'])}`",
            ]
        )
        if coverage["gaps"]:
            lines.extend(
                ["", "| Model | Task | Status | Reason |", "|---|---|---|---|"]
            )
            for gap in coverage["gaps"]:
                reason = str(gap.get("reason") or "").replace("|", "\\|")
                lines.append(
                    f"| {gap['model']} | {gap['task']} | {gap['status']} | {reason} |"
                )
    manual_review = summary.get("manual_review")
    if manual_review:
        lines.extend(
            [
                "",
                "## Generated media manual review",
                "",
                f"- Verdict: `{manual_review['verdict']}`",
                f"- Artifacts: `{manual_review.get('artifact_count', 0)}`",
                f"- Pending human review: `{manual_review.get('manual_pending_count', 0)}`",
                f"- JSON: `{manual_review['json']}`",
                f"- Markdown: `{manual_review['markdown']}`",
            ]
        )
        if manual_review.get("error"):
            lines.append(f"- Error: `{manual_review['error']}`")
    examples_report = summary.get("examples_report")
    if isinstance(examples_report, dict):
        lines.extend(
            [
                "",
                render_examples_markdown(examples_report, heading_level=2).rstrip(),
            ]
        )
    markdown = "\n".join(lines) + "\n"
    _write_text(root / "summary.md", markdown)
    _write_text(
        root / "summary.html",
        "<html><body><pre>" + html.escape(markdown) + "</pre></body></html>\n",
    )
    aggregate = ET.Element("testsuites", name="omni-flow-pipeline")
    sources = [root / "static/stage/junit.xml"]
    for model in _unique_model_artifacts(summary):
        if model.get("artifact_root"):
            sources.append(Path(model["artifact_root"]) / "junit.xml")
    for source in sources:
        if not source.is_file():
            continue
        parsed = ET.parse(source).getroot()
        if parsed.tag == "testsuites":
            aggregate.extend(list(parsed))
        else:
            aggregate.append(parsed)
    ET.ElementTree(aggregate).write(
        root / "junit.xml", encoding="utf-8", xml_declaration=True
    )
    if isinstance(examples_report, dict):
        print(render_examples_terminal(examples_report), flush=True)
    terminal_summary = {
        "run_id": summary["run_id"],
        "verdict": summary["verdict"],
        "report": str(root / "summary.md"),
    }
    if isinstance(examples_report, dict):
        terminal_summary["examples_summary"] = examples_report.get("artifacts", {}).get(
            "json"
        )
        terminal_summary["examples_counts"] = examples_report.get("counts", {})
    print(json.dumps(terminal_summary, ensure_ascii=False), flush=True)
    return 0 if summary["verdict"] in {"passed", "planned"} else 1


def _persist_failure_snapshot(root: Path, summary: dict[str, Any]) -> None:
    """Persist reproducible failure context without retaining live processes."""
    environment: dict[str, str] = {}
    for name, value in sorted(os.environ.items()):
        if not (
            name.startswith("OMNI_CI_")
            or name.startswith("OMNI_FLOW_")
            or name in {"CUDA_VISIBLE_DEVICES", "PATH"}
        ):
            continue
        if any(marker in name for marker in ("TOKEN", "SECRET", "PASSWORD")):
            environment[name] = "<redacted>"
        else:
            environment[name] = value
    snapshot = {
        "schema_version": "1.0",
        "run_id": summary.get("run_id"),
        "workload_profile": summary.get("workload_profile"),
        "failure": summary.get("failure"),
        "execution_order": [
            {
                "stage": item.get("stage"),
                "deployment_group": item.get("deployment_group"),
                "model": item.get("name"),
                "suite": item.get("suite"),
                "verdict": item.get("summary", {}).get("verdict"),
                "artifact_root": item.get("artifact_root"),
            }
            for item in summary.get("models", [])
        ],
        "stages": summary.get("stages", []),
        "preflight": summary.get("preflight"),
        "environment": environment,
        "artifacts": {
            "checkpoint": str(root / "checkpoint.json"),
            "progress": str(root / "progress.json"),
            "summary": str(root / "summary.json"),
        },
    }
    _atomic_json(root / "failure-snapshot.json", snapshot)


def _finish_initialization_failure(
    root: Path,
    summary: dict[str, Any],
    started: float,
    preserve_existing: bool,
) -> int:
    """Record a refused resume without destroying its authenticated artifacts."""

    if not preserve_existing:
        return _finish(root, summary, started)
    refusal = dict(summary)
    refusal["duration_ms"] = (time.time() - started) * 1000
    refusal["status"] = "refused"
    _atomic_json(root / "resume-failure.json", refusal)
    print(json.dumps(refusal, ensure_ascii=False), file=sys.stderr, flush=True)
    return 1


def repair_finalized_pipeline_reports(run_root: str | Path) -> int:
    """Rebuild duplicated reports from finalized model artifacts, fail closed."""

    root = Path(run_root).resolve(strict=True)
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("command") != "examples":
        raise ValueError("report repair requires an examples pipeline")
    models = summary.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("report repair requires model artifacts")
    stage_verdicts: dict[str, str] = {}
    repaired_by_root: dict[Path, dict[str, Any]] = {}
    for model in models:
        artifact_value = model.get("artifact_root")
        stage = str(model.get("stage") or "")
        if not artifact_value or not stage:
            raise ValueError("pipeline model record has no artifact identity")
        model_root = Path(str(artifact_value)).resolve(strict=True)
        model_root.relative_to(root)
        model_summary = repaired_by_root.get(model_root)
        if model_summary is None:
            model_summary = json.loads(
                (model_root / "summary.json").read_text(encoding="utf-8")
            )
            if model_summary.get("run_id") not in {
                summary.get("run_id"),
                model_root.name,
            }:
                raise ValueError(f"model artifact run identity changed: {stage}")
            if any(model_root.glob("cases/**/metrics/deferred-evaluations.json")):
                synchronize_finalized_cases(model_root, model_summary)
            model_summary = refresh_finalized_model_review(model_root, model_summary)
            repaired_by_root[model_root] = model_summary
        model["summary"] = model_summary
        stage_verdicts[stage] = _model_stage_verdict(model)

    summary["stages"] = [
        {
            **stage,
            "verdict": stage_verdicts.get(str(stage.get("name")), stage.get("verdict")),
        }
        for stage in summary.get("stages", [])
        if stage.get("name")
        not in {"judge-finalize", "manual-review", "examples-summary"}
    ]
    failed = any(value == "failed" for value in stage_verdicts.values())
    planned = any(value == "planned" for value in stage_verdicts.values())
    summary["verdict"] = "failed" if failed else "planned" if planned else "passed"
    summary["failure"] = (
        "one or more finalized model stages failed" if failed else None
    )
    judge_finalize = summary.get("judge_finalize")
    if isinstance(judge_finalize, dict):
        judge_finalize["status"] = summary["verdict"]
        summary["stages"].append(
            {"name": "judge-finalize", "verdict": summary["verdict"]}
        )
    summary.pop("manual_review", None)
    summary.pop("examples_report", None)
    duration_ms = float(summary.get("duration_ms") or 0.0)
    return _finish(root, summary, time.time() - duration_ms / 1000.0)


def recover_deferred_pipeline_reports(
    run_root: str | Path, *, judge_tags: list[str]
) -> int:
    """Recover a damaged pipeline wrapper from immutable candidate artifacts."""

    root = Path(run_root).resolve(strict=True)
    checkpoint = json.loads((root / "checkpoint.json").read_text(encoding="utf-8"))
    summary_path = root / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        # A candidate deployment can finish and write its immutable model
        # summary before the pipeline-level aggregation runs.  If aggregation
        # itself crashes (for example, a long-lived process still has an older
        # manifest schema loaded), retain the expensive candidate instead of
        # forcing every benchmark to run again.  Rebuild only the wrapper from
        # authenticated checkpoint paths and the recorded discovery selection;
        # finalize_deferred_models still validates every judge result below.
        discovery = json.loads((root / "discovery.json").read_text(encoding="utf-8"))
        selected = {
            str(item.get("stage_id")): item
            for item in discovery.get("selected", [])
            if item.get("stage_id")
        }
        models: list[dict[str, Any]] = []
        stages: list[dict[str, Any]] = [
            {"name": "discovery", "verdict": "passed"},
            {"name": "coverage", "verdict": "passed"},
            {"name": "preflight", "verdict": "passed"},
        ]
        loaded_summaries: dict[Path, dict[str, Any]] = {}
        for stage_id, stage_state in sorted(checkpoint.get("stages", {}).items()):
            summary_file = Path(str(stage_state.get("summary") or "")).resolve(
                strict=True
            )
            summary_file.relative_to(root)
            model_root = summary_file.parent
            model_summary = loaded_summaries.get(summary_file)
            if model_summary is None:
                model_summary = json.loads(summary_file.read_text(encoding="utf-8"))
                loaded_summaries[summary_file] = model_summary
            discovered = selected.get(stage_id)
            if discovered is None:
                raise ValueError(
                    f"deferred recovery checkpoint stage is not selected: {stage_id}"
                )
            deployment_group = str(stage_state.get("deployment_group") or "")
            models.append(
                {
                    "artifact_root": str(model_root),
                    "deployment_group": deployment_group,
                    "manifest": discovered.get("manifest"),
                    "name": discovered.get("name"),
                    "stage": stage_id,
                    "suite": discovered.get("suite"),
                    "summary": model_summary,
                }
            )
            stages.append(
                {
                    "deployment_group": deployment_group,
                    "name": stage_id,
                    "verdict": str(stage_state.get("verdict") or "failed"),
                }
            )
        if not models:
            raise ValueError("deferred recovery checkpoint has no completed model stage")
        invocation = checkpoint.get("invocation", {})
        first_model = models[0]["summary"]
        summary = {
            "schema_version": "1.0",
            "run_id": root.name,
            "config": "omni_flow/ci/pipeline.yaml",
            "fingerprint": checkpoint.get("fingerprint"),
            "command": "examples",
            "continue_on_failure": bool(invocation.get("continue_on_failure")),
            "continue_after_group_failure": bool(
                invocation.get("continue_after_group_failure")
            ),
            "workload_profile": invocation.get("workload_profile", "standard"),
            "defer_judges": True,
            "verdict": "planned",
            "stages": stages,
            "models": models,
            "discovery": discovery,
        }
        coverage_path = root / "coverage.json"
        if coverage_path.is_file():
            summary["coverage"] = json.loads(coverage_path.read_text(encoding="utf-8"))
    if summary.get("fingerprint") != checkpoint.get("fingerprint"):
        raise ValueError("pipeline/checkpoint fingerprint identity changed")
    if summary.get("command") != "examples" or summary.get("defer_judges") is not True:
        raise ValueError("deferred recovery requires an examples candidate pipeline")
    models = summary.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("deferred recovery requires model artifacts")
    pending = 0
    failed = False
    loaded_by_root: dict[Path, dict[str, Any]] = {}
    for model in models:
        artifact_value = model.get("artifact_root")
        if not artifact_value:
            raise ValueError("pipeline model record has no artifact root")
        model_root = Path(str(artifact_value)).resolve(strict=True)
        model_root.relative_to(root)
        model_summary = loaded_by_root.get(model_root)
        first_observation = model_summary is None
        if model_summary is None:
            artifact_summary_path = model_root / "summary.json"
            if artifact_summary_path.is_file():
                model_summary = json.loads(
                    artifact_summary_path.read_text(encoding="utf-8")
                )
            else:
                # SIGINT/SIGTERM can stop a deployment after its immutable
                # artifact root is allocated but before the model wrapper has
                # written summary.json.  Recovery may retain that known-red
                # stage, but it must never invent a successful or judgeable
                # result for the missing artifact.
                embedded = model.get("summary")
                if (
                    not isinstance(embedded, dict)
                    or embedded.get("verdict") != "failed"
                    or any(model_root.glob("cases/**/metrics/deferred-evaluations.json"))
                ):
                    raise ValueError(
                        f"deferred recovery model summary is missing: {model_root}"
                    )
                model_summary = dict(embedded)
            loaded_by_root[model_root] = model_summary
        judge_pending = model_summary.get("judge_phase", {}).get("pending") is True
        pending += int(judge_pending and first_observation)
        failed = failed or model_summary.get("verdict") == "failed"
        model["summary"] = model_summary
    if not pending:
        raise ValueError("deferred recovery found no pending model artifact")
    # A sibling stage can fail before another stage's retained media is judged.
    # Keep that real failure red while allowing the pending stage to close.
    summary["verdict"] = "failed" if failed else "planned"
    summary["failure"] = (
        "one or more candidate model stages failed before deferred finalize"
        if failed
        else None
    )
    summary["stages"] = [
        stage
        for stage in summary.get("stages", [])
        if stage.get("name")
        not in {"judge-finalize", "manual-review", "examples-summary"}
    ]
    summary.pop("manual_review", None)
    summary.pop("examples_report", None)
    finalized = finalize_deferred_models(root, summary, judge_tags=judge_tags)
    duration_ms = float(finalized.get("duration_ms") or 0.0)
    return _finish(root, finalized, time.time() - duration_ms / 1000.0)


def _model_stage_verdict(model: dict[str, Any]) -> str:
    model_summary = model.get("summary", {})
    suite_id = str(model.get("suite") or "")
    for suite in model_summary.get("suites", []):
        if str(suite.get("suite_id") or "") == suite_id:
            return str(suite.get("verdict") or "failed")
    return str(model_summary.get("verdict") or "failed")


def _ensure_examples_report(run_root: Path, summary: dict[str, Any]) -> dict[str, Any]:
    """Publish the final artifact-backed examples hand-off and enforce it as a gate."""

    try:
        report = build_examples_report(run_root, summary)
    except Exception as error:
        report = failed_examples_report(summary, error)

    report_stage = {
        "name": "examples-summary",
        "verdict": "passed" if report.get("valid") is True else "failed",
        "benchmarks": report.get("counts", {}).get("benchmark_count", 0),
        "skipped": report.get("counts", {}).get("skipped_stage_count", 0),
        "not_executed": report.get("counts", {}).get("unexecuted_stage_count", 0),
    }
    summary["stages"] = [
        stage
        for stage in summary.get("stages", [])
        if stage.get("name") != "examples-summary"
    ]
    summary["stages"].append(report_stage)
    if report_stage["verdict"] != "passed":
        summary["verdict"] = "failed"
        detail = "examples summary failed closed: " + "; ".join(
            str(error) for error in report.get("errors", ["unknown report error"])
        )
        prior = summary.get("failure")
        summary["failure"] = f"{prior}; {detail}" if prior else detail

    # Persist the verdict after the report gate has had a chance to fail the
    # pipeline.  The standalone JSON and embedded summary therefore agree.
    report["pipeline_verdict"] = summary["verdict"]
    try:
        report = persist_examples_report(run_root, report)
    except Exception as error:
        summary["verdict"] = "failed"
        detail = f"examples summary artifact write failed: {error}"
        prior = summary.get("failure")
        summary["failure"] = f"{prior}; {detail}" if prior else detail
        report = failed_examples_report(summary, error)
        report["pipeline_verdict"] = "failed"
        report_stage["verdict"] = "failed"
        try:
            report = persist_examples_report(run_root, report)
        except Exception as fallback_error:
            report["errors"].append(
                f"failed to persist fail-closed report: {fallback_error}"
            )
    summary["examples_report"] = report
    return report


def _ensure_pipeline_accuracy_consistency(
    repository_root: Path,
    run_root: Path,
    summary: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate cross-deployment accuracy only after all model stages finish.

    A pipeline stage owns one deployment and one suite, so a per-stage runner
    cannot legitimately require outputs from other deployment stages.  Stage
    runners defer bootstrap consistency; this aggregator resolves the exact
    run-owned JSONL artifacts and performs the fail-closed comparison before
    any prepared baseline update can be published.
    """

    existing = summary.get("accuracy_consistency")
    if isinstance(existing, list):
        return existing

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for model in _unique_model_artifacts(summary):
        manifest_path = model.get("manifest")
        if not manifest_path:
            continue
        grouped.setdefault((str(model.get("name")), str(manifest_path)), []).append(
            model
        )

    reports: list[dict[str, Any]] = []
    output_root = run_root / "aggregate" / "accuracy-consistency"
    suite_filter = {
        str(value)
        for value in (
            summary.get("discovery", {}).get("filters", {}).get("suites", [])
            or []
        )
    }
    for (model_name, manifest_path), model_records in grouped.items():
        manifest = load_manifest(_resolve(repository_root, manifest_path))
        for spec in manifest.accuracy_consistency:
            selected: dict[str, dict[str, Any]] = {}
            stage_statuses: list[str] = []
            for model_record in model_records:
                model_summary = model_record.get("summary", {})
                for item in model_summary.get("accuracy_consistency", []):
                    if item.get("id") == spec.id:
                        stage_statuses.append(str(item.get("status")))
                for suite in model_summary.get("suites", []):
                    suite_id = str(suite.get("suite_id"))
                    for run in suite.get("runs", []):
                        reference = f"{suite_id}/{run.get('run_id')}"
                        if reference not in spec.runs:
                            continue
                        if reference in selected:
                            raise ValueError(
                                f"pipeline accuracy consistency {spec.id!r} "
                                f"observed duplicate run {reference!r}"
                            )
                        selected[reference] = model_record

            if not selected:
                continue
            if stage_statuses and all(
                status == "not_required_separate_baselines" for status in stage_statuses
            ):
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "not_required_separate_baselines",
                        "passed": True,
                        "runs": sorted(selected),
                    }
                )
                continue

            required_runs = [
                reference
                for reference in spec.runs
                if not suite_filter or reference.split("/", 1)[0] in suite_filter
            ]
            missing = sorted(set(required_runs) - set(selected))
            if missing:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "failed",
                        "passed": False,
                        "runs": sorted(selected),
                        "missing_runs": missing,
                        "error": (
                            "initial topology baseline requires every equivalent "
                            "accuracy run in one pipeline invocation"
                        ),
                    }
                )
                continue

            # An explicit --suite filter is a deliberate targeted comparison,
            # not a failed attempt to establish the complete topology baseline.
            # Compare every selected equivalent run with the original gate
            # thresholds while leaving unselected topologies out of this run.
            # A single selected topology has nothing to compare and is deferred;
            # a missing run from a selected suite still fails closed above.
            if suite_filter and len(required_runs) < 2:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "not_applicable_partial_selection",
                        "passed": True,
                        "runs": required_runs,
                    }
                )
                continue

            effective_spec = (
                spec.model_copy(update={"runs": required_runs})
                if required_runs != list(spec.runs)
                else spec
            )

            try:
                result_files: dict[str, Path] = {}
                for reference in effective_spec.runs:
                    suite_id, run_id = reference.split("/", 1)
                    artifact_root = Path(
                        str(selected[reference].get("artifact_root") or "")
                    )
                    pattern = (
                        f"cases/{manifest.name}/*/*/{suite_id}/{run_id}/"
                        f"iteration-*/case/{spec.result_path}"
                    )
                    candidates = sorted(artifact_root.glob(pattern))
                    if len(candidates) != 1:
                        raise ValueError(
                            f"accuracy consistency {spec.id!r} expected one "
                            f"artifact for {reference!r}; observed "
                            f"{len(candidates)} under {artifact_root}"
                        )
                    result_files[reference] = candidates[0]
                report = evaluate_accuracy_consistency(effective_spec, result_files)
                report.update(
                    {
                        "model": model_name,
                        "status": "passed" if report["passed"] else "failed",
                        "partial_selection": bool(suite_filter),
                    }
                )
                destination = output_root / f"{model_name}--{spec.id}.json"
                _atomic_json(destination, report)
                report["artifact"] = destination.relative_to(run_root).as_posix()
                reports.append(report)
            except Exception as error:
                reports.append(
                    {
                        "model": model_name,
                        "id": spec.id,
                        "status": "failed",
                        "passed": False,
                        "runs": list(spec.runs),
                        "error": str(error),
                    }
                )

    summary["accuracy_consistency"] = reports
    if reports:
        failed = any(item.get("status") == "failed" for item in reports)
        summary["stages"] = [
            stage
            for stage in summary.get("stages", [])
            if stage.get("name") != "accuracy-consistency"
        ]
        summary["stages"].append(
            {
                "name": "accuracy-consistency",
                "verdict": "failed" if failed else "passed",
                "checks": len(reports),
            }
        )
        if failed:
            prior = summary.get("failure")
            detail = "cross-deployment accuracy consistency gate failed"
            summary["failure"] = f"{prior}; {detail}" if prior else detail
            summary["verdict"] = "failed"
    return reports


def _ensure_pipeline_manual_review(
    run_root: Path, summary: dict[str, Any]
) -> dict[str, Any]:
    """Write one fail-closed, all-example human review checklist.

    Every executed model stage writes its own checklist, including an empty
    checklist for stages without generated media.  Requiring those source
    files prevents an interrupted or partially persisted stage from silently
    disappearing from the final human hand-off.  Planned/preflight-only stages
    have no artifact root and are intentionally excluded.
    """

    existing = summary.get("manual_review")
    if isinstance(existing, dict):
        return existing

    sources: list[Path] = []
    missing: list[str] = []
    output_json = run_root / "manual-review.json"
    output_markdown = run_root / "manual-review.md"
    for model in _unique_model_artifacts(summary):
        artifact_root = model.get("artifact_root")
        if not artifact_root:
            continue
        source = Path(artifact_root) / "manual-review.json"
        if source.is_file():
            sources.append(source)
        else:
            missing.append(str(source))

    merged: dict[str, Any] | None = None
    try:
        merged = merge_manual_reviews(
            sources,
            output_json,
            output_markdown,
        )
        invalid_judge_statuses = sum(
            item.get("judge_status") not in {"passed", "missing"}
            for item in merged.get("artifacts", [])
        )
        categorized_judges = sum(
            int(merged["judge_counts"].get(status, 0))
            for status in ("passed", "failed", "missing")
        )
        if (
            invalid_judge_statuses
            or categorized_judges != int(merged["artifact_count"])
            or (
                int(merged["judge_counts"].get("missing", 0)) > 0
                and not summary.get("defer_judges")
            )
        ):
            raise ValueError(
                "generated media review contains failed, missing, or invalid "
                "blocking judge results: "
                f"counts={merged['judge_counts']} artifacts={merged['artifact_count']}"
            )
        if missing:
            raise ValueError(
                "executed model stages are missing manual-review artifacts: "
                + ", ".join(sorted(missing))
            )
    except Exception as error:
        failure_inventory = merged or {
            "schema_version": "1.0",
            "scope": "all_models",
            "source_review_count": 0,
            "source_reviews": [],
            "artifact_count": 0,
            "warmup_excluded_count": 0,
            "judge_counts": {"passed": 0, "failed": 0, "missing": 0},
            "manual_pending_count": 0,
            "artifacts": [],
        }
        failure_inventory.update(
            {
                "verdict": "failed",
                "errors": [str(error)],
                "expected_source_reviews": sorted(
                    [str(path.resolve()) for path in sources] + missing
                ),
            }
        )
        prior_markdown = ""
        if output_markdown.is_file():
            try:
                prior_markdown = output_markdown.read_text(encoding="utf-8")
            except OSError:
                prior_markdown = ""
        _atomic_json(output_json, failure_inventory)
        _write_text(
            output_markdown,
            "# Generated media manual review (FAILED)\n\n"
            f"- Error: `{error}`\n"
            f"- Recoverable artifacts listed: `{failure_inventory['artifact_count']}`\n\n"
            + prior_markdown,
        )
        report = {
            "verdict": "failed",
            "error": str(error),
            "json": str(output_json),
            "markdown": str(output_markdown),
        }
        report.update(
            {
                "source_review_count": failure_inventory["source_review_count"],
                "artifact_count": failure_inventory["artifact_count"],
                "warmup_excluded_count": failure_inventory["warmup_excluded_count"],
                "judge_counts": failure_inventory["judge_counts"],
                "manual_pending_count": failure_inventory["manual_pending_count"],
            }
        )
        summary["manual_review"] = report
        if not any(stage.get("name") == "manual-review" for stage in summary["stages"]):
            summary["stages"].append(
                {"name": "manual-review", "verdict": "failed", "error": str(error)}
            )
        prior = summary.get("failure")
        message = f"manual review aggregation failed: {error}"
        summary["failure"] = f"{prior}; {message}" if prior else message
        summary["verdict"] = "failed"
        return report

    pending_judges = int(merged["judge_counts"].get("missing", 0))
    report = {
        "verdict": "planned" if pending_judges else "passed",
        "json": str(output_json),
        "markdown": str(output_markdown),
        "source_review_count": merged["source_review_count"],
        "artifact_count": merged["artifact_count"],
        "warmup_excluded_count": merged["warmup_excluded_count"],
        "judge_counts": merged["judge_counts"],
        "manual_pending_count": merged["manual_pending_count"],
    }
    summary["manual_review"] = report
    if not any(stage.get("name") == "manual-review" for stage in summary["stages"]):
        summary["stages"].append(
            {
                "name": "manual-review",
                "verdict": report["verdict"],
                "artifacts": merged["artifact_count"],
                "pending": merged["manual_pending_count"],
            }
        )
    return report


def _pipeline_fingerprint(
    root, path, config, _git_sha, discovered=None, *, lightweight: bool = False
):
    """Identify an invocation without hashing repository source code."""

    inputs = {
        "config": config,
        "config_path": str(Path(path).resolve()),
        "python": sys.executable,
        "identity_mode": "invocation",
        "manifests": sorted({stage["manifest"] for stage in (discovered or [])}),
    }
    for key in ("inventory", "resource_inventory", "asset_manifest"):
        if config.get(key):
            inputs[key] = str(_resolve(root, config[key]))
    # Baseline bytes are data, not code, and must invalidate a stale resume.
    baseline = config.get("baseline", {}).get("root")
    if baseline:
        inputs["baseline"] = _tree_hash(_resolve(root, baseline) / "promoted")
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def _deferred_finalize_resume_fingerprint(
    _root: Path, run_root: Path, config_path: Path, _git_sha: str
) -> str:
    """Authenticate a stopped candidate without replaying its runtime env.

    Deferred requests already bind evaluator identities and retained artifacts.
    The pipeline checkpoint binds the original invocation. Finalization only
    needs to prove that the checkpoint, summary, and config path agree;
    environment-expanded service settings are neither consumed nor restarted.
    """

    checkpoint_path = run_root / "checkpoint.json"
    summary_path = run_root / "summary.json"
    if not checkpoint_path.is_file() or not summary_path.is_file():
        raise ValueError("deferred finalize requires completed checkpoint and summary")
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    original = json.loads(summary_path.read_text(encoding="utf-8"))
    fingerprint = checkpoint.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("deferred finalize checkpoint has no fingerprint")
    if original.get("fingerprint") != fingerprint:
        raise ValueError("deferred finalize summary/checkpoint fingerprint differs")
    try:
        original_config = Path(str(original.get("config", ""))).resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError("deferred finalize original config is unavailable") from error
    if original_config != config_path.resolve(strict=True):
        raise ValueError("deferred finalize config path changed")
    return fingerprint


def _checkpoint(path, fingerprint, resume):
    if not resume or not path.is_file():
        return {"fingerprint": fingerprint, "stages": {}}
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("fingerprint") != fingerprint:
        raise ValueError(
            "resume invocation changed (config/inventory/baseline)"
        )
    return value


def _git_root(path):
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=path,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(result.stdout.strip()).resolve()


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else (root / path).resolve()


def _file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree_hash(path, exclude: set[str] | None = None):
    if not path.is_dir():
        return "missing"
    digest = hashlib.sha256()
    blocked = exclude or set()
    for source in sorted(
        item
        for item in path.rglob("*")
        if item.is_file() and not set(item.relative_to(path).parts) & blocked
    ):
        digest.update(source.relative_to(path).as_posix().encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _invocation(args, selected: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    value = {
        "command": getattr(args, "command", LEGACY_PIPELINE_COMMAND),
        # Model order controls stage execution order and is therefore part of
        # the resumable invocation identity.  The remaining selectors are
        # sets, so canonical ordering keeps equivalent invocations reusable.
        "models": list(args.model or []),
        "suites": sorted(args.suite or []),
        "skip_models": sorted(args.skip_model or []),
        "skip_suites": sorted(args.skip_suite or []),
        "tier": args.tier,
        "deployment_strategies": sorted(args.deployment_strategy or []),
        "baseline_mode": args.baseline_mode,
        "allow_dirty_capture": bool(args.allow_dirty_capture),
        "selected_stage_ids": [stage["stage_id"] for stage in (selected or [])],
        "static_only": bool(args.static_only),
        "dry_run_models": bool(args.dry_run_models),
        "preflight_only": bool(args.preflight_only),
        "continue_on_failure": bool(args.continue_on_failure),
        "continue_after_group_failure": bool(
            getattr(args, "continue_after_group_failure", False)
        ),
        "workload_profile": str(getattr(args, "workload_profile", "standard")),
        "defer_judges": bool(getattr(args, "defer_judges", False)),
        "resource_inventory": getattr(args, "resource_inventory", None),
    }
    value["fingerprint"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return value


def _selected_stages_require_ffmpeg(
    root: Path, selected: list[dict[str, Any]]
) -> bool:
    """Return whether a selected command explicitly invokes the video executable.

    CI media validation and the in-tree request clients decode video through
    imageio/PyAV.  Merely transporting raw video therefore does not imply a
    dependency on a separately installed ``ffmpeg`` command.
    """

    manifests: dict[Path, Any] = {}
    for stage in selected:
        manifest_path = _resolve(root, str(stage["manifest"]))
        manifest = manifests.get(manifest_path)
        if manifest is None:
            manifest = load_manifest(manifest_path)
            manifests[manifest_path] = manifest
        suite = next(
            item for item in manifest.suites if item.id == str(stage["suite"])
        )
        for run in suite.runs:
            if re.search(
                r"(^|[\s/])ffmpeg(?:[\s]|$)", run.command or ""
            ):
                return True
    return False


def _selection_filters(args) -> dict[str, Any]:
    filters = {
        "models": list(args.model or []),
        "suites": sorted(args.suite or []),
        "skip_models": sorted(args.skip_model or []),
        "skip_suites": sorted(args.skip_suite or []),
        "tier": args.tier,
        "deployment_strategies": sorted(args.deployment_strategy or []),
    }
    profile = str(getattr(args, "workload_profile", "standard"))
    if profile != "standard":
        filters["workload_profile"] = profile
    return filters


def _example_baseline_root(root: Path, manifest: str | Path) -> Path:
    """Return the versioned baseline directory owned by one example manifest."""

    manifest_path = _resolve(root, manifest)
    return (manifest_path.parent / "baselines").resolve()


def _finalize_pipeline_baseline_updates(
    summary: dict[str, Any], run_root: Path
) -> dict[str, Any]:
    """Publish baselines and their pipeline artifacts in one rollback domain."""

    decisions: list[str] = []
    for model in _unique_model_artifacts(summary):
        model_summary = model.get("summary", {})
        for update in model_summary.get("baseline_updates", []):
            if update.get("status") in {"prepared", "not_better"}:
                decision = update.get("decision")
                if not decision:
                    raise ValueError(
                        "prepared baseline update is missing its immutable decision"
                    )
                decisions.append(str(decision))
    # A single suite cannot legitimately prepare the same decision twice.
    if len(decisions) != len(set(decisions)):
        raise ValueError("duplicate prepared baseline decision in pipeline summary")
    missing = object()
    model_records: list[tuple[dict[str, Any], Any, Path | None]] = []
    artifact_paths: list[Path] = [run_root / "baseline-updates.json"]
    for model in _unique_model_artifacts(summary):
        model_summary = model.get("summary", {})
        artifact_root = model.get("artifact_root")
        summary_path = Path(artifact_root) / "summary.json" if artifact_root else None
        model_records.append(
            (
                model_summary,
                model_summary.get("baseline_updates", missing),
                summary_path,
            )
        )
        if summary_path is not None:
            artifact_paths.append(summary_path)
    snapshots = _snapshot_artifact_files(artifact_paths)
    written: dict[str, Any] = {}

    def write_artifacts(finalized: list[dict[str, Any]]) -> None:
        finalized_by_decision = {str(item.get("decision")): item for item in finalized}
        all_updates: list[dict[str, Any]] = []
        try:
            for model_summary, _original, summary_path in model_records:
                updates = []
                for update in model_summary.get("baseline_updates", []):
                    decision = update.get("decision")
                    updates.append(finalized_by_decision.get(str(decision), update))
                model_summary["baseline_updates"] = updates
                all_updates.extend(updates)
                if summary_path is not None:
                    _atomic_json(summary_path, model_summary)

            transaction_ids = sorted(
                {
                    str(item["transaction_id"])
                    for item in finalized
                    if item.get("transaction_id")
                }
            )
            result = {
                "schema_version": "1.0",
                "status": "finalized",
                "transaction_ids": transaction_ids,
                "decision_count": len(all_updates),
                "updated_count": sum(
                    item.get("updated") is True for item in all_updates
                ),
                "not_better_count": sum(
                    item.get("status") in {"not_better", "not_applicable"}
                    for item in all_updates
                ),
                "updates": all_updates,
            }
            _atomic_json(run_root / "baseline-updates.json", result)
            written.update(result)
        except Exception as error:
            for model_summary, original, _summary_path in model_records:
                if original is missing:
                    model_summary.pop("baseline_updates", None)
                else:
                    model_summary["baseline_updates"] = original
            try:
                _restore_artifact_files(snapshots)
            except Exception as restore_error:
                raise RuntimeError(
                    "baseline artifact write failed and exact artifact rollback "
                    f"also failed: {restore_error}"
                ) from error
            raise

    finalize_prepared_updates(decisions, artifact_writer=write_artifacts)
    if not written:
        raise RuntimeError("baseline finalizer did not invoke its artifact writer")
    return {
        "update_status": written["status"],
        "transaction_ids": written["transaction_ids"],
        "decision_count": written["decision_count"],
        "updated_count": written["updated_count"],
        "not_better_count": written["not_better_count"],
        "updates": written["updates"],
        "update_report": str(run_root / "baseline-updates.json"),
    }


def _snapshot_artifact_files(paths: list[Path]) -> dict[Path, bytes | None]:
    snapshots: dict[Path, bytes | None] = {}
    for path in paths:
        resolved = path.resolve()
        if resolved in snapshots:
            continue
        if path.is_symlink():
            raise ValueError(f"refusing baseline artifact symlink: {path}")
        snapshots[resolved] = resolved.read_bytes() if resolved.is_file() else None
    return snapshots


def _restore_artifact_files(snapshots: dict[Path, bytes | None]) -> None:
    failures: list[str] = []
    for path, value in reversed(list(snapshots.items())):
        try:
            if value is None:
                path.unlink(missing_ok=True)
            else:
                _atomic_bytes(path, value)
        except Exception as error:
            failures.append(f"{path}: {error}")
    if failures:
        raise RuntimeError("; ".join(failures))


def _commit_completed_baseline_updates(
    root: Path,
    run_root: Path,
    *,
    tests_run_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Commit only source-clean, finalized per-example baseline improvements.

    This is intentionally a commit-only resume action.  It never runs examples,
    never stages an unrelated path, and never pushes.
    """

    summary_path = run_root / "summary.json"
    update_path = run_root / "baseline-updates.json"
    if not summary_path.is_file() or not update_path.is_file():
        raise FileNotFoundError(
            "completed update artifacts are missing; run examples "
            "--update-baselines first"
        )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    update_report = json.loads(update_path.read_text(encoding="utf-8"))
    if summary.get("command") != "examples" or summary.get("verdict") != "passed":
        raise ValueError("baseline commit requires a passed examples run")
    baseline = summary.get("baseline", {})
    if baseline.get("mode") != "update" or baseline.get("update_status") != "finalized":
        raise ValueError("examples run did not finalize update-mode baselines")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != baseline.get("git_sha"):
        raise ValueError("repository HEAD differs from the validated examples run")
    tests_gate = _validate_baseline_commit_tests(root, tests_run_root)

    improved = [
        item for item in update_report.get("updates", []) if item.get("updated") is True
    ]
    expected: dict[str, str] = {}
    for item in improved:
        for relative, expected_hash in _baseline_update_commit_paths(
            root, item
        ).items():
            if relative in expected and expected[relative] != expected_hash:
                raise ValueError(f"conflicting updates target one baseline: {relative}")
            expected[relative] = expected_hash

    changed = _git_changed_paths(root)
    if not expected:
        if changed:
            raise ValueError(
                "no baseline improved, but the worktree changed: "
                + ", ".join(sorted(changed))
            )
        return {
            "schema_version": "1.0",
            "run_id": summary["run_id"],
            "tests_run_id": tests_gate["run_id"],
            "tests_fingerprint": tests_gate["fingerprint"],
            "status": "no_improvement",
            "committed": False,
            "dry_run": dry_run,
            "paths": [],
            "pushed": False,
        }
    unexpected = sorted(set(changed) - set(expected))
    missing = sorted(set(expected) - set(changed))
    if unexpected or missing:
        raise ValueError(
            "worktree differs from finalized baseline allowlist: "
            f"unexpected={unexpected} missing={missing}"
        )
    cached = _git_cached_paths(root)
    if cached:
        raise ValueError(
            "refusing to include an existing staged change: "
            + ", ".join(sorted(cached))
        )
    for relative, expected_hash in sorted(expected.items()):
        path = root / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"baseline is not a regular file: {relative}")
        if _file_hash(path) != expected_hash:
            raise ValueError(
                f"baseline content differs from finalized update: {relative}"
            )
        ignored = subprocess.run(
            ["git", "check-ignore", "--quiet", "--", relative],
            cwd=root,
            check=False,
        )
        if ignored.returncode == 0:
            raise ValueError(f"baseline is ignored instead of versioned: {relative}")
        if ignored.returncode not in {0, 1}:
            raise RuntimeError(f"could not inspect Git ignore state: {relative}")

    paths = sorted(expected)
    if dry_run:
        return {
            "schema_version": "1.0",
            "run_id": summary["run_id"],
            "tests_run_id": tests_gate["run_id"],
            "tests_fingerprint": tests_gate["fingerprint"],
            "status": "would_commit",
            "committed": False,
            "dry_run": True,
            "paths": paths,
            "pushed": False,
        }
    if not _truthy_environment("OMNI_CI_BASELINE_BOT"):
        raise ValueError("baseline commit requires OMNI_CI_BASELINE_BOT=true")
    if not any(
        _truthy_environment(name)
        for name in (
            "OMNI_CI_PROTECTED_BRANCH",
            "CI_COMMIT_REF_PROTECTED",
            "GITHUB_REF_PROTECTED",
        )
    ):
        raise ValueError("baseline commit requires an explicit protected-branch signal")

    subprocess.run(["git", "add", "--", *paths], cwd=root, check=True)
    staged = _git_cached_paths(root)
    if staged != set(paths):
        subprocess.run(
            ["git", "restore", "--staged", "--", *paths], cwd=root, check=False
        )
        raise ValueError(
            "staged baseline set differs from the exact allowlist: "
            f"staged={sorted(staged)} expected={paths}"
        )
    try:
        subprocess.run(
            ["git", "commit", "-m", "ci: update improved example baselines"],
            cwd=root,
            check=True,
        )
    except Exception:
        subprocess.run(
            ["git", "restore", "--staged", "--", *paths], cwd=root, check=False
        )
        raise
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    committed_paths = {
        item
        for item in subprocess.run(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                "--root",
                commit,
            ],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if item
    }
    if committed_paths != set(paths):
        raise RuntimeError(
            "created baseline commit contains paths outside the exact allowlist; "
            "manual repository recovery is required: "
            f"committed={sorted(committed_paths)} expected={paths}"
        )
    return {
        "schema_version": "1.0",
        "run_id": summary["run_id"],
        "tests_run_id": tests_gate["run_id"],
        "tests_fingerprint": tests_gate["fingerprint"],
        "status": "committed",
        "committed": True,
        "commit": commit,
        "dry_run": False,
        "paths": paths,
        "pushed": False,
    }


def _validate_baseline_commit_tests(
    root: Path,
    tests_run_root: Path,
) -> dict[str, Any]:
    """Require a complete full-static run of the exact candidate worktree."""

    tests_run_root = tests_run_root.resolve()
    summary_path = tests_run_root / "summary.json"
    if not summary_path.is_file() or summary_path.is_symlink():
        raise FileNotFoundError(
            f"tests run summary is missing or unsafe: {summary_path}"
        )
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"tests run summary is invalid: {error}") from error
    run_id = tests_run_root.name
    if (
        summary.get("command") != "tests"
        or summary.get("verdict") != "passed"
        or summary.get("run_id") != run_id
    ):
        raise ValueError(
            "baseline commit requires a passed tests artifact with matching run id"
        )
    if summary.get("stages") != [{"name": "static", "verdict": "passed"}]:
        raise ValueError("tests run did not contain exactly one passed static stage")

    static_path = tests_run_root / "static" / "stage" / "summary.json"
    if not _static_artifacts_complete(static_path):
        raise ValueError("tests static summary or per-file artifacts are incomplete")
    static_summary = json.loads(static_path.read_text(encoding="utf-8"))
    selected = static_summary.get("selected_file_count")
    discovered = static_summary.get("discovered_file_count")
    files = static_summary.get("files")
    collection = static_summary.get("collection")
    file_paths = [item.get("path") for item in files] if isinstance(files, list) else []
    if (
        not isinstance(selected, int)
        or isinstance(selected, bool)
        or not isinstance(discovered, int)
        or isinstance(discovered, bool)
        or selected <= 0
        or selected != discovered
    ):
        raise ValueError(
            "tests must select every discovered static file and discover at least one"
        )
    if (
        not isinstance(files, list)
        or len(files) != selected
        or any(item.get("passed") is not True for item in files)
        or any(not isinstance(path, str) or not path for path in file_paths)
        or len(set(file_paths)) != selected
    ):
        raise ValueError("tests static execution file set is incomplete")
    if (
        not isinstance(collection, list)
        or len(collection) != selected
        or any(item.get("passed") is not True for item in collection)
        or {item.get("path") for item in collection} != set(file_paths)
    ):
        raise ValueError("tests static collection file set is incomplete")
    if static_summary.get("excluded_files") != []:
        raise ValueError("tests run used an explicit partial static file selection")
    if summary.get("static") != static_summary:
        raise ValueError("tests pipeline summary does not match its static summary")

    config_value = summary.get("config")
    if not isinstance(config_value, str) or not config_value:
        raise ValueError("tests run does not identify its pipeline config")
    config_path = _resolve(root, config_value)
    if not config_path.is_file() or config_path.is_symlink():
        raise ValueError(f"tests pipeline config is missing or unsafe: {config_path}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    recorded_fingerprint = summary.get("fingerprint")
    current_fingerprint = _pipeline_fingerprint(
        root, config_path, config, None, []
    )
    if (
        not isinstance(recorded_fingerprint, str)
        or recorded_fingerprint != current_fingerprint
    ):
        raise ValueError(
            "tests fingerprint is stale for the current config/baseline"
        )
    return {
        "run_id": run_id,
        "fingerprint": recorded_fingerprint,
        "static_file_count": selected,
        "config": str(config_path),
    }


def _is_versioned_example_baseline(relative: str) -> bool:
    parts = Path(relative).parts
    if (
        len(parts) < 6
        or parts[:2] != ("omni_flow", "examples")
        or parts[3:5] != ("ci", "baselines")
        or not parts[2]
    ):
        return False
    return bool(
        (len(parts) == 6 and parts[5] == "index.json")
        or (
            len(parts) == 8
            and parts[5] == "promoted"
            and parts[6] in {"performance", "accuracy"}
            and parts[7].endswith(".json")
            and parts[7] != ".json"
        )
    )


def _baseline_update_commit_paths(
    root: Path,
    item: dict[str, Any],
) -> dict[str, str]:
    """Validate an update item's two exact versioned path roles."""

    kind = item.get("kind")
    key = item.get("key")
    if kind not in {"performance", "accuracy"}:
        raise ValueError(f"baseline update has unsupported kind: {kind!r}")
    if (
        not isinstance(key, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]+", key)
        or key in {".", ".."}
    ):
        raise ValueError(f"baseline update has unsafe key: {key!r}")

    baseline_root = _canonical_baseline_update_path(
        item.get("baseline_root"), field="baseline_root"
    )
    try:
        relative_root = baseline_root.relative_to(root.resolve())
    except ValueError as error:
        raise ValueError(
            f"baseline_root is outside the repository: {baseline_root}"
        ) from error
    root_parts = relative_root.parts
    if (
        len(root_parts) != 5
        or root_parts[:2] != ("omni_flow", "examples")
        or root_parts[3:] != ("ci", "baselines")
        or not root_parts[2]
    ):
        raise ValueError(
            "baseline_root is not exactly <repo>/omni_flow/examples/"
            f"<example>/ci/baselines: {baseline_root}"
        )

    payload = _canonical_baseline_update_path(item.get("baseline"), field="baseline")
    index = _canonical_baseline_update_path(item.get("index"), field="index")
    expected_payload = baseline_root / "promoted" / str(kind) / f"{key}.json"
    expected_index = baseline_root / "index.json"
    if payload != expected_payload:
        raise ValueError(
            "baseline payload path does not match baseline_root/kind/key: "
            f"{payload} != {expected_payload}"
        )
    if index != expected_index:
        raise ValueError(
            f"baseline index path is not canonical: {index} != {expected_index}"
        )

    result: dict[str, str] = {}
    for path, hash_field in (
        (payload, "baseline_after_sha256"),
        (index, "index_after_sha256"),
    ):
        expected_hash = item.get(hash_field)
        if (
            not isinstance(expected_hash, str)
            or re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) is None
        ):
            raise ValueError(f"baseline update lacks a valid {hash_field}: {path}")
        relative = path.relative_to(root.resolve()).as_posix()
        if not _is_versioned_example_baseline(relative):
            raise ValueError(f"baseline update path is not allowlisted: {relative}")
        result[relative] = expected_hash.lower()
    return result


def _canonical_baseline_update_path(value: Any, *, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"baseline update requires {field}")
    path = Path(value)
    if not path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"baseline update {field} is not an absolute canonical path")
    absolute = path.absolute()
    resolved = path.resolve()
    if absolute != resolved:
        raise ValueError(f"baseline update {field} contains a symlink or alias: {path}")
    return resolved


def _git_changed_paths(root: Path) -> set[str]:
    result = subprocess.run(
        [
            "git",
            "status",
            "--porcelain=v1",
            "-z",
            "--no-renames",
            "--untracked-files=all",
        ],
        cwd=root,
        capture_output=True,
        check=True,
    )
    paths: set[str] = set()
    for entry in result.stdout.split(b"\0"):
        if not entry:
            continue
        if len(entry) < 4 or entry[2:3] != b" ":
            raise ValueError("could not parse Git worktree status")
        paths.add(entry[3:].decode("utf-8", errors="surrogateescape"))
    return paths


def _git_cached_paths(root: Path) -> set[str]:
    result = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "-z", "--no-renames"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    return {
        item.decode("utf-8", errors="surrogateescape")
        for item in result.stdout.split(b"\0")
        if item
    }


def _truthy_environment(name: str) -> bool:
    return os.getenv(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def _group_selected_stages(
    selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collapse suite stages onto their shared model deployment lifecycle."""
    groups: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for stage in selected:
        key = (
            str(stage["manifest"]),
            str(stage["name"]),
            str(stage.get("variant", "default")),
            str(stage.get("execution_mode", "run")),
        )
        group = by_key.get(key)
        if group is None:
            identity = "::".join(key)
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10]
            group = {
                **stage,
                "stage_id": (
                    f"deployment.{stage['name']}.{stage.get('variant', 'default')}."
                    f"{digest}"
                ),
                "artifact_key": f"{stage['name']}-{stage.get('variant', 'default')}-{digest}",
                "suite": stage["suite"],
                "suites": [],
                "members": [],
                # Explicit suite ids are authoritative; the runner permits
                # their smoke/quality/perf levels and triggers to coexist.
                "trigger": None,
            }
            by_key[key] = group
            groups.append(group)
        group["suites"].append(stage["suite"])
        group["members"].append(stage)
    for group in groups:
        if len(group["members"]) == 1:
            member = group["members"][0]
            group["stage_id"] = member["stage_id"]
            group["artifact_key"] = member["artifact_key"]
    return groups


def _quarantine_failed_preflight_groups(
    selected: list[dict[str, Any]], preflight: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Remove whole deployment groups containing a failed selected stage.

    Global preflight failures are intentionally left untouched. The caller
    reruns preflight with the remaining selection, so missing commands,
    inventory errors, or host-wide resource failures still block execution.
    """

    failed_stage_errors = {
        str(report.get("stage_id")): str(report.get("error") or "preflight failed")
        for report in preflight.get("models", [])
        if report.get("selected")
        and report.get("passed") is False
        and report.get("stage_id")
    }
    if not failed_stage_errors:
        return selected, [], []

    failed_stage_ids: set[str] = set()
    group_reports: list[dict[str, Any]] = []
    group_by_member: dict[str, dict[str, Any]] = {}
    for group in _group_selected_stages(selected):
        failed_members = [
            member
            for member in group["members"]
            if member["stage_id"] in failed_stage_errors
        ]
        if not failed_members:
            continue
        member_ids = {member["stage_id"] for member in group["members"]}
        failed_stage_ids.update(member_ids)
        errors = sorted(
            {failed_stage_errors[member["stage_id"]] for member in failed_members}
        )
        group_report = {
            "stage_id": group["stage_id"],
            "model": group["name"],
            "variant": group.get("variant", "default"),
            "suites": list(group["suites"]),
            "failed_suites": [member["suite"] for member in failed_members],
            "errors": errors,
        }
        group_reports.append(group_report)
        group_by_member.update(
            {member_id: group_report for member_id in member_ids}
        )

    remaining = [
        stage for stage in selected if stage["stage_id"] not in failed_stage_ids
    ]
    quarantined = []
    for stage in selected:
        group = group_by_member.get(stage["stage_id"])
        if group is None:
            continue
        quarantined.append(
            {
                **stage,
                "verdict": "skipped",
                "skip_source": "preflight_group_failure",
                "reason": (
                    f"deployment group {group['stage_id']} quarantined after "
                    f"preflight failure: {'; '.join(group['errors'])}"
                ),
            }
        )
    return remaining, quarantined, group_reports


def _unique_model_artifacts(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one model record per shared deployment artifact."""
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for model in summary.get("models", []):
        identity = str(model.get("artifact_root") or model.get("stage") or "")
        if identity in seen:
            continue
        seen.add(identity)
        records.append(model)
    return records


def _video_generation_groups_last(
    root: Path, groups: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Stable-partition expensive generated-video deployments to the tail."""
    manifest_cache: dict[str, Any] = {}

    def generates_video(group: dict[str, Any]) -> bool:
        manifest_path = str(group["manifest"])
        manifest = manifest_cache.get(manifest_path)
        if manifest is None:
            manifest = load_manifest(_resolve(root, manifest_path))
            manifest_cache[manifest_path] = manifest
        selected = set(group["suites"])
        return any(
            "video" in run.output_modalities
            for suite in manifest.suites
            if suite.id in selected
            for run in suite.runs
        )

    ordinary: list[dict[str, Any]] = []
    video: list[dict[str, Any]] = []
    for group in groups:
        (video if generates_video(group) else ordinary).append(group)
    return ordinary + video


def _stage_run_id(pipeline_run_id: str, stage: dict[str, Any]) -> str:
    """Return a unique, human-readable ownership marker for one deployment group."""
    value = f"{pipeline_run_id}.{stage['artifact_key']}"
    return validate_id(value, "stage run_id")


def _source_state(root: Path, *, lightweight: bool = False) -> dict[str, Any]:
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=all"],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("could not inspect worktree state for baseline capture")
    entries = [item for item in result.stdout.split(b"\0") if item]
    return {
        "dirty": bool(entries),
        "entry_count": len(entries),
    }


def _resume_reclaim_local_stages(
    root: Path,
    pipeline_run_root: Path,
    pipeline_run_id: str,
    stages: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reclaim only local resources carrying this resumed run's exact marker."""
    reports: list[dict[str, Any]] = []
    for stage in stages:
        manifest = apply_pipeline_overrides(
            load_manifest(_resolve(root, stage["manifest"])), stage
        )
        deployment = manifest.deployments[stage["variant"]]
        if deployment.strategy != "local":
            reports.append(
                {
                    "stage_id": stage["stage_id"],
                    "status": "not_applicable",
                    "reason": "distributed lifecycle owns its resume cleanup",
                }
            )
            continue
        stage_parent = (
            pipeline_run_root / "models" / stage["name"] / stage["artifact_key"]
        )
        context = RunContext(
            _stage_run_id(pipeline_run_id, stage),
            stage_parent,
            manifest.name,
            stage.get("variant", "default"),
            stage["level"],
        )
        store = ArtifactStore(context)
        process_report = cleanup_runtime(
            manifest.runtime.cleanup_patterns,
            run_id=context.run_id,
            cleanup_shm=False,
            match_all_owned=True,
        )
        redis_report = None
        redis = ManagedRedis(store)
        if redis.marker_path.is_file():
            redis_report = redis.stop()
        shm_report = None
        shm_artifact = store.run_root / "owned_shm.json"
        if shm_artifact.is_file():
            record = json.loads(shm_artifact.read_text(encoding="utf-8"))
            configured_path = Path(str(record.get("path", "")))
            if configured_path.name != f"omni-ci-{context.run_id}":
                raise RuntimeError(
                    f"owned SHM artifact has unexpected path: {configured_path}"
                )
            shm = OwnedSharedMemory(store, parent=configured_path.parent)
            if shm.path.exists() or shm.path.is_symlink():
                shm_report = shm.stop()
        ray_tmp_report = None
        ray_tmp = OwnedRayTempDirectory(store)
        if (
            ray_tmp.artifact_path.is_file()
            or ray_tmp.path.exists()
            or ray_tmp.path.is_symlink()
        ):
            ray_tmp_report = ray_tmp.stop()
        port_release = wait_for_local_ports_released(
            (port for node in deployment.nodes for port in node.service_ports),
            timeout_s=deployment.cleanup_timeout_s,
        )
        reports.append(
            {
                "stage_id": stage["stage_id"],
                "status": "reclaimed" if port_release["passed"] else "cleanup_failed",
                "run_id": context.run_id,
                "processes": process_report,
                "managed_redis": redis_report,
                "owned_shm": shm_report,
                "owned_ray_tmp": ray_tmp_report,
                "port_release": port_release,
            }
        )
    failures = [
        report["port_release"]["error"]
        for report in reports
        if report.get("port_release", {}).get("passed") is False
    ]
    return {
        "schema_version": "1.0",
        "passed": not failures,
        "error": "; ".join(failures) if failures else None,
        "stages": reports,
    }


def _restore_invocation(args, value: dict[str, Any]) -> None:
    args.model = list(value.get("models") or [])
    args.suite = list(value.get("suites") or [])
    args.skip_model = list(value.get("skip_models") or [])
    args.skip_suite = list(value.get("skip_suites") or [])
    args.tier = value.get("tier")
    args.deployment_strategy = list(value.get("deployment_strategies") or [])
    args.baseline_mode = value.get("baseline_mode")
    args.allow_dirty_capture = bool(value.get("allow_dirty_capture"))
    args.static_only = bool(value.get("static_only"))
    args.dry_run_models = bool(value.get("dry_run_models"))
    args.preflight_only = bool(value.get("preflight_only"))
    args.continue_on_failure = bool(value.get("continue_on_failure"))
    args.continue_after_group_failure = bool(
        value.get("continue_after_group_failure")
    )
    args.workload_profile = str(value.get("workload_profile") or "standard")
    args.defer_judges = bool(value.get("defer_judges"))
    args.resource_inventory = value.get("resource_inventory")


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(value)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value, encoding="utf-8")


def _write_pipeline_progress(
    root: Path,
    summary: dict[str, Any],
    *,
    current_stage: str,
    current_index: int | None = None,
    total: int | None = None,
    status: str = "running",
) -> None:
    """Publish a small atomic status snapshot for humans and CI controllers."""

    command = str(summary.get("command") or LEGACY_PIPELINE_COMMAND)
    resume_prefix = "bash omni_flow/ci/run_ci.sh local"
    if command in PIPELINE_COMMANDS:
        resume_prefix += f" {command}"
    progress = {
        "schema_version": "1.0",
        "run_id": summary.get("run_id"),
        "command": command,
        "status": status,
        "current_stage": current_stage,
        "current_index": current_index,
        "total": total,
        "completed_stages": [
            {"name": item.get("name"), "verdict": item.get("verdict")}
            for item in summary.get("stages", [])
        ],
        "resume_command": f"{resume_prefix} --resume {summary.get('run_id')}",
        "updated_at": time.time(),
    }
    examples_report = summary.get("examples_report")
    if isinstance(examples_report, dict):
        counts = dict(examples_report.get("counts", {}))
        progress["examples"] = {
            "status": examples_report.get("status"),
            "valid": examples_report.get("valid"),
            "counts": counts,
            "summary_json": examples_report.get("artifacts", {}).get("json"),
            "summary_markdown": examples_report.get("artifacts", {}).get("markdown"),
        }
        if current_index is None:
            progress["current_index"] = counts.get("attempted_stage_count")
        if total is None:
            progress["total"] = counts.get("selected_stage_count")
    _atomic_json(root / "progress.json", progress)


def _static_artifacts_complete(summary_path: Path) -> bool:
    if not summary_path.is_file():
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    root = summary_path.parent
    aggregate = root / "junit.xml"
    if summary.get("verdict") != "passed" or not aggregate.is_file():
        return False
    try:
        if ET.parse(aggregate).getroot().tag not in {"testsuite", "testsuites"}:
            return False
    except (OSError, ET.ParseError):
        return False
    files = summary.get("files")
    collection = summary.get("collection")
    if (
        not isinstance(files, list)
        or not files
        or not isinstance(collection, list)
        or len(collection) != len(files)
        or {item.get("path") for item in collection}
        != {item.get("path") for item in files}
    ):
        return False
    for item in collection:
        if item.get("passed") is not True or not _static_item_artifacts_complete(
            root, item, ("stdout", "stderr")
        ):
            return False
    for item in files:
        if item.get("passed") is not True:
            return False
        if not _static_item_artifacts_complete(
            root, item, ("junit", "stdout", "stderr")
        ):
            return False
        try:
            if ET.parse(root / item["junit"]).getroot().tag not in {
                "testsuite",
                "testsuites",
            }:
                return False
        except (OSError, ET.ParseError):
            return False
    return True


def _static_item_artifacts_complete(
    root: Path,
    item: dict[str, Any],
    keys: tuple[str, ...],
) -> bool:
    """Verify run-owned static artifacts and their recorded content hashes."""

    hashes = item.get("artifact_sha256")
    if not isinstance(hashes, dict):
        return False
    resolved_root = root.resolve()
    for key in keys:
        relative = item.get(key)
        expected = hashes.get(key)
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or not isinstance(expected, str)
            or re.fullmatch(r"[0-9a-f]{64}", expected) is None
        ):
            return False
        try:
            artifact = (resolved_root / relative).resolve()
            artifact.relative_to(resolved_root)
        except (OSError, ValueError):
            return False
        if (
            not artifact.is_file()
            or artifact.is_symlink()
            or hashlib.sha256(artifact.read_bytes()).hexdigest() != expected
        ):
            return False
    return True


def _model_artifacts_complete(summary_path: Path) -> bool:
    root = summary_path.parent
    required = (
        summary_path,
        root / "plan.json",
        root / "junit.xml",
        root / "summary.md",
    )
    if not all(path.is_file() for path in required):
        return False
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        junit = ET.parse(root / "junit.xml").getroot()
    except (OSError, json.JSONDecodeError, ET.ParseError):
        return False
    if junit.tag not in {"testsuite", "testsuites"}:
        return False
    planned_suites = plan.get("suites")
    if not isinstance(planned_suites, list) or not planned_suites:
        return False
    if summary.get("verdict") == "planned":
        return not summary.get("suites")
    if summary.get("verdict") != "passed" or not (root / "cleanup.json").is_file():
        return False
    summary_suites = summary.get("suites")
    if not isinstance(summary_suites, list) or not summary_suites:
        return False
    by_suite = {item.get("suite_id"): item for item in summary_suites}
    if set(by_suite) != {item.get("id") for item in planned_suites}:
        return False
    total_runs = 0
    for suite_plan in planned_suites:
        suite_id = suite_plan.get("id")
        suite_summary = by_suite.get(suite_id)
        planned_runs = suite_plan.get("runs")
        if (
            not isinstance(suite_summary, dict)
            or suite_summary.get("verdict") != "passed"
            or not isinstance(planned_runs, list)
            or not planned_runs
        ):
            return False
        summarized_runs = {
            item.get("run_instance_id"): item for item in suite_summary.get("runs", [])
        }
        if set(summarized_runs) != {item.get("instance_id") for item in planned_runs}:
            return False
        for run in planned_runs:
            total_runs += 1
            run_summary = summarized_runs.get(run.get("instance_id"))
            if not isinstance(run_summary, dict) or run_summary.get("verdict") not in {
                "passed",
                "flaky",
            }:
                return False
            case_root = (
                root
                / "cases"
                / str(summary.get("model"))
                / str(summary.get("variant"))
                / str(summary.get("level"))
                / str(suite_id)
                / str(run.get("run_id"))
                / f"iteration-{int(run.get('iteration', 0)):03d}"
                / "case"
            )
            case_path = case_root / "case.json"
            assertions_path = case_root / "assertions/assertions.json"
            if not case_path.is_file() or not assertions_path.is_file():
                return False
            try:
                case = json.loads(case_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return False
            if case.get("run_instance_id") != run.get("instance_id") or case.get(
                "verdict"
            ) not in {"passed", "flaky"}:
                return False
            assertions = run.get("assertions") or {}
            if assertions.get("evaluators") and not any(
                case_root.glob("**/metrics/evaluations.json")
            ):
                return False
            if assertions.get("quality") and not any(
                case_root.glob("**/metrics/quality.json")
            ):
                return False
            performance_case_artifact = any(
                case_root.glob("**/metrics/performance.json")
            ) or any(case_root.glob("**/metrics/concurrency.json"))
            if run.get("performance") and not (
                performance_case_artifact
                and (root / "aggregate" / str(suite_id) / "performance.json").is_file()
                and (root / "aggregate" / str(suite_id) / "regression.json").is_file()
            ):
                return False
            if run.get("dataset") and not all(
                (case_root / "progress/dataset" / name).is_file()
                for name in ("checkpoint.json", "progress.json")
            ):
                return False
    tests = junit.get("tests")
    return tests is not None and int(tests) >= total_runs


if __name__ == "__main__":
    raise SystemExit(main())
