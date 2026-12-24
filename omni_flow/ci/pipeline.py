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

from .artifacts import ArtifactStore, find_case_artifacts
from .comparisons.consistency import evaluate_accuracy_consistency
from .baseline import current_git_sha, finalize_prepared_updates
from .deferred_finalize import (
    _has_model_wide_failure,
    finalize_deferred_models,
    refresh_finalized_model_review,
    synchronize_finalized_cases,
    synchronize_deferred_judge_outcome,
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
from omni_flow.utils.redis_management.owned import ManagedRedis
from .managed_judges import configure_judge_environment, run_managed_judges
from .owned_ray_tmp import OwnedRayTempDirectory
from .owned_shm import OwnedSharedMemory
from .preflight import run_preflight
from .resources import load_resource_inventory
from .runner import SuiteRunner, load_inventory
from .workload_profile import CI_WORKLOAD_PROFILES, apply_workload_profile


PIPELINE_COMMANDS = ("examples", "tests")
LEGACY_PIPELINE_COMMAND = "pipeline"


class _WorkloadProfileAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace.workload_profile_explicit = True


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
        workload_profile="release",
        workload_profile_explicit=False,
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
            choices=CI_WORKLOAD_PROFILES,
            default="release",
            action=_WorkloadProfileAction,
            help="release (default) uses the full acceptance workload",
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
    explicit_defer_judges = bool(args.defer_judges)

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
    managed_judges = config.get("managed_judges", {})
    managed_judges_enabled = bool(
        command == "examples"
        and managed_judges.get("enabled", False)
        and not args.finalize_deferred_judges
    )
    if command == "examples" and managed_judges.get("services"):
        configure_judge_environment(managed_judges)
    if managed_judges_enabled:
        # Candidate latency must never include judge model startup or inference.
        # Retain all judge inputs, release candidate deployments, then judge in
        # one batch after the model loop.
        args.defer_judges = True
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
        "workload_profile": str(getattr(args, "workload_profile", "release")),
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
                lightweight=True,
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
                explicit_defer_judges,
                getattr(args, "workload_profile_explicit", False),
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
    profile_preflight = config.setdefault("preflight", {})
    # CI assumes immutable mounted datasets during one run. Validate revisions,
    # receipts, paths and byte sizes without streaming multi-gigabyte payloads
    # through SHA-256 on every invocation.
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
    if _selected_stages_require_ffmpeg(root, selected):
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
        # Comparing with an existing baseline neither captures nor promotes
        # source state. Avoid a full untracked-file walk on large worktrees.
        source_state = (
            _source_state(root) if baseline_mode in {"capture", "update"} else None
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
            "protected_master_eligible": (
                source_state is not None and not source_state["dirty"]
            ),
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
            require_model_revision=baseline_mode in {"capture", "update"},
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
                    require_model_revision=baseline_mode in {"capture", "update"},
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
                    stage
                    and (
                        stage.get("verdict") == "passed"
                        or (
                            args.defer_judges
                            and stage.get("verdict") == "planned"
                        )
                    )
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
                    "verdict": _model_stage_verdict(
                        {"suite": member["suite"], "summary": model_summary}
                    ),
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
        if managed_judges_enabled and any(
            find_case_artifacts(run_root, "metrics/deferred-evaluations.json")
        ):
            try:
                print(
                    "[pipeline][judges] starting managed deferred ASR/VL phase",
                    flush=True,
                )
                managed_report = run_managed_judges(
                    root=root,
                    run_root=run_root,
                    config=managed_judges,
                )
                _atomic_json(run_root / "managed-judges.json", managed_report)
                summary = finalize_deferred_models(
                    run_root, summary, judge_tags=managed_report["tags"]
                )
                _ensure_pipeline_manual_review(run_root, summary)
                _ensure_examples_report(run_root, summary)
                summary["stages"].append(
                    {"name": "managed-judges", "verdict": "passed"}
                )
            except Exception as error:
                summary["stages"].append(
                    {"name": "managed-judges", "verdict": "failed"}
                )
                summary["failure"] = f"managed judge phase failed: {error}"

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


from .pipeline_recovery import (
    _ensure_examples_report,
    _ensure_pipeline_accuracy_consistency,
    _ensure_pipeline_manual_review,
    _model_stage_verdict,
    recover_deferred_pipeline_reports,
    repair_finalized_pipeline_reports,
)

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
        "workload_profile": str(getattr(args, "workload_profile", "release")),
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
    filters["workload_profile"] = str(getattr(args, "workload_profile", "release"))
    return filters


from .baseline_commit import (
    _baseline_update_commit_paths,
    _canonical_baseline_update_path,
    _commit_completed_baseline_updates,
    _example_baseline_root,
    _finalize_pipeline_baseline_updates,
    _git_cached_paths,
    _git_changed_paths,
    _is_versioned_example_baseline,
    _restore_artifact_files,
    _snapshot_artifact_files,
    _truthy_environment,
    _validate_baseline_commit_tests,
)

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


def _source_state(root: Path) -> dict[str, Any]:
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
    args.workload_profile = str(value.get("workload_profile") or "release")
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
    resume_prefix = "bash omni_flow/ci/run_ci.sh"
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
                find_case_artifacts(case_root, "metrics/evaluations.json")
            ):
                return False
            if assertions.get("quality") and not any(
                find_case_artifacts(case_root, "metrics/quality.json")
            ):
                return False
            performance_case_artifact = any(
                find_case_artifacts(case_root, "metrics/performance.json")
            ) or any(find_case_artifacts(case_root, "metrics/concurrency.json"))
            if run.get("performance") and not (
                performance_case_artifact
                and (root / "aggregate" / str(suite_id) / "performance.json").is_file()
                and (root / "aggregate" / str(suite_id) / "regression.json").is_file()
            ):
                return False
            # Dataset checkpoints are transient resume aids for an interrupted
            # benchmark. A finalized passing case is authenticated by its case,
            # assertion/evaluation, aggregate, summary, and JUnit artifacts
            # above; runners are not required to retain intermediate progress
            # files after successful completion.
    tests = junit.get("tests")
    return tests is not None and int(tests) >= total_runs


if __name__ == "__main__":
    raise SystemExit(main())
