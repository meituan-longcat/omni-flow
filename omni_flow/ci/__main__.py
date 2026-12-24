"""Command-line entry point for the platform-independent CI harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .context import RunContext
from .manifest import load_manifest
from .resources import load_resource_inventory
from .runner import SuiteRunner, load_inventory
from .workload_profile import CI_WORKLOAD_PROFILES, apply_workload_profile


def main(argv: list[str] | None = None) -> int:
    normalized = list(sys.argv[1:] if argv is None else argv)
    if normalized and normalized[0] in ("examples", "tests"):
        # Keep the manifest-level runner available for focused debugging while
        # making the two one-click workflows available from the package root.
        from .pipeline import main as pipeline_main

        return pipeline_main(normalized)

    parser = argparse.ArgumentParser(prog="python3 -m omni_flow.ci")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--level", required=True)
    parser.add_argument(
        "--trigger", choices=("pr", "merge", "nightly", "weekly", "release")
    )
    parser.add_argument("--variant", default="default")
    parser.add_argument("--suite", action="append", dest="suites")
    parser.add_argument("--workload-profile", choices=CI_WORKLOAD_PROFILES, default="release")
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument("--inventory")
    parser.add_argument("--resource-inventory")
    parser.add_argument("--baseline-root")
    parser.add_argument("--record-baselines", action="store_true")
    parser.add_argument(
        "--defer-judges",
        action="store_true",
        help=(
            "retain candidate outputs and mark blocking ASR/VL evaluation pending "
            "instead of requiring a live judge"
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(normalized)

    if args.record_baselines and not args.baseline_root:
        parser.error("--record-baselines requires --baseline-root")

    manifest = apply_workload_profile(
        load_manifest(args.manifest), args.workload_profile, suite_ids=args.suites,
    )
    context = RunContext.from_environment(
        model=manifest.name, variant=args.variant, level=args.level
    )
    if "OMNI_CI_ARTIFACT_ROOT" not in __import__("os").environ:
        context = RunContext(
            context.run_id,
            Path(args.artifact_root),
            context.model,
            context.variant,
            context.level,
            context.attempt,
        )
    summary = SuiteRunner(
        manifest,
        context,
        inventory=load_inventory(args.inventory),
        resource_inventory=(
            load_resource_inventory(args.resource_inventory)
            if args.resource_inventory
            else None
        ),
        baseline_root=args.baseline_root,
        record_baselines=args.record_baselines,
        defer_model_judges=args.defer_judges,
        workload_profile=args.workload_profile,
    ).run(args.level, trigger=args.trigger, dry_run=args.dry_run, suite_ids=args.suites)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["verdict"] in ("passed", "planned") else 1


if __name__ == "__main__":
    raise SystemExit(main())
