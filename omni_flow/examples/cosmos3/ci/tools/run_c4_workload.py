#!/usr/bin/env python3
"""Run and validate one real Cosmos3 heterogeneous C4 workload."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

# CI invokes this file by path, so Python otherwise places only this ``tools``
# directory on sys.path. Pin imports to the owning checkout, never a sibling
# installation or third-party model repository.
REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from omni_flow.ci.comparisons.action import capture as capture_actions
from omni_flow.ci.comparisons.action import compare as compare_actions
from omni_flow.ci.heterogeneous_batch import validate_report


CATALOGS = {
    "generation": "diffusion_v2_generation_cases.json",
    "action": "diffusion_v2_action_cases.json",
    "reason": "diffusion_v2_reasoner_cases.json",
}
VARIANT_CATALOGS = {
    ("edge", "forward"): "diffusion_v2_forward_cases.json",
    ("nano", "forward"): "diffusion_v2_nano_forward_cases.json",
}
ARTIFACTS = {
    "generation": "generated.mp4",
    "action": "result.json",
    "forward": "generated.mp4",
    "reason": "result.json",
}
METRICS = {
    "generation": "generated_media_bytes=media_bytes",
    "action": "action_values=action_values",
    "forward": "generated_media_bytes=media_bytes",
    "reason": "output_characters=output_characters",
}


def run_workload(args: argparse.Namespace) -> dict[str, object]:
    tools_dir = Path(__file__).resolve().parent
    cases_dir = tools_dir.parent / "cases"
    repository_root = REPOSITORY_ROOT
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report = output_dir / (
        "stress.json" if args.mode == "accuracy" else "performance.json"
    )
    driver = tools_dir / "heterogeneous_task_command.py"
    command = [
        sys.executable,
        str(repository_root / "omni_flow/ci/benchmark/command_stress.py"),
        "--requests", str(args.requests), "--concurrency", str(args.concurrency),
        "--warmup", str(args.warmup if args.warmup is not None else (0 if args.mode == "accuracy" else 1)),
        "--command-timeout-s", str(args.command_timeout_s),
        "--output", str(report), "--protocol", "ndjson", "--require-stdout",
        "--require-file", "{request_dir}/result.json",
        "--require-file", "{request_dir}/prompt.txt",
        "--require-file", "{request_dir}/task.txt",
        "--metrics-file", "{request_dir}/result.json",
        "--metric", METRICS[args.workload],
    ]
    if args.min_duration_s is not None:
        command.extend(["--min-duration-s", str(args.min_duration_s)])
    if args.workload in {"generation", "forward"}:
        command.extend(["--require-file", "{request_dir}/generated.mp4"])
    command.extend(["--prepare", "omni_flow.examples.cosmos3.request:prepare_native", "--prepare-options",
                    json.dumps({"argument_adapter": "omni_flow.examples.cosmos3.ci.tools.heterogeneous_task_command:prepare_argv"})])
    catalog_name = VARIANT_CATALOGS.get(
        (args.variant, args.workload), CATALOGS.get(args.workload)
    )
    if catalog_name is None:
        raise ValueError(
            f"no C4 catalog for variant={args.variant!r} workload={args.workload!r}"
        )
    command.extend(
        [
            "--", sys.executable, str(driver),
            "--cases", str(cases_dir / catalog_name),
            "--model-root", str(args.model_root.resolve(strict=True)),
            "--variant", args.variant,
            "--workload", args.workload,
            "--steps", str(args.steps),
            "--frames", str(args.frames),
            "--height", str(args.height),
            "--width", str(args.width),
            "--max-new-tokens", str(args.max_new_tokens),
            "--action-horizon", str(args.action_horizon),
            "--seed-offset", str(args.seed_offset),
        ]
    )
    subprocess.run(command, cwd=repository_root, check=True)
    isolation = validate_report(
        report,
        expected_requests=args.requests,
        expected_concurrency=args.concurrency,
        identity_file="task.txt",
        artifact_files=[ARTIFACTS[args.workload]],
    )
    (output_dir / "batch-isolation.json").write_text(
        json.dumps(isolation, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    result: dict[str, object] = {
        "schema_version": "1.0",
        "passed": True,
        "variant": args.variant,
        "workload": args.workload,
        "mode": args.mode,
        "report": str(report),
        "batch_isolation": str(output_dir / "batch-isolation.json"),
    }
    if args.workload == "action" and args.mode == "accuracy":
        if args.action_baseline is None:
            raise ValueError("action accuracy requires --action-baseline")
        baseline_mode = os.environ.get("OMNI_CI_ACTION_BASELINE_MODE", "compare")
        if baseline_mode == "capture":
            action = capture_actions(
                report, args.action_baseline, candidate_file="actions.json"
            )
        elif baseline_mode == "compare":
            action = compare_actions(
                report, args.action_baseline,
                minimum_cosine=args.minimum_cosine,
                maximum_mae=args.maximum_mae,
                candidate_file="actions.json",
            )
        else:
            raise ValueError(f"unsupported action baseline mode: {baseline_mode!r}")
        (output_dir / "action-ab.json").write_text(
            json.dumps(action, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result["action_ab"] = action
        result["passed"] = bool(action["passed"])
    print(json.dumps(result, sort_keys=True))
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("edge", "nano"), required=True)
    parser.add_argument(
        "--workload", choices=("generation", "action", "forward", "reason"),
        required=True,
    )
    parser.add_argument("--mode", choices=("accuracy", "performance"), required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--action-baseline", type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--seed-offset", type=int, default=100)
    parser.add_argument("--command-timeout-s", type=int, default=7200)
    parser.add_argument("--requests", type=int, default=4)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--min-duration-s", type=float, default=None)
    parser.add_argument("--minimum-cosine", type=float, default=0.999)
    parser.add_argument("--maximum-mae", type=float, default=0.01)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.requests != 4 or args.concurrency != 4:
        raise SystemExit("protected Cosmos3 workloads require N4/C4")
    result = run_workload(args)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
