#!/usr/bin/env python3
"""Create a Cosmos generated-video baseline bundle with semantic file names."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def materialize(
    *,
    run_root: Path,
    output_root: Path,
    expected_profile: str,
    status: str,
    comparison_eligible: bool,
    suite_runs: tuple[str, ...],
    video_selections: tuple[str, ...],
    expected_videos: int | None,
) -> dict[str, object]:
    repository_root = Path.cwd().resolve()
    run_root = run_root.resolve(strict=True)
    summary_path = run_root / "summary.json"
    examples_path = run_root / "examples-summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    profile = summary.get("workload_profile")
    if profile != expected_profile:
        raise ValueError(f"expected {expected_profile!r} run, found {profile!r}")
    counts = examples.get("counts", {})
    if examples.get("errors") or examples.get("unexecuted_benchmarks"):
        raise ValueError("source run contains errors or unexecuted benchmarks")
    if int(counts.get("unexecuted_benchmark_count", -1)) != 0:
        raise ValueError("source run is incomplete")

    benchmarks = [
        item
        for item in examples.get("executed_benchmarks", [])
        if item.get("model") == "cosmos3"
    ]
    if not benchmarks or any(item.get("verdict") != "passed" for item in benchmarks):
        raise ValueError("all Cosmos source benchmarks must pass before bundling media")
    if comparison_eligible and examples.get("pipeline_verdict") != "passed":
        raise ValueError("comparison-eligible media requires a finalized passing pipeline")
    if suite_runs:
        selected = set(suite_runs)
        benchmarks = [
            item
            for item in benchmarks
            if f"{item.get('suite')}/{item.get('run_id')}" in selected
        ]
        found = {f"{item.get('suite')}/{item.get('run_id')}" for item in benchmarks}
        if found != selected:
            raise ValueError(f"missing requested suite/run entries: {sorted(selected - found)}")
    selected_videos: set[tuple[str, int]] = set()
    for value in video_selections:
        workload, separator, sequence_text = value.rpartition(":")
        if not separator or not sequence_text.isdigit() or "/" not in workload:
            raise ValueError(f"invalid video selection {value!r}; use <suite>/<run>:<sequence>")
        selected_videos.add((workload, int(sequence_text)))
    found_videos: set[tuple[str, int]] = set()

    destination = output_root.resolve()
    if destination.exists():
        raise FileExistsError(f"refusing to replace existing bundle: {destination}")
    temporary = destination.with_name(f".{destination.name}.tmp.{os.getpid()}")
    files_root = temporary / "files"
    files_root.mkdir(parents=True)
    records: list[dict[str, object]] = []
    try:
        for benchmark in benchmarks:
            artifact = benchmark.get("artifact")
            if not isinstance(artifact, str) or not artifact:
                raise ValueError("benchmark is missing its case artifact")
            case_path = (run_root / artifact).resolve(strict=True)
            if not case_path.is_relative_to(run_root):
                raise ValueError("case artifact escapes the source run")
            videos = sorted((case_path.parent / "outputs" / "video").glob("*.mp4"))
            for sequence, source in enumerate(videos):
                workload = f"{benchmark.get('suite')}/{benchmark.get('run_id')}"
                if selected_videos and (workload, sequence) not in selected_videos:
                    continue
                found_videos.add((workload, sequence))
                filename = (
                    f"{int(benchmark.get('execution_order') or 0):03d}-"
                    f"{benchmark.get('suite')}-{benchmark.get('run_id')}-"
                    f"{sequence:03d}.mp4"
                )
                target = files_root / filename
                shutil.copyfile(source, target)
                records.append(
                    {
                        "benchmark_order": benchmark.get("execution_order"),
                        "stage_id": benchmark.get("stage_id"),
                        "suite": benchmark.get("suite"),
                        "run_id": benchmark.get("run_id"),
                        "sequence": sequence,
                        "path": f"files/{filename}",
                        "size_bytes": source.stat().st_size,
                        "source": source.relative_to(repository_root).as_posix(),
                    }
                )
        if not records:
            raise ValueError("source run contains no canonical generated videos")
        if selected_videos != found_videos:
            missing = sorted(selected_videos - found_videos)
            raise ValueError(f"missing requested video entries: {missing}")
        if expected_videos is not None and len(records) != expected_videos:
            raise ValueError(
                f"expected {expected_videos} generated videos, found {len(records)}"
            )
        payload: dict[str, object] = {
            "schema_version": "1.0",
            "kind": "cosmos3_generated_video_baseline",
            "status": status,
            "comparison_eligible": comparison_eligible,
            "model": "cosmos3",
            "model_revision": summary.get("runtime", {}).get("model_revision")
            or "9eff1178c4e6dcbed1e27c8113109a6cd6d3706e",
            "workload_profile": profile,
            "run_id": examples.get("run_id"),
            "pipeline_verdict": examples.get("pipeline_verdict"),
            "benchmark_count": len(benchmarks),
            "video_count": len(records),
            "videos": records,
        }
        (temporary / "manifest.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(temporary, destination)
        return payload
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--profile", choices=("release", "quick"), required=True)
    parser.add_argument("--status", required=True)
    parser.add_argument("--comparison-eligible", action="store_true")
    parser.add_argument(
        "--suite-run",
        action="append",
        default=[],
        help="retain only this exact <suite>/<run-id> (repeatable)",
    )
    parser.add_argument(
        "--video",
        action="append",
        default=[],
        help="retain one exact <suite>/<run-id>:<sequence> (repeatable)",
    )
    parser.add_argument("--expected-videos", type=int)
    args = parser.parse_args()
    payload = materialize(
        run_root=args.run_root,
        output_root=args.output_root,
        expected_profile=args.profile,
        status=args.status,
        comparison_eligible=args.comparison_eligible,
        suite_runs=tuple(args.suite_run),
        video_selections=tuple(args.video),
        expected_videos=args.expected_videos,
    )
    print(json.dumps({"output": str(args.output_root), "videos": payload["video_count"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
