#!/usr/bin/env python3
"""Dispatch one checked-in Cosmos3 generation/reason/action/dynamics C4 row."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[5]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from omni_flow.ci.benchmark.catalog_command import retain_conditioning_input


class CosmosTaskCatalogError(ValueError):
    """The workload catalog cannot define a safe, complete C4 batch."""


def load_cases(path: Path, model_root: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or len(cases) != 4:
        raise CosmosTaskCatalogError("Cosmos3 workload must contain exactly four cases")
    normalized = []
    identities: set[str] = set()
    prompts: set[str] = set()
    for raw in cases:
        if not isinstance(raw, dict):
            raise CosmosTaskCatalogError("Cosmos3 cases must be JSON objects")
        case_id = str(raw.get("id", "")).strip()
        prompt = str(raw.get("prompt", "")).strip()
        if not case_id or case_id in identities or not prompt or prompt in prompts:
            raise CosmosTaskCatalogError("case IDs and prompts must be non-empty and distinct")
        item = dict(raw)
        media = item.get("media")
        if media is not None:
            selected = (model_root / str(media)).resolve(strict=True)
            selected.relative_to(model_root.resolve())
            if not selected.is_file() or selected.is_symlink():
                raise CosmosTaskCatalogError(f"unsafe model asset: {selected}")
            item["media"] = selected
        vector = item.get("action_vector")
        action_file = item.get("action_file")
        if vector is not None and action_file is not None:
            raise CosmosTaskCatalogError(
                "forward cases cannot define both action_vector and action_file"
            )
        if vector is not None:
            if not isinstance(vector, list) or not vector:
                raise CosmosTaskCatalogError(
                    "forward action vectors must be non-empty lists"
                )
            normalized_vector = [float(value) for value in vector]
            if len(normalized_vector) > 64 or not all(
                math.isfinite(value) for value in normalized_vector
            ):
                raise CosmosTaskCatalogError(
                    "forward action vectors must be finite and at most 64-D"
                )
            item["action_vector"] = normalized_vector
        if action_file is not None:
            selected = (model_root / str(action_file)).resolve(strict=True)
            selected.relative_to(model_root.resolve())
            if not selected.is_file() or selected.is_symlink():
                raise CosmosTaskCatalogError(f"unsafe action asset: {selected}")
            action_payload = json.loads(selected.read_text(encoding="utf-8"))
            chunk_index = int(item.get("action_chunk_index", 0))
            if isinstance(action_payload, dict):
                metadata = action_payload
                chunks = metadata.get("action_chunks")
                if not isinstance(chunks, list) or not 0 <= chunk_index < len(chunks):
                    raise CosmosTaskCatalogError(
                        f"invalid action_chunk_index={chunk_index} for {selected}"
                    )
                action_payload = chunks[chunk_index]
                for source_name, target_name in (
                    ("domain_name", "domain_name"),
                    ("fps", "fps"),
                    ("image_size", "height"),
                    ("image_size", "width"),
                ):
                    value = metadata.get(source_name)
                    if target_name not in item and value is not None:
                        item[target_name] = value
            if (
                not isinstance(action_payload, list)
                or not action_payload
                or not all(isinstance(row, list) and row for row in action_payload)
            ):
                raise CosmosTaskCatalogError(
                    f"forward action asset must contain non-empty [T,D] chunks: {selected}"
                )
            dimensions = {len(row) for row in action_payload}
            if len(dimensions) != 1 or next(iter(dimensions)) > 64:
                raise CosmosTaskCatalogError(
                    f"forward action asset has an invalid action dimension: {selected}"
                )
            normalized_action = [
                [float(value) for value in row] for row in action_payload
            ]
            if not all(
                math.isfinite(value)
                for row in normalized_action
                for value in row
            ):
                raise CosmosTaskCatalogError(
                    f"forward action asset contains non-finite values: {selected}"
                )
            item["action"] = normalized_action
            item.setdefault("raw_action_dim", next(iter(dimensions)))
            item.setdefault("frames", len(normalized_action) + 1)
            if not str(item.get("domain_name") or "").strip():
                raise CosmosTaskCatalogError(
                    f"forward action asset does not define a domain: {selected}"
                )
        item["id"] = case_id
        item["prompt"] = prompt
        normalized.append(item)
        identities.add(case_id)
        prompts.add(prompt)
    return normalized


def build_command(
    args: argparse.Namespace,
    case: dict[str, object],
    request_dir: Path,
    request_id: int | None = None,
) -> list[str]:
    resolved_request_id = (
        int(os.environ["OMNI_STRESS_REQUEST_ID"])
        if request_id is None
        else int(request_id)
    )
    case_id = str(case["id"])
    prompt = str(case["prompt"])
    request_dir.mkdir(parents=True, exist_ok=True)
    (request_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (request_dir / "task.txt").write_text(case_id + "\n", encoding="utf-8")
    command = [
        os.environ.get("OMNI_CI_PYTHON", "python3"),
        str(args.request_client),
        "--variant", args.variant,
        "--prompt", prompt,
        "--result-json", str(request_dir / "result.json"),
    ]
    media = case.get("media")
    if media is not None:
        media = retain_conditioning_input(media, request_dir)
        command.extend(["--media", str(media)])
        (request_dir / "media.txt").write_text(str(media) + "\n", encoding="utf-8")
    if args.workload == "generation":
        command.extend([
            "--graph", "generate_video", "--mode", str(case["mode"]),
            "--steps", str(args.steps), "--frames", str(args.frames),
            "--height", str(args.height), "--width", str(args.width),
            "--fps", "24", "--seed", str(args.seed_offset + resolved_request_id),
            "--output-media", str(request_dir / "generated.mp4"),
        ])
    elif args.workload == "action":
        mode = str(case["mode"])
        if args.variant == "nano" and bool(case.get("edge_only")):
            mode = "policy"
        command.extend([
            "--graph", "predict_action", "--mode", mode,
            "--domain-name", "agibotworld", "--raw-action-dim", "14",
            "--steps", str(args.steps), "--frames", "17",
        ])
    elif args.workload == "forward":
        if "action" in case:
            action = [list(row) for row in case["action"]]
        else:
            action = [list(case["action_vector"]) for _ in range(args.action_horizon)]
        frames = int(case.get("frames", args.frames))
        if frames not in (len(action), len(action) + 1):
            raise CosmosTaskCatalogError(
                "forward num_frames must equal action length or action length + 1"
            )
        command.extend([
            "--graph", "forward_dynamics", "--mode", "forward_dynamics",
            "--domain-name", str(case.get("domain_name", "agibotworld")),
            "--raw-action-dim", str(case.get("raw_action_dim", len(action[0]))),
            "--action", json.dumps(action, separators=(",", ":")),
            "--steps", str(case.get("steps", args.steps)), "--frames", str(frames),
            "--height", str(case.get("height", args.height)),
            "--width", str(case.get("width", args.width)),
            "--fps", str(case.get("fps", 24)),
            "--seed", str(args.seed_offset + resolved_request_id),
            "--output-media", str(request_dir / "generated.mp4"),
        ])
    elif args.workload == "reason":
        command.extend([
            "--graph", "reason", "--max-new-tokens", str(args.max_new_tokens),
        ])
    else:  # pragma: no cover - argparse constrains this
        raise CosmosTaskCatalogError(args.workload)
    return command


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--variant", choices=("edge", "nano"), required=True)
    parser.add_argument("--workload", choices=("generation", "action", "forward", "reason"), required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--action-horizon", type=int, default=16)
    parser.add_argument("--seed-offset", type=int, default=100)
    parser.add_argument(
        "--request-client", type=Path,
        default=Path("omni_flow/examples/cosmos3/request.py"),
    )
    return parser.parse_args(argv)


def prepare_argv(argv, index, directory):
    """Only indexed input construction; do not execute the returned command."""
    args = parse_args(argv[2:])
    cases = load_cases(args.cases, args.model_root)
    if index >= len(cases):
        raise ValueError("request index exceeds the declared heterogeneous catalog")
    return build_command(args, cases[index], directory, request_id=index)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if min(args.steps, args.frames, args.height, args.width, args.max_new_tokens, args.action_horizon) <= 0:
        raise SystemExit("numeric workload arguments must be positive")
    request_id = int(os.environ["OMNI_STRESS_REQUEST_ID"])
    cases = load_cases(args.cases.resolve(strict=True), args.model_root.resolve(strict=True))
    if request_id < 0 or request_id >= len(cases):
        raise SystemExit(f"request ID {request_id} is outside C4")
    request_dir = Path(os.environ["OMNI_STRESS_REQUEST_DIR"]).resolve()
    command = build_command(args, cases[request_id], request_dir)
    os.execvp(command[0], command)
    return 127  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
