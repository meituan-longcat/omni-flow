#!/usr/bin/env python3
"""Dispatch one request-indexed Hunyuan T2I/TI2I case without a shell shim."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


class HeterogeneousGenerationError(ValueError):
    """The checked-in workload or stress identity is invalid."""


ALLOWED_CASES = {
    "t2i": 0,
    "ti2i": 1,
    "ti2i_fridge": 2,
    "ti2i_pets": 3,
}


def load_cases(path: Path, example_root: Path) -> list[dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or len(cases) != 4:
        raise HeterogeneousGenerationError("Hunyuan heterogeneous C4 requires four cases")
    ids: set[str] = set()
    prompts: set[str] = set()
    normalized = []
    for raw in cases:
        if not isinstance(raw, dict):
            raise HeterogeneousGenerationError("every Hunyuan case must be an object")
        case_id = str(raw.get("id", "")).strip()
        prompt = str(raw.get("prompt", "")).strip()
        request_case = str(raw.get("request_case", "")).strip()
        images = raw.get("images")
        if not case_id or case_id in ids or not prompt or prompt in prompts:
            raise HeterogeneousGenerationError("case IDs and prompts must be non-empty and distinct")
        if request_case not in ALLOWED_CASES or not isinstance(images, list):
            raise HeterogeneousGenerationError(f"unsupported request case: {request_case!r}")
        if len(images) != ALLOWED_CASES[request_case]:
            raise HeterogeneousGenerationError(
                f"{request_case} requires {ALLOWED_CASES[request_case]} conditioning images"
            )
        resolved_images = []
        for relative in images:
            candidate = (example_root / str(relative)).resolve(strict=True)
            candidate.relative_to(example_root.resolve())
            if not candidate.is_file() or candidate.is_symlink():
                raise HeterogeneousGenerationError(f"unsafe conditioning image: {candidate}")
            resolved_images.append(candidate)
        seed = int(raw.get("seed", -1))
        if seed < 0:
            raise HeterogeneousGenerationError("case seed must be non-negative")
        ids.add(case_id)
        prompts.add(prompt)
        normalized.append(
            {
                "id": case_id,
                "prompt": prompt,
                "request_case": request_case,
                "images": resolved_images,
                "seed": seed,
            }
        )
    if {str(case["request_case"]) for case in normalized} != set(ALLOWED_CASES):
        raise HeterogeneousGenerationError("C4 must contain T2I plus one-, two-, and three-image TI2I")
    return normalized


def build_environment(
    case: dict[str, object], *, request_dir: Path, steps: int, height: int,
    width: int, session_prefix: str, request_timeout_s: int = 1800,
) -> dict[str, str]:
    request_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(case["prompt"])
    case_id = str(case["id"])
    (request_dir / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
    (request_dir / "task.txt").write_text(case_id + "\n", encoding="utf-8")
    images = list(case["images"])
    environment = dict(os.environ)
    environment.update(
        {
            "PROMPT": prompt,
            "SEED": str(case["seed"]),
            "STEPS": str(steps),
            "H": str(height),
            "W": str(width),
            "SESSION_ID": f"{session_prefix}-{case_id}",
            "OUTPUT_MEDIA": str(request_dir / "generated.png"),
            "RESULT_JSON": str(request_dir / "result.json"),
            "REQUEST_TIMEOUT_S": str(request_timeout_s),
        }
    )
    if len(images) == 1:
        environment["IMG_PATH"] = str(images[0])
    else:
        for index, image in enumerate(images, start=1):
            environment[f"IMG_PATH_{index}"] = str(image)
    return environment


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--session-prefix", required=True)
    parser.add_argument("--request-timeout-s", type=int, default=1800)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if min(args.steps, args.height, args.width, args.request_timeout_s) <= 0:
        raise SystemExit("steps, height, width and request timeout must be positive")
    example_root = Path(__file__).resolve().parents[2]
    request_id = int(os.environ["OMNI_STRESS_REQUEST_ID"])
    request_dir = Path(os.environ["OMNI_STRESS_REQUEST_DIR"]).resolve()
    cases = load_cases(args.cases.resolve(strict=True), example_root)
    if request_id < 0 or request_id >= len(cases):
        raise SystemExit(f"request ID {request_id} is outside C4")
    case = cases[request_id]
    environment = build_environment(
        case,
        request_dir=request_dir,
        steps=args.steps,
        height=args.height,
        width=args.width,
        session_prefix=args.session_prefix,
        request_timeout_s=args.request_timeout_s,
    )
    request_script = example_root / "e2e/request.sh"
    os.execvpe(
        "bash",
        ["bash", str(request_script), str(case["request_case"])],
        environment,
    )
    return 127  # pragma: no cover


if __name__ == "__main__":
    raise SystemExit(main())
