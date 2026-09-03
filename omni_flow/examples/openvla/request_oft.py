#!/usr/bin/env python3
"""Send one LIBERO OpenVLA-OFT action-chunk request."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import uuid

try:
    from omni_flow.compute_flow.llm.vla.client import post_action_request
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.llm.vla.client import (  # type: ignore[no-redef]
        post_action_request,
    )


def _uri(value: str) -> str:
    if value.startswith(("file://", "http://", "https://", "data:")):
        return value
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.as_uri()


def _write_result(path: Path, responses: list[dict]) -> None:
    actions = [
        action
        for response in responses
        for action in response.get("actions", [])
    ]
    action_dim = len(actions[0]) if actions else 0
    canonical_actions = json.dumps(actions, separators=(",", ":"), allow_nan=False)
    models = {str(response.get("model") or "").strip() for response in responses}
    models.discard("")
    if actions and len(models) != 1:
        raise ValueError("OpenVLA-OFT result chunks must declare one consistent model")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "passed": bool(actions),
                "response_chunks": len(responses),
                "action_horizon": len(actions),
                "action_dim": action_dim,
                "action_values": len(actions) * action_dim,
                "action_sha256": hashlib.sha256(
                    canonical_actions.encode("utf-8")
                ).hexdigest(),
                "actions": actions,
                "model": next(iter(models), "openvla-oft"),
                "normalized": False,
                "metadata": {
                    "response_chunks": [
                        response.get("metadata") or {} for response in responses
                    ]
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", required=True)
    parser.add_argument("--state", nargs=8, type=float, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--unnorm-key", default="libero_goal_no_noops")
    parser.add_argument("--session-id")
    parser.add_argument("--url", default="http://127.0.0.1:8182/request")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args()
    if len(args.image) != 2:
        parser.error("LIBERO OpenVLA-OFT requires exactly two --image arguments")
    payload = {
        "name": "predict_action",
        "meta": {"session_id": args.session_id or f"openvla-oft-{uuid.uuid4().hex}"},
        "timeout": args.timeout,
        "input_params": {
            "input_request": {
                "model": "openvla-oft",
                "unnorm_key": args.unnorm_key,
                "observation": {
                    "state": args.state,
                    "task": args.task,
                    "images": {
                        "camera1": _uri(args.image[0]),
                        "wrist": _uri(args.image[1]),
                    },
                },
            }
        },
    }
    responses = post_action_request(
        args.url,
        payload,
        timeout=args.timeout + 30,
    )
    for action_response in responses:
        print(json.dumps(action_response, indent=2))
    if args.result_json is not None:
        _write_result(args.result_json, responses)


if __name__ == "__main__":
    main()
