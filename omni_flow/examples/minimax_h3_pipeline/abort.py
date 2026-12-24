#!/usr/bin/env python3
"""Cancel one active MiniMax-H3 graph session through OmniFlow control."""

from __future__ import annotations


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json

from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat


from omni_flow.utils.client.sync_http import open_response


def build_abort_payload(session_id: str) -> dict[str, object]:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be non-empty")
    return {
        "name": "interrupt_or_abort",
        "meta": {"session_id": session_id.strip()},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument("--session-id", required=True)
    parser.add_argument(
        "--require-match",
        action="store_true",
        help="fail when the session has no active graph call",
    )
    args = parser.parse_args()
    request = (args.url, graph_envelope_to_chat(build_abort_payload(args.session_id), args.url))
    with open_response(*request, timeout=60, framing="json") as response:
        value = json.loads(response.read())
    if not isinstance(value, dict) or value.get("ok") is not True:
        raise RuntimeError(f"abort control failed: {value!r}")
    cancelled = value.get("cancelled")
    if not isinstance(cancelled, list):
        raise RuntimeError("abort response has no cancelled graph-call list")
    print(json.dumps(value, sort_keys=True))
    return int(args.require_match and not cancelled)


if __name__ == "__main__":
    raise SystemExit(main())
