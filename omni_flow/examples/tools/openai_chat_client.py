"""OpenAI Chat fixture CLI over the shared Rust transport."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import json
import os

# CLI compatibility for existing example scripts; protocol ownership is shared.
from omni_flow.utils.client.openai import (
    discover_model, graph_envelope_to_chat, iter_native_frames,
    validate_openai_sse_stdout,
)


def main() -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Send an internal example fixture over OpenAI Chat")
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--input-file")
    parser.add_argument("--export-plan", default=os.environ.get("OMNI_FLOW_EXPORT_REQUEST"))
    args = parser.parse_args()
    if args.input_file:
        with open(args.input_file, encoding="utf-8") as source:
            envelope = json.load(source)
    else:
        envelope = json.load(sys.stdin)
    if args.export_plan:
        from omni_flow.utils.client.batch import discover_model
        model = os.environ.get("OMNI_FLOW_EXPORT_MODEL") or discover_model(args.url)
        value = dict(export_contract="wire-request-v1", url=args.url,
                     payload=graph_envelope_to_chat(envelope, args.url, model=model), framing="sse",
                     output_json_pointers=["/choices/0/delta/content", "/choices/0/delta/reasoning_content"])
        Path(args.export_plan).write_text(json.dumps(value, ensure_ascii=False)+"\n")
        return 0
    from omni_flow.utils.client.sync_http import open_response
    payload = graph_envelope_to_chat(envelope, args.url)
    with open_response(args.url, payload, timeout=args.timeout, framing="chunks") as response:
        for frame in response:
            sys.stdout.buffer.write(frame)
            sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
