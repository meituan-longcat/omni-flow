"""Send one Cosmos3 graph request without model-framework dependencies."""


import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import argparse
import json
import os
import shutil
import uuid

from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames


from omni_flow.utils.client.sync_http import open_response


def _prompt_file(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8").strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def _reason_messages(prompt: str, media: str | None) -> list[dict]:
    content: list[dict] = []
    if media:
        suffix = Path(media.removeprefix("file://")).suffix.lower()
        media_type = (
            "video_url"
            if suffix in {".mp4", ".mov", ".webm", ".mkv"}
            else "image_url"
        )
        location = media
        if not media.startswith(("file://", "http://", "https://", "data:")):
            path = Path(media).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            location = str(path) if media_type == "video_url" else path.as_uri()
        content.append({"type": media_type, media_type: {"url": location}})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _write_result(
    path: Path,
    *,
    graph: str,
    frames: list[dict],
    output_media: Path | None,
) -> None:
    terminal = next(
        (frame for frame in reversed(frames) if frame.get("kind") == "finish"),
        None,
    )
    if terminal is None:
        raise RuntimeError("Cosmos3 stream ended without a finish frame")
    data = terminal.get("data") or {}
    source_media = data.get("video_response") or data.get("image_response")
    action_response = data.get("action_response")
    if isinstance(action_response, str):
        action_response = json.loads(action_response)
    if action_response is not None and not isinstance(action_response, dict):
        raise RuntimeError("Cosmos3 action response is not a JSON object")
    output_text = str(
        data.get("full_output_text") or data.get("output_text") or ""
    )
    media_bytes = 0
    if output_media is not None:
        if not source_media:
            raise RuntimeError("Cosmos3 response did not contain generated media")
        source = Path(source_media.removeprefix("file://"))
        if not source.is_file():
            raise FileNotFoundError(source)
        output_media.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, output_media)
        media_bytes = output_media.stat().st_size
        if source.name.startswith("omni-flow-response-") and source.resolve() != output_media.resolve():
            source.unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "schema_version": "1.0",
        "passed": True,
        "graph": graph,
        "stream_frames": len(frames),
        "media_bytes": media_bytes,
    }
    if action_response is not None:
        result.update(action_response)
        actions = action_response.get("actions")
        if isinstance(actions, list):
            result["action_values"] = sum(
                len(row) for row in actions if isinstance(row, list)
            )
    if output_text:
        result["output_text"] = output_text
        result["output_characters"] = len(output_text)
    serialized = json.dumps(result, indent=2) + "\n"
    path.write_text(serialized, encoding="utf-8")
    # The shared CI action collector consumes a modality-specific filename.
    # Retain result.json for diagnostics and publish the same checked payload
    # under the stable action A/B and performance contract.
    if graph == "predict_action" and action_response is not None:
        (path.parent / "actions.json").write_text(serialized, encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--url",
        default=os.environ.get(
            "OMNI_CI_SERVICE_ENDPOINT", "http://127.0.0.1:8181/v1/chat/completions"
        ),
    )
    parser.add_argument(
        "--graph",
        default="generate_video",
        choices=("generate_video", "predict_action", "forward_dynamics", "reason"),
    )
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file")
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--negative-prompt-file")
    parser.add_argument(
        "--use-system-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--add-resolution-template",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--add-duration-template",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--mode", default="text_to_video")
    parser.add_argument("--media")
    parser.add_argument("--action", help="JSON [T,D] action chunk")
    parser.add_argument("--domain-name")
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--raw-action-dim", type=int)
    parser.add_argument("--variant", default="edge", choices=("edge", "nano"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--flow-shift", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--output-media", type=Path)
    parser.add_argument("--result-json", type=Path)
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument(
        "--use-karras-sigmas",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    args = parser.parse_args(argv)
    if bool(args.prompt) == bool(args.prompt_file):
        parser.error("provide exactly one of --prompt or --prompt-file")
    return args


def build_envelope(args):
    prompt = _prompt_file(args.prompt_file) if args.prompt_file else args.prompt
    negative_prompt = (
        _prompt_file(args.negative_prompt_file)
        if args.negative_prompt_file
        else args.negative_prompt
    )
    request = {
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "mode": args.mode,
        "model_variant": args.variant,
    }
    for name, value in (
        ("num_inference_steps", args.steps),
        ("num_frames", args.frames),
        ("height", args.height),
        ("width", args.width),
        ("guidance_scale", args.guidance),
        ("flow_shift", args.flow_shift),
        ("seed", args.seed),
        ("fps", args.fps),
        ("use_karras_sigmas", args.use_karras_sigmas),
        ("use_system_prompt", args.use_system_prompt),
        ("add_resolution_template", args.add_resolution_template),
        ("add_duration_template", args.add_duration_template),
        ("raw_action_dim", args.raw_action_dim),
    ):
        if value is not None:
            request[name] = value
    if args.media:
        request["condition_media"] = args.media
    if args.action:
        request["action"] = json.loads(args.action)
        request["action_chunk_size"] = len(request["action"])
    if args.domain_name:
        request["domain_name"] = args.domain_name
    if args.domain_id is not None:
        request["domain_id"] = args.domain_id
    if args.graph == "reason":
        request = {
            "messages": _reason_messages(prompt, args.media),
            "sampling_params": {
                "max_new_tokens": args.max_new_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
                "ignore_eos": args.ignore_eos,
            },
            "input_extra_infos": {},
        }
    envelope = {
            "name": args.graph,
            "meta": {"session_id": uuid.uuid4().hex},
            "input_params": {"input_request": request},
            "timeout": args.timeout,
        }
    return envelope


def prepare_native(options, requests, warmup, *, directory):
    """Prepare the existing CLI payloads; the shared Rust client performs IO."""
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
    from omni_flow.ci.benchmark.native_command import input_cases
    bound, specs = {}, {"requests": [], "warmup": []}
    models = {}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parse_args(argv)
        envelope = build_envelope(args)
        if args.url not in models:
            models[args.url] = native_client.discover_model(args.url)
        payload = graph_envelope_to_chat(envelope, args.url, model=models[args.url])
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(native_client.http_spec(args.url, payload))
        bound[identity] = args
    def evaluate(row, path):
        args = bound[template_row_id(row)]
        frames = native_client.native_frames(row, path)
        for frame in frames:
            if frame.get("kind") == "error":
                raise ValueError(f"Cosmos3 graph failed: {frame.get('data')}")
        if args.graph == "reason" and not str(frames[-1].get("data", {}).get("full_output_text", "")).strip():
            raise ValueError("reasoning response contains no generated text")
        result_path = rebase_artifact_path(args.result_json, directory, row, path) or (path / "result.json")
        output_media = rebase_artifact_path(args.output_media, directory, row, path)
        _write_result(result_path, graph=args.graph, frames=frames, output_media=output_media)
        if not (path / "prompt.txt").exists():
            prompt = _prompt_file(args.prompt_file) if args.prompt_file else args.prompt
            (path / "prompt.txt").write_text(prompt + "\n")
        result = json.loads(result_path.read_text())
        return dict(result, ok=result["passed"], error="")
    return Prepared(specs["requests"], specs["warmup"], evaluate)


def main():
    args = parse_args()
    envelope = build_envelope(args)
    req = (args.url, graph_envelope_to_chat(envelope, args.url))
    frames = []
    with open_response(*req, timeout=args.timeout) as response:
        for line in iter_native_frames(response):
            text = line.decode().rstrip()
            if not text:
                continue
            print(text)
            frame = json.loads(text)
            if frame.get("kind") == "error":
                raise RuntimeError(f"Cosmos3 request failed: {frame.get('data')}")
            frames.append(frame)
    if args.output_media is not None or args.result_json is not None:
        result_path = args.result_json or args.output_media.with_suffix(".json")
        _write_result(
            result_path,
            graph=args.graph,
            frames=frames,
            output_media=args.output_media,
        )


if __name__ == "__main__":
    main()
