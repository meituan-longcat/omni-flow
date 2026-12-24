"""Small client for the Omni Flow MiniCPM-o graph NDJSON endpoint."""

from __future__ import annotations


import argparse
import base64
import json
import mimetypes
import os
import sys
import uuid
import wave
from pathlib import Path

try:
    from omni_flow.compute_flow.entry.stream_protocol import (
        StreamProtocolError,
        parse_frame,
    )
    from omni_flow.ci.benchmark.prompt_catalog import (
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )
except ModuleNotFoundError:
    repository_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repository_root))
    from omni_flow.compute_flow.entry.stream_protocol import (  # type: ignore[no-redef]
        StreamProtocolError,
        parse_frame,
    )
    from omni_flow.ci.benchmark.prompt_catalog import (  # type: ignore[no-redef]
        select_prompt,
        select_reference,
        write_prompt_record,
        write_reference_record,
    )


from omni_flow.utils.client.sync_http import open_response


def data_url(path: str) -> str:
    file = Path(path).expanduser().resolve(strict=True)
    mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
    return f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode()}"


from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames


def parse_args(argv: list[str] | None = None, *, request_id=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8183/v1/chat/completions")
    parser.add_argument("--text", default="请描述你看到和听到的内容。")
    parser.add_argument("--text-catalog")
    parser.add_argument("--reference-catalog")
    parser.add_argument("--image")
    parser.add_argument("--video")
    parser.add_argument("--audio")
    parser.add_argument("--reference-audio")
    parser.add_argument("--output-audio", help="Write streamed decoder PCM to WAV")
    parser.add_argument(
        "--result-json",
        help="Atomically write client-observed text/audio metrics",
    )
    parser.add_argument(
        "--min-audio-duration-s",
        type=float,
        default=0.0,
        help="fail if requested decoder audio is shorter than this duration",
    )
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument(
        "--require-text",
        action="store_true",
        help="exit non-zero if a successful stream contains no generated text",
    )
    parser.add_argument("--session-id")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--played-step",
        type=int,
        help="Last session-global playback_step completely played by the client",
    )
    args = parser.parse_args(argv)
    if args.text_catalog:
        if args.text != "请描述你看到和听到的内容。":
            parser.error("--text and --text-catalog cannot be used together")
        try:
            args.text = select_prompt(args.text_catalog, request_id=request_id)
        except ValueError as error:
            parser.error(str(error))
    if args.reference_catalog:
        if not args.text_catalog:
            parser.error("--reference-catalog requires --text-catalog")
        try:
            args.reference = select_reference(args.reference_catalog, request_id=request_id)
        except ValueError as error:
            parser.error(str(error))
    else:
        args.reference = None
    return args


def _write_result(path: str | None, value: dict) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)


def build_request(args: argparse.Namespace) -> dict:
    """Build the graph request without contacting the service."""

    messages = []
    if args.reference_audio:
        messages.append(
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "模仿输入音频中的声音特征。"},
                    {
                        "type": "audio_url",
                        "audio_url": {"url": data_url(args.reference_audio)},
                    },
                    {
                        "type": "text",
                        "text": (
                            "你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。"
                            "请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。"
                        ),
                    },
                ],
            }
        )
    content = []
    if args.image:
        content.append({"type": "image_url", "image_url": {"url": data_url(args.image)}})
    if args.video:
        content.append({"type": "video_url", "video_url": {"url": data_url(args.video)}})
    if args.audio:
        content.append({"type": "audio_url", "audio_url": {"url": data_url(args.audio)}})
    content.append({"type": "text", "text": args.text})
    messages.append({"role": "user", "content": content})
    body: dict = {
        "name": "send_request",
        "meta": {
            "session_id": args.session_id or f"minicpmo-{uuid.uuid4().hex}"
        },
        "input_params": {
            "input_request": {
                "model": "MiniCPM-o-4_5",
                "messages": messages,
                "modalities": ["text"] if args.text_only else ["text", "audio"],
                "sampling_params": {
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": 0.0,
                },
            }
        },
    }
    if args.played_step is not None:
        body["input_params"]["input_request"]["played_step"] = args.played_step
    return body


def prepare_native(options, requests, warmup, *, directory):
    from omni_flow.utils.client import batch as native_client
    from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
    from omni_flow.ci.benchmark.native_command import input_cases
    bound, specs = {}, {"requests": [], "warmup": []}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parse_args(argv, request_id=identity.rsplit("-", 1)[1])
        if args.min_audio_duration_s < 0:
            raise ValueError("minimum audio duration must be nonnegative")
        body = build_request(args)
        payload = graph_envelope_to_chat(body, args.url, model=body["input_params"]["input_request"]["model"])
        spec = native_client.http_spec(args.url, payload)
        if not args.text_only:
            spec["output_json_pointers"].append("/choices/0/delta/audio/data")
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(spec)
        bound[identity] = args
    def evaluate(row, path):
        base_args = bound[template_row_id(row)]
        if template_row_id(row) != row["id"]:
            row_args = argparse.Namespace(**vars(base_args))
            if base_args.output_audio:
                row_args.output_audio = str(rebase_artifact_path(base_args.output_audio, directory, row, path))
            if base_args.result_json:
                row_args.result_json = str(rebase_artifact_path(base_args.result_json, directory, row, path))
            return evaluate_response(row, path, row_args)
        return evaluate_response(row, path, base_args)
    return Prepared(specs["requests"], specs["warmup"], evaluate)


def evaluate_response(row, path, args):
    from omni_flow.ci.benchmark.audio_native import analyze_audio_stream
    value = analyze_audio_stream(row)
    text = value["text"]
    if args.require_text and not text.strip():
        raise ValueError("response completed without generated text")
    audio = None
    if args.output_audio:
        if not value["pcm"] or not value["format"]:
            raise ValueError("response completed without decoder audio")
        _, rate, channels, bits = value["format"]
        frames = len(value["pcm"]) // (channels*(bits//8))
        duration = frames/rate
        if duration < args.min_audio_duration_s:
            raise ValueError("decoder audio is shorter than the required duration")
        target = Path(args.output_audio)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with wave.open(str(temporary), "wb") as output:
            output.setparams((channels, bits//8, rate, 0, "NONE", "not compressed"))
            output.writeframes(value["pcm"])
        os.replace(temporary, target)
        audio = dict(audio_file=str(target), sample_rate=rate, channels=channels,
                     pcm_bytes=len(value["pcm"]), frames=frames, duration_s=duration)
        if args.text_catalog:
            write_prompt_record(target, args.text)
        if args.reference:
            write_reference_record(target, args.reference)
    report = dict(schema_version="1.0", passed=True, text=text, text_length_chars=len(text),
                  e2e_ms=(row["drained_ns"]-row["start_ns"])/1e6, audio=audio,
                  audio_timing=dict(value["timing"], clock="CLOCK_MONOTONIC/client-host/ns"))
    _write_result(args.result_json, report)
    return dict(report, ok=True, error="")

def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.min_audio_duration_s < 0:
        raise SystemExit("--min-audio-duration-s must be non-negative")
    body = build_request(args)
    model = body["input_params"]["input_request"]["model"]
    payload = graph_envelope_to_chat(body, args.url, model=model)
    with open_response(args.url, payload, timeout=3600) as response:
        events = []
        for raw in iter_native_frames(response):
            event = parse_frame(raw, line_number=len(events)+1)
            events.append(event)
            print(json.dumps(event, ensure_ascii=False), flush=True)
        try:
            result = evaluate_response(response.row, Path(args.result_json or ".").parent, args)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if result["audio"]:
        print(json.dumps({"client_output": result["audio"]}, ensure_ascii=False), file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
