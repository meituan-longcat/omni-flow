"""Offline audio preparation/analysis over immutable Rust arrival events."""
import base64
import json
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from omni_flow.utils.client import batch as native_client
from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
from omni_flow.ci.benchmark.native_command import input_cases


def analyze_audio_stream(row):
    from omni_flow.ci.benchmark.openai_multimodal_request import read_audio_stream
    if row.get("error"):
        raise ValueError(row["error"])
    observed = row["start_ns"] / 1e9
    def lines():
        nonlocal observed
        for event in row["events"]:
            observed = event["observed_ns"]/1e9
            data = base64.b64decode(event["data_base64"], validate=True)
            if data != b"[DONE]":
                value = json.loads(data)
                for choice in value.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if isinstance(delta.get("content"), list):
                        text = []
                        for part in delta["content"]:
                            if part.get("type") == "text":
                                text.append(part.get("text") or "")
                            elif part.get("type") == "omni_event" and part.get("name") == "audio":
                                delta["audio"] = part.get("data")
                        delta["content"] = "".join(text)
                data = json.dumps(value).encode()
            yield b"data: " + data + b"\n"
            yield b"\n"
    # This is offline statistical analysis. It samples NO Python clock and
    # performs NO socket IO or model computation.
    return read_audio_stream(lines(), started=row["start_ns"]/1e9, clock=lambda: observed)


def asr_spec(args, audio_url, model):
    """Pure wire conversion shared by direct smoke and performance inputs."""
    from urllib.parse import unquote
    audio = Path(unquote(urlsplit(audio_url).path))
    url = args.url
    if args.stream:
        parsed = urlsplit(url)
        if parsed.path.endswith("/v1/audio/transcriptions"):
            url = urlunsplit(parsed._replace(path=parsed.path.removesuffix("/audio/transcriptions")+"/chat/completions"))
    payload = {"model": model, "language": args.language, "task": "transcribe", "temperature": 0,
        "stream": args.stream, "stream_options": {"include_usage": True},
        "messages": [{"role": "user", "content": [{"type": "audio_url", "audio_url": {
            "url": "data:audio/wav;base64," + base64.b64encode(audio.read_bytes()).decode()}}]}]}
    if not args.stream and args.language and args.language.casefold()=="auto":
        payload.pop("language",None)
    return native_client.http_spec(url, payload, audio=not args.stream,
        audio_fields=("model", "language", "temperature"))


def asr_result(row, *, stream):
    value = native_client.openai_result(row, audio=not stream)
    if stream and (value["output_tokens"] is None or value["output_tokens"] <= 0):
        value.update(ok=False, passed=False, error=value["error"] or "ASR stream requires explicit generated token usage")
    return value


def prepare_asr(options, requests, warmup, *, directory, parser):
    bound, specs, models = {}, {"requests": [], "warmup": []}, {}
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        args = parser(argv)
        if args.requests != 1 or args.concurrency != 1:
            raise ValueError("nested client load must be declared as one native batch")
        audio = Path(args.audio.removeprefix("file://")).resolve(strict=True)
        import soundfile
        metadata = soundfile.info(str(audio))
        duration = metadata.frames / metadata.samplerate
        if duration <= 0:
            raise ValueError("audio input is empty")
        if args.url not in models:
            models[args.url] = args.model or native_client.discover_model(args.url)
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(asr_spec(args, audio.as_uri(), models[args.url]))
        bound[identity] = args, duration
    def evaluate(row, path):
        args, duration = bound[template_row_id(row)]
        value = asr_result(row, stream=args.stream)
        metrics = {key: value[key] for key in ("ttft_ms", "tpot_ms", "e2e_ms", "output_tokens")}
        metrics["rtf"] = value["e2e_ms"]/1000/duration
        result = dict(passed=value["ok"], metrics=metrics, transcript=value["prediction"],
                      audio_duration_s=duration, timing_identity=native_client.TIMING_IDENTITY)
        if args.output:
            output_path = rebase_artifact_path(args.output, directory, row, path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(result, ensure_ascii=False)+"\n")
        return dict(result, ok=value["ok"], error=value["error"])
    return Prepared(specs["requests"], specs["warmup"], evaluate)
