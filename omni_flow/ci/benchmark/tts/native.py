"""Speech request preparation and WAV evaluation, with no Python network IO."""
from __future__ import annotations

from omni_flow.ci.benchmark.native_report import command_report
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import wave
from argparse import Namespace
from omni_flow.utils.client import batch as native_client


def valid_utf8(value):
    if isinstance(value, str):
        return "".join("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in value)
    if isinstance(value, list):
        return [valid_utf8(v) for v in value]
    if isinstance(value, dict):
        return {k: valid_utf8(v) for k, v in value.items()}
    return value


def payload_config(path: Path) -> dict:
    config = json.loads(path.read_text())
    values = dict(config["payload_defaults"])
    # All options are request payload semantics, rather than transport/algorithm
    # selectors. Any speech endpoint can declare the same contract.
    optional = {"seed": int, "initial_codec_chunk_frames": int}
    for key in set(values) | set(optional):
        env = "OMNI_FLOW_TTS_" + key.upper()
        if env in os.environ:
            default = values.get(key)
            convert = type(default) if default is not None else optional[key]
            values[key] = convert(os.environ[env])
    return values


def prepare_cli(options, requests, warmup, *, directory):
    from omni_flow.ci.benchmark.native_benchmark import Prepared, rebase_artifact_path, template_row_id
    from omni_flow.ci.benchmark.native_command import input_cases
    values = payload_config(Path(options["request_config"]))
    stream = os.environ.get("OMNI_FLOW_TTS_STREAM", "0").lower() in ("1", "true", "yes", "on")
    if stream and os.environ.get("OMNI_FLOW_TTS_STREAM_FORMAT", "audio").lower() != "audio":
        raise ValueError("streaming WAV output requires stream_format=audio")
    url = "http://{}:{}/v1/audio/speech".format(os.environ.get("OMNI_FLOW_TTS_HOST", "127.0.0.1"), os.environ.get("OMNI_FLOW_TTS_PORT", "8182"))
    catalog = os.environ.get("OMNI_FLOW_TTS_TEXT_CATALOG")
    manifest = os.environ.get("OMNI_FLOW_TTS_SAMPLE_MANIFEST")
    samples = None
    if manifest:
        samples = valid_utf8(json.loads(Path(manifest).read_text()).get("samples"))
        if not isinstance(samples, list) or not samples:
            raise ValueError("speech sample manifest is empty")
    texts = [line for line in Path(catalog).read_text().splitlines() if line.strip()] if catalog and samples is None else []
    if catalog and samples is None and not texts:
        raise ValueError("speech text catalog is empty")
    bound, specs = {}, {"requests": [], "warmup": []}
    args = Namespace(streaming=stream, model_revision=os.environ.get("OMNI_FLOW_TTS_MODEL_REVISION", "unconfigured"))
    for identity, path, argv in input_cases(options, requests, warmup, directory):
        if len(argv) != 3:
            raise ValueError("speech input description requires text, output WAV, and metrics JSON")
        index = int(identity.rsplit("-", 1)[1])
        text = texts[index % len(texts)] if texts else argv[0]
        sample = samples[index % len(samples)] if samples is not None else {"text": text, "reference": text, "sample_id": f"{'warmup' if identity.startswith('warmup-') else 'request'}-{index:06d}"}
        text = str(sample["text"])
        payload = dict(values, input=text, stream=stream, response_format="pcm" if stream else "wav", stream_format="audio")
        spec = dict(url=url, body=json.dumps(payload, ensure_ascii=True).encode(), headers={"content-type": "application/json"},
                    framing="chunks" if stream else "binary", terminal=None)
        specs["warmup" if identity.startswith("warmup-") else "requests"].append(spec)
        bound[identity] = sample, Path(argv[1]), Path(argv[2])
    def evaluate(row, path):
        sample, audio, metrics = bound[template_row_id(row)]
        audio = rebase_artifact_path(audio, directory, row, path)
        metrics = rebase_artifact_path(metrics, directory, row, path)
        phase = "warmup" if row["id"].startswith("warmup-") else "measured"
        value = evaluate_speech(row, sample, phase, 0, args=args, artifacts=directory)
        if value["ok"] and audio != path / "audio.wav":
            (path / "audio.wav").rename(audio)
        result = dict(passed=value["ok"], metrics={k:v for k,v in value.items() if k not in ("ok", "error")},
                      audio={"path": str(audio)}, error=value["error"])
        metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_text(json.dumps(result)+"\n")
        return dict(result, ok=value["ok"])
    return Prepared(specs["requests"], specs["warmup"], evaluate)


def evaluate_speech(row, sample, phase, index, *, args, artifacts):
    index = int(row["id"].rsplit("-", 1)[1])
    path = artifacts / f"{phase}-{index:06d}"
    path.mkdir(parents=True, exist_ok=True)
    metrics = {}
    error = row.get("error")
    try:
        parts = [base64.b64decode(event["data_base64"], validate=True) for event in row["events"]]
        data = b"".join(parts)
        if not data:
            raise ValueError("speech response contained no audio")
        headers = row["response_headers"]
        if args.streaming:
            if headers.get("content-type", "").split(";", 1)[0].lower() != "audio/pcm":
                raise ValueError("streaming speech requires audio/pcm")
            rate = int(headers.get("x-sample-rate", os.environ.get("OMNI_FLOW_TTS_SAMPLE_RATE", "24000")))
            channels = int(headers.get("x-channels", os.environ.get("OMNI_FLOW_TTS_CHANNELS", "1")))
            bits = int(headers.get("x-bit-depth", str(int(os.environ.get("OMNI_FLOW_TTS_SAMPLE_WIDTH_BYTES", "2"))*8)))
            if min(rate, channels, bits) <= 0 or bits % 8 or len(data) % (channels*(bits//8)):
                raise ValueError("invalid or truncated PCM format")
            with wave.open(str(path / "audio.wav"), "wb") as output:
                output.setparams((channels, bits//8, rate, 0, "NONE", "not compressed"))
                output.writeframes(data)
            duration = len(data)/(rate*channels*(bits//8))
        else:
            with wave.open(io.BytesIO(data), "rb") as source:
                rate, channels, width, frames = source.getframerate(), source.getnchannels(), source.getsampwidth(), source.getnframes()
                if min(rate, channels, width, frames) <= 0 or len(source.readframes(frames)) != frames*channels*width:
                    raise ValueError("invalid or truncated WAV")
                duration = frames/rate
            (path / "audio.wav").write_bytes(data)
        effective_events=row["events"]
        if args.streaming:
            # A transport fragment may end in the middle of a PCM sample. The
            # first audio clock is the arrival that makes samples decodable.
            effective_events=[]
            buffered=0
            frame_bytes=channels*(bits//8)
            for event,part in zip(row["events"],parts,strict=True):
                buffered+=len(part)
                frames,buffered=divmod(buffered,frame_bytes)
                if frames:
                    effective_events.append(event)
        gaps = [(b["observed_ns"]-a["observed_ns"])/1e6 for a,b in zip(effective_events,effective_events[1:])]
        mean_gap = sum(gaps)/len(gaps) if gaps else 0.0
        e2e_ms = (row["drained_ns"]-row["start_ns"])/1e6
        metrics.update(e2e_ms=e2e_ms, audio_rtf=e2e_ms/1000/duration, audio_duration_s=duration,
                       audio_chunks=len(effective_events), transport_chunks=len(row["events"]), audio_bytes=len(data),
                       inter_chunk_gap_ms=max(gaps, default=0.0),
                       inter_chunk_jitter_ms=math.sqrt(sum((v-mean_gap)**2 for v in gaps)/len(gaps)) if gaps else 0.0)
        if args.streaming:
            metrics["ttfa_ms"] = (effective_events[0]["observed_ns"]-row["start_ns"])/1e6
    except Exception as failure:
        error = error or f"{type(failure).__name__}: {failure}"
    prompt, reference = str(sample["text"]).strip(), str(sample.get("reference", sample["text"])).strip()
    (path / "prompt.txt").write_text(prompt+"\n")
    (path / "reference.txt").write_text(reference+"\n")
    pass_index = int(row.get("pass_index") or 0)
    effective_sample = dict(sample)
    if pass_index > 0 and "sample_id" in effective_sample:
        effective_sample["template_sample_id"] = str(sample["sample_id"])
        effective_sample["pass_index"] = pass_index
        effective_sample["sample_id"] = f"{sample['sample_id']}#p{pass_index}"
    metadata = dict(effective_sample, model_revision=args.model_revision,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    reference_sha256=hashlib.sha256(reference.encode()).hexdigest())
    (path / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=True)+"\n")
    return dict(metrics, ok=error is None, error=error or "")


def run(selection: dict, args, artifacts: Path) -> dict:
    values = payload_config(args.request_config)
    url = args.url or "http://{}:{}/v1/audio/speech".format(
        os.environ.get("OMNI_FLOW_TTS_HOST", "127.0.0.1"), os.environ.get("OMNI_FLOW_TTS_PORT", "8182"))
    samples = valid_utf8(selection["samples"])
    def prepare(sample):
        payload = dict(values, input=str(sample["text"]), stream=args.streaming,
                       response_format="pcm" if args.streaming else "wav", stream_format="audio")
        return dict(url=url, body=json.dumps(payload, ensure_ascii=True).encode(),
                    headers={"content-type": "application/json"},
                    framing="chunks" if args.streaming else "binary", terminal=None)
    raw = native_client.run_batch([prepare(s) for s in samples],
        [prepare(samples[index % len(samples)]) for index in range(args.warmup)],
        concurrency=args.concurrency, warmup_concurrency=args.warmup_concurrency,
        timeout_s=args.command_timeout_s, directory=artifacts / "native",
        min_duration_s=getattr(args, "min_duration_s", None))
    measured = [
        evaluate_speech(
            row,
            samples[int((row.get("template_id") or row["id"]).split("-")[-1])],
            "measured",
            index,
            args=args,
            artifacts=artifacts,
        )
        for index, row in enumerate(raw["requests"])
    ]
    warmups = [evaluate_speech(row, samples[index % len(samples)], "warmup", index, args=args, artifacts=artifacts) for index,row in enumerate(raw["warmup"])]
    names = ("e2e_ms", "audio_rtf", "audio_duration_s", "audio_chunks", "inter_chunk_gap_ms", "inter_chunk_jitter_ms")
    if args.streaming:
        names += ("ttfa_ms",)
    measured_requests = raw["requested_count"] if getattr(args, "min_duration_s", None) is not None else args.requests
    report = command_report(raw, measured, warmups, requests=measured_requests,
        concurrency=args.concurrency, warmup=args.warmup, warmup_concurrency=args.warmup_concurrency,
        directory=artifacts, metrics=names)
    report["audio_chunk_boundary"] = "HTTP transport body fragments; not codec/model tokens"
    return report
