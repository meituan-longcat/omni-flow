#!/usr/bin/env python3
"""Repeat realtime cancellations in one session, then require recovery."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr


def load_pcm(path: str, seconds: float) -> bytes:
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio[: int(sample_rate * seconds)]
    if sample_rate != 16_000:
        audio = soxr.resample(audio, sample_rate, 16_000)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype("<i2")
    if not pcm.size:
        raise ValueError(f"audio fixture is empty: {path}")
    return pcm.tobytes()










def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )


def check_recovery_content(text: str, instructions: str) -> dict[str, Any]:
    policy = " ".join(instructions.split()).casefold()
    if not policy:
        raise ValueError("recovery policy must contain non-empty instructions")
    answer = " ".join(text.split()).casefold()
    reason = "empty recovery text" if not answer else (
        "recovery response repeats configured system instructions"
        if policy in answer else None
    )
    return {"passed": reason is None, "failure": reason}




def run(args: argparse.Namespace) -> dict[str, Any]:
    from omni_flow.utils.client import batch as native_client
    instructions=None
    if getattr(args,"recovery_policy_config",None):
        import yaml
        instructions=yaml.safe_load(Path(args.recovery_policy_config).read_text())["entry"]["realtime"]["instructions"]
        if not isinstance(instructions,str) or not instructions.strip():
            raise ValueError("recovery policy config must provide non-empty instructions")
    payload=dict(type="input_audio_buffer.append",format="pcm_s16le",sample_rate=16000,
        audio=base64.b64encode(load_pcm(args.audio,args.audio_seconds)).decode("ascii"))
    steps=[]
    def mark(name,timeout=None):
        value=dict(kind="mark",name=name)
        if timeout is not None:value["timeout_s"]=timeout
        steps.append(value)
    def send(body,**kwargs):steps.append(dict(kind="send",body=body,**kwargs))
    def event(kind,tag,*,generation=False,capture=False):
        value=dict(equals={"/type":kind},tag=tag)
        if generation:value["bindings"]={"/generation_id":"generation"}
        if capture:value.update(nonempty=["/generation_id"],capture={"generation":"/generation_id"})
        return value
    for cycle in range(1,args.cycles+1):
        prefix=f"cycle-{cycle}"
        mark(prefix+"-start",args.phase_timeout)
        send(payload);send({"type":"input_audio_buffer.commit"})
        steps.append(dict(kind="wait",all=[event("response.created",prefix+"-created",capture=True)]))
        steps.append(dict(kind="wait",all=[event("response.audio.delta",prefix+"-audio",generation=True)],
            reject=[dict(equals={"/type":"response.done"},bindings={"/generation_id":"generation"})]))
        send(dict(type="response.cancel",generation_id=None,reason="realtime_cancel_stress"),
            bindings={"/generation_id":"generation"},tag=prefix+"-cancel-sent")
        steps.append(dict(kind="wait",all=[event("response.cancelled",prefix+"-cancelled",generation=True),
            event("input_audio_buffer.drained",prefix+"-drained")]))
        mark(prefix+"-end")
    mark("settle",args.settle_seconds+args.phase_timeout)
    steps.append(dict(kind="delay",seconds=args.settle_seconds))
    mark("recovery-start",args.phase_timeout)
    send(payload);send({"type":"input_audio_buffer.commit"})
    steps.append(dict(kind="wait",all=[event("response.created","recovery-created",capture=True)]))
    steps.append(dict(kind="wait",all=[event("response.done","recovery-done",generation=True),
        event("input_audio_buffer.drained","recovery-drained")],
        reject=[dict(equals={"/type":"response.cancelled"},bindings={"/generation_id":"generation"})]))
    mark("recovery-end")
    send({"type":"session.close"})
    directory=native_client.invocation_directory(Path(args.output).with_suffix(".native"))
    raw=native_client.run_sessions([dict(url=args.url,hello={"type":"session.created"},measured=True,
        flow=dict(kind="event_script",steps=steps))],concurrency=1,warmup_concurrency=1,
        timeout_s=(args.cycles+1)*args.phase_timeout+args.settle_seconds+30,directory=directory,
        fixed_requests=1,fixed_warmup=0)
    row=raw["requests"][0] if raw["requests"] else None
    events=[] if row is None else [dict(json.loads(base64.b64decode(e["data_base64"])),observed_ns=e["observed_ns"]) for e in row["events"]]
    stamps={} if row is None else row.get("protocol_metadata",{})
    def timestamp(tag):
        value=stamps.get("script:"+tag+":ns")
        return int(value) if value is not None else None
    def delta(end,start):
        a,b=timestamp(start),timestamp(end)
        return round((b-a)/1e6,1) if a is not None and b is not None else None
    rows=[]
    for cycle in range(1,args.cycles+1):
        prefix=f"cycle-{cycle}"
        if timestamp(prefix+"-end") is None:break
        created=timestamp(prefix+"-created")
        generation=next(e.get("generation_id") for e in events if e["observed_ns"]==created and e.get("type")=="response.created")
        rows.append(dict(cycle=cycle,generation_id=generation,created_ms=delta(prefix+"-created",prefix+"-start"),
            first_audio_ms=delta(prefix+"-audio",prefix+"-start"),cancel_ack_ms=delta(prefix+"-cancelled",prefix+"-cancel-sent"),
            drained_ms=delta(prefix+"-drained",prefix+"-start"),cycle_ms=delta(prefix+"-end",prefix+"-start")))
    recovery_created=timestamp("recovery-created")
    generation=next((e.get("generation_id") for e in events if e["observed_ns"]==recovery_created and e.get("type")=="response.created"),None)
    recovery_events=[e for e in events if generation is not None and e.get("generation_id")==generation]
    audio_deltas=0
    for event_value in recovery_events:
        if event_value.get("type")=="response.audio.delta":
            try:audio_deltas+=bool(base64.b64decode(event_value.get("audio") or "",validate=True))
            except (ValueError,binascii.Error):pass
    recovery=dict(generation_id=generation,duration_ms=delta("recovery-end","recovery-start"),
        text="".join(str(e.get("text") or "") for e in recovery_events if e.get("type")=="response.text.delta").strip(),
        audio_deltas=audio_deltas)
    def distribution(name):
        values=[r[name] for r in rows]
        return dict(mean=round(statistics.fmean(values),1),p95=round(percentile(values,.95),1),max=max(values)) if values else None
    counts=Counter(e.get("type") for e in events)
    counts["session.created"]=raw["session_count"]
    result=dict(url=args.url,cycles=len(rows),successes=len(rows),settle_seconds=args.settle_seconds,
        total_s=round(native_client.measured_wall_s(raw),3),cancel_ack_ms=distribution("cancel_ack_ms"),
        cycle_ms=distribution("cycle_ms"),event_counts=dict(sorted(counts.items())),recovery=recovery,rows=rows,
        timing_identity=native_client.TIMING_IDENTITY,native_events_file=raw["raw_events_file"],native_passed=raw["passed"],
        lifecycle_errors=raw["errors"])
    if instructions is not None:result["recovery_content_check"]=check_recovery_content(recovery["text"],instructions)
    result["passed"]=raw["passed"] and len(rows)==args.cycles and generation is not None and audio_deltas>0 and result.get("recovery_content_check",{}).get("passed",True)
    output=Path(args.output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False),flush=True)
    if not result["passed"]:
        raise RuntimeError(result.get("recovery_content_check",{}).get("failure") or "native cancel/recovery protocol failed")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--audio-seconds", type=float, default=4.0)
    parser.add_argument("--cycles", type=int, default=128)
    parser.add_argument("--settle-seconds", type=float, default=12.0)
    parser.add_argument("--phase-timeout", type=float, default=180.0)
    parser.add_argument("--recovery-policy-config", help="Reject recovery text that echoes entry.realtime.instructions from this YAML")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.audio_seconds <= 0 or args.settle_seconds < 0:
        parser.error("audio seconds must be positive and settle seconds non-negative")
    run(args)


if __name__ == "__main__":
    main()
