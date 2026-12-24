"""Offline OpenAI multimodal turn preparation and validation for native sequences.

The Rust client owns session concurrency, causal turn admission, IO and clocks.
This adapter never sends requests or runs the command used to describe inputs.
"""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path

from omni_flow.ci.benchmark.command_stress import atomic_write_json
from omni_flow.ci.benchmark.native_client_contract import Prepared
from omni_flow.ci.benchmark.openai_multimodal_request import build_content, validate_wav
from omni_flow.utils.client import batch as native_client


def _configuration(options):
    names = ("url", "model", "voice", "max_tokens", "temperature", "request_timeout_s",
             "session_id", "output_directory", "result_json", "turns", "transport_timeout_s")
    configured = {name: copy.deepcopy(options[name]) for name in names if name in options}
    for pointer, environment_name in options.get("environment_keys", {}).items():
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise ValueError("environment_keys paths must be JSON pointers")
        if environment_name not in os.environ:
            continue
        parts = [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]
        target = configured
        for part in parts[:-1]:
            target = target[int(part)] if isinstance(target, list) else target[part]
        if isinstance(target, list):
            target[int(parts[-1])] = os.environ[environment_name]
        else:
            target[parts[-1]] = os.environ[environment_name]
    if not configured.get("url") or not configured.get("model"):
        raise ValueError("url and model must be declared explicitly")
    turns = configured.get("turns")
    if not isinstance(turns, list) or not turns or not all(isinstance(turn, dict) for turn in turns):
        raise ValueError("turns must be a nonempty list of input objects")
    configured["max_tokens"] = int(configured.get("max_tokens", 64))
    configured["temperature"] = float(configured.get("temperature", 0))
    configured["request_timeout_s"] = float(configured.get("request_timeout_s", 600))
    if configured["max_tokens"] <= 0 or configured["request_timeout_s"] <= 0:
        raise ValueError("max_tokens and request_timeout_s must be positive")
    if not configured.get("session_id"):
        raise ValueError("a session_id template must be declared explicitly")
    return configured


def _render(value, replacements):
    if isinstance(value, str):
        for key, replacement in replacements.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, dict):
        return {key: _render(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_render(item, replacements) for item in value]
    return value


def prepare_native(options, requests, warmup, *, directory):
    configured = _configuration(options)
    groups, bound = {"requests": [], "warmup": []}, {}
    for phase, count in (("warmup", warmup), ("requests", requests)):
        for index in range(count):
            label = "warmup" if phase == "warmup" else "measured"
            path = directory / f"{label}-{index:06d}"
            values = _render(configured, dict(request_dir=str(path.resolve()),
                request_id=str(index), phase=label))
            chain = []
            history = []
            for turn in values["turns"]:
                prompt = turn.get("prompt", "")
                if not isinstance(prompt, str):
                    raise TypeError("turn prompt must be text")
                media = {name: turn.get(name) for name in ("image", "audio", "video")}
                content = build_content(prompt, **media) if any(media.values()) else prompt
                user_message = dict(role="user", content=content)
                messages = [*history, user_message]
                payload = dict(model=values["model"], session_id=values["session_id"],
                    messages=messages, modalities=["text", "audio"],
                    stream=False, max_tokens=values["max_tokens"],
                    temperature=values["temperature"], timeout=values["request_timeout_s"])
                if values.get("voice"):
                    payload["voice"] = values["voice"]
                history.append(user_message)
                history.append(dict(role="assistant", content=str(turn.get("assistant") or "Understood.")))
                spec = native_client.http_spec(values["url"], payload)
                spec.update(framing="json", terminal=None,
                    output_json_pointers=["/choices/0/message/content"],
                    expected_frames=[dict(nonempty_strings=["/choices/0/message/content"],
                        nonempty_wav_base64=["/choices/0/message/audio/data"])])
                chain.append(spec)
            groups[phase].append(chain)
            bound[f"{phase}-{index}"] = values

    def evaluate(row, path):
        from omni_flow.ci.benchmark.native_benchmark import rebase_artifact_path, template_row_id
        values = bound[template_row_id(row)]
        if row.get("error"):
            raise ValueError(row["error"])
        results = row["sequence_results"]
        if len(results) != len(values["turns"]):
            raise ValueError("native sequence did not complete every declared turn")
        output_directory = rebase_artifact_path(values.get("output_directory", path), directory, row, path)
        rounds = []
        for index, result in enumerate(results, 1):
            if result.get("error"):
                raise ValueError(f"round {index}: {result['error']}")
            if len(result["events"]) != 1:
                raise ValueError(f"round {index}: expected one JSON response")
            response = json.loads(base64.b64decode(result["events"][0]["data_base64"], validate=True))
            message = response["choices"][0]["message"]
            text = message.get("content")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"round {index}: response contains no generated text")
            audio = (message.get("audio") or {}).get("data")
            if not isinstance(audio, str) or not audio:
                raise ValueError(f"round {index}: response contains no generated audio")
            wav = validate_wav(audio, output_directory / f"round{index}.wav")
            rounds.append(dict(round=index, text=text, audio_file=wav["path"], audio_bytes=wav["bytes"],
                audio_frames=wav["frames"], audio_duration_s=wav["duration_s"],
                e2e_ms=(result["drained_ns"] - result["start_ns"]) / 1e6))
        value = dict(schema_version="1.0", passed=True, ok=True, error="", rounds=rounds)
        value.update({f"round{index}_text": item["text"] for index, item in enumerate(rounds, 1)})
        result_path = rebase_artifact_path(values.get("result_json", output_directory / "client_result.json"), directory, row, path)
        atomic_write_json(result_path, value)
        return value

    return Prepared(groups["requests"], groups["warmup"], evaluate, protocol="http_sequences",
        http_request_timeout_s=float(configured["transport_timeout_s"]) if "transport_timeout_s" in configured else None)
