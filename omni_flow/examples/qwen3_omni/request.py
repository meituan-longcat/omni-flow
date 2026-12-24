"""Existing two-turn example parameters over the shared native sequence client."""
from __future__ import annotations

from argparse import Namespace
import json
import os
from pathlib import Path

from omni_flow.ci.benchmark.native_benchmark import run


def main():
    output_directory = Path(os.environ["OMNI_FLOW_QWEN3_OMNI_OUTPUT_DIR"]).resolve()
    result_json = Path(os.environ["OMNI_FLOW_QWEN3_OMNI_RESULT_JSON"]).resolve()
    options = dict(
        url=os.environ["OMNI_FLOW_QWEN3_OMNI_URL"],
        model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        session_id=os.environ["OMNI_FLOW_QWEN3_OMNI_SESSION_ID"],
        voice=os.environ["OMNI_FLOW_QWEN3_OMNI_VOICE"],
        max_tokens=int(os.environ["OMNI_FLOW_QWEN3_OMNI_MAX_NEW_TOKENS"]),
        temperature=0.0, request_timeout_s=600, transport_timeout_s=660,
        output_directory=str(output_directory), result_json=str(result_json),
        turns=[dict(prompt=os.environ["OMNI_FLOW_QWEN3_OMNI_ROUND1"],
                    image=os.environ["OMNI_FLOW_QWEN3_OMNI_IMAGE"],
                    audio=os.environ["OMNI_FLOW_QWEN3_OMNI_AUDIO"]),
               dict(prompt=os.environ["OMNI_FLOW_QWEN3_OMNI_ROUND2"])],
    )
    report = run(Namespace(prepare="omni_flow.ci.benchmark.openai_multimodal_sequence:prepare_native",
        client_options=options, requests=1, concurrency=1, warmup=0, warmup_concurrency=1,
        request_timeout_s=1320, metric=[], output=output_directory / "native_benchmark.json"))
    if not report["passed"]:
        print(json.dumps(report, ensure_ascii=False))
        return 1
    result = json.loads(result_json.read_text())
    for item in result["rounds"]:
        print(f"round {item['round']}: {item['text']}")
        print(f"  audio={item['audio_file']} bytes={item['audio_bytes']} frames={item['audio_frames']} "
              f"duration={item['audio_duration_s']:.3f}s elapsed={item['e2e_ms'] / 1000:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
