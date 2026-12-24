"""Consume generated-video Graph events into ordered local segments."""

import base64
import json
from pathlib import Path
from omni_flow.utils.client.sync_http import open_response

from .stream_protocol import validate_frame
from omni_flow.utils.client.openai import graph_envelope_to_chat, iter_native_frames


def run_video_request(*, url, model=None, graph_name, video_request, generation_id,
                      session_id, output_dir, num_frames):
    """Validate Entry stream ordering/terminal state and persist chunks."""
    input_request = dict(video_request)
    if model:
        input_request["model"] = model
    payload = {"name": graph_name, "meta": {"session_id": session_id},
               "input_params": {"input_request": input_request}, "timeout": 86400}
    chat_payload = graph_envelope_to_chat(payload, url)
    if model:
        chat_payload["model"] = model
    output = Path(output_dir) / generation_id
    output.mkdir(parents=True, exist_ok=False)
    print(json.dumps({"session_id": session_id, "generation_id": generation_id,
                      "output_dir": str(output)}), flush=True)
    completed = finish = False
    sequence = frames = 0
    with open_response(url, chat_payload, timeout=1800) as response, (output / "events.jsonl").open("w") as report:
        for line_number, line in enumerate(iter_native_frames(response), 1):
            frame = validate_frame(json.loads(line), line_number=line_number)
            if frame["kind"] == "error":
                raise RuntimeError(frame.get("data"))
            if frame["kind"] == "finish":
                if finish or not completed:
                    raise RuntimeError("invalid video finish")
                finish = True
                continue
            data = frame.get("data") or {}
            event = data.get("video_event", data.get("video_started"))
            if event is None:
                continue
            if isinstance(event, str):
                event = json.loads(event)
            if finish or event.get("generation_id") != generation_id:
                raise RuntimeError("video stream identity/order changed")
            if event["type"] == "segment":
                if event["sequence_no"] != sequence or event["frame_start"] != frames:
                    raise RuntimeError("video segment order differs")
                segment_path = output / f"{sequence:06d}.mp4"
                segment_path.write_bytes(base64.b64decode(event.pop("data"), validate=True))
                sequence += 1
                frames += event["frame_count"]
            if event["type"] == "completed":
                if event["frame_count"] != frames or frames != num_frames:
                    raise RuntimeError("video output frame count differs")
                completed = True
            report.write(json.dumps(event) + "\n")
            report.flush()
            print(json.dumps(event), flush=True)
    if not completed or not finish:
        raise RuntimeError("video stream ended without completion")
