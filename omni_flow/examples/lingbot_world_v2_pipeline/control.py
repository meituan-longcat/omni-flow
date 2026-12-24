"""Send one live camera update to an active LingBot World V2 generation."""


import argparse
import json
import uuid

from omni_flow.compute_flow.entry.stream_protocol import validate_frame
from omni_flow.examples.tools.openai_chat_client import graph_envelope_to_chat, iter_native_frames

from .contracts import CONTROL_GRAPH_NAME


from omni_flow.utils.client.sync_http import open_response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument("--generation-id", required=True)
    parser.add_argument("--sequence-no", required=True, type=int)
    parser.add_argument("--move", nargs=3, type=float, default=(0., 0., 0.),
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--yaw", type=float, default=0., help="absolute yaw in radians")
    parser.add_argument("--pitch", type=float, default=0., help="absolute pitch in radians")
    parser.add_argument("--played-frames", type=int)
    parser.add_argument(
        "--control-session-id",
        default=None,
        help="control-only OmniFlow session; it must differ from the generation session",
    )
    args = parser.parse_args()

    command = {
        "generation_id": args.generation_id,
        "sequence_no": args.sequence_no,
        "move": list(args.move),
        "yaw": args.yaw,
        "pitch": args.pitch,
    }
    if args.played_frames is not None:
        command["played_frames"] = args.played_frames
    # OmniFlow graph calls in one session are replacement/FIFO work. A live
    # control graph therefore needs a separate transport session and routes to
    # the generation by generation_id inside the Diffusion role.
    control_session = args.control_session_id or f"lingbot-control-{uuid.uuid4().hex}"
    payload = {
        "name": CONTROL_GRAPH_NAME,
        "meta": {"session_id": control_session},
        "input_params": {"camera_command": command},
        "timeout": 10,
    }
    request = (args.url, graph_envelope_to_chat(payload, args.url))
    acknowledgement = None
    finished = False
    with open_response(*request, timeout=20) as response:
        for line_number, line in enumerate(iter_native_frames(response), 1):
            frame = validate_frame(json.loads(line), line_number=line_number)
            if frame["kind"] == "error":
                raise RuntimeError(frame.get("data"))
            data = frame.get("data") or {}
            if isinstance(data, dict) and "camera_ack" in data:
                acknowledgement = data["camera_ack"]
                if isinstance(acknowledgement, str):
                    acknowledgement = json.loads(acknowledgement)
            finished = finished or frame["kind"] == "finish"
    if not finished or not isinstance(acknowledgement, dict):
        raise RuntimeError("camera update ended without an acknowledgement")
    print(json.dumps(acknowledgement), flush=True)


if __name__ == "__main__":
    main()
