"""Parse Solar-H3 CLI inputs and consume its common Graph video stream."""

import argparse
from pathlib import Path
import uuid

from omni_flow.compute_flow.entry.video_stream_client import run_video_request
from omni_flow.examples.solar_h3_pipeline.contracts import GRAPH_NAME, VideoRequest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8181/v1/chat/completions")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--camera", default="", help="one C2W 4x4 matrix per source frame (.npy)")
    parser.add_argument("--condition-path", default="", help="pre-encoded condition.safetensors")
    parser.add_argument("--interactive", action="store_true", help="start stationary; accept camera control graph calls")
    parser.add_argument("--num-frames", type=int, default=158)
    parser.add_argument("--fps", type=float, default=24.)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("output/solar-h3"))
    parser.add_argument("--session-id", default=None)
    args = parser.parse_args()
    generation = uuid.uuid4().hex
    session = args.session_id or f"solar-{generation}"
    raw = {key: getattr(args, key) for key in (
        "prompt", "image", "camera", "condition_path", "interactive", "num_frames", "fps", "seed",
    )}
    for key in ("image", "camera", "condition_path"):
        if raw[key]:
            raw[key] = str(Path(raw[key]).expanduser().resolve())
    video = VideoRequest.parse({**raw, "generation_id": generation})
    run_video_request(url=args.url, graph_name=GRAPH_NAME, video_request=video.to_dict(),
                      generation_id=generation, session_id=session,
                      output_dir=args.output_dir, num_frames=args.num_frames)


if __name__ == "__main__":
    main()
