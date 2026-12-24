"""CPU-only request and stream contracts shared by the service and clients."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

SCHEMA = "omni.video.stream.v1"
GRAPH_NAME = "generate_stream_video"


@dataclass(frozen=True)
class VideoRequest:
    prompt: str
    image: str
    camera: str
    num_frames: int = 158
    fps: float = 24.0
    seed: int = 42
    condition_path: str = ""
    interactive: bool = False
    generation_id: str = ""

    @classmethod
    def parse(cls, value, *, max_frames=9600):
        if not isinstance(value, dict):
            raise ValueError("video request must be an object")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unsupported video fields: {sorted(unknown)}")
        frames = value.get("num_frames", 158)
        seed = value.get("seed", 42)
        fps = value.get("fps", 24.0)
        if type(frames) is not int or not 22 <= frames <= max_frames:
            raise ValueError(f"num_frames must be an integer in [22, {max_frames}]")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(fps) not in (int, float) or not math.isfinite(fps) or not 1 <= fps <= 60:
            raise ValueError("fps must be finite and in [1, 60]")
        text = {k: value.get(k, "") for k in ("prompt", "image", "camera", "condition_path")}
        if any(not isinstance(v, str) for v in text.values()):
            raise ValueError("prompt and input paths must be strings")
        interactive = value.get("interactive", False)
        generation_id = value.get("generation_id", "")
        if type(interactive) is not bool:
            raise ValueError("interactive must be a boolean")
        if interactive and text["camera"]:
            raise ValueError("interactive camera cannot be combined with a fixed trajectory")
        if not isinstance(generation_id, str) or not 1 <= len(generation_id) <= 128:
            raise ValueError("generation_id must contain 1–128 characters")
        if text["condition_path"]:
            if any(text[k] for k in ("prompt", "image", "camera")):
                raise ValueError("condition_path cannot be combined with raw conditions")
            paths = [text["condition_path"]]
        else:
            if not text["prompt"].strip() or len(text["prompt"]) > 32000:
                raise ValueError("prompt must contain 1–32000 characters")
            paths = [text["image"]]
            if text["camera"]:
                paths.append(text["camera"])
            elif not interactive:
                raise ValueError("camera trajectory is required unless interactive=true")
        for path in paths:
            if not path or not Path(path).expanduser().is_file():
                raise ValueError(f"input file does not exist: {path}")
        for field in ("image", "camera", "condition_path"):
            if text[field]:
                text[field] = str(Path(text[field]).expanduser().resolve())
        return cls(**text, num_frames=frames, fps=float(fps), seed=seed,
                   interactive=interactive, generation_id=generation_id)

    def to_dict(self):
        return asdict(self)


def geometry(frames):
    # SolarWM full_length.full_length_geometry: preserve its 17-pixel cadence.
    clips = (frames - 5 + 16) // 17
    decode = 5 * clips + 2
    return decode, (decode + 4) // 5 * 5, 17 * clips + 5
