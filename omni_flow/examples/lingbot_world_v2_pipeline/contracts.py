"""CPU-only request and graph contracts for LingBot World V2."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path

SCHEMA = "omni.video.stream.v1"
GRAPH_NAME = "generate_lingbot_world_stream"
CONTROL_GRAPH_NAME = "update_lingbot_world_camera"


@dataclass(frozen=True)
class VideoRequest:
    prompt: str
    image: str
    action_path: str = ""
    interactive: bool = False
    pause_when_idle: bool = False
    num_frames: int = 81
    fps: float = 16.0
    seed: int = 42
    generation_id: str = ""

    @classmethod
    def parse(cls, value, *, max_frames=1021):
        if not isinstance(value, dict):
            raise ValueError("video request must be an object")
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unsupported video fields: {sorted(unknown)}")
        frames, seed, fps = value.get("num_frames", 81), value.get("seed", 42), value.get("fps", 16.0)
        if type(frames) is not int or not 5 <= frames <= max_frames:
            raise ValueError(f"num_frames must be an integer in [5, {max_frames}]")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(fps) not in (int, float) or not math.isfinite(fps) or not 1 <= fps <= 60:
            raise ValueError("fps must be finite and in [1, 60]")
        prompt, image = value.get("prompt", ""), value.get("image", "")
        action = value.get("action_path", "")
        interactive = value.get("interactive", False)
        pause_when_idle = value.get("pause_when_idle", False)
        generation = value.get("generation_id", "")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32000:
            raise ValueError("prompt must contain 1-32000 characters")
        if not isinstance(image, str) or not Path(image).expanduser().is_file():
            raise ValueError(f"input image does not exist: {image}")
        if not isinstance(action, str) or (action and not Path(action).expanduser().is_dir()):
            raise ValueError(f"action_path is not a directory: {action}")
        if type(interactive) is not bool or (interactive and action) or (not interactive and not action):
            raise ValueError("choose exactly one of interactive=true or action_path")
        if type(pause_when_idle) is not bool or (pause_when_idle and not interactive):
            raise ValueError("pause_when_idle requires interactive=true")
        if not isinstance(generation, str) or not 1 <= len(generation) <= 128:
            raise ValueError("generation_id must contain 1-128 characters")
        return cls(prompt=prompt, image=str(Path(image).expanduser().resolve()),
                   action_path=str(Path(action).expanduser().resolve()) if action else "",
                   interactive=interactive, pause_when_idle=pause_when_idle,
                   num_frames=frames, fps=float(fps),
                   seed=seed, generation_id=generation)

    def to_dict(self):
        return asdict(self)


def latent_geometry(num_frames, chunk_size=4):
    """Return padded latent count/chunks; decoded tail is cropped exactly."""
    required = math.ceil((num_frames - 1) / 4) + 1
    padded = math.ceil(required / chunk_size) * chunk_size
    return required, padded, padded // chunk_size
