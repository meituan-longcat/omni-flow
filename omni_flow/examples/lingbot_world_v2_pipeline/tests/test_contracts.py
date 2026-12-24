from pathlib import Path
import json
from threading import Event, Thread
from time import sleep

import numpy as np
import pytest
import torch
from types import SimpleNamespace

from omni_flow.examples.lingbot_world_v2_pipeline.camera import CameraController
from omni_flow.examples.lingbot_world_v2_pipeline.contracts import VideoRequest, latent_geometry
from omni_flow.examples.lingbot_world_v2_pipeline.geometry import relative_framewise
from omni_flow.examples.lingbot_world_v2_pipeline.roles import LingBotDiffusionRole
from omni_flow.examples.lingbot_world_v2_pipeline.sampler import shifted_schedule


class _Memory:
    async def get_real_tensor_async(self, values, **kwargs):
        return values

    async def wrap_output_for_return_async(self, values):
        return values


def test_request_and_padded_geometry(tmp_path):
    image = tmp_path / "image.png"
    image.touch()
    action = tmp_path / "action"
    action.mkdir()
    raw = dict(prompt="world", image=str(image), action_path=str(action), generation_id="g")
    assert VideoRequest.parse(raw).num_frames == 81
    assert latent_geometry(5) == (2, 4, 1)
    assert latent_geometry(81) == (21, 24, 6)
    for patch in ({"num_frames": True}, {"fps": float("nan")}, {"seed": -1},
                  {"interactive": True}, {"action_path": ""}):
        with pytest.raises(ValueError):
            VideoRequest.parse({**raw, **patch})
    parsed = VideoRequest.parse({**raw, "action_path": "", "interactive": True})
    assert parsed.interactive
    assert VideoRequest.parse({**raw, "action_path": "", "interactive": True,
                               "pause_when_idle": True}).pause_when_idle
    with pytest.raises(ValueError, match="requires interactive"):
        VideoRequest.parse({**raw, "pause_when_idle": True})


def test_four_step_schedule_matches_reference_values():
    timesteps, sigmas = shifted_schedule()
    assert timesteps.tolist() == [999, 957, 899, 702]
    assert len(sigmas) == 4 and torch.all(sigmas[:-1] > sigmas[1:])


def test_fixed_pose_conversion_and_live_camera_order():
    poses = np.tile(np.eye(4, dtype=np.float32), (5, 1, 1))
    poses[:, 0, 3] = np.arange(5)
    relative = relative_framewise(poses)
    torch.testing.assert_close(relative[0], torch.eye(4))
    torch.testing.assert_close(relative[1:, 0, 3], torch.ones(4))
    camera = CameraController(fps=16)
    command = {"sequence_no": 2, "move": [0, 0, 1], "yaw": .2, "pitch": 0.}
    assert camera.update(command)["accepted"]
    window, sequence = camera.window(0)
    assert window.shape == (4, 4, 4) and sequence == 2
    assert not camera.update({**command, "sequence_no": 1})["accepted"]
    with pytest.raises(ValueError, match="in order"):
        camera.window(0)


def test_camera_control_routes_by_generation_across_graph_sessions():
    role = object.__new__(LingBotDiffusionRole)
    role.memory_manager = _Memory()
    role.active = {"generation": (CameraController(fps=16), object())}
    command = {"generation_id": "generation", "sequence_no": 3,
               "move": [0, 0, 1], "yaw": 0., "pitch": 0.}
    async def collect():
        return [frame async for frame in role.update_camera(
            SimpleNamespace(session_id="independent-control-session", gc_id="control-call"),
            {"camera_command": command},
        )]
    output = __import__("asyncio").run(collect())
    assert json.loads(output[0]["camera_ack"])["accepted"]


def test_camera_pauses_until_action_then_pauses_after_release():
    camera = CameraController(fps=16, pause_when_idle=True)
    resumed = Event()
    waiter = Thread(target=lambda: (camera.wait_for_action(0, lambda: None), resumed.set()), daemon=True)
    waiter.start()
    sleep(.1)
    assert not resumed.is_set()
    camera.update({"sequence_no": 1, "move": [0, 0, 1], "yaw": 0., "pitch": 0.})
    assert resumed.wait(1)
    poses, _ = camera.window(0)
    assert poses[1:, 2, 3].max() > 0
    camera.update({"sequence_no": 2, "move": [0, 0, 0], "yaw": 0., "pitch": 0.})
    resumed.clear()
    waiter = Thread(target=lambda: (camera.wait_for_action(1, lambda: None), resumed.set()), daemon=True)
    waiter.start()
    sleep(.1)
    assert not resumed.is_set()
    camera.update({"sequence_no": 3, "move": [0, 0, 0], "yaw": .2, "pitch": 0.})
    assert resumed.wait(1)


def test_runtime_python_does_not_import_reference_checkout():
    package = Path(__file__).resolve().parents[1]
    for path in package.rglob("*.py"):
        if "tests" in path.parts:
            continue
        source = path.read_text()
        assert "from wan" not in source and "import wan" not in source
        assert "lingbot-world-v2/wan" not in source
    launcher = (package / "start.sh").read_text()
    assert "lingbot-world-v2/" not in launcher
