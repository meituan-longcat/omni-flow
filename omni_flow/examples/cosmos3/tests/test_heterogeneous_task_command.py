import argparse
import json
from pathlib import Path

from omni_flow.examples.cosmos3.ci.tools.heterogeneous_task_command import (
    build_command,
    load_cases,
)


ROOT = Path(__file__).parents[1]
ASSETS = (
    "example_i2v_input.jpg",
    "example_reasoning_input.png",
    "example_action_id_av_0_input.mp4",
    "example_action_id_av_1_input.mp4",
)


def _model_root(tmp_path: Path) -> Path:
    root = tmp_path / "model"
    (root / "assets").mkdir(parents=True)
    for name in ASSETS:
        (root / "assets" / name).write_bytes(name.encode())
    (root / "assets/example_action_fd_umi_first_frame.png").write_bytes(b"image")
    (root / "assets/example_action_fd_umi_action_chunks.json").write_text(
        json.dumps(
            {
                "domain_name": "umi",
                "fps": 20,
                "image_size": 256,
                "action_chunks": [
                    [[float(row), 0.0] for row in range(16)],
                    [[float(row), 1.0] for row in range(16)],
                ],
            }
        )
    )
    return root


def test_all_checked_in_task_catalogs_are_distinct_c4(tmp_path: Path) -> None:
    model_root = _model_root(tmp_path)
    for name in (
        "diffusion_v2_generation_cases.json",
        "diffusion_v2_action_cases.json",
        "diffusion_v2_forward_cases.json",
        "diffusion_v2_reasoner_cases.json",
    ):
        cases = load_cases(ROOT / "ci" / "cases" / name, model_root)
        assert len(cases) == 4
        assert len({case["id"] for case in cases}) == 4
        assert len({case["prompt"] for case in cases}) == 4


def test_forward_command_loads_official_action_chunk(tmp_path: Path, monkeypatch) -> None:
    model_root = _model_root(tmp_path)
    case = load_cases(
        ROOT / "ci/cases/diffusion_v2_forward_cases.json", model_root
    )[0]
    monkeypatch.setenv("OMNI_STRESS_REQUEST_ID", "0")
    args = argparse.Namespace(
        request_client=Path("omni_flow/examples/cosmos3/request.py"),
        variant="edge", workload="forward", steps=8, frames=17,
        height=480, width=832, max_new_tokens=64, action_horizon=16,
        seed_offset=100,
    )
    command = build_command(args, case, tmp_path / "request")
    action = json.loads(command[command.index("--action") + 1])
    assert len(action) == 16
    assert all(len(row) == 2 for row in action)
    assert command[command.index("--domain-name") + 1] == "umi"
    assert command[command.index("--raw-action-dim") + 1] == "2"
    assert command[command.index("--frames") + 1] == "17"
    assert command[command.index("--height") + 1] == "256"
    assert command[command.index("--width") + 1] == "256"
    assert command[command.index("--fps") + 1] == "20"
    assert command[command.index("--output-media") + 1].endswith("generated.mp4")


def test_forward_judge_retains_exact_client_conditioning(tmp_path: Path, monkeypatch) -> None:
    model_root = _model_root(tmp_path)
    case = load_cases(ROOT / "ci/cases/diffusion_v2_forward_cases.json", model_root)[0]
    original = Path(case["media"])
    expected = original.read_bytes()
    request_dir = tmp_path / "request"
    monkeypatch.setenv("OMNI_STRESS_REQUEST_ID", "0")
    args = argparse.Namespace(
        request_client=Path("request.py"), variant="edge", workload="forward",
        steps=8, frames=17, height=480, width=832, max_new_tokens=64,
        action_horizon=16, seed_offset=100,
    )
    command = build_command(args, case, request_dir)
    actual_input = Path(command[command.index("--media") + 1])
    declared_input = request_dir / (request_dir / "conditioning.txt").read_text().strip()
    assert actual_input == declared_input.resolve()
    assert actual_input != original
    original.write_bytes(b"changed after snapshot")
    assert actual_input.read_bytes() == expected
    assert (request_dir / "media.txt").read_text().strip() == str(actual_input)
