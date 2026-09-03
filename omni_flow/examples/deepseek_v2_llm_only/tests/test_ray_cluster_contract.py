from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "start_ray_cluster.sh"


def test_cluster_nodes_use_common_bounded_ray_start_policy() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert "OMNI_RAY_START_CMD=(python -m omni_flow.deploy.launch.cli start)" in source
    assert '"${OMNI_RAY_START_CMD[@]}" --head' in source
    assert source.count('"${OMNI_RAY_START_CMD[@]}"') == 2
    assert '"${RAY_CMD[@]}" start' not in source
