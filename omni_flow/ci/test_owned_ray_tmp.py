from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.executor import CommandResult, Executor
from omni_flow.ci.manifest import Manifest
from omni_flow.ci.owned_ray_tmp import (
    RAY_TMP_PATH_MAX_BYTES,
    OwnedRayTempDirectory,
    OwnedRayTempError,
)
from omni_flow.ci.runner import SuiteRunner


class _RecordingExecutor(Executor):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []

    def run(
        self, command, *, node, env=None, cwd=None, timeout_s=None, background=False
    ):
        self.calls.append((command, dict(env or {})))
        return CommandResult(command, node.id, 0, 0, 1, "ok", "")


def _store(
    tmp_path: Path, run_id: str, *, artifact_name: str = "artifacts"
) -> ArtifactStore:
    return ArtifactStore(
        RunContext(run_id, tmp_path / artifact_name, "model", "local", "smoke")
    )


def test_owned_ray_tmp_stays_short_for_a_long_human_run_id_and_cleans_exactly(tmp_path):
    run_id = "pipeline-" + "x" * 210
    manager = OwnedRayTempDirectory(_store(tmp_path, run_id))
    report = manager.start()
    try:
        assert report["path_bytes"] <= RAY_TMP_PATH_MAX_BYTES
        assert len(os.fsencode(str(manager.path))) <= RAY_TMP_PATH_MAX_BYTES
        assert manager.environment == {"RAY_TMPDIR": str(manager.path)}
        marker = json.loads(manager.marker_path.read_text(encoding="utf-8"))
        assert marker["run_id"] == run_id
        assert marker["run_root"] == str(manager.store.run_root.resolve())
        assert marker["uid"] == os.getuid()
        (manager.path / "ray-owned-data").write_text("owned", encoding="utf-8")
    finally:
        stopped = manager.stop()
    assert stopped["status"] == "stopped"
    assert not manager.path.exists()
    artifact = json.loads(manager.artifact_path.read_text(encoding="utf-8"))
    assert artifact["status"] == "stopped"


def test_owned_ray_tmp_refuses_a_replaced_symlink_and_preserves_foreign_data(tmp_path):
    manager = OwnedRayTempDirectory(_store(tmp_path, "symlink-guard"))
    manager.start()
    foreign = tmp_path / "foreign-ray-data"
    foreign.mkdir()
    sentinel = foreign / "do-not-delete"
    sentinel.write_text("foreign", encoding="utf-8")
    # Simulate replacement after setup.  Removing this test-owned empty root is
    # safe; the cleanup operation under test sees only the foreign symlink.
    for child in manager.path.iterdir():
        child.unlink()
    manager.path.rmdir()
    manager.path.symlink_to(foreign, target_is_directory=True)
    try:
        with pytest.raises(OwnedRayTempError, match="non-directory"):
            manager.stop()
        assert sentinel.read_text(encoding="utf-8") == "foreign"
    finally:
        if manager.path.is_symlink():
            manager.path.unlink()


def test_owned_ray_tmp_identity_includes_artifact_run_root(tmp_path):
    first = OwnedRayTempDirectory(_store(tmp_path, "same-run", artifact_name="first"))
    second = OwnedRayTempDirectory(_store(tmp_path, "same-run", artifact_name="second"))
    assert first.path != second.path
    assert first.owner_key != second.owner_key


def test_suite_runner_injects_one_authoritative_short_ray_tmp_and_removes_it(tmp_path):
    manifest = Manifest.model_validate(
        {
            "name": "ray-env-fixture",
            "runtime": {"accelerator_cleanup": False},
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [
                        {
                            "id": "service",
                            "start": "fake-start",
                            "env": {"RAY_TMPDIR": "/tmp/stale-node-value"},
                        }
                    ],
                }
            },
            "suites": [
                {
                    "id": "smoke",
                    "trigger": "pr",
                    "level": "smoke",
                    "deployment": "local",
                    "runs": [
                        {
                            "id": "request",
                            "command": "fake-request",
                            "env": {"RAY_TMPDIR": "/tmp/stale-run-value"},
                        }
                    ],
                }
            ],
        }
    )
    executor = _RecordingExecutor()
    run_id = "long-pipeline-and-stage-" + "y" * 180
    summary = SuiteRunner(
        manifest,
        RunContext(run_id, tmp_path, manifest.name, "local", "smoke"),
        executor=executor,
    ).run("smoke")

    assert summary["verdict"] == "passed"
    assert summary["owned_ray_tmp"]["status"] == "stopped"
    ray_path = Path(summary["owned_ray_tmp"]["path"])
    assert len(os.fsencode(str(ray_path))) <= RAY_TMP_PATH_MAX_BYTES
    assert not ray_path.exists()
    start_env = next(env for command, env in executor.calls if command == "fake-start")
    run_env = next(env for command, env in executor.calls if command == "fake-request")
    assert start_env["RAY_TMPDIR"] == run_env["RAY_TMPDIR"] == str(ray_path)


def test_example_manifests_delegate_ray_tmp_ownership_to_the_common_runner():
    manifests = sorted(Path("omni_flow/examples").glob("*/ci/ci.yaml"))
    assert manifests
    for manifest in manifests:
        assert "RAY_TMPDIR" not in manifest.read_text(encoding="utf-8"), manifest
