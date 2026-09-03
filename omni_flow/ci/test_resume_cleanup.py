from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import yaml

from omni_flow.ci.cleanup import cleanup_runtime
from omni_flow.ci import pipeline
from omni_flow.ci.artifacts import ArtifactStore
from omni_flow.ci.context import RunContext
from omni_flow.ci.owned_ray_tmp import OwnedRayTempDirectory


def test_match_all_owned_cleanup_never_touches_a_foreign_marker():
    owned_environment = os.environ.copy()
    owned_environment["OMNI_CI_RUN_ID"] = "resume-owned-unit"
    foreign_environment = os.environ.copy()
    foreign_environment["OMNI_CI_RUN_ID"] = "resume-foreign-unit"
    owned = subprocess.Popen(["sleep", "30"], env=owned_environment)
    foreign = subprocess.Popen(["sleep", "30"], env=foreign_environment)
    try:
        report = cleanup_runtime(
            [],
            run_id="resume-owned-unit",
            cleanup_shm=False,
            match_all_owned=True,
        )
        owned.wait(timeout=5)
        assert owned.returncode is not None
        assert foreign.poll() is None
        assert {item["pid"] for item in report["matched_processes"]} == {owned.pid}
        assert report["match_all_owned"] is True
        assert report["global_ray_stop"] is False
    finally:
        if owned.poll() is None:
            owned.terminate()
            owned.wait(timeout=5)
        if foreign.poll() is None:
            foreign.terminate()
            foreign.wait(timeout=5)


def test_cleanup_never_deletes_paths_by_fuzzy_run_id_name():
    run_id = "a"
    foreign = Path(tempfile.mkdtemp(prefix=f"foreign-{run_id}-", dir="/tmp"))
    sentinel = foreign / "owned-by-someone-else"
    sentinel.write_text("preserve", encoding="utf-8")
    try:
        report = cleanup_runtime((), run_id=run_id, cleanup_shm=True)
        assert sentinel.read_text(encoding="utf-8") == "preserve"
        assert report["removed_shared_memory"] == []
        assert report["legacy_shared_memory_cleanup_skipped"] is True
    finally:
        shutil.rmtree(foreign)


def test_pipeline_resume_reclaims_exact_local_stage_before_preflight(tmp_path):
    manifest_path = tmp_path / "examples/model/ci.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "name": "resume_model",
                "runtime": {
                    "accelerator_cleanup": False,
                    "cleanup_shm": False,
                    "cleanup_patterns": ["this-pattern-is-intentionally-irrelevant"],
                },
                "deployments": {
                    "local": {
                        "strategy": "local",
                        "nodes": [{"id": "service", "start": "true"}],
                    }
                },
                "suites": [
                    {
                        "id": "smoke",
                        "trigger": "pr",
                        "level": "smoke",
                        "deployment": "local",
                        "runs": [{"id": "request", "command": "true"}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    stage = {
        "stage_id": "model.resume_model.smoke.deadbeef00",
        "name": "resume_model",
        "manifest": "examples/model/ci.yaml",
        "suite": "smoke",
        "suites": ["smoke"],
        "level": "smoke",
        "variant": "local",
        "trigger": "pr",
        "artifact_key": "model-deadbeef00",
    }
    stage_run_id = pipeline._stage_run_id("resume-pipeline", stage)
    stage_parent = (
        tmp_path / "artifacts/resume-pipeline/models/resume_model/model-deadbeef00"
    )
    ray_tmp = OwnedRayTempDirectory(
        ArtifactStore(
            RunContext(
                stage_run_id,
                stage_parent,
                "resume_model",
                "local",
                "smoke",
            )
        )
    )
    ray_tmp.start()
    foreign_ray_tmp = OwnedRayTempDirectory(
        ArtifactStore(
            RunContext(
                "foreign-stage-run",
                tmp_path / "artifacts/foreign",
                "resume_model",
                "local",
                "smoke",
            )
        )
    )
    foreign_ray_tmp.start()
    environment = os.environ.copy()
    environment["OMNI_CI_RUN_ID"] = stage_run_id
    process = subprocess.Popen(["sleep", "30"], env=environment)
    try:
        report = pipeline._resume_reclaim_local_stages(
            tmp_path,
            tmp_path / "artifacts/resume-pipeline",
            "resume-pipeline",
            [stage],
        )
        process.wait(timeout=5)
        assert report["passed"] is True
        assert report["stages"][0]["status"] == "reclaimed"
        assert report["stages"][0]["port_release"]["status"] == "not_required"
        assert report["stages"][0]["run_id"] == stage_run_id
        assert {
            item["pid"]
            for item in report["stages"][0]["processes"]["matched_processes"]
        } == {process.pid}
        assert report["stages"][0]["owned_ray_tmp"]["status"] == "stopped"
        assert not ray_tmp.path.exists()
        assert foreign_ray_tmp.path.is_dir()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        if foreign_ray_tmp.path.exists() or foreign_ray_tmp.path.is_symlink():
            foreign_ray_tmp.stop()


def test_pipeline_resume_fails_closed_while_declared_port_is_occupied(tmp_path):
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    port = held.getsockname()[1]
    held.listen()
    manifest_path = tmp_path / "examples/model/ci.yaml"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "name": "resume_port_model",
                "runtime": {"accelerator_cleanup": False, "cleanup_shm": False},
                "deployments": {
                    "local": {
                        "strategy": "local",
                        "managed_redis": False,
                        "cleanup_timeout_s": 0.1,
                        "nodes": [
                            {
                                "id": "service",
                                "start": "true",
                                "service_ports": [port],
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
                        "runs": [{"id": "request", "command": "true"}],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    stage = {
        "stage_id": "model.resume_port_model.smoke.deadbeef00",
        "name": "resume_port_model",
        "manifest": "examples/model/ci.yaml",
        "suite": "smoke",
        "suites": ["smoke"],
        "level": "smoke",
        "variant": "local",
        "trigger": "pr",
        "artifact_key": "model-deadbeef00",
    }
    try:
        report = pipeline._resume_reclaim_local_stages(
            tmp_path,
            tmp_path / "artifacts/resume-port-pipeline",
            "resume-port-pipeline",
            [stage],
        )
    finally:
        held.close()

    assert report["passed"] is False
    assert report["stages"][0]["status"] == "cleanup_failed"
    release = report["stages"][0]["port_release"]
    assert release["status"] == "timeout"
    assert release["occupied_ports"] == [port]
