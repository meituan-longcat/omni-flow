from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from omni_flow.ci import static as static_module


def test_static_environment_normalizes_loopback_proxy_exclusions():
    environment = {
        "NO_PROXY": "metadata.internal,127.0.0.1",
        "no_proxy": "",
        "HTTP_PROXY": "http://proxy.invalid:3128",
    }

    static_module._ensure_loopback_no_proxy(environment)

    assert environment["NO_PROXY"] == environment["no_proxy"]
    assert environment["NO_PROXY"].split(",") == [
        "metadata.internal",
        "127.0.0.1",
        "localhost",
        "::1",
    ]
    assert environment["HTTP_PROXY"] == "http://proxy.invalid:3128"


def test_static_timeout_is_checkpointed_and_later_files_continue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repository = tmp_path / "repo"
    repository.mkdir()
    (repository / "test_hangs.py").write_text(
        "import time\n\ndef test_hangs():\n    time.sleep(30)\n", encoding="utf-8"
    )
    (repository / "test_passes.py").write_text(
        "def test_passes():\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repository,
        check=True,
    )

    @contextmanager
    def fake_snapshot(
        root, run_id, source_files=None, submodule_files=None, *, ownership=None
    ):
        yield root

    def fake_environment(
        root, source_root, run_id, redis_binary, shm_root, *, ownership
    ):
        owned_shm = ownership.create_directory(
            "shm", Path(ownership.allowed_parents["shm"])
        )
        environment = os.environ.copy()
        environment.update(ownership.child_environment)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        return environment, None, owned_shm

    real_run_file = static_module._run_file
    run_calls: list[str] = []

    def bounded_run(root, path, python, environment, artifact_root, timeout):
        run_calls.append(path)
        effective_timeout = 0.1 if path == "test_hangs.py" else 10
        return real_run_file(
            root, path, python, environment, artifact_root, effective_timeout
        )

    monkeypatch.setattr(static_module, "repository_submodule_files", lambda _root: [])
    monkeypatch.setattr(static_module, "_snapshot_worktree", fake_snapshot)
    monkeypatch.setattr(static_module, "_environment", fake_environment)
    monkeypatch.setattr(static_module, "_find_redis", lambda _explicit=None: None)
    monkeypatch.setattr(static_module, "_stop_redis", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(static_module, "_run_file", bounded_run)

    artifact_base = tmp_path / "artifacts"
    arguments = [
        "--root",
        str(repository),
        "--artifact-root",
        str(artifact_base),
        "--run-id",
        "stage",
        "--python",
        sys.executable,
        "--timeout",
        "10",
        "--collection-timeout",
        "30",
        "--shm-root",
        str(tmp_path / "runtime-shm"),
    ]
    assert static_module.main(arguments) == 1

    run_root = artifact_base / "stage"
    summary = json.loads((run_root / "summary.json").read_text())
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    assert summary["verdict"] == "failed"
    assert "failure" not in summary
    assert [item["path"] for item in summary["files"]] == [
        "test_hangs.py",
        "test_passes.py",
    ]
    assert summary["files"][0]["timed_out"] is True
    assert summary["files"][0]["errors"] == 1
    assert summary["files"][1]["passed"] is True
    assert set(checkpoint["execution"]) == {"test_hangs.py", "test_passes.py"}
    aggregate = ET.parse(run_root / "junit.xml").getroot()
    assert sum(int(suite.get("errors", "0")) for suite in aggregate) == 1

    run_calls.clear()
    assert static_module.main([*arguments, "--resume"]) == 1
    assert run_calls == ["test_hangs.py"]
    resumed = json.loads((run_root / "summary.json").read_text())
    assert resumed["files"][0]["timed_out"] is True
    assert resumed["files"][0]["errors"] == 1
    timeout_junit = run_root / resumed["files"][0]["junit"]
    assert timeout_junit.with_suffix(".previous.xml").is_file()


from omni_flow.ci import pipeline


def test_interrupted_static_runtime_reclaims_only_exact_token(tmp_path: Path):
    artifact_root = tmp_path / "artifacts/static/stage"
    runtime_parent = tmp_path / "runtime"
    token = "1" * 32
    ownership = static_module._StaticRuntimeOwnership(
        artifact_root,
        "stage",
        token,
        temp_parent=runtime_parent,
        shm_parent=runtime_parent,
    )
    ownership.begin()
    resources = {
        kind: ownership.create_directory(kind, runtime_parent)
        for kind in ("snapshot", "redis", "shm")
    }
    for path in resources.values():
        (path / "owned-data").write_text("fixture", encoding="utf-8")

    owned_environment = os.environ.copy()
    owned_environment.update(ownership.child_environment)
    foreign_environment = os.environ.copy()
    foreign_environment.update(
        {
            static_module._STATIC_TOKEN_ENV: "2" * 32,
            static_module._STATIC_ARTIFACT_ENV: str(artifact_root.resolve()),
        }
    )
    owned = subprocess.Popen(["sleep", "30"], env=owned_environment)
    foreign = subprocess.Popen(["sleep", "30"], env=foreign_environment)
    try:
        report = static_module._reclaim_static_runtime(
            artifact_root,
            "stage",
            temp_parent=runtime_parent,
            shm_parent=runtime_parent,
        )
        owned.wait(timeout=5)

        assert report["status"] == "reclaimed"
        assert {item["pid"] for item in report["processes"]} == {owned.pid}
        assert set(report["removed"]) == {"snapshot", "redis", "shm"}
        assert not (artifact_root / static_module._STATIC_OWNERSHIP_FILE).exists()
        assert all(not path.exists() for path in resources.values())
        assert foreign.poll() is None
    finally:
        if owned.poll() is None:
            owned.terminate()
            owned.wait(timeout=5)
        if foreign.poll() is None:
            foreign.terminate()
            foreign.wait(timeout=5)


def test_static_reclaim_refuses_mismatched_directory_marker(tmp_path: Path):
    artifact_root = tmp_path / "artifacts/static/stage"
    runtime_parent = tmp_path / "runtime"
    ownership = static_module._StaticRuntimeOwnership(
        artifact_root,
        "stage",
        "3" * 32,
        temp_parent=runtime_parent,
        shm_parent=runtime_parent,
    )
    ownership.begin()
    snapshot = ownership.create_directory("snapshot", runtime_parent)
    marker_path = snapshot / static_module._STATIC_RESOURCE_MARKER
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["token"] = "4" * 32
    static_module._atomic_json(marker_path, marker)
    static_module._atomic_json(ownership._sidecar_path("snapshot"), marker)

    with pytest.raises(RuntimeError, match="unauthenticated snapshot ownership path"):
        static_module._reclaim_static_runtime(
            artifact_root,
            "stage",
            temp_parent=runtime_parent,
            shm_parent=runtime_parent,
        )

    assert snapshot.is_dir()
    assert (artifact_root / static_module._STATIC_OWNERSHIP_FILE).is_file()


def test_static_reclaim_never_trusts_an_unrelated_recorded_owner(tmp_path: Path):
    artifact_root = tmp_path / "artifacts/static/stage"
    runtime_parent = tmp_path / "runtime"
    ownership = static_module._StaticRuntimeOwnership(
        artifact_root,
        "stage",
        "5" * 32,
        temp_parent=runtime_parent,
        shm_parent=runtime_parent,
    )
    ownership.begin()
    ownership.create_directory("snapshot", runtime_parent)
    foreign = subprocess.Popen(["sleep", "30"])
    try:
        ownership.state["owner"] = static_module._process_identity(foreign.pid)
        ownership._write()

        report = static_module._reclaim_static_runtime(
            artifact_root,
            "stage",
            temp_parent=runtime_parent,
            shm_parent=runtime_parent,
        )

        assert report["owner"]["status"] == "not_running_or_identity_changed"
        assert foreign.poll() is None
    finally:
        if foreign.poll() is None:
            foreign.terminate()
            foreign.wait(timeout=5)


def test_static_collection_cache_requires_both_owned_logs(tmp_path: Path):
    item = {
        "stdout": "collection/test.stdout.txt",
        "stderr": "collection/test.stderr.txt",
    }
    stdout = tmp_path / item["stdout"]
    stderr = tmp_path / item["stderr"]
    stdout.parent.mkdir(parents=True)
    stdout.write_text("1 test collected\n", encoding="utf-8")

    assert not static_module._collection_artifacts_complete(tmp_path, item)
    stderr.write_text("", encoding="utf-8")
    item["artifact_sha256"] = {
        "stdout": static_module._file_sha256(stdout),
        "stderr": static_module._file_sha256(stderr),
    }
    assert static_module._collection_artifacts_complete(tmp_path, item)
    assert not static_module._collection_artifacts_complete(
        tmp_path, {"stdout": str(stdout), "stderr": str(stderr)}
    )


def test_static_signal_handler_unwinds_as_an_interruption():
    with pytest.raises(static_module._StaticTermination) as caught:
        with static_module._static_termination_signals():
            os.kill(os.getpid(), static_module.signal.SIGTERM)

    assert caught.value.signum == static_module.signal.SIGTERM


def test_static_artifact_lock_refuses_concurrent_takeover(tmp_path: Path):
    artifact_root = tmp_path / "artifacts/static/stage"
    first = static_module._acquire_static_run_lock(artifact_root, "stage")
    try:
        with pytest.raises(RuntimeError, match="already active"):
            static_module._acquire_static_run_lock(artifact_root, "stage")
    finally:
        static_module._release_static_run_lock(first)

    second = static_module._acquire_static_run_lock(artifact_root, "stage")
    static_module._release_static_run_lock(second)


def test_static_main_interrupt_then_resume_reuses_only_completed_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repository = tmp_path / "repository"
    repository.mkdir()
    for name in ("test_a.py", "test_b.py"):
        (repository / name).write_text(
            "def test_ok():\n    assert True\n", encoding="utf-8"
        )
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=CI",
            "-c",
            "user.email=ci@example.invalid",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=repository,
        check=True,
    )
    artifact_base = tmp_path / "artifacts"
    collection_calls: list[str] = []

    class _StoppedProcess:
        def poll(self):
            return 0

    @contextmanager
    def fake_snapshot(root, run_id, source_files, submodule_files, *, ownership):
        ownership.create_directory(
            "snapshot", Path(ownership.allowed_parents["snapshot"])
        )
        try:
            yield root
        finally:
            ownership.remove_directory("snapshot")

    def fake_environment(
        root, source_root, run_id, redis_binary, shm_root, *, ownership
    ):
        redis_root = ownership.create_directory(
            "redis", Path(ownership.allowed_parents["redis"])
        )
        shm = ownership.create_directory("shm", Path(ownership.allowed_parents["shm"]))
        return ownership.child_environment, (_StoppedProcess(), redis_root), shm

    def collection_result(path: str, artifact_root: Path) -> dict[str, object]:
        key = static_module._path_key(path)
        stdout = artifact_root / "collection" / f"{key}.stdout.txt"
        stderr = artifact_root / "collection" / f"{key}.stderr.txt"
        static_module._write_text(stdout, "1 test collected\n")
        static_module._write_text(stderr, "")
        return {
            "path": path,
            "passed": True,
            "returncode": 0,
            "test_count": 1,
            "duration_ms": 1,
            "empty_test_file": False,
            "execution_mode": "pytest_collection",
            "stdout": str(stdout.relative_to(artifact_root)),
            "stderr": str(stderr.relative_to(artifact_root)),
            "artifact_sha256": {
                "stdout": static_module._file_sha256(stdout),
                "stderr": static_module._file_sha256(stderr),
            },
        }

    def first_collect(root, path, python, environment, artifact_root, timeout):
        collection_calls.append(path)
        if path == "test_b.py":
            raise static_module._StaticTermination(static_module.signal.SIGTERM)
        return collection_result(path, artifact_root)

    def resumed_collect(root, path, python, environment, artifact_root, timeout):
        collection_calls.append(path)
        return collection_result(path, artifact_root)

    def fake_run(root, path, python, environment, artifact_root, timeout):
        key = static_module._path_key(path)
        junit = artifact_root / "junit" / f"{key}.xml"
        junit.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(
            ET.Element("testsuite", tests="1", failures="0", errors="0", skipped="0")
        ).write(junit, encoding="utf-8", xml_declaration=True)
        stdout = artifact_root / "execution" / f"{key}.stdout.txt"
        stderr = artifact_root / "execution" / f"{key}.stderr.txt"
        static_module._write_text(stdout, "")
        static_module._write_text(stderr, "")
        return {
            "path": path,
            "passed": True,
            "returncode": 0,
            "duration_ms": 1,
            "tests": 1,
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "skip_reasons": {},
            "empty_test_file": False,
            "execution_mode": "pytest",
            "junit": str(junit.relative_to(artifact_root)),
            "stdout": str(stdout.relative_to(artifact_root)),
            "stderr": str(stderr.relative_to(artifact_root)),
            "artifact_sha256": {
                "junit": static_module._file_sha256(junit),
                "stdout": static_module._file_sha256(stdout),
                "stderr": static_module._file_sha256(stderr),
            },
        }

    monkeypatch.setattr(static_module, "repository_submodule_files", lambda _root: [])
    monkeypatch.setattr(static_module, "_snapshot_worktree", fake_snapshot)
    monkeypatch.setattr(static_module, "_environment", fake_environment)
    monkeypatch.setattr(static_module, "_collect_file", first_collect)
    monkeypatch.setattr(static_module, "_run_file", fake_run)
    arguments = [
        "--root",
        str(repository),
        "--artifact-root",
        str(artifact_base),
        "--run-id",
        "stage",
        "--python",
        sys.executable,
        "--shm-root",
        str(tmp_path / "runtime-shm"),
    ]

    assert static_module.main(arguments) == 143
    interrupted = json.loads((artifact_base / "stage/summary.json").read_text())
    assert interrupted["interrupted"] is True
    assert collection_calls == ["test_a.py", "test_b.py"]
    assert not (artifact_base / "stage/runtime_ownership.json").exists()
    assert not list((tmp_path / "runtime-shm").iterdir())

    collection_calls.clear()
    monkeypatch.setattr(static_module, "_collect_file", resumed_collect)
    assert static_module.main([*arguments, "--resume"]) == 0
    resumed = json.loads((artifact_base / "stage/summary.json").read_text())
    assert resumed["verdict"] == "passed"
    assert collection_calls == ["test_b.py"]
    assert [item["path"] for item in resumed["files"]] == ["test_a.py", "test_b.py"]


def test_pipeline_ctrl_c_reports_interruption_without_checkpointing_static(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0",
                "artifact_root": str(tmp_path / "artifacts"),
                "static": {"enabled": True},
                "coverage": {"enabled": False},
                "discovery": {
                    "root": str(tmp_path / "examples"),
                    "run_by_default": False,
                },
                "baseline": {"mode": "compare"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline, "_git_root", lambda _path: tmp_path)
    monkeypatch.setattr(pipeline, "current_git_sha", lambda _root: "a" * 40)
    monkeypatch.setattr(
        pipeline, "discover_example_stages", lambda *_args, **_kwargs: []
    )
    monkeypatch.setattr(
        pipeline, "_pipeline_fingerprint", lambda *_args, **_kwargs: "fp"
    )
    monkeypatch.setattr(
        pipeline,
        "_source_state",
        lambda _root: {"dirty": False, "entry_count": 0, "digest": "source"},
    )
    monkeypatch.setattr(
        pipeline,
        "run_preflight",
        lambda *_args, **_kwargs: {
            "passed": True,
            "machine_fingerprint": "machine",
            "checks": [],
        },
    )
    monkeypatch.setattr(
        pipeline,
        "_execute_static",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    run_id = "pipeline-interrupt-unit"
    assert (
        pipeline.main(
            ["--config", str(config_path), "--run-id", run_id, "--static-only"]
        )
        == 130
    )

    run_root = tmp_path / "artifacts" / run_id
    summary = json.loads((run_root / "summary.json").read_text())
    checkpoint = json.loads((run_root / "checkpoint.json").read_text())
    assert summary["interrupted"] is True
    assert summary["stages"][-1] == {"name": "static", "verdict": "interrupted"}
    assert "--resume pipeline-interrupt-unit" in summary["failure"]
    assert "static" not in checkpoint["stages"]


def test_pipeline_static_executor_forwards_interrupt_before_escalation(tmp_path: Path):
    ready = tmp_path / "ready"
    cleaned = tmp_path / "cleaned"
    code = (
        "import pathlib,signal,time,sys;"
        f"ready=pathlib.Path({str(ready)!r});"
        f"cleaned=pathlib.Path({str(cleaned)!r});"
        "signal.signal(signal.SIGINT,lambda *_:(cleaned.write_text('yes'),sys.exit(130)));"
        "ready.write_text('yes');"
        "time.sleep(30)"
    )

    def interrupt_when_ready():
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not ready.exists():
            time.sleep(0.01)
        os.kill(os.getpid(), pipeline.signal.SIGINT)

    sender = threading.Thread(target=interrupt_when_ready)
    sender.start()
    try:
        with pytest.raises(pipeline._PipelineStaticSignal) as caught:
            pipeline._execute_static([sys.executable, "-c", code], tmp_path)
    finally:
        sender.join(timeout=5)

    assert caught.value.signum == pipeline.signal.SIGINT
    assert cleaned.read_text(encoding="utf-8") == "yes"


def test_pipeline_static_resume_rejects_tampered_artifact(tmp_path: Path):
    root = tmp_path / "static/stage"
    (root / "junit").mkdir(parents=True)
    (root / "execution").mkdir()
    (root / "collection").mkdir()
    junit = root / "junit/test.xml"
    aggregate = root / "junit.xml"
    stdout = root / "execution/test.stdout.txt"
    stderr = root / "execution/test.stderr.txt"
    collection_stdout = root / "collection/test.stdout.txt"
    collection_stderr = root / "collection/test.stderr.txt"
    valid_xml = b"<?xml version='1.0'?><testsuite tests='1'/>"
    junit.write_bytes(valid_xml)
    aggregate.write_bytes(valid_xml)
    stdout.write_text("ok", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    collection_stdout.write_text("collected", encoding="utf-8")
    collection_stderr.write_text("", encoding="utf-8")
    item = {
        "path": "test.py",
        "passed": True,
        "junit": "junit/test.xml",
        "stdout": "execution/test.stdout.txt",
        "stderr": "execution/test.stderr.txt",
        "artifact_sha256": {
            "junit": static_module._file_sha256(junit),
            "stdout": static_module._file_sha256(stdout),
            "stderr": static_module._file_sha256(stderr),
        },
    }
    collection_item = {
        "path": "test.py",
        "passed": True,
        "stdout": "collection/test.stdout.txt",
        "stderr": "collection/test.stderr.txt",
        "artifact_sha256": {
            "stdout": static_module._file_sha256(collection_stdout),
            "stderr": static_module._file_sha256(collection_stderr),
        },
    }
    (root / "summary.json").write_text(
        json.dumps(
            {"verdict": "passed", "collection": [collection_item], "files": [item]}
        ),
        encoding="utf-8",
    )

    assert pipeline._static_artifacts_complete(root / "summary.json")
    stdout.write_text("tampered", encoding="utf-8")
    assert not pipeline._static_artifacts_complete(root / "summary.json")


def test_pipeline_run_lock_refuses_same_run_root(tmp_path: Path):
    run_root = tmp_path / "artifacts/run"
    first = pipeline._acquire_pipeline_run_lock(run_root, "run")
    try:
        with pytest.raises(RuntimeError, match="already active"):
            pipeline._acquire_pipeline_run_lock(run_root, "run")
    finally:
        pipeline._release_pipeline_run_lock(first)


def test_pipeline_run_lock_uses_private_uid_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(pipeline.tempfile, "gettempdir", lambda: str(tmp_path))
    first = pipeline._acquire_pipeline_run_lock(tmp_path / "run", "run")
    try:
        lock_dir = tmp_path / f"omni-ci-pipeline-locks-{os.geteuid()}"
        assert first.name.startswith(str(lock_dir))
        assert lock_dir.stat().st_mode & 0o777 == 0o700
    finally:
        pipeline._release_pipeline_run_lock(first)


def test_static_environment_remaps_source_packages_without_importing_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    source = tmp_path / 'source'
    snapshot = tmp_path / 'snapshot'
    external = tmp_path / 'external'
    for root, value in ((source, 'mutable'), (snapshot, 'frozen')):
        package = root / 'nested/python'
        package.mkdir(parents=True)
        (package / 'isolated_probe.py').write_text(f'VALUE = {value!r}\n')
    external.mkdir()
    (external / 'external_probe.py').write_text('VALUE = "external"\n')
    monkeypatch.setenv('PYTHONPATH', os.pathsep.join((
        str(source / 'nested/python'), str(external), str(source))))
    with monkeypatch.context() as patch:
        patch.setattr(static_module, '_find_redis', lambda binary: 'unused-redis')
        patch.setattr(static_module, '_wait_port', lambda *args: None)
        patch.setattr(static_module.subprocess, 'Popen', lambda *args, **kwargs: object())
        environment, _, _ = static_module._environment(
            snapshot, source, 'source-path-test', None, str(tmp_path))
    paths = environment['PYTHONPATH'].split(os.pathsep)
    assert str(source / 'nested/python') not in paths
    assert str(snapshot / 'nested/python') in paths
    assert str(external) in paths
    assert paths.count(str(snapshot)) == 1
    result = subprocess.run(
        [sys.executable, '-c',
         'import isolated_probe, external_probe; '
         'assert isolated_probe.VALUE == "frozen"; '
         'assert external_probe.VALUE == "external"'],
        cwd=tmp_path, env=environment, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
