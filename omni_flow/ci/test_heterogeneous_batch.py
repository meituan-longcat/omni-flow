import json
from pathlib import Path

import pytest

from omni_flow.ci.heterogeneous_batch import (
    HeterogeneousBatchError,
    validate_report,
)
from omni_flow.examples.benchmark.heterogeneous_fixtures import create_fixtures


def _report(tmp_path: Path, *, duplicate: bool = False) -> Path:
    results = []
    for request_id in range(4):
        request_dir = tmp_path / f"request-{request_id}"
        request_dir.mkdir()
        (request_dir / "prompt.txt").write_text(f"prompt {request_id}\n")
        value = b"same" if duplicate else f"output {request_id}".encode()
        (request_dir / "output.bin").write_bytes(value)
        results.append(
            {"request_id": request_id, "request_dir": str(request_dir), "ok": True}
        )
    path = tmp_path / "stress.json"
    path.write_text(
        json.dumps(
            {"passed": True, "requests": 4, "concurrency": 4, "results": results}
        )
    )
    return path


def test_heterogeneous_batch_requires_distinct_inputs_and_outputs(
    tmp_path: Path,
) -> None:
    result = validate_report(
        _report(tmp_path),
        expected_requests=4,
        expected_concurrency=4,
        identity_file="prompt.txt",
        artifact_files=["output.bin"],
    )
    assert result["passed"] is True
    assert result["distinct_identity_count"] == 4


def test_heterogeneous_batch_rejects_cross_request_duplicate_output(
    tmp_path: Path,
) -> None:
    with pytest.raises(HeterogeneousBatchError, match="not request-distinct"):
        validate_report(
            _report(tmp_path, duplicate=True),
            expected_requests=4,
            expected_concurrency=4,
            identity_file="prompt.txt",
            artifact_files=["output.bin"],
        )


def test_heterogeneous_fixture_catalog_supports_sixteen_distinct_images(
    tmp_path: Path,
) -> None:
    paths = create_fixtures(tmp_path / "inputs", count=16, size=64)

    assert len(paths) == 16
    assert len({path.read_bytes() for path in paths}) == 16
