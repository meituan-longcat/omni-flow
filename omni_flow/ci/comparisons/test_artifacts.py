from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omni_flow.ci.comparisons.artifacts import capture_artifact_subset


def test_capture_artifact_subset_verifies_and_copies_prefix(tmp_path: Path) -> None:
    source = tmp_path / "source"
    files = source / "files"
    files.mkdir(parents=True)
    samples = []
    for index, payload in enumerate((b"first", b"second", b"third")):
        artifact = files / f"{index}.wav"
        artifact.write_bytes(payload)
        samples.append({
            "sample_id": f"request-{index:06d}",
            "path": f"files/{index}.wav",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "reference": f"reference-{index}",
            "prompt": f"prompt-{index}",
        })
    manifest = source / "artifacts.json"
    manifest.write_text(json.dumps({
        "schema_version": "1.0",
        "modality": "audio",
        "sample_count": 3,
        "samples": samples,
    }))

    output = tmp_path / "subset"
    destination = capture_artifact_subset(
        source_manifest=manifest,
        output_dir=output,
        modality="audio",
        source_run_id="fixed16-c8",
        sample_count=2,
    )

    captured = json.loads(destination.read_text())
    assert captured["sample_count"] == 2
    assert [item["sample_id"] for item in captured["samples"]] == [
        "request-000000",
        "request-000001",
    ]
    assert [
        (output / item["path"]).read_bytes() for item in captured["samples"]
    ] == [b"first", b"second"]
