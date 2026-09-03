#!/usr/bin/env python3
"""Validate the shared input-asset catalog and stored checksums."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


ASSET_ROOT = Path(__file__).resolve().parent
MANIFEST = ASSET_ROOT / "manifest.yaml"
MEDIA_KINDS = {"image", "audio", "video"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("asset manifest must be a mapping")
    return payload


def validate_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    root = path.resolve().parent
    payload = load_manifest(path)
    errors: list[str] = []
    if payload.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    policy = payload.get("policy") or {}
    forbidden = {str(value) for value in policy.get("forbidden_path_segments") or []}
    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        errors.append("assets must be a non-empty list")
        assets = []
    seen: set[str] = set()
    stored = generated = 0
    for index, asset in enumerate(assets):
        label = f"assets[{index}]"
        if not isinstance(asset, dict):
            errors.append(f"{label} must be a mapping")
            continue
        asset_id = str(asset.get("id") or "")
        if not asset_id:
            errors.append(f"{label}.id is required")
        elif asset_id in seen:
            errors.append(f"duplicate asset id: {asset_id}")
        seen.add(asset_id)
        kind = asset.get("kind")
        if kind not in MEDIA_KINDS:
            errors.append(f"{asset_id or label}: unsupported kind {kind!r}")
        if not asset.get("mime_type") or not isinstance(asset.get("metadata"), dict):
            errors.append(f"{asset_id or label}: mime_type and metadata are required")
        if not str(asset.get("description") or "").strip():
            errors.append(f"{asset_id or label}: description is required")
        if not isinstance(asset.get("labels"), list) or not asset.get("labels"):
            errors.append(f"{asset_id or label}: labels must be a non-empty list")
        source = asset.get("source")
        if not isinstance(source, dict) or not source.get("origin") or not source.get("license"):
            errors.append(f"{asset_id or label}: source origin/license are required")

        relative = asset.get("path")
        recipe = asset.get("generated")
        if bool(relative) == bool(recipe):
            errors.append(f"{asset_id or label}: set exactly one of path or generated")
            continue
        if relative:
            stored += 1
            relative_path = Path(str(relative))
            if relative_path.is_absolute() or ".." in relative_path.parts:
                errors.append(f"{asset_id}: path must remain below the asset root")
                continue
            if forbidden.intersection(relative_path.parts):
                errors.append(f"{asset_id}: path contains a forbidden output segment")
            if len(relative_path.parts) != 2 or relative_path.parts[0] != kind:
                errors.append(
                    f"{asset_id}: stored media paths must be flat <kind>/<filename>"
                )
            if asset_id.count("/") != 1 or not asset_id.startswith(f"{kind}/"):
                errors.append(f"{asset_id}: ID must be model-independent <kind>/<name>")
            file_path = (root / relative_path).resolve()
            if root not in file_path.parents or not file_path.is_file():
                errors.append(f"{asset_id}: missing file {relative_path}")
                continue
            actual_size = file_path.stat().st_size
            if int(asset.get("bytes", -1)) != actual_size:
                errors.append(f"{asset_id}: byte size mismatch")
            expected_hash = str(asset.get("sha256") or "")
            if len(expected_hash) != 64 or sha256_file(file_path) != expected_hash:
                errors.append(f"{asset_id}: sha256 mismatch")
        else:
            generated += 1
            if not isinstance(recipe, dict):
                errors.append(f"{asset_id}: generated recipe must be a mapping")
                continue
            script = Path(str(recipe.get("script") or ""))
            script_path = root / script
            if script.is_absolute() or ".." in script.parts or not script_path.is_file():
                errors.append(f"{asset_id}: generated script is missing or unsafe")
            elif sha256_file(script_path) != str(recipe.get("script_sha256") or ""):
                errors.append(f"{asset_id}: generated script sha256 mismatch")
            if not recipe.get("output_name"):
                errors.append(f"{asset_id}: generated.output_name is required")

    truth_config = payload.get("ground_truth") or {}
    truth_relative = Path(str(truth_config.get("path") or ""))
    truth_path = root / truth_relative
    bound_assets: set[str] = set()
    truth_count = 0
    if (
        not truth_relative.parts
        or truth_relative.is_absolute()
        or ".." in truth_relative.parts
        or not truth_path.is_file()
    ):
        errors.append("ground_truth.path must name a JSONL file below the asset root")
    else:
        truth_ids: set[str] = set()
        for line_number, line in enumerate(truth_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                truth = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(f"ground truth line {line_number} is invalid JSON: {error}")
                continue
            truth_count += 1
            truth_id = str(truth.get("id") or "")
            if not truth_id or truth_id in truth_ids:
                errors.append(f"ground truth line {line_number} has a missing/duplicate id")
            truth_ids.add(truth_id)
            references = truth.get("asset_ids")
            if not isinstance(references, list) or not references:
                errors.append(f"ground truth {truth_id or line_number} has no asset_ids")
                continue
            unknown = {str(value) for value in references} - seen
            if unknown:
                errors.append(
                    f"ground truth {truth_id}: unknown asset IDs {sorted(unknown)}"
                )
            bound_assets.update(str(value) for value in references)
            if "accuracy_eligible" not in truth or not isinstance(
                truth.get("scoring"), dict
            ):
                errors.append(
                    f"ground truth {truth_id}: scoring and accuracy_eligible are required"
                )
            if "video/synthetic-motion-v1" in references and truth.get(
                "accuracy_eligible"
            ) is not False:
                errors.append("synthetic video ground truth must not be accuracy eligible")
        missing_truth = seen - bound_assets
        if missing_truth:
            errors.append(f"assets without ground truth bindings: {sorted(missing_truth)}")

    return {
        "schema_version": 1,
        "valid": not errors,
        "manifest": str(path.resolve()),
        "asset_count": len(assets),
        "stored_count": stored,
        "generated_count": generated,
        "ground_truth_count": truth_count,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    report = validate_manifest(args.manifest)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
