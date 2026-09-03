#!/usr/bin/env python3
"""Check availability of external benchmark datasets without loading samples."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

try:
    from omni_flow.examples.benchmark.dataset_manager import (
        DEFAULT_REGISTRY,
        load_registry as load_source_registry,
        verify_source,
    )
except ModuleNotFoundError:  # Direct execution by an absolute script path.
    from dataset_manager import (
        DEFAULT_REGISTRY,
        load_registry as load_source_registry,
        verify_source,
    )


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "datasets.yaml"


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"dataset manifest must be a mapping: {path}")
    return payload


def default_data_root(manifest: dict[str, Any]) -> Path:
    config = manifest["data_root"]
    environment = str(config["environment"])
    return Path(os.environ.get(environment, str(config["local_default"]))).expanduser()


def scan_datasets(
    data_root: Path,
    manifest: dict[str, Any],
    sources_manifest: dict[str, Any] | None = None,
    *,
    require_source_receipt: bool = False,
) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    source_entries = (sources_manifest or {}).get("sources") or {}
    unregistered: list[str] = []
    unreceipted: list[str] = []
    for name, config in manifest["datasets"].items():
        subdir = config.get("data_subdir")
        if subdir is None:
            datasets[name] = {
                "available": True,
                "external_data": False,
                "root": None,
                "requirements": [],
            }
            continue
        root = data_root / str(subdir)
        requirements = []
        for pattern in config.get("required_globs") or []:
            files = [path for path in sorted(root.glob(str(pattern))) if path.is_file()]
            requirements.append(
                {
                    "pattern": str(pattern),
                    "file_count": len(files),
                    "bytes": sum(path.stat().st_size for path in files),
                    "available": bool(files),
                }
            )
        datasets[name] = {
            "available": root.is_dir()
            and bool(requirements)
            and all(item["available"] for item in requirements),
            "external_data": True,
            "root": str(root.resolve()),
            "requirements": requirements,
        }
        if sources_manifest is not None:
            source = source_entries.get(name)
            if source is None:
                unregistered.append(name)
                datasets[name]["source"] = {"registered": False}
            else:
                source_state = verify_source(
                    name,
                    source,
                    data_root,
                    hash_receipt_content=require_source_receipt,
                )
                datasets[name]["source"] = {
                    "registered": True,
                    "revision": source_state["source_revision"],
                    "receipt_status": source_state["receipt_status"],
                    "license": source_state["license"],
                    "warnings": source_state["warnings"],
                }
                if source_state["receipt_status"] != "valid":
                    unreceipted.append(name)
    missing = [name for name, value in datasets.items() if not value["available"]]
    source_gate_failed = bool(unregistered) or (
        require_source_receipt and bool(unreceipted)
    )
    return {
        "contract_version": 1,
        "data_root": str(data_root.resolve()),
        "all_available": not missing and not source_gate_failed,
        "missing": missing,
        "source_registry_checked": sources_manifest is not None,
        "require_source_receipt": require_source_receipt,
        "all_receipted": not unregistered and not unreceipted,
        "unregistered_sources": unregistered,
        "unreceipted_sources": unreceipted,
        "datasets": datasets,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--sources", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--require-source-receipt",
        action="store_true",
        help="fail external datasets without a pinned-source manager receipt",
    )
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    sources_manifest = load_source_registry(args.sources)
    data_root = args.data_root or default_data_root(manifest)
    report = scan_datasets(
        data_root,
        manifest,
        sources_manifest,
        require_source_receipt=args.require_source_receipt,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["all_available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
