#!/usr/bin/env python3
"""List, verify, and explicitly download pinned external benchmark datasets.

The source repository contains only ``sources.yaml`` and evaluator code. Real
dataset payloads are always materialized below the external data root. Downloads
use a stable staging directory so interrupted Hugging Face or HTTP transfers can
resume, then rename the completed directory into place atomically.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO, Iterator
from urllib.parse import urlsplit

import yaml

# Support invocation by file path as well as python -m.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


ROOT = Path(__file__).resolve().parent
DEFAULT_REGISTRY = ROOT / "sources.yaml"
RECEIPT_NAME = ".omni-flow-source-receipt.json"
PARTIAL_MARKER = ".omni-flow-partial.json"
LARGE_SIZE_CLASSES = {"large", "xlarge"}
PINNED_REVISION = re.compile(r"^[0-9a-f]{40}$")
HF_REPO_ID = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
GOOGLE_DRIVE_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class DatasetManagerError(RuntimeError):
    """An actionable registry, verification, or download error."""


def _safe_relative(value: str, *, label: str, allow_glob: bool = False) -> str:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value:
        raise DatasetManagerError(
            f"{label} must be a safe relative POSIX path: {value!r}"
        )
    if not allow_glob and any(character in value for character in "*?["):
        raise DatasetManagerError(f"{label} cannot contain glob characters: {value!r}")
    return value


def _contained(root: Path, value: Path, *, label: str) -> Path:
    resolved_root = root.resolve()
    resolved_value = value.resolve()
    try:
        resolved_value.relative_to(resolved_root)
    except ValueError as error:
        raise DatasetManagerError(
            f"{label} resolves outside data root: {resolved_value}"
        ) from error
    # Retain the lexical path after checking its resolved destination. Callers
    # can then still detect and reject a symlink at the final path component.
    return value.absolute()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for candidate in path.rglob("*"):
        if candidate.is_file() and not candidate.is_symlink():
            total += candidate.stat().st_size
    return total


def _reject_symlinks(path: Path) -> None:
    links = [candidate for candidate in path.rglob("*") if candidate.is_symlink()]
    if links:
        raise DatasetManagerError(f"download tree contains a symlink: {links[0]}")


def _normalize_proxy_environment() -> None:
    """Honor populated standard proxy variables when lowercase aliases are empty."""
    for lowercase, uppercase in (
        ("http_proxy", "HTTP_PROXY"),
        ("https_proxy", "HTTPS_PROXY"),
    ):
        if not os.environ.get(lowercase) and os.environ.get(uppercase):
            os.environ[lowercase] = os.environ[uppercase]


def load_registry(path: Path = DEFAULT_REGISTRY) -> dict[str, Any]:
    """Load and validate every security-sensitive registry field."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise DatasetManagerError(f"unsupported or invalid source registry: {path}")
    sources = payload.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise DatasetManagerError(f"source registry contains no datasets: {path}")
    for name, source in sources.items():
        if not isinstance(source, dict):
            raise DatasetManagerError(f"sources.{name} must be a mapping")
        _safe_relative(
            str(source.get("data_subdir") or ""), label=f"sources.{name}.data_subdir"
        )
        required = source.get("required_globs")
        if not isinstance(required, list) or not required:
            raise DatasetManagerError(
                f"sources.{name}.required_globs must be non-empty"
            )
        for pattern in required:
            _safe_relative(
                str(pattern), label=f"sources.{name}.required_globs", allow_glob=True
            )
        if source.get("size_class") not in {"small", "medium", "large", "xlarge"}:
            raise DatasetManagerError(f"sources.{name}.size_class is invalid")
        if int(source.get("estimated_download_bytes") or 0) <= 0:
            raise DatasetManagerError(
                f"sources.{name}.estimated_download_bytes must be positive"
            )
        license_info = source.get("license")
        if not isinstance(license_info, dict) or not license_info.get("name"):
            raise DatasetManagerError(f"sources.{name}.license is required")
        evaluation = source.get("evaluation")
        if not isinstance(evaluation, dict) or evaluation.get("status") not in {
            "ready",
            "planned",
        }:
            raise DatasetManagerError(f"sources.{name}.evaluation status is invalid")
        download = source.get("download")
        if not isinstance(download, dict):
            raise DatasetManagerError(f"sources.{name}.download is required")
        revision = str(download.get("revision") or "")
        if not PINNED_REVISION.fullmatch(revision):
            raise DatasetManagerError(
                f"sources.{name}.download.revision must be a 40-character commit"
            )
        strategy = download.get("type")
        if strategy == "huggingface_snapshot":
            if not HF_REPO_ID.fullmatch(str(download.get("repo_id") or "")):
                raise DatasetManagerError(f"sources.{name}.download.repo_id is invalid")
            patterns = download.get("allow_patterns")
            if not isinstance(patterns, list) or not patterns:
                raise DatasetManagerError(
                    f"sources.{name}.download.allow_patterns must be non-empty"
                )
            for pattern in patterns:
                _safe_relative(
                    str(pattern),
                    label=f"sources.{name}.download.allow_patterns",
                    allow_glob=True,
                )
        elif strategy == "direct_files":
            allowed_hosts = download.get("allowed_hosts")
            files = download.get("files")
            if not isinstance(allowed_hosts, list) or not allowed_hosts:
                raise DatasetManagerError(
                    f"sources.{name}.download.allowed_hosts must be non-empty"
                )
            if not isinstance(files, list) or not files:
                raise DatasetManagerError(
                    f"sources.{name}.download.files must be non-empty"
                )
            for index, file_info in enumerate(files):
                label = f"sources.{name}.download.files[{index}]"
                if not isinstance(file_info, dict):
                    raise DatasetManagerError(f"{label} must be a mapping")
                _safe_relative(str(file_info.get("path") or ""), label=f"{label}.path")
                parsed = urlsplit(str(file_info.get("url") or ""))
                if parsed.scheme != "https" or parsed.hostname not in allowed_hosts:
                    raise DatasetManagerError(
                        f"{label}.url must use HTTPS and an allowed host"
                    )
                if not re.fullmatch(
                    r"[0-9a-f]{64}", str(file_info.get("sha256") or "")
                ):
                    raise DatasetManagerError(f"{label}.sha256 is invalid")
                if int(file_info.get("bytes") or 0) <= 0:
                    raise DatasetManagerError(f"{label}.bytes must be positive")
        elif strategy == "google_drive_files":
            folder_id = str(download.get("folder_id") or "")
            files = download.get("files")
            if not GOOGLE_DRIVE_ID.fullmatch(folder_id):
                raise DatasetManagerError(
                    f"sources.{name}.download.folder_id is invalid"
                )
            if not isinstance(files, list) or not files:
                raise DatasetManagerError(
                    f"sources.{name}.download.files must be non-empty"
                )
            if download.get("extract") not in {None, "zip"}:
                raise DatasetManagerError(
                    f"sources.{name}.download.extract must be zip when set"
                )
            for index, file_info in enumerate(files):
                label = f"sources.{name}.download.files[{index}]"
                if not isinstance(file_info, dict):
                    raise DatasetManagerError(f"{label} must be a mapping")
                _safe_relative(str(file_info.get("path") or ""), label=f"{label}.path")
                if not GOOGLE_DRIVE_ID.fullmatch(str(file_info.get("file_id") or "")):
                    raise DatasetManagerError(f"{label}.file_id is invalid")
                if not re.fullmatch(
                    r"[0-9a-f]{64}", str(file_info.get("sha256") or "")
                ):
                    raise DatasetManagerError(f"{label}.sha256 is invalid")
                if int(file_info.get("bytes") or 0) <= 0:
                    raise DatasetManagerError(f"{label}.bytes must be positive")
        else:
            raise DatasetManagerError(
                f"sources.{name}.download.type is unsupported: {strategy!r}"
            )
    return payload


def default_data_root(registry: dict[str, Any]) -> Path:
    config = registry["data_root"]
    return Path(
        os.environ.get(str(config["environment"]), str(config["local_default"]))
    ).expanduser()


def _select_sources(registry: dict[str, Any], names: list[str] | None) -> list[str]:
    available = registry["sources"]
    selected = list(available) if not names else names
    unknown = sorted(set(selected) - set(available))
    if unknown:
        raise DatasetManagerError(f"unknown datasets: {', '.join(unknown)}")
    return list(dict.fromkeys(selected))


def _required_file_inventory(
    target: Path, patterns: list[str]
) -> tuple[list[dict[str, Any]], dict[str, Path], list[str]]:
    """Resolve the exact regular files covered by required_globs."""
    requirements: list[dict[str, Any]] = []
    selected: dict[str, Path] = {}
    unsafe_files: list[str] = []
    resolved_target = target.resolve()
    for pattern in patterns:
        files: list[Path] = []
        if target.is_dir():
            for candidate in sorted(target.glob(str(pattern))):
                if not candidate.is_file():
                    continue
                try:
                    relative = candidate.relative_to(target).as_posix()
                    resolved = candidate.resolve()
                    resolved.relative_to(resolved_target)
                except ValueError:
                    unsafe_files.append(str(candidate))
                    continue
                cursor = target
                contains_symlink = False
                for part in PurePosixPath(relative).parts:
                    cursor = cursor / part
                    if cursor.is_symlink():
                        contains_symlink = True
                        break
                if contains_symlink:
                    unsafe_files.append(str(candidate))
                    continue
                files.append(candidate)
                selected[relative] = candidate
        requirements.append(
            {
                "pattern": str(pattern),
                "file_count": len(files),
                "bytes": sum(path.stat().st_size for path in files),
                "available": bool(files),
            }
        )
    return requirements, selected, unsafe_files


def _content_records(files: dict[str, Path]) -> list[dict[str, Any]]:
    return [
        {
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for relative, path in sorted(files.items())
    ]


def _source_identity(source: dict[str, Any]) -> dict[str, Any]:
    download = source["download"]
    if download["type"] == "huggingface_snapshot":
        return {"repo_id": download["repo_id"]}
    if download["type"] == "google_drive_files":
        return {
            "folder_id": download["folder_id"],
            "file_ids": [item["file_id"] for item in download["files"]],
        }
    return {"urls": [item["url"] for item in download["files"]]}


def _receipt_identity_matches(
    receipt: dict[str, Any], name: str, source: dict[str, Any]
) -> bool:
    download = source["download"]
    return (
        receipt.get("dataset") == name
        and receipt.get("source_revision") == download["revision"]
        and receipt.get("source_type") == download["type"]
        and receipt.get("source_identity") == _source_identity(source)
    )


def _verify_receipt_content(
    receipt: dict[str, Any],
    files: dict[str, Path],
    *,
    hash_content: bool,
) -> tuple[str, list[str]]:
    if receipt.get("contract_version") != 2:
        return "legacy_unhashed", []
    content = receipt.get("content")
    if not isinstance(content, dict) or content.get("algorithm") != "sha256":
        return "invalid", ["receipt content contract is missing or unsupported"]
    records = content.get("files")
    if not isinstance(records, list):
        return "invalid", ["receipt content.files must be a list"]
    expected: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            return "invalid", [f"receipt content.files[{index}] is not a mapping"]
        try:
            relative = _safe_relative(
                str(record.get("path") or ""),
                label=f"receipt content.files[{index}].path",
            )
        except DatasetManagerError as error:
            return "invalid", [str(error)]
        digest = str(record.get("sha256") or "")
        size = record.get("bytes")
        if (
            relative in expected
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
        ):
            return "invalid", [f"receipt content record is invalid: {relative!r}"]
        expected[relative] = record
    if int(content.get("file_count", -1)) != len(expected):
        return "invalid", ["receipt content.file_count does not match content.files"]
    if int(content.get("total_bytes", -1)) != sum(
        int(record["bytes"]) for record in expected.values()
    ):
        return "invalid", ["receipt content.total_bytes does not match content.files"]
    current_paths = set(files)
    expected_paths = set(expected)
    if current_paths != expected_paths:
        missing = sorted(expected_paths - current_paths)
        unexpected = sorted(current_paths - expected_paths)
        return "content_mismatch", [
            f"required file set changed: missing={missing} unexpected={unexpected}"
        ]
    size_errors = [
        relative
        for relative, path in files.items()
        if path.stat().st_size != int(expected[relative]["bytes"])
    ]
    if size_errors:
        return "content_mismatch", [f"required file byte size changed: {size_errors}"]
    if not hash_content:
        return "pinned_unchecked", []
    digest_errors = [
        relative
        for relative, path in sorted(files.items())
        if _sha256(path) != expected[relative]["sha256"]
    ]
    if digest_errors:
        return "content_mismatch", [f"required file sha256 changed: {digest_errors}"]
    return "valid", []


def verify_source(
    name: str,
    source: dict[str, Any],
    data_root: Path,
    *,
    hash_receipt_content: bool = True,
) -> dict[str, Any]:
    target = _contained(
        data_root,
        data_root / str(source["data_subdir"]),
        label=f"sources.{name}.data_subdir",
    )
    requirements, required_files, unsafe_files = _required_file_inventory(
        target, [str(value) for value in source["required_globs"]]
    )
    available = (
        target.is_dir()
        and not target.is_symlink()
        and all(item["available"] for item in requirements)
        and not unsafe_files
    )
    receipt_path = target / RECEIPT_NAME
    receipt_status = "missing"
    receipt: dict[str, Any] | None = None
    receipt_integrity_errors: list[str] = []
    if receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("receipt must be a mapping")
            receipt = loaded
            if _receipt_identity_matches(loaded, name, source):
                receipt_status, receipt_integrity_errors = _verify_receipt_content(
                    loaded,
                    required_files,
                    hash_content=hash_receipt_content,
                )
            else:
                receipt_status = "revision_mismatch"
        except (OSError, ValueError, json.JSONDecodeError):
            receipt_status = "invalid"
    integrity_errors: list[str] = []
    if available and source["download"]["type"] == "direct_files":
        for file_info in source["download"]["files"]:
            path = target / str(file_info["path"])
            if not path.is_file() or _sha256(path) != file_info["sha256"]:
                integrity_errors.append(str(file_info["path"]))
        if integrity_errors:
            available = False
    if receipt_status == "content_mismatch":
        available = False
    warnings: list[str] = []
    if receipt_status != "valid":
        warnings.append(f"source receipt is {receipt_status}")
    if source["license"].get("review_required"):
        warnings.append("license/use review is required")
    if unsafe_files:
        warnings.append("required glob resolved through an unsafe symlink")
    return {
        "dataset": name,
        "available": available,
        "root": str(target),
        "size_class": source["size_class"],
        "evaluation_status": source["evaluation"]["status"],
        "license": source["license"],
        "source_revision": source["download"]["revision"],
        "receipt_status": receipt_status,
        "receipt": receipt,
        "requirements": requirements,
        "integrity_errors": integrity_errors,
        "receipt_integrity_errors": receipt_integrity_errors,
        "warnings": warnings,
    }


def verify_sources(
    registry: dict[str, Any],
    data_root: Path,
    names: list[str] | None = None,
    *,
    require_receipt: bool = False,
) -> dict[str, Any]:
    selected = _select_sources(registry, names)
    datasets = {
        name: verify_source(name, registry["sources"][name], data_root)
        for name in selected
    }
    missing = [name for name, value in datasets.items() if not value["available"]]
    unreceipted = [
        name for name, value in datasets.items() if value["receipt_status"] != "valid"
    ]
    passed = not missing and (not require_receipt or not unreceipted)
    return {
        "contract_version": 1,
        "operation": "verify",
        "data_root": str(data_root.resolve()),
        "passed": passed,
        "require_receipt": require_receipt,
        "missing": missing,
        "unreceipted": unreceipted,
        "datasets": datasets,
    }


def list_sources(
    registry: dict[str, Any], data_root: Path, names: list[str] | None = None
) -> dict[str, Any]:
    selected = _select_sources(registry, names)
    entries = []
    for name in selected:
        source = registry["sources"][name]
        # Listing must stay cheap for very large datasets. It validates the
        # receipt shape and exact file set/bytes, but labels v2 content
        # `pinned_unchecked` until an explicit verify re-hashes every file.
        state = verify_source(name, source, data_root, hash_receipt_content=False)
        entries.append(
            {
                "dataset": name,
                "available": state["available"],
                "data_subdir": source["data_subdir"],
                "size_class": source["size_class"],
                "estimated_download_bytes": source["estimated_download_bytes"],
                "evaluation": source["evaluation"],
                "license": source["license"],
                "download_type": source["download"]["type"],
                "source_revision": source["download"]["revision"],
                "receipt_status": state["receipt_status"],
            }
        )
    return {
        "contract_version": 1,
        "operation": "list",
        "data_root": str(data_root.resolve()),
        "datasets": entries,
    }


def _check_disk_space(
    data_root: Path,
    stage: Path,
    expected_bytes: int,
    minimum_free_gib: float,
) -> dict[str, int]:
    existing_bytes = _tree_bytes(stage)
    remaining_bytes = max(expected_bytes - existing_bytes, 0)
    reserve_bytes = int(minimum_free_gib * 1024**3)
    free_bytes = shutil.disk_usage(data_root).free
    required_bytes = remaining_bytes + reserve_bytes
    if free_bytes < required_bytes:
        raise DatasetManagerError(
            "insufficient free space: "
            f"free={free_bytes}, required={required_bytes} "
            f"(remaining={remaining_bytes}, reserve={reserve_bytes})"
        )
    return {
        "free_bytes_before": free_bytes,
        "estimated_remaining_bytes": remaining_bytes,
        "reserve_bytes": reserve_bytes,
    }


@contextlib.contextmanager
def _dataset_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise DatasetManagerError(f"another download owns lock {path}") from error
        yield


def _download_huggingface(
    source: dict[str, Any], stage: Path, max_workers: int
) -> None:
    _normalize_proxy_environment()
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise DatasetManagerError(
            "Hugging Face downloads require `python3 -m pip install huggingface_hub`"
        ) from error
    download = source["download"]
    snapshot_download(
        repo_id=str(download["repo_id"]),
        repo_type="dataset",
        revision=str(download["revision"]),
        allow_patterns=[str(value) for value in download["allow_patterns"]],
        local_dir=str(stage),
        token=os.environ.get("HF_TOKEN") or None,
        max_workers=max_workers,
    )


def _copy_response(response: BinaryIO, destination: Path, append: bool) -> None:
    mode = "ab" if append else "wb"
    with destination.open(mode) as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def _download_direct_file(
    file_info: dict[str, Any], stage: Path, allowed_hosts: set[str]
) -> None:
    _normalize_proxy_environment()
    destination = _contained(
        stage,
        stage / str(file_info["path"]),
        label=f"direct download path {file_info['path']}",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        if _sha256(destination) == file_info["sha256"]:
            return
        raise DatasetManagerError(
            f"staged file has an unexpected checksum; inspect {destination}"
        )
    partial = destination.with_name(destination.name + ".part")
    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {"User-Agent": "omni-flow-benchmark-dataset-manager/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(str(file_info["url"]), headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        final_url = urlsplit(response.geturl())
        if final_url.scheme != "https" or final_url.hostname not in allowed_hosts:
            raise DatasetManagerError(
                f"download redirected to a disallowed URL: {response.geturl()}"
            )
        status = int(getattr(response, "status", 200))
        append = bool(offset and status == 206)
        _copy_response(response, partial, append)
    actual_bytes = partial.stat().st_size
    if actual_bytes != int(file_info["bytes"]):
        raise DatasetManagerError(
            f"download size mismatch for {file_info['path']}: "
            f"expected {file_info['bytes']}, got {actual_bytes}"
        )
    actual_digest = _sha256(partial)
    if actual_digest != file_info["sha256"]:
        raise DatasetManagerError(
            f"download checksum mismatch for {file_info['path']}: {actual_digest}"
        )
    os.replace(partial, destination)


def _download_direct(source: dict[str, Any], stage: Path) -> None:
    download = source["download"]
    allowed_hosts = {str(value) for value in download["allowed_hosts"]}
    for file_info in download["files"]:
        print(f"[dataset] download {file_info['url']}", file=sys.stderr, flush=True)
        _download_direct_file(file_info, stage, allowed_hosts)


def _download_google_drive(source: dict[str, Any], stage: Path) -> None:
    _normalize_proxy_environment()
    try:
        import gdown
    except ImportError as error:
        raise DatasetManagerError(
            "Google Drive downloads require `python3 -m pip install gdown`"
        ) from error
    for file_info in source["download"]["files"]:
        destination = _contained(
            stage,
            stage / str(file_info["path"]),
            label=f"Google Drive download path {file_info['path']}",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.is_file():
            if (
                destination.stat().st_size == int(file_info["bytes"])
                and _sha256(destination) == file_info["sha256"]
            ):
                continue
            raise DatasetManagerError(
                f"staged file has unexpected content; inspect {destination}"
            )
        print(
            f"[dataset] download Google Drive file {file_info['file_id']}",
            file=sys.stderr,
            flush=True,
        )
        result = gdown.download(
            id=str(file_info["file_id"]),
            output=str(destination),
            quiet=False,
            resume=True,
        )
        if result is None or not destination.is_file():
            raise DatasetManagerError(
                f"Google Drive download failed for {file_info['path']}"
            )
        if destination.stat().st_size != int(file_info["bytes"]):
            raise DatasetManagerError(
                f"download size mismatch for {file_info['path']}"
            )
        if _sha256(destination) != file_info["sha256"]:
            raise DatasetManagerError(
                f"download checksum mismatch for {file_info['path']}"
            )
    if source["download"].get("extract") == "zip":
        _extract_google_drive_zips(source, stage)


def _extract_google_drive_zips(source: dict[str, Any], stage: Path) -> None:
    for file_info in source["download"]["files"]:
        archive_path = _contained(
            stage,
            stage / str(file_info["path"]),
            label=f"Google Drive archive path {file_info['path']}",
        )
        destination_root = archive_path.parent
        with zipfile.ZipFile(archive_path) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise DatasetManagerError(
                    f"ZIP CRC check failed for {file_info['path']}: {bad_member}"
                )
            for member in archive.infolist():
                relative = PurePosixPath(member.filename)
                if not relative.parts or relative.parts[0] == "__MACOSX":
                    continue
                if relative.is_absolute() or ".." in relative.parts:
                    raise DatasetManagerError(
                        f"unsafe ZIP member in {file_info['path']}: {member.filename}"
                    )
                mode = member.external_attr >> 16
                if stat.S_IFMT(mode) == stat.S_IFLNK:
                    raise DatasetManagerError(
                        f"ZIP symlink is not allowed: {member.filename}"
                    )
                destination = _contained(
                    stage,
                    destination_root.joinpath(*relative.parts),
                    label=f"ZIP member {member.filename}",
                )
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if (
                        destination.is_file()
                        and destination.stat().st_size == member.file_size
                    ):
                        continue
                    raise DatasetManagerError(
                        f"refusing to replace extracted ZIP member: {destination}"
                    )
                with archive.open(member) as source_stream, destination.open("wb") as output:
                    shutil.copyfileobj(source_stream, output, length=1024 * 1024)


def _receipt(
    name: str,
    source: dict[str, Any],
    registry_path: Path,
    stage: Path,
    requirements: list[dict[str, Any]],
) -> dict[str, Any]:
    download = source["download"]
    _, required_files, unsafe_files = _required_file_inventory(
        stage, [str(value) for value in source["required_globs"]]
    )
    if unsafe_files:
        raise DatasetManagerError(
            f"cannot receipt unsafe required file: {unsafe_files[0]}"
        )
    content_files = _content_records(required_files)
    return {
        "contract_version": 2,
        "dataset": name,
        "acquired_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_type": download["type"],
        "source_revision": download["revision"],
        "source_identity": _source_identity(source),
        "registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        "observed_tree_bytes": _tree_bytes(stage),
        "requirements": requirements,
        "content": {
            "algorithm": "sha256",
            "file_count": len(content_files),
            "total_bytes": sum(int(item["bytes"]) for item in content_files),
            "files": content_files,
        },
    }


def download_source(
    name: str,
    source: dict[str, Any],
    data_root: Path,
    registry_path: Path,
    *,
    allow_large: bool,
    minimum_free_gib: float,
    max_workers: int,
) -> dict[str, Any]:
    before = verify_source(name, source, data_root)
    if before["available"]:
        return {"dataset": name, "status": "already_available", "verification": before}
    if source["size_class"] in LARGE_SIZE_CLASSES and not allow_large:
        raise DatasetManagerError(
            f"{name} is size_class={source['size_class']}; rerun with --allow-large"
        )
    data_root.mkdir(parents=True, exist_ok=True)
    target = _contained(
        data_root,
        data_root / str(source["data_subdir"]),
        label=f"sources.{name}.data_subdir",
    )
    if target.exists() or target.is_symlink():
        raise DatasetManagerError(
            f"refusing to overwrite incomplete existing dataset directory: {target}"
        )
    staging_root = _contained(
        data_root, data_root / ".omni-flow-downloads", label="staging root"
    )
    stage = _contained(
        data_root, staging_root / f"{name}.partial", label=f"{name} staging directory"
    )
    lock = staging_root / f"{name}.lock"
    with _dataset_lock(lock):
        if stage.is_symlink():
            raise DatasetManagerError(f"refusing symlink staging directory: {stage}")
        stage.mkdir(parents=True, exist_ok=True)
        _reject_symlinks(stage)
        marker_path = stage / PARTIAL_MARKER
        marker = {
            "dataset": name,
            "source_revision": source["download"]["revision"],
        }
        if marker_path.is_file():
            existing = json.loads(marker_path.read_text(encoding="utf-8"))
            if existing != marker:
                raise DatasetManagerError(
                    f"staging metadata does not match the registry: {marker_path}"
                )
        else:
            _atomic_json(marker_path, marker)
        disk = _check_disk_space(
            data_root,
            stage,
            int(source["estimated_download_bytes"]),
            minimum_free_gib,
        )
        strategy = source["download"]["type"]
        if strategy == "huggingface_snapshot":
            _download_huggingface(source, stage, max_workers)
        elif strategy == "google_drive_files":
            _download_google_drive(source, stage)
        else:
            _download_direct(source, stage)
        _reject_symlinks(stage)
        # verify_source expects data_subdir below the supplied root. Point a
        # shallow copy at the stable staging directory name for verification.
        staged_source = dict(source)
        staged_source["data_subdir"] = stage.name
        staged = verify_source(name, staged_source, staging_root)
        if not staged["available"]:
            raise DatasetManagerError(
                f"download completed but required files are missing: {staged['requirements']}"
            )
        receipt = _receipt(name, source, registry_path, stage, staged["requirements"])
        _atomic_json(stage / RECEIPT_NAME, receipt)
        marker_path.unlink()
        if target.exists():
            raise DatasetManagerError(
                f"target appeared during download; refusing to overwrite: {target}"
            )
        stage.rename(target)
    after = verify_source(name, source, data_root)
    if not after["available"] or after["receipt_status"] != "valid":
        raise DatasetManagerError(f"post-download verification failed for {name}")
    return {
        "dataset": name,
        "status": "downloaded",
        "disk": disk,
        "verification": after,
    }


def download_sources(
    registry: dict[str, Any],
    data_root: Path,
    registry_path: Path,
    names: list[str],
    *,
    allow_all: bool,
    allow_large: bool,
    minimum_free_gib: float,
    max_workers: int,
) -> dict[str, Any]:
    if not names and not allow_all:
        raise DatasetManagerError(
            "download requires dataset names or an explicit --all"
        )
    selected = _select_sources(registry, None if allow_all else names)
    results: dict[str, Any] = {}
    for name in selected:
        print(f"[dataset] {name}: preparing", file=sys.stderr, flush=True)
        try:
            results[name] = download_source(
                name,
                registry["sources"][name],
                data_root,
                registry_path,
                allow_large=allow_large,
                minimum_free_gib=minimum_free_gib,
                max_workers=max_workers,
            )
        except Exception as error:  # Keep the remaining explicit downloads auditable.
            results[name] = {
                "dataset": name,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
    failures = [
        name for name, result in results.items() if result["status"] == "failed"
    ]
    return {
        "contract_version": 1,
        "operation": "download",
        "data_root": str(data_root.resolve()),
        "passed": not failures,
        "failures": failures,
        "datasets": results,
    }


def upgrade_receipt(
    name: str,
    source: dict[str, Any],
    data_root: Path,
    registry_path: Path,
) -> dict[str, Any]:
    """Add v2 hashes to legacy or exactly content-pinned direct-file data.

    A missing receipt is adoptable only for ``direct_files`` sources, where
    every declared path has an authoritative byte count and SHA-256 in the
    registry.  Hugging Face snapshots still require a manager-created receipt;
    matching a few required globs cannot prove the complete snapshot identity.
    """
    target = _contained(
        data_root,
        data_root / str(source["data_subdir"]),
        label=f"sources.{name}.data_subdir",
    )
    staging_root = _contained(
        data_root, data_root / ".omni-flow-downloads", label="staging root"
    )
    lock = staging_root / f"{name}.lock"
    with _dataset_lock(lock):
        state = verify_source(name, source, data_root, hash_receipt_content=False)
        if not state["available"]:
            raise DatasetManagerError(
                f"cannot upgrade receipt for incomplete dataset {name}: "
                f"{state['requirements']}"
            )
        status = state["receipt_status"]
        if status == "pinned_unchecked":
            verified = verify_source(name, source, data_root, hash_receipt_content=True)
            if verified["receipt_status"] != "valid":
                raise DatasetManagerError(
                    f"existing v2 receipt failed verification for {name}: "
                    f"{verified['receipt_integrity_errors']}"
                )
            return {
                "dataset": name,
                "status": "already_current",
                "verification": verified,
            }
        if status == "missing" and source["download"]["type"] in {
            "direct_files",
            "google_drive_files",
        }:
            for file_info in source["download"]["files"]:
                relative = _safe_relative(
                    str(file_info["path"]), label=f"sources.{name}.download.files.path"
                )
                path = _contained(
                    target, target / relative, label=f"{name} direct file"
                )
                if path.is_symlink() or not path.is_file():
                    raise DatasetManagerError(
                        f"cannot adopt missing or unsafe direct file: {relative}"
                    )
                actual_bytes = path.stat().st_size
                if actual_bytes != int(file_info["bytes"]):
                    raise DatasetManagerError(
                        f"cannot adopt direct file with size mismatch: {relative}"
                    )
                actual_digest = _sha256(path)
                if actual_digest != str(file_info["sha256"]):
                    raise DatasetManagerError(
                        f"cannot adopt direct file with checksum mismatch: {relative}"
                    )
            adopted = _receipt(
                name, source, registry_path, target, state["requirements"]
            )
            adopted["adopted_content_pinned_direct_files"] = True
            _atomic_json(target / RECEIPT_NAME, adopted)
            verified = verify_source(name, source, data_root, hash_receipt_content=True)
            if verified["receipt_status"] != "valid":
                raise DatasetManagerError(
                    f"adopted receipt failed verification for {name}: "
                    f"{verified['receipt_integrity_errors']}"
                )
            return {
                "dataset": name,
                "status": "adopted_content_pinned_direct_files",
                "verification": verified,
            }
        if status != "legacy_unhashed":
            raise DatasetManagerError(
                f"receipt upgrade requires a matching legacy receipt; "
                f"observed {status!r} for {name}"
            )
        legacy = state["receipt"]
        if not isinstance(legacy, dict) or not _receipt_identity_matches(
            legacy, name, source
        ):
            raise DatasetManagerError(
                f"legacy receipt identity does not match pinned source for {name}"
            )
        upgraded = _receipt(
            name,
            source,
            registry_path,
            target,
            state["requirements"],
        )
        upgraded["acquired_at_utc"] = legacy.get("acquired_at_utc")
        upgraded["upgraded_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        upgraded["upgraded_from_contract_version"] = legacy.get("contract_version", 1)
        _atomic_json(target / RECEIPT_NAME, upgraded)
        verified = verify_source(name, source, data_root, hash_receipt_content=True)
        if verified["receipt_status"] != "valid":
            raise DatasetManagerError(
                f"upgraded receipt failed verification for {name}: "
                f"{verified['receipt_integrity_errors']}"
            )
        return {
            "dataset": name,
            "status": "upgraded",
            "verification": verified,
        }


def upgrade_receipts(
    registry: dict[str, Any],
    data_root: Path,
    registry_path: Path,
    names: list[str],
    *,
    allow_all: bool,
) -> dict[str, Any]:
    if not names and not allow_all:
        raise DatasetManagerError(
            "upgrade-receipt requires dataset names or an explicit --all"
        )
    selected = _select_sources(registry, None if allow_all else names)
    results: dict[str, Any] = {}
    for name in selected:
        try:
            results[name] = upgrade_receipt(
                name,
                registry["sources"][name],
                data_root,
                registry_path,
            )
        except Exception as error:
            results[name] = {
                "dataset": name,
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            }
    failures = [
        name for name, result in results.items() if result["status"] == "failed"
    ]
    return {
        "contract_version": 1,
        "operation": "upgrade-receipt",
        "data_root": str(data_root.resolve()),
        "passed": not failures,
        "failures": failures,
        "datasets": results,
    }


def _render(payload: Any, output: Path | None) -> None:
    if output:
        _atomic_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--json-output", type=Path)
    subparsers = parser.add_subparsers(dest="command")
    list_parser = subparsers.add_parser(
        "list", help="show pinned sources and local state"
    )
    list_parser.add_argument("datasets", nargs="*")
    verify_parser = subparsers.add_parser("verify", help="verify local required files")
    verify_parser.add_argument("datasets", nargs="*")
    verify_parser.add_argument(
        "--require-receipt",
        action="store_true",
        help=(
            "require a v2 manager receipt and re-hash every required file; "
            "missing or legacy_unhashed receipts fail"
        ),
    )
    download_parser = subparsers.add_parser(
        "download", help="explicitly download named pinned sources"
    )
    download_parser.add_argument("datasets", nargs="*")
    download_parser.add_argument("--all", action="store_true")
    download_parser.add_argument("--allow-large", action="store_true")
    download_parser.add_argument("--minimum-free-gib", type=float, default=5.0)
    download_parser.add_argument("--max-workers", type=int, default=4)
    upgrade_parser = subparsers.add_parser(
        "upgrade-receipt",
        help="hash required files and upgrade matching legacy manager receipts",
    )
    upgrade_parser.add_argument("datasets", nargs="*")
    upgrade_parser.add_argument("--all", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        registry = load_registry(args.registry)
        data_root = (args.data_root or default_data_root(registry)).expanduser()
        command = args.command or "verify"
        if command == "list":
            report = list_sources(registry, data_root, args.datasets)
            exit_code = 0
        elif command == "verify":
            report = verify_sources(
                registry,
                data_root,
                getattr(args, "datasets", None),
                require_receipt=bool(getattr(args, "require_receipt", False)),
            )
            exit_code = 0 if report["passed"] else 1
        elif command == "download":
            if args.minimum_free_gib < 0 or args.max_workers < 1:
                raise DatasetManagerError(
                    "--minimum-free-gib must be non-negative and --max-workers positive"
                )
            report = download_sources(
                registry,
                data_root,
                args.registry,
                args.datasets,
                allow_all=args.all,
                allow_large=args.allow_large,
                minimum_free_gib=args.minimum_free_gib,
                max_workers=args.max_workers,
            )
            exit_code = 0 if report["passed"] else 1
        else:
            report = upgrade_receipts(
                registry,
                data_root,
                args.registry,
                args.datasets,
                allow_all=args.all,
            )
            exit_code = 0 if report["passed"] else 1
        _render(report, args.json_output)
        return exit_code
    except (DatasetManagerError, OSError, ValueError, yaml.YAMLError) as error:
        print(f"dataset manager: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
