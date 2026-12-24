"""PEP 517 source packaging for the existing cross-directory Rust modules.

All compilation and metadata hooks belong to maturin. Only its source archive
needs the source owners that are not themselves Cargo packages.
"""
from __future__ import annotations

import io
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

import maturin


_SOURCE_TREES = (
    "omni_flow/data_flow/client/native",
    "omni_flow/compute_flow/llm/backends/sglang/native",
)
_SOURCE_FILES = ("omni_flow/compute_flow/llm/backends/sglang/sampling.rs",)


def __getattr__(name):
    return getattr(maturin, name)


def _source_root():
    here = Path(__file__).resolve().parent
    for root in (here, *here.parents):
        if (root / "omni_flow/utils/native_sdk/Cargo.toml").is_file():
            return root
    raise RuntimeError("native SDK source distribution requires its workspace sources")


def _archive_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"source archive path escapes its root: {name!r}")
    return path


def build_sdist(sdist_directory, config_settings=None):
    filename = maturin.build_sdist(sdist_directory, config_settings)
    archive = Path(sdist_directory) / filename
    root = _source_root()
    additions = {}
    for tree in _SOURCE_TREES:
        directory = root / tree
        if not directory.is_dir():
            raise RuntimeError(f"missing native SDK source owner: {tree}")
        for source in sorted(directory.rglob("*.rs")):
            source.resolve().relative_to(root)  # Reject out-of-workspace symlinks.
            additions[source.relative_to(root).as_posix()] = source.read_bytes()
    for relative in _SOURCE_FILES:
        source = root / relative
        source.resolve().relative_to(root)
        additions[relative] = source.read_bytes()
    # Maturin moves pyproject.toml to the archive root. Its in-tree backend
    # must live there too so PEP 517 wheel/metadata hooks remain importable.
    additions["_build_backend.py"] = Path(__file__).read_bytes()

    with tempfile.NamedTemporaryFile(dir=archive.parent, suffix=".tar.gz", delete=False) as temporary:
        candidate = Path(temporary.name)
    try:
        with tarfile.open(archive, "r:gz") as original, tarfile.open(candidate, "w:gz", format=tarfile.PAX_FORMAT) as output:
            members = original.getmembers()
            prefixes = {_archive_path(member.name).parts[0] for member in members}
            if len(prefixes) != 1:
                raise ValueError("source archive must have one distribution root")
            prefix = prefixes.pop()
            for member in members:
                if member.issym() or member.islnk():
                    _archive_path(member.linkname)
                relative = _archive_path(member.name).relative_to(prefix).as_posix()
                if relative in additions:
                    stream = original.extractfile(member)
                    if stream is None or stream.read() != additions.pop(relative):
                        raise ValueError(f"conflicting source archive member: {member.name}")
                output.addfile(member, original.extractfile(member) if member.isfile() else None)
            for relative, data in sorted(additions.items()):
                member = tarfile.TarInfo(f"{prefix}/{_archive_path(relative)}")
                member.size = len(data)
                member.mode = 0o644
                member.mtime = int(os.environ.get("SOURCE_DATE_EPOCH", "0"))
                output.addfile(member, io.BytesIO(data))
        os.replace(candidate, archive)
    finally:
        candidate.unlink(missing_ok=True)
    return filename
