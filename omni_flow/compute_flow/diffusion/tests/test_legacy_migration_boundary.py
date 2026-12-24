# SPDX-License-Identifier: Apache-2.0
"""Prevent reintroducing the removed V1 diffusion package."""

from __future__ import annotations

import ast
from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_REPOSITORY_ROOT = _PACKAGE_ROOT.parents[2]
_EXAMPLES_ROOT = _REPOSITORY_ROOT / "omni_flow" / "examples"

# Direct cutover is complete.  Keep this exact empty ledger so no production
# example can silently reintroduce the V1 diffusion package.
_REMAINING_V1_ROLE_FILES = frozenset()


def _production_files() -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in _EXAMPLES_ROOT.rglob("*.py")
            if not {"__pycache__", "tests", "runs"}.intersection(path.relative_to(_EXAMPLES_ROOT).parts)
        )
    )


def _imports_legacy_diffusion(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "omni_flow.compute_flow.diffusion_v2" or module.startswith(
                "omni_flow.compute_flow.diffusion_v2."
            ):
                return True
        elif isinstance(node, ast.Import):
            if any(
                alias.name == "omni_flow.compute_flow.diffusion_v2"
                or alias.name.startswith("omni_flow.compute_flow.diffusion_v2.")
                for alias in node.names
            ):
                return True
    return False


def test_remaining_example_v1_imports_match_explicit_cutover_ledger() -> None:
    actual = frozenset(
        str(path.relative_to(_EXAMPLES_ROOT))
        for path in _production_files()
        if _imports_legacy_diffusion(path)
    )
    assert actual == _REMAINING_V1_ROLE_FILES


def test_production_scan_excludes_archived_run_snapshots_not_live_roles(tmp_path, monkeypatch) -> None:
    import sys
    monkeypatch.setattr(sys.modules[__name__], "_EXAMPLES_ROOT", tmp_path)
    live = tmp_path / "example" / "role.py"
    archive = tmp_path / "example" / "runs" / "old" / "remote-source" / "role.py"
    for path in (live, archive):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("import omni_flow.compute_flow.diffusion_v2\n")
    assert _production_files() == (live,)
    assert _imports_legacy_diffusion(live)


def test_diffusion_examples_do_not_import_pipeline_stage() -> None:
    offenders: list[str] = []
    for path in _production_files():
        relative = str(path.relative_to(_EXAMPLES_ROOT))
        if "diffusion" not in relative and "decoder/vae.py" not in relative:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                alias.name == "PipelineStage" for alias in node.names
            ):
                offenders.append(relative)
                break
    assert not offenders, f"PipelineStage imports remain: {offenders!r}"


def test_compute_flow_has_no_legacy_diffusion_package_or_imports() -> None:
    compute_root = _PACKAGE_ROOT.parent
    assert not (compute_root / "diffusion_v2").exists()
    offenders = [str(path.relative_to(compute_root))
                 for path in compute_root.rglob("*.py")
                 if _imports_legacy_diffusion(path)]
    assert not offenders, f"Legacy diffusion_v2 imports remain: {offenders!r}"
