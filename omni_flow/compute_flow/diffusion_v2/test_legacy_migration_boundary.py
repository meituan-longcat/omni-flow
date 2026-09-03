# SPDX-License-Identifier: Apache-2.0
"""Lock the remaining example-to-V1 dependency surface during cutover."""

from __future__ import annotations

import ast
from pathlib import Path


_PACKAGE_ROOT = Path(__file__).resolve().parent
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
            if "__pycache__" not in path.parts and "tests" not in path.parts
        )
    )


def _imports_legacy_diffusion(path: Path) -> bool:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if module == "omni_flow.compute_flow.diffusion" or module.startswith(
                "omni_flow.compute_flow.diffusion."
            ):
                return True
        elif isinstance(node, ast.Import):
            if any(
                alias.name == "omni_flow.compute_flow.diffusion"
                or alias.name.startswith("omni_flow.compute_flow.diffusion.")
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
