# SPDX-License-Identifier: Apache-2.0
"""Fail-closed dependency checks for the diffusion V2 package."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

import pytest


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_REPOSITORY_ROOT = _PACKAGE_ROOT.parents[2]

# Leaf model/operator implementations are imported only after an execution domain
# has been admitted.  They may depend on PyTorch, while manifests, registries and
# control-plane modules must remain framework-free and safe to enumerate.
_EXECUTION_FRAMEWORK_MODULES: frozenset[str] = frozenset(
    {
        "backends.torch.algebra",
        "backends.torch.cache_dit",
        "backends.torch.cache_dit_state",
        "backends.torch.flow_match",
        "backends.torch.world_mrope",
        "runtime.role",
    }
)

# This is deliberately empty for the runtime-independent foundation.  Future SRT-backed
# work must add an exact module -> imported-symbol entry as part of the same
# reviewed change.  Plain ``import module`` and star imports remain forbidden
# because neither gives us a symbol-level boundary.
_SGLANG_LEAF_IMPORT_ALLOWLIST: dict[str, frozenset[str]] = {}

_FORBIDDEN_SGLANG_SYMBOLS = frozenset(
    {
        "AsyncEngine",
        "ChunkCache",
        "Engine",
        "ForwardBatch",
        "ModelRunner",
        "PipelineStage",
        "RadixCache",
        "Req",
        "ReqToTokenPool",
        "Scheduler",
        "TokenToKVPoolAllocator",
    }
)
_SYS_PATH_MUTATORS = frozenset(
    {"append", "extend", "insert", "remove", "pop", "clear", "sort", "reverse"}
)


def _is_module_or_child(module: str, root: str) -> bool:
    return module == root or module.startswith(f"{root}.")


def _is_sglang_leaf_adapter(path: Path) -> bool:
    try:
        relative = path.resolve().relative_to(_PACKAGE_ROOT)
    except ValueError:
        return False
    parts = relative.parts
    return len(parts) >= 3 and parts[:2] == ("backends", "sglang")


class _BoundaryVisitor(ast.NodeVisitor):
    """Collect dependency violations without importing the inspected module."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.violations: list[str] = []
        self._sys_aliases = {"sys"}
        self._sys_path_aliases: set[str] = set()
        self._importlib_aliases = {"importlib"}
        self._import_module_aliases: set[str] = set()
        self._diffusers_aliases: set[str] = set()

    def _report(self, node: ast.AST, reason: str) -> None:
        self.violations.append(f"{self.path}:{node.lineno}: {reason}")

    def _check_module_import(
        self,
        node: ast.AST,
        module: str,
        imported_symbols: frozenset[str] | None,
    ) -> None:
        if _is_module_or_child(module, "omni_flow.examples"):
            self._report(
                node,
                "Diffusion V2 production code cannot depend on example adapters: "
                f"{module}",
            )
            return

        if _is_module_or_child(module, "vllm_omni") or _is_module_or_child(
            module, "vllm"
        ):
            self._report(node, f"vLLM dependency is forbidden: {module}")
            return

        if not _is_module_or_child(module, "sglang"):
            return

        if _is_module_or_child(module, "sglang.multimodal_gen"):
            self._report(node, f"SGLang diffusion runtime is forbidden: {module}")
            return

        if not _is_sglang_leaf_adapter(self.path):
            self._report(
                node,
                "SGLang imports are only permitted in backends/sglang/: " f"{module}",
            )
            return

        if imported_symbols is None:
            self._report(
                node,
                f"SGLang imports must name allowlisted symbols explicitly: {module}",
            )
            return

        forbidden = imported_symbols & _FORBIDDEN_SGLANG_SYMBOLS
        if forbidden:
            self._report(
                node,
                "SGLang control-plane/private runtime symbols are forbidden: "
                + ", ".join(sorted(forbidden)),
            )
            return

        allowed = _SGLANG_LEAF_IMPORT_ALLOWLIST.get(module)
        if allowed is None:
            self._report(node, f"SGLang module is not allowlisted: {module}")
            return

        unexpected = imported_symbols - allowed
        if unexpected:
            self._report(
                node,
                f"SGLang symbols are not allowlisted for {module}: "
                + ", ".join(sorted(unexpected)),
            )

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            self._check_module_import(node, alias.name, imported_symbols=None)
            if alias.name == "sys":
                self._sys_aliases.add(alias.asname or alias.name)
            elif alias.name == "importlib":
                self._importlib_aliases.add(alias.asname or alias.name)
            elif alias.name == "diffusers":
                self._diffusers_aliases.add(alias.asname or alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        # Relative imports are package-local and cannot name either forbidden
        # top-level dependency.
        if node.level == 0 and node.module:
            symbols = frozenset(alias.name for alias in node.names)
            self._check_module_import(node, node.module, imported_symbols=symbols)

            if node.module == "sys":
                for alias in node.names:
                    if alias.name == "path":
                        self._sys_path_aliases.add(alias.asname or alias.name)
            elif node.module == "importlib":
                for alias in node.names:
                    if alias.name == "import_module":
                        self._import_module_aliases.add(alias.asname or alias.name)

            if _is_module_or_child(node.module, "diffusers"):
                pipelines = sorted(
                    alias.name
                    for alias in node.names
                    if alias.name == "DiffusionPipeline"
                    or alias.name == "PipelineStage"
                    or alias.name.endswith("Pipeline")
                )
                if pipelines:
                    self._report(
                        node,
                        "external diffusion pipelines are forbidden: "
                        + ", ".join(pipelines),
                    )
        self.generic_visit(node)

    def _is_sys_path(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self._sys_path_aliases
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "path"
            and isinstance(node.value, ast.Name)
            and node.value.id in self._sys_aliases
        )

    def _contains_sys_path_target(self, node: ast.AST) -> bool:
        if self._is_sys_path(node):
            return True
        if isinstance(node, ast.Subscript):
            return self._is_sys_path(node.value)
        if isinstance(node, (ast.Tuple, ast.List)):
            return any(self._contains_sys_path_target(item) for item in node.elts)
        return False

    @staticmethod
    def _constant_module_argument(node: ast.Call) -> str | None:
        if not node.args:
            return None
        value = node.args[0]
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return value.value
        return None

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _SYS_PATH_MUTATORS
            and self._is_sys_path(node.func.value)
        ):
            self._report(node, f"sys.path.{node.func.attr} bootstrap is forbidden")

        is_dynamic_import = isinstance(node.func, ast.Name) and (
            node.func.id == "__import__" or node.func.id in self._import_module_aliases
        )
        is_dynamic_import = is_dynamic_import or (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "import_module"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in self._importlib_aliases
        )
        if is_dynamic_import:
            module = self._constant_module_argument(node)
            if module:
                # Dynamic SGLang imports can never satisfy a symbol-level
                # allowlist and therefore fail closed, including in the leaf.
                self._check_module_import(node, module, imported_symbols=None)
            else:
                self._report(node, "non-literal dynamic imports are forbidden")

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:  # noqa: N802
        if (
            isinstance(node.value, ast.Name)
            and node.value.id in self._diffusers_aliases
            and (node.attr == "DiffusionPipeline" or node.attr.endswith("Pipeline"))
        ):
            self._report(node, f"external diffusion pipeline is forbidden: {node.attr}")
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        if any(self._contains_sys_path_target(target) for target in node.targets):
            self._report(node, "assigning to sys.path is forbidden")
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:  # noqa: N802
        if self._contains_sys_path_target(node.target):
            self._report(node, "assigning to sys.path is forbidden")
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:  # noqa: N802
        if self._contains_sys_path_target(node.target):
            self._report(node, "mutating sys.path is forbidden")
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:  # noqa: N802
        if any(self._contains_sys_path_target(target) for target in node.targets):
            self._report(node, "deleting from sys.path is forbidden")
        self.generic_visit(node)


def _dependency_violations(path: Path, source: str) -> list[str]:
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        return [f"{path}:{error.lineno}: could not parse module: {error.msg}"]
    visitor = _BoundaryVisitor(path)
    visitor.visit(tree)
    return visitor.violations


def _production_python_files() -> list[Path]:
    return sorted(
        path
        for path in _PACKAGE_ROOT.rglob("*.py")
        if "__pycache__" not in path.parts
        and "tests" not in path.relative_to(_PACKAGE_ROOT).parts
        and not path.name.startswith("test_")
    )


def test_production_modules_respect_dependency_boundary() -> None:
    violations = [
        violation
        for path in _production_python_files()
        for violation in _dependency_violations(path, path.read_text(encoding="utf-8"))
    ]
    assert not violations, "\n" + "\n".join(violations)


@pytest.mark.parametrize(
    ("relative_path", "source"),
    [
        ("runtime/core.py", "import sglang.srt.layers.linear\n"),
        ("runtime/core.py", "from vllm_omni.diffusion import Engine\n"),
        ("runtime/core.py", "from vllm import LLM\n"),
        ("runtime/core.py", "import sglang.multimodal_gen.runtime\n"),
        (
            "backends/sglang/executor.py",
            "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n",
        ),
        (
            "backends/sglang/executor.py",
            "from sglang.srt.model_executor.model_runner import ModelRunner\n",
        ),
        ("runtime/core.py", "import sys as system\nsystem.path.insert(0, '/tmp')\n"),
        ("runtime/core.py", "from sys import path as p\np += ['/tmp']\n"),
        (
            "runtime/core.py",
            "import importlib as loader\nloader.import_module('vllm_omni.diffusion')\n",
        ),
        ("runtime/core.py", "from diffusers import DiffusionPipeline\n"),
        (
            "runtime/core.py",
            "from omni_flow.examples.lance_pipeline import role_impl\n",
        ),
        ("runtime/core.py", "import diffusers as d\nd.DiffusionPipeline\n"),
        (
            "runtime/core.py",
            "import importlib\nname = 'module'\nimportlib.import_module(name)\n",
        ),
    ],
)
def test_boundary_parser_rejects_forbidden_dependencies(
    relative_path: str, source: str
) -> None:
    path = _PACKAGE_ROOT / relative_path
    assert _dependency_violations(path, source)


def test_boundary_parser_allows_package_local_and_standard_imports() -> None:
    source = "from dataclasses import dataclass\nfrom .contracts import RequestKey\n"
    assert not _dependency_violations(_PACKAGE_ROOT / "runtime/core.py", source)


def test_package_import_is_foundation_only_and_lightweight() -> None:
    code = """
import sys
import omni_flow.compute_flow.diffusion as diffusion

assert diffusion.__all__ == ()
for forbidden in ("torch", "sglang", "vllm", "vllm_omni", "diffusers"):
    assert not any(
        name == forbidden or name.startswith(forbidden + ".")
        for name in sys.modules
    ), (forbidden, sorted(name for name in sys.modules if name.startswith(forbidden)))
"""
    environment = os.environ.copy()
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT) + (
        os.pathsep + existing_path if existing_path else ""
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPOSITORY_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_all_production_modules_import_without_execution_frameworks() -> None:
    module_names = [
        "omni_flow.compute_flow.diffusion"
        + (
            ""
            if path.name == "__init__.py"
            else "." + ".".join(path.relative_to(_PACKAGE_ROOT).with_suffix("").parts)
        )
        for path in _production_python_files()
        if ".".join(path.relative_to(_PACKAGE_ROOT).with_suffix("").parts)
        not in _EXECUTION_FRAMEWORK_MODULES
    ]
    code = f"""
import importlib
import sys

for module_name in {module_names!r}:
    torch_was_loaded = "torch" in sys.modules
    importlib.import_module(module_name)
    if not torch_was_loaded and "torch" in sys.modules:
        raise AssertionError(("module imported torch", module_name))

for forbidden in ("torch", "sglang", "vllm", "vllm_omni", "diffusers"):
    assert not any(
        name == forbidden or name.startswith(forbidden + ".")
        for name in sys.modules
    ), (forbidden, sorted(name for name in sys.modules if name.startswith(forbidden)))
"""
    environment = os.environ.copy()
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(_REPOSITORY_ROOT) + (
        os.pathsep + existing_path if existing_path else ""
    )
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=_REPOSITORY_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
