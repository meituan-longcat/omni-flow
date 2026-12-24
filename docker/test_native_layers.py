"""Check real Cargo edges so new applications cannot leak into framework builds."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_framework_dependency_closure_excludes_applications():
    metadata = json.loads(subprocess.check_output([
        "cargo", "metadata", "--offline", "--locked", "--no-deps", "--format-version", "1"
    ], cwd=ROOT, text=True))
    packages = {package["name"]: package for package in metadata["packages"]}
    for package in packages.values():
        path = Path(package["manifest_path"]).relative_to(ROOT)
        if "examples" in path.parts or "tools" in path.parts:
            continue
        for dependency in package["dependencies"]:
            target = dependency.get("path")
            if target:
                assert not {"examples", "tools"}.intersection(Path(target).relative_to(ROOT).parts), (
                    package["name"], dependency["name"])
    assert "omni-flow-python-sdk" in packages
    assert (ROOT / "omni_flow/data_flow/client/native").is_dir() and not (ROOT / "omni_flow/data_flow/v2").exists()
    assert not (ROOT / "omni_flow/compute_flow/entry/native_bindings.rs").exists()
    defaults = set(metadata["workspace_default_members"])
    assert not any(p["id"] in defaults and "/examples/" in p["manifest_path"]
                   for p in packages.values())


def test_compute_runtime_imports_do_not_depend_on_examples():
    for path in (ROOT / "omni_flow/compute_flow").rglob("*.py"):
        if path.name.startswith("test_") or "tests" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            assert not any(module == "omni_flow.examples" or
                           module.startswith("omni_flow.examples.") for module in modules), path


def _cache_frontend():
    spec = importlib.util.spec_from_file_location("cached_build", ROOT / "docker/build_cached_image.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cached_image_keeps_canonical_build_and_external_target():
    source = (ROOT / "docker/Dockerfile").read_text()
    assert "RUN --mount=" not in source  # Canonical recipe stays Kaniko-compatible.
    cached = _cache_frontend().cached_recipe(source)
    assert cached.count("RUN --mount=") == 2
    assert 'rm -rf "$CARGO_TARGET_DIR"' not in cached
    assert cached.count("bash docker/build_native.sh all") == 1
    assert "target=/tmp/omni-flow-native-build,sharing=locked" in cached
    assert "target=/workspace/sglang/rust/sglang-radix-tree/target,sharing=locked" in cached
    with pytest.raises(ValueError):
        _cache_frontend().cached_recipe(source.replace("BUILD_OMNI", "RENAMED"))


def test_shared_client_package_is_independent_from_benchmark_reports():
    metadata=json.loads(subprocess.check_output([
        "cargo","metadata","--offline","--locked","--no-deps","--format-version","1"
    ],cwd=ROOT,text=True))
    package=next(package for package in metadata["packages"] if package["name"]=="omni-flow-client")
    assert Path(package["manifest_path"]).relative_to(ROOT)==Path("omni_flow/utils/client/native/Cargo.toml")
    assert not (ROOT/"omni_flow/examples/benchmark/native_client.py").exists()
    assert not (ROOT/"omni_flow/examples/benchmark/http_native.py").exists()
    for path in (ROOT/"omni_flow/utils/client").glob("*.py"):
        tree=ast.parse(path.read_text())
        for node in ast.walk(tree):
            modules=([node.module or ""] if isinstance(node,ast.ImportFrom) else
                [alias.name for alias in node.names] if isinstance(node,ast.Import) else [])
            assert not any(module=="omni_flow.examples" or module.startswith("omni_flow.examples.") for module in modules),path
