from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).parents[1]
FORBIDDEN_MODULES = ("sglang_omni", "vllm_omni")


def test_python_has_no_forbidden_runtime_imports():
    violations = []
    for path in ROOT.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                if name.startswith(FORBIDDEN_MODULES):
                    violations.append(f"{path.relative_to(ROOT)}:{node.lineno}:{name}")
    assert not violations, "forbidden imports:\n" + "\n".join(violations)


def test_launch_and_config_do_not_inject_forbidden_projects():
    violations = []
    for suffix in ("*.sh", "*.yaml", "*.yml"):
        for path in ROOT.rglob(suffix):
            source = path.read_text(encoding="utf-8").lower()
            for token in ("sglang-omni", "vllm-omni"):
                if token in source:
                    violations.append(f"{path.relative_to(ROOT)}:{token}")
    assert not violations, "forbidden runtime paths:\n" + "\n".join(violations)


def test_official_component_and_token2wav_boundaries_are_explicit():
    encoders = (ROOT / "role_impl" / "encoders.py").read_text(encoding="utf-8")
    decoder = (ROOT / "role_impl" / "decoder.py").read_text(encoding="utf-8")
    config = (ROOT / "config.yaml").read_text(encoding="utf-8")
    assert "official_component" in encoders
    assert "AutoImageProcessor.from_pretrained" in encoders
    assert "AutoFeatureExtractor.from_pretrained" in encoders
    assert "from stepaudio2 import Token2wav" in decoder
    assert "._core" not in decoder
    assert "MiniCPMO45SglangTalker" in config
