"""Keep the migrated VLA runtime independent of reference model frameworks."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
RUNTIME_PATHS = (
    ROOT / "compute_flow" / "llm" / "vla",
    ROOT / "compute_flow" / "utils" / "modeling" / "gpt2_tokenizer.py",
    ROOT / "compute_flow" / "utils" / "modeling" / "sentencepiece_tokenizer.py",
    ROOT / "compute_flow" / "utils" / "modeling" / "vision_transformer.py",
    ROOT / "examples" / "smolvla" / "role_impl",
    ROOT / "examples" / "openvla" / "role_impl",
)
FORBIDDEN_ROOTS = {"transformers", "lerobot", "openvla", "timm", "vllm", "vllm_omni"}


def _python_files(path: Path):
    if path.is_file():
        yield path
    else:
        yield from path.rglob("*.py")


def test_vla_runtime_has_no_reference_framework_imports():
    violations = []
    for runtime_path in RUNTIME_PATHS:
        for source_path in _python_files(runtime_path):
            tree = ast.parse(source_path.read_text(), filename=str(source_path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if name.split(".", 1)[0] in FORBIDDEN_ROOTS:
                        violations.append(f"{source_path}:{node.lineno}: {name}")
    assert not violations, "forbidden runtime imports:\n" + "\n".join(violations)


def test_smolvla_resource_has_no_reference_checkout_path_override():
    resource = (ROOT / "examples" / "smolvla" / "resource.yaml").read_text(
        encoding="utf-8"
    )
    assert "OMNI_FLOW_LEROBOT_SRC" not in resource
    assert "PYTHONPATH:" not in resource


def test_smolvla_has_a_local_sglang_model_config():
    config_path = ROOT / "examples" / "smolvla" / "sglang_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["architectures"] == ["SmolVLAForCausalLM"]
    assert config["num_hidden_layers"] == 16
    assert config["hidden_size"] == 960
    assert config["num_attention_heads"] == 15
    assert config["num_key_value_heads"] == 5
