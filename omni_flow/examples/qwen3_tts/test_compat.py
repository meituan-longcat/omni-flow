# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys

import pytest


def test_compat_installs_removed_check_model_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.utils import generic

    from omni_flow.examples.qwen3_tts.compat import (
        apply_qwen_tts_transformers_compatibility_patches,
    )

    monkeypatch.delattr(generic, "check_model_inputs", raising=False)
    monkeypatch.delitem(ROPE_INIT_FUNCTIONS, "default", raising=False)

    apply_qwen_tts_transformers_compatibility_patches()

    def target():
        return None

    installed = generic.check_model_inputs
    assert generic.check_model_inputs()(target) is target
    assert generic.check_model_inputs(target) is target
    assert "default" in ROPE_INIT_FUNCTIONS

    apply_qwen_tts_transformers_compatibility_patches()
    assert generic.check_model_inputs is installed


def test_compat_wraps_required_decorator_argument(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers.utils import generic

    from omni_flow.examples.qwen3_tts.compat import (
        apply_qwen_tts_transformers_compatibility_patches,
    )

    calls = []

    def required_argument_decorator(func):
        calls.append(func)
        return f"wrapped:{func.__name__}"

    monkeypatch.setattr(
        generic,
        "check_model_inputs",
        required_argument_decorator,
        raising=False,
    )

    apply_qwen_tts_transformers_compatibility_patches()

    def target():
        return None

    assert generic.check_model_inputs()(target) == "wrapped:target"
    assert generic.check_model_inputs(target) == "wrapped:target"
    assert calls == [target, target]


def test_spawn_sitecustomize_initializes_qwen_tts_before_user_imports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from omni_flow.examples.qwen3_tts.compat import (
        configure_qwen_tts_spawn_compat,
    )

    # configure_spawn_sitecustomize intentionally mutates the parent process
    # so later multiprocessing children inherit the hook. Keep that production
    # behavior scoped to this test; otherwise unrelated subprocess tests load
    # qwen_tts (and torch) from sitecustomize merely because they run later.
    original_pythonpath = os.environ.get("PYTHONPATH")
    if original_pythonpath is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", original_pythonpath)
    directory = configure_qwen_tts_spawn_compat()
    env = dict(os.environ)
    project_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "../../..")
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [directory, project_root, env.get("PYTHONPATH", "")]
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from transformers.utils.generic import check_model_inputs; "
                "from transformers.models.auto.configuration_auto import "
                "CONFIG_MAPPING; "
                "assert callable(check_model_inputs); "
                "assert CONFIG_MAPPING['qwen3_tts'].__name__ == "
                "'Qwen3TTSConfig'"
            ),
        ],
        check=True,
        env=env,
        cwd=project_root,
    )


def test_processor_loader_patches_transformers_5_regex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers
    from qwen_tts.core.models import Qwen3TTSProcessor

    from omni_flow.examples.qwen3_tts.compat import load_qwen3_tts_processor

    calls = []

    class FakeTokenizer:
        init_kwargs = {"name_or_path": "checkpoint"}

        @classmethod
        def _patch_mistral_regex(cls, tokenizer, model_path, **kwargs):
            calls.append((tokenizer, model_path, kwargs))
            return tokenizer

    processor = type("FakeProcessor", (), {"tokenizer": FakeTokenizer()})()

    def from_pretrained(model_path, **kwargs):
        calls.append((model_path, kwargs))
        return processor

    monkeypatch.setattr(transformers, "__version__", "5.3.0")
    monkeypatch.setattr(Qwen3TTSProcessor, "from_pretrained", from_pretrained)

    assert load_qwen3_tts_processor("checkpoint") is processor
    assert calls[0] == ("checkpoint", {})
    assert calls[1][0] is processor.tokenizer
    assert calls[1][1] == "checkpoint"
    assert calls[1][2]["fix_mistral_regex"] is True
