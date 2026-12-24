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
                "'Qwen3TTSConfig'; "
                "from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 "
                "import Qwen3TTSTokenizerV2DecoderTransformerModel; "
                "assert Qwen3TTSTokenizerV2DecoderTransformerModel is not None"
            ),
        ],
        check=True,
        env=env,
        cwd=project_root,
    )


def test_auto_docstring_exempts_only_exact_qwen_decoder(monkeypatch):
    import transformers.utils as utils
    from omni_flow.examples.qwen3_tts.compat import _patch_lenient_auto_docstring

    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        raise ValueError("cache_position is part of signature, but not documented")

    monkeypatch.setattr(utils, "auto_docstring", original)
    _patch_lenient_auto_docstring()
    installed = utils.auto_docstring
    _patch_lenient_auto_docstring()
    assert utils.auto_docstring is installed

    def target():
        pass

    target.__module__ = "qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2"
    target.__qualname__ = "Qwen3TTSTokenizerV2DecoderTransformerModel.forward"
    assert installed(target) is target
    assert calls == []
    target.__module__ = "another_model"
    with pytest.raises(ValueError, match="not documented"):
        installed(target)
    target.__module__ = "qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2"
    target.__qualname__ = "AnotherDecoder.forward"
    with pytest.raises(ValueError, match="not documented"):
        installed(target)
    with pytest.raises(ValueError, match="not documented"):
        installed(custom_intro="other decorator form")


def test_auto_docstring_preserves_normal_decorator(monkeypatch):
    import transformers.utils as utils
    from omni_flow.examples.qwen3_tts.compat import _patch_lenient_auto_docstring

    def original(target=None, **kwargs):
        if target is None:
            return lambda func: (func, kwargs)
        return (target, kwargs)

    monkeypatch.setattr(utils, "auto_docstring", original)
    _patch_lenient_auto_docstring()
    target = lambda: None
    assert utils.auto_docstring(target) == (target, {})
    assert utils.auto_docstring(custom_intro="test")(target) == (
        target, {"custom_intro": "test"}
    )


def test_processor_loader_patches_transformers_5_regex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import transformers
    from omni_flow.examples.qwen3_tts.compat import (
        apply_qwen_tts_transformers_compatibility_patches,
        load_qwen3_tts_processor,
    )

    # Match the production loader: Transformers compatibility must be applied
    # before importing the upstream package, including when preparing mocks.
    apply_qwen_tts_transformers_compatibility_patches()
    from qwen_tts.core.models import Qwen3TTSProcessor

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


def test_codec_mask_adapter_matches_actual_transformers_masks():
    from types import SimpleNamespace
    import torch
    from transformers import PretrainedConfig
    from transformers import masking_utils
    from omni_flow.examples.qwen3_tts.compat import patch_tokenizer_decoder_mask_api

    module = SimpleNamespace(
        create_causal_mask=masking_utils.create_causal_mask,
        create_sliding_window_causal_mask=masking_utils.create_sliding_window_causal_mask,
    )
    originals = (module.create_causal_mask, module.create_sliding_window_causal_mask)
    patch_tokenizer_decoder_mask_api(module)
    config = PretrainedConfig(sliding_window=2)
    config._attn_implementation = 'eager'
    embeddings = torch.zeros(2, 4, 8)
    positions = torch.arange(4).unsqueeze(0)
    for name, original in zip(('create_causal_mask', 'create_sliding_window_causal_mask'), originals):
        import inspect
        params = inspect.signature(original).parameters
        current = dict(config=config, attention_mask=None, past_key_values=None, position_ids=positions)
        current['inputs_embeds' if 'inputs_embeds' in params else 'input_embeds'] = embeddings
        if 'cache_position' in params:
            current['cache_position'] = positions[0]
        expected = original(**current)
        actual = getattr(module, name)(config=config, input_embeds=embeddings,
            attention_mask=None, cache_position=positions[0], past_key_values=None,
            position_ids=positions)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert masking_utils.create_causal_mask is originals[0]
    patched = module.create_causal_mask
    patch_tokenizer_decoder_mask_api(module)
    assert module.create_causal_mask is patched
    if 'cache_position' not in inspect.signature(originals[0]).parameters:
        with pytest.raises(ValueError, match='cache-free'):
            module.create_causal_mask(input_embeds=embeddings, cache_position=positions[0], past_key_values=object())
