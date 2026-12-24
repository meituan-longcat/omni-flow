# SPDX-License-Identifier: Apache-2.0
"""OmniFlow compatibility shims for upstream qwen-tts."""

from __future__ import annotations

import inspect
import os
import threading
from typing import Any, Callable

import torch
from packaging.version import Version

from omni_flow.compute_flow.llm.tts.spawn_compat import configure_spawn_sitecustomize

_APPLY_LOCK = threading.Lock()
_PATCHED_FLAG = "_omni_flow_qwen_tts_compat_patched"
_AUTO_DOCSTRING_PATCHED_FLAG = "_omni_flow_qwen_tts_auto_docstring_patched"


def patch_tokenizer_decoder_mask_api(module: Any) -> None:
    """Adapt the upstream codec's cache-free mask calls to Transformers 5.

    The codec invokes its transformer on complete chunks without a KV cache;
    its internally generated cache_position is consequently arange(chunk_len).
    Transformers 5 derives that same offset from the empty cache. Do not apply
    this adapter to cached generation or change Transformers' global helpers.
    """
    from functools import wraps

    for name in ("create_causal_mask", "create_sliding_window_causal_mask"):
        original = getattr(module, name)
        if getattr(original, "_omni_flow_codec_mask_api", False):
            continue
        params = inspect.signature(original).parameters
        if "input_embeds" in params:
            continue
        if "inputs_embeds" not in params:
            raise RuntimeError(f"Unsupported tokenizer mask API: {name}")

        def adapt(function, accepts_cache_position):
            @wraps(function)
            def call(*args, **kwargs):
                if "input_embeds" in kwargs:
                    if "inputs_embeds" in kwargs:
                        raise TypeError("Both input_embeds and inputs_embeds supplied")
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                if not accepts_cache_position and "cache_position" in kwargs:
                    if kwargs.get("past_key_values") is not None:
                        raise ValueError("Codec mask compatibility requires cache-free chunks")
                    kwargs.pop("cache_position")
                return function(*args, **kwargs)

            call._omni_flow_codec_mask_api = True
            return call

        setattr(module, name, adapt(original, "cache_position" in params))


def _patch_lenient_auto_docstring() -> None:
    """Exempt only qwen-tts's incompatible tokenizer decoder docstring.

    Newer Transformers auto-documentation rejects its cache_position argument.
    All other targets, including their documentation errors, remain untouched.
    """
    from functools import wraps
    import transformers.utils as transformers_utils

    current = getattr(transformers_utils, "auto_docstring", None)
    if current is None or getattr(current, _AUTO_DOCSTRING_PATCHED_FLAG, False):
        return

    @wraps(current)
    def auto_docstring_compat(*args: Any, **kwargs: Any) -> Any:
        if len(args) == 1 and not kwargs:
            target = args[0]
            if (
                getattr(target, "__module__", "")
                == "qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2"
                and getattr(target, "__qualname__", "")
                == "Qwen3TTSTokenizerV2DecoderTransformerModel.forward"
            ):
                return target
        return current(*args, **kwargs)

    setattr(auto_docstring_compat, _AUTO_DOCSTRING_PATCHED_FLAG, True)
    transformers_utils.auto_docstring = auto_docstring_compat


def configure_qwen_tts_spawn_compat() -> str:
    """Prepend the scoped sitecustomize directory for spawned interpreters."""
    return configure_spawn_sitecustomize(__file__)


def _compute_default_rope_parameters(
    config: Any,
    device: torch.device | None = None,
    seq_len: int | None = None,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, float]:
    del seq_len, layer_type
    base = getattr(config, "rope_theta", getattr(config, "default_theta", 10000.0))
    partial_rotary_factor = getattr(config, "partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        head_dim = config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, dim, 2, dtype=torch.int64).to(
                device=device, dtype=torch.float
            )
            / dim
        )
    )
    return inv_freq, 1.0


def apply_qwen_tts_transformers_compatibility_patches() -> None:
    """Patch Transformers APIs expected by qwen-tts."""
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.utils import generic

    with _APPLY_LOCK:
        _patch_lenient_auto_docstring()
        ROPE_INIT_FUNCTIONS.setdefault("default", _compute_default_rope_parameters)

        current = getattr(generic, "check_model_inputs", None)
        if current is None:

            def check_model_inputs_compat(
                func: Callable[..., Any] | None = None,
            ) -> Callable[..., Any]:
                """Provide the decorator API missing from some Transformers releases."""
                if func is None:

                    def decorator(inner: Callable[..., Any]) -> Callable[..., Any]:
                        return inner

                    return decorator
                return func

            setattr(check_model_inputs_compat, _PATCHED_FLAG, True)
            generic.check_model_inputs = check_model_inputs_compat
            return

        if getattr(current, _PATCHED_FLAG, False):
            return

        try:
            signature = inspect.signature(current)
        except (TypeError, ValueError):
            return

        params = list(signature.parameters.values())
        needs_func_arg = (
            len(params) == 1
            and params[0].default is inspect.Parameter.empty
            and params[0].kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        )
        if not needs_func_arg:
            return

        original = current

        def check_model_inputs_compat(
            func: Callable[..., Any] | None = None,
        ) -> Callable[..., Any]:
            if func is None:

                def decorator(inner: Callable[..., Any]) -> Callable[..., Any]:
                    return original(inner)

                return decorator
            return original(func)

        check_model_inputs_compat.__name__ = getattr(
            original, "__name__", "check_model_inputs"
        )
        check_model_inputs_compat.__doc__ = getattr(original, "__doc__", None)
        setattr(check_model_inputs_compat, _PATCHED_FLAG, True)
        generic.check_model_inputs = check_model_inputs_compat


def register_qwen3_tts_hf_config() -> None:
    """Register the official Qwen3-TTS config before SGLang reads it."""
    apply_qwen_tts_transformers_compatibility_patches()
    from qwen_tts.core.models import Qwen3TTSConfig
    from transformers import AutoConfig

    if not getattr(Qwen3TTSConfig, "_omni_flow_sglang_patched", False):
        original_init = Qwen3TTSConfig.__init__

        def _patched_init(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            talker_config = getattr(self, "talker_config", None)
            if talker_config is not None:
                self.text_config = talker_config

        Qwen3TTSConfig.__init__ = _patched_init
        Qwen3TTSConfig._omni_flow_sglang_patched = True
    try:
        AutoConfig.register("qwen3_tts", Qwen3TTSConfig)
    except ValueError:
        pass


def load_qwen3_tts_processor(model_path: str):
    """Load the official processor across Transformers 4.57 and 5.x."""
    apply_qwen_tts_transformers_compatibility_patches()
    import transformers
    from qwen_tts.core.models import Qwen3TTSProcessor

    if Version(transformers.__version__).major < 5:
        return Qwen3TTSProcessor.from_pretrained(
            model_path,
            fix_mistral_regex=True,
        )

    # Transformers 5.3 forwards fix_mistral_regex both explicitly and through
    # **kwargs inside TokenizersBackend, which raises before the patch runs.
    # Load first, then invoke the same patch on the tokenizer instance.
    processor = Qwen3TTSProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer
    patch_regex = getattr(type(tokenizer), "_patch_mistral_regex", None)
    if patch_regex is not None:
        patch_regex(
            tokenizer,
            model_path,
            init_kwargs=tokenizer.init_kwargs,
            fix_mistral_regex=True,
            is_local=os.path.isdir(model_path),
        )
    return processor
