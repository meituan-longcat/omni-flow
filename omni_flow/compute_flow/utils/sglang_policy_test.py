from types import SimpleNamespace

from omni_flow.compute_flow.utils.sglang_policy import (
    configure_omni_language_only,
    strip_sglang_native_mm_args,
)


class _FakeServerArgs:
    def __init__(self):
        self.language_only = False
        self.model_config = object()
        self.language_only_seen_by_model_config = None

    def get_model_config(self):
        self.language_only_seen_by_model_config = self.language_only
        self.model_config = SimpleNamespace(hf_config=SimpleNamespace())
        return self.model_config


def test_strip_sglang_native_mm_args_preserves_omni_runner_args():
    params = {
        "model_path": "/checkpoint",
        "language_only": None,
        "encoder_urls": ["http://encoder"],
        "enable_prefix_mm_cache": True,
        "tensor_parallel_size": 2,
    }

    removed = strip_sglang_native_mm_args(params)

    assert removed == ("enable_prefix_mm_cache", "encoder_urls", "language_only")
    assert params == {"model_path": "/checkpoint", "tensor_parallel_size": 2}


def test_language_only_is_scoped_to_model_config_not_runtime_epd():
    server_args = _FakeServerArgs()

    model_config = configure_omni_language_only(server_args)

    assert server_args.language_only_seen_by_model_config is True
    assert server_args.language_only is False
    assert server_args.enable_multimodal is False
    assert server_args.encoder_only is False
    assert server_args.encoder_urls == []
    assert server_args.enable_prefix_mm_cache is False
    assert model_config.hf_config.language_only is True
    assert model_config.hf_config.encoder_only is False
