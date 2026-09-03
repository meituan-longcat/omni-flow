from types import SimpleNamespace

from omni_flow.examples.qwen3_vl.role_impl.config import (
    decoder_hidden_and_deepstack_size,
    promote_text_config_fields,
)


class _TextConfig:
    hidden_size = 4096

    def to_dict(self):
        return {
            "hidden_size": self.hidden_size,
            "vocab_size": 151936,
            "rope_parameters": {"mrope_section": [24, 20, 20]},
        }


def test_qwen3_vl_dimensions_are_read_from_nested_text_config():
    config = SimpleNamespace(
        text_config=_TextConfig(),
        vision_config=SimpleNamespace(deepstack_visual_indexes=[8, 16, 24]),
    )
    assert decoder_hidden_and_deepstack_size(config) == (4096, 12288)


def test_promote_text_fields_preserves_outer_vl_config_and_existing_values():
    vision_config = SimpleNamespace(deepstack_visual_indexes=[8, 16, 24])
    config = SimpleNamespace(
        text_config=_TextConfig(),
        vision_config=vision_config,
        vocab_size=7,
    )

    assert promote_text_config_fields(config) is config
    assert config.hidden_size == 4096
    assert config.vocab_size == 7
    assert config.rope_parameters["mrope_section"] == [24, 20, 20]
    assert config.vision_config is vision_config
