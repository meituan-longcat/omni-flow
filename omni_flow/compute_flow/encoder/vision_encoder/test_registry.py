import pytest

from omni_flow.compute_flow.encoder.vision_encoder.base import VisionEncoderHook
from omni_flow.compute_flow.encoder.vision_encoder.registry import (
    load_vision_encoder_hook_class,
)


def test_load_hook_class_by_dotted_path():
    cls = load_vision_encoder_hook_class(
        "omni_flow.compute_flow.encoder.vision_encoder.base.VisionEncoderHook"
    )
    assert cls is VisionEncoderHook


def test_reject_non_hook_dotted_path():
    with pytest.raises(TypeError, match="must subclass VisionEncoderHook"):
        load_vision_encoder_hook_class("builtins.dict")
