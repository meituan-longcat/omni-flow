from types import SimpleNamespace
from pathlib import Path

import torch
import yaml

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.tts.test_support import (
    complete_tts_request_cache_config,
)
from omni_flow.compute_flow.utils.gen_page_ids import HISTORY_INPUT_EMBS_KEY
from omni_flow.examples.qwen3_tts.role_impl.modeling import Qwen3TTSTalker


def test_qwen_tts_request_cache_yaml_is_self_contained():
    config = yaml.safe_load(
        Path(__file__).with_name("config.yaml").read_text(encoding="utf-8")
    )
    assert config["talker"]["backend_params"]["request_cache_config"] == (
        complete_tts_request_cache_config(
            hidden_size=2048, audio_code_width=16
        )
    )


def test_qwen_tts_decode_preserves_feedback_and_leaves_mask_to_request_cache():
    model = object.__new__(Qwen3TTSTalker)
    feedback = torch.full((4, 3), 9.0)
    mask = torch.ones((4, 1), dtype=torch.bool)
    buffers = {
        HISTORY_INPUT_EMBS_KEY: feedback,
        MULTIMODAL_FILL_MASK_KEY: mask,
    }
    req = SimpleNamespace()
    model.fill_input_buffer_decode(
        buffers=buffers,
        req=req,
        decode_offset=0,
        generation_step=1,
        history_offset=4,
        buffer_offset=1,
        length=2,
    )
    assert torch.all(feedback == 9)
    assert mask.all()
    assert model._request_cache_generation_steps[id(req)] == 1
