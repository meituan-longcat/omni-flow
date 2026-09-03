import json

import pytest
import torch

from omni_flow.examples.cosmos3.role_impl.llm import Cosmos3LlmBackend
from omni_flow.examples.cosmos3.role_impl.modeling.cosmos3 import Cosmos3ForCausalLM


def test_model_card_json_prompt_is_not_rewritten_when_templates_are_disabled():
    prompt = '{"duration":"7s","fps":24,"resolution":{"H":720,"W":1280}}'

    formatted = Cosmos3LlmBackend._format_video_prompt(
        prompt,
        {
            "num_frames": 121,
            "fps": 24.0,
            "height": 480,
            "width": 832,
            "add_duration_template": False,
            "add_resolution_template": False,
        },
    )

    assert json.loads(formatted) == json.loads(prompt)


def test_generator_model_returns_placeholder_without_sampling_empty_logits():
    batch = type(
        "Batch",
        (),
        {"batch_size": 2, "seq_lens": torch.tensor([3, 4], device="cpu")},
    )()
    output = type("Output", (), {"next_token_logits": None})()

    ids, cache = Cosmos3ForCausalLM.sample(
        object(), batch, lambda *_args: pytest.fail("sampler must not run"), output
    )

    assert ids.tolist() == [0, 0]
    assert cache == {}
