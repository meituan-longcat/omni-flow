from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.fish_speech_s2_pro.role_impl.modeling import (
    _FISH_CONTROL_SPECS,
    S2ProSGLangTextModel,
)


def test_fish_tts_decode_overwrites_controls_and_keeps_generic_fields():
    model = object.__new__(S2ProSGLangTextModel)
    model._rep_history_len = 16
    buffers = {
        name: torch.full((4, dim), 123, dtype=dtype)
        for name, (dim, dtype) in _FISH_CONTROL_SPECS.items()
    }
    feedback = torch.full((4, 3), 9.0)
    mask = torch.ones((4, 1), dtype=torch.bool)
    buffers[SEQUENCE_INPUT_EMBS_KEY] = feedback
    buffers["sequence_input_ids"] = torch.tensor(
        [[0], [99], [99], [0]], dtype=torch.int32
    )
    buffers[MULTIMODAL_FILL_MASK_KEY] = mask
    req = SimpleNamespace(input_extra_infos={}, output_ids=[3, 4])
    model.fill_input_buffer_decode(
        buffers=buffers,
        req=req,
        decode_offset=2,
        generation_step=3,
        history_offset=4,
        buffer_offset=1,
        length=2,
    )
    for name in _FISH_CONTROL_SPECS:
        assert not torch.all(buffers[name][1:3] == 123), name
        assert torch.all(buffers[name][[0, 3]] == 123), name
    assert torch.all(feedback == 9)
    assert mask.all()
    assert buffers["fish_step_count"][1:3].tolist() == [[3], [3]]
    assert buffers["fish_prev_token_count"][1:3].tolist() == [[3], [3]]
    assert buffers["fish_prev_tokens"][1:3, :3].tolist() == [
        [3, 4, 99],
        [3, 4, 99],
    ]
