from __future__ import annotations

import torch

from omni_flow.examples.minicpmo_4_5.role_impl.thinker import (
    _aligned_tts_condition,
)


def test_tts_condition_uses_stop_forward_for_last_text_token():
    tokens = torch.tensor([10, 11, 151704])
    # Rows correspond to: prompt -> token 10, token 10 -> token 11,
    # token 11 -> stop. The first row must not be paired with token 10.
    hidden = torch.tensor([[100.0], [110.0], [120.0]])

    text, aligned = _aligned_tts_condition(tokens, hidden, {151704})

    assert text.tolist() == [10, 11]
    assert aligned.tolist() == [[110.0], [120.0]]


def test_tts_condition_drops_unfed_last_token_on_length_finish():
    tokens = torch.tensor([10, 11, 12])
    hidden = torch.tensor([[100.0], [110.0], [120.0]])

    text, aligned = _aligned_tts_condition(tokens, hidden, {151704})

    assert text.tolist() == [10, 11]
    assert aligned.tolist() == [[110.0], [120.0]]
