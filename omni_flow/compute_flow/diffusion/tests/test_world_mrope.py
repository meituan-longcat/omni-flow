from __future__ import annotations

import torch

from ..backends.torch.world_mrope import (
    action_positions,
    text_positions,
    vision_positions,
)


def test_world_mrope_text_video_and_action_axes() -> None:
    text, offset = text_positions(3, 2)
    torch.testing.assert_close(text, torch.tensor([[2, 3, 4]]).expand(3, -1))
    assert offset == 5
    vision, next_offset = vision_positions(2, 2, 2, offset, fps=None)
    assert vision.shape == (3, 8)
    assert vision[0].tolist() == [5, 5, 5, 5, 6, 6, 6, 6]
    assert next_offset == 7
    action, _ = action_positions(2, 4, action_fps=None)
    assert action[0].tolist() == [5, 6]
