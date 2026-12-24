import pytest
import torch

from ..world_model import (
    WorldModelHistoryWindow,
    WorldModelMode,
    action_tensor,
    normalize_world_model_mode,
)


def test_world_model_modes_have_explicit_io_contracts():
    assert normalize_world_model_mode("t2v") is WorldModelMode.TEXT_TO_VIDEO
    assert normalize_world_model_mode("inverse-dynamics").produces_action
    assert normalize_world_model_mode("forward_dynamics").requires_action
    with pytest.raises(ValueError, match="unsupported"):
        normalize_world_model_mode("predict")


def test_action_tensor_validates_and_pads():
    value, raw_dim = action_tensor([[1, 2], [3, 4]], max_dim=4, expected_length=2)
    assert raw_dim == 2
    assert value.shape == (2, 4)
    assert torch.equal(value[:, 2:], torch.zeros(2, 2))
    with pytest.raises(ValueError, match="NaN"):
        action_tensor([[float("nan")]], max_dim=4)
    with pytest.raises(ValueError, match="max_dim"):
        action_tensor([[1.0]], max_dim=0)


def test_history_window_rolls_without_embedding_media_in_metadata():
    window = WorldModelHistoryWindow(max_frames=3, max_actions=2)
    window = window.append(frame_timestamps_ms=[1, 2], action_count=1)
    window = window.append(frame_timestamps_ms=[3, 4], action_count=2)
    assert window.turn == 2
    assert window.frame_timestamps_ms == (2, 3, 4)
    assert window.frame_count == 3
    assert window.action_count == 2
    with pytest.raises(ValueError, match="action_count"):
        window.append(action_count=-1)
    with pytest.raises(ValueError, match="exceeds"):
        WorldModelHistoryWindow(frame_count=2, max_frames=1)
