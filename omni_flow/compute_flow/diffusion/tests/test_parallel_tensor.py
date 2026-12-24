from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from ..parallel.contracts import shard_range
from ..parallel.sp import shard_sequence, unpad_gathered_sequence
from ..parallel.tp import shard_tensor


def test_tp_reference_slice_zero_pads_the_final_shard() -> None:
    tensor = torch.arange(10)
    shard = shard_range(10, 3, 2, allow_padding=True)
    assert shard_tensor(tensor, shard, axis=0).tolist() == [8, 9, 0, 0]


def test_sp_reference_shard_and_gather_unpad_round_trip() -> None:
    tensor = torch.arange(10).reshape(1, 10, 1)
    shards = tuple(
        shard_sequence(
            tensor,
            shard_range(10, 3, rank, allow_padding=True),
            sequence_axis=1,
        )
        for rank in range(3)
    )
    gathered = torch.cat(shards, dim=1)
    restored = unpad_gathered_sequence(
        gathered, shard_range(10, 3, 0, allow_padding=True), sequence_axis=1
    )
    torch.testing.assert_close(restored, tensor)
