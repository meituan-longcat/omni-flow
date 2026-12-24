from types import SimpleNamespace as NS

from omni_flow.compute_flow.llm.backends.sglang.state_layout import state_partition


def test_packed_channels_are_sharded_per_subblock():
    shape = NS(conv_shard_groups=[4, 4, 8], num_heads=8)
    left = state_partition(shape, (8, 3), field='conv', rank=0, size=2)
    right = state_partition(shape, (8, 3), field='conv', rank=1, size=2)
    assert left == dict(axis=0, full_size=16, ranges=[
        dict(start=0, length=2), dict(start=4, length=2), dict(start=8, length=4)])
    assert right['ranges'] == [dict(start=2, length=2), dict(start=6, length=2), dict(start=12, length=4)]
    full = state_partition(shape, (16, 3), field='conv', rank=0, size=1)
    assert full['full_size'] == left['full_size'] == right['full_size']


def test_inner_channel_axis_and_temporal_heads():
    shape = NS(conv_shard_groups=[4, 4, 8], conv_slice_axis=1, num_heads=8)
    assert state_partition(shape, (3, 8), field='conv', rank=1, size=2)['axis'] == 1
    assert state_partition(shape, (4, 2, 3), field='temporal', rank=1, size=2) == dict(
        axis=0, full_size=8, ranges=[dict(start=4, length=4)])


def test_opaque_or_replicated_shapes_do_not_invent_semantic_coordinates():
    assert state_partition(NS(num_heads=8), (8, 3), field='conv', rank=0, size=2) is None
    assert state_partition(NS(conv_shard_groups=[3, 5]), (4, 3), field='conv', rank=0, size=2) is None
    assert state_partition(NS(num_heads=8), (8, 2, 3), field='temporal', rank=0, size=2) == dict(
        axis=0, full_size=8, ranges=[dict(start=0, length=8)], replicated=True)


def test_multi_head_per_rank_replicated_strided_and_contiguous_partitions():
    shape = NS(num_heads=32, conv_slice_axis=0, conv_shard_groups=[16, 16, 32])
    # Strided multi-node: linear_tp=8, world_tp=16, 4 temporal heads per rank.
    for rank in range(8):
        node0 = state_partition(shape, (4, 128, 128), field='temporal', rank=rank, size=16, replica_stride=8)
        node1 = state_partition(shape, (4, 128, 128), field='temporal', rank=rank + 8, size=16, replica_stride=8)
        assert node0 == node1
        assert node0 == dict(
            axis=0, full_size=32, ranges=[dict(start=rank * 4, length=4)], replicated=True
        )
    # Contiguous replication (replica_stride=None): ranks 0,1 share heads 0..4; ranks 14,15 share heads 28..32.
    assert state_partition(shape, (4, 128, 128), field='temporal', rank=0, size=16) == dict(
        axis=0, full_size=32, ranges=[dict(start=0, length=4)], replicated=True
    )
    assert state_partition(shape, (4, 128, 128), field='temporal', rank=1, size=16) == dict(
        axis=0, full_size=32, ranges=[dict(start=0, length=4)], replicated=True
    )
    assert state_partition(shape, (4, 128, 128), field='temporal', rank=15, size=16) == dict(
        axis=0, full_size=32, ranges=[dict(start=28, length=4)], replicated=True
    )
    # Multi-group conv strided across linear_tp=8, world_tp=16 (8 channels per rank: 2+2+4).
    conv_n0 = state_partition(shape, (8, 4), field='conv', rank=3, size=16, replica_stride=8)
    conv_n1 = state_partition(shape, (8, 4), field='conv', rank=11, size=16, replica_stride=8)
    assert conv_n0 == conv_n1
    assert conv_n0 == dict(
        axis=0,
        full_size=64,
        ranges=[dict(start=6, length=2), dict(start=22, length=2), dict(start=44, length=4)],
        replicated=True,
    )
