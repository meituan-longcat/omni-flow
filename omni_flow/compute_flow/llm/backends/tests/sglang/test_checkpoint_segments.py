"""Logical SWA ring windows across fixed physical checkpoint blocks."""
import pytest
from omni_flow.data_flow.client.checkpoints import source_segments


def test_ring_slice_crosses_blocks_without_copying_padding():
    field = dict(bytes=80, segments=[dict(index=4, offset=0, bytes=32),
        dict(index=7, offset=0, bytes=32), dict(index=9, offset=0, bytes=16)])
    assert source_segments(field, 24, 48) == [(4, 24, 8), (7, 0, 32), (9, 0, 8)]
    assert source_segments(field, 72, 8) == [(9, 8, 8)]
    with pytest.raises(ValueError):
        source_segments(field, 72, 16)
    with pytest.raises(ValueError):
        source_segments(dict(field, bytes=96), 0, 16)


def test_indivisible_field_preserves_existing_offset():
    assert source_segments(dict(bytes=80, index=3, offset=16), 8, 24) == [(3, 24, 24)]


def test_startup_transfer_unit_is_explicit_and_dtype_aligned():
    from omni_flow.compute_flow.llm.backends.sglang.state_checkpoint import checkpoint_output_plan
    row = dict(participant=0, state_checkpoint_fields={'state': dict(dtype='f32', shape=[2, 3])},
               state_checkpoint_field_contiguous_bytes={'state': 4})
    plan = checkpoint_output_plan([row], [0])
    assert plan['field_contiguous_bytes'] == {'checkpoint:0:state': 4}
    for bad in (True, 3, 16, 0):
        row['state_checkpoint_field_contiguous_bytes']['state'] = bad
        with pytest.raises(ValueError, match='contiguous unit'):
            checkpoint_output_plan([row], [0])
