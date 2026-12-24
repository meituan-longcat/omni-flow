"""Prepared output callbacks consume shared views without per-row MM calls."""
import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.data_flow.client.forward.stream import (
    PreparedOutputTensors, export_stream, publish_rows_batch, consume_rows_async,
    close_compute_buffers_steps,
)


class NoMM:
    def __getattr__(self, name):
        raise AssertionError(f'per-row MM call: {name}')


@pytest.mark.asyncio
async def test_default_row_notifications_need_no_mm_or_copy_after_worker_close(monkeypatch):
    from omni_flow.compute_flow.utils import resource_program
    def forbidden(*args, **kwargs):
        raise AssertionError('default prepared views must not dispatch Compute')
    monkeypatch.setattr(resource_program, 'capture_compute_context', forbidden)
    tensor = torch.arange(8, dtype=torch.int64).reshape(8, 1)
    outputs = PreparedOutputTensors({'ids': tensor}, [{'ids': {'capability': {}, 'index': 0, 'spec': {}}}])
    authority = export_stream(NoMM(), 1, outputs)
    address = tensor.data_ptr()
    # The final terminal callback runs after worker views have been cleared.
    for start, end in [(0, 3), (3, 8)]:
        packet, = publish_rows_batch(NoMM(), [(authority, {}, start, end)])
        assert not isinstance(packet, BaseException)
        await consume_rows_async(NoMM(), packet, outputs)
    assert outputs['ids'].data_ptr() == address
    assert outputs['ids'].flatten().tolist() == list(range(8))


@pytest.mark.asyncio
async def test_actual_override_targets_are_populated_from_prepared_transport():
    source = PreparedOutputTensors({'ids': torch.arange(4).reshape(4, 1)}, [{}])
    target = torch.full((4, 1), -1, dtype=torch.int64)
    outputs = PreparedOutputTensors({'ids': target}, source.allocations_by_rank, source)
    packet = dict(format='prepared_stream_v1', start=1, end=3, names=['ids'])
    await consume_rows_async(NoMM(), packet, outputs)
    assert target.flatten().tolist() == [-1, 1, 2, -1]


@pytest.mark.asyncio
async def test_notifications_cannot_exceed_original_buffer_or_change_fields():
    outputs = PreparedOutputTensors({'ids': torch.empty(4, 1)}, [{}])
    for packet in [dict(start=0, end=5, names=['ids']), dict(start=0, end=1, names=['other'])]:
        with pytest.raises(ValueError):
            await consume_rows_async(NoMM(), dict(format='prepared_stream_v1', **packet), outputs)


@pytest.mark.asyncio
async def test_merged_row_notifications_copy_custom_targets_once(monkeypatch):
    from omni_flow.data_flow.client.forward import stream
    source = PreparedOutputTensors({'ids': torch.arange(8).reshape(8, 1)}, [{}])
    target = torch.full((8, 1), -1, dtype=torch.int64)
    outputs = PreparedOutputTensors({'ids': target}, source.allocations_by_rank, source)
    original, calls = stream._copy_prepared_rows, []
    def copy(*args):
        calls.append(args[-2:])
        return original(*args)
    monkeypatch.setattr(stream, '_copy_prepared_rows', copy)
    packets = [dict(format='prepared_stream_v1', start=a, end=b, names=['ids'])
               for a, b in [(1, 3), (3, 5), (5, 7)]]
    assert await stream.consume_rows_batch_async(NoMM(), packets, outputs, expected_start=1) == 7
    assert calls == [(1, 7)]
    assert target.flatten().tolist() == [-1, 1, 2, 3, 4, 5, 6, -1]


@pytest.mark.asyncio
async def test_later_invalid_row_notification_prevents_all_custom_copies(monkeypatch):
    from omni_flow.data_flow.client.forward import stream
    source = PreparedOutputTensors({'ids': torch.arange(8).reshape(8, 1)}, [{}])
    target = torch.full((8, 1), -1, dtype=torch.int64)
    outputs = PreparedOutputTensors({'ids': target}, source.allocations_by_rank, source)
    def forbidden(*args):
        raise AssertionError('partial copy before whole callback validation')
    monkeypatch.setattr(stream, '_copy_prepared_rows', forbidden)
    for second in [dict(start=4, end=5, names=['ids']), dict(start=3, end=9, names=['ids']),
                   dict(start=3, end=4, names=['ids', 'ids']), dict(start=3, end=4, names=['other'])]:
        packets = [dict(format='prepared_stream_v1', start=0, end=3, names=['ids']),
                   dict(format='prepared_stream_v1', **second)]
        with pytest.raises(ValueError):
            await stream.consume_rows_batch_async(NoMM(), packets, outputs, expected_start=0)
        assert target.flatten().tolist() == [-1] * 8
    assert await stream.consume_rows_batch_async(NoMM(), [], outputs, expected_start=3) == 3
    assert await stream.consume_rows_batch_async(NoMM(), [], {}, expected_start=0) == 0


@pytest.mark.asyncio
async def test_malformed_row_metadata_is_rejected_before_compute():
    from omni_flow.data_flow.client.forward import stream
    outputs = PreparedOutputTensors({'ids': torch.empty(4, 1)}, [{}])
    for packet in [dict(start=0, end=1, names=['ids']),
                   dict(format='prepared_stream_v1', start=-1, end=1, names=['ids']),
                   dict(format='prepared_stream_v1', start=0, end=1, names=3)]:
        with pytest.raises(ValueError):
            await stream.consume_rows_batch_async(NoMM(), [packet], outputs, expected_start=0)
