"""Actual async completion hooks retain every rank's completion attempt."""
import pytest
from omni_flow.data_flow.client.checkpoints import finish_capture_buffers
from omni_flow.data_flow.client.resources import DataFlowV2Resources

@pytest.mark.asyncio
async def test_checkpoint_completion_attempts_later_rank_after_failure():
    events = []
    class Manager:
        async def finish_output_async(self, name, request, device, session):
            events.append((name, request, device, session))
            if name == 'a':
                raise ValueError('rank completion failed')
    with pytest.raises(ValueError, match='rank completion failed'):
        await finish_capture_buffers(Manager(), 'r', 's', {},
            {'names_by_rank': [{'a': 'x', 'other': 'y'}, {}, {'b': 'z'}]})
    assert events == [('a', 'r', 'cpu', 's'), ('b', 'r', 'cpu', 's')]

@pytest.mark.asyncio
async def test_checkpoint_completion_rejects_inherited_async_over_sync_override():
    class Manager(DataFlowV2Resources):
        def __init__(self):
            pass
        def finish_output(self, *args):
            raise AssertionError('sync override must not run')
    with pytest.raises(TypeError, match='explicit async'):
        await finish_capture_buffers(Manager(), 'r', 's', {}, {'names_by_rank': [{'a': 'x'}]})
