"""Standalone native yields retain SDK values and await physical delivery ACKs."""
from test_python_roles import BLOCK_OLD, run_python


def test_forward_carriers_keep_opaque_route_metadata_and_yield_ack_order():
    run_python(BLOCK_OLD + '''
import asyncio, threading
from omni_flow.control_flow import native
from omni_flow.control_flow.sdk.protocol import DataEvent, LeaseOutcome, RequestKey
from omni_flow.control_flow.tests.deterministic_runtime import ForwardRunner, ForwardRoute

async def main():
    request = RequestKey('forward-carrier', 'call')
    opaque, metadata = object(), object()
    owner = threading.get_ident()
    deliveries, acknowledged = [], []
    async def frames():
        yield {'value': opaque}
        assert acknowledged == [0]
        yield {'value': opaque}
        assert acknowledged == [0, 1]
    async def emit(event):
        assert threading.get_ident() == owner
        assert isinstance(event, DataEvent)
        assert event.payload['value'] is opaque
        assert event.user_meta['metadata'] is metadata
        assert event.framework_meta['flag'] is True
        deliveries.append(event)
        await asyncio.sleep(0)
        acknowledged.append(event.path[-1].yield_ordinal)
    old_from_wire = native().protocol_from_wire
    def forbidden(*args):
        raise AssertionError('prepared native event reentered protocol wire decoder')
    native().protocol_from_wire = forbidden
    try:
        result = await ForwardRunner(emit).run(
            request=request, activation_id='activation', source_node='worker.interface',
            base_path=(), routes=(ForwardRoute(
                'route', 'sink.interface', 'group', 'slot', 'lane',
                user_meta={'metadata': metadata}, framework_meta={'flag': True}),),
            forward_result=frames())
    finally:
        native().protocol_from_wire = old_from_wire
    assert result.outcome is LeaseOutcome.SUCCESS and result.error is None
    assert result.yield_count == 2 and acknowledged == [0, 1]
    assert len(deliveries) == 2
    assert deliveries[0].delivery_id != deliveries[1].delivery_id
    assert deliveries[1].predecessor_delivery_id == deliveries[0].delivery_id
asyncio.run(main())
''')
