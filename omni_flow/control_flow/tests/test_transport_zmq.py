"""Injected SDK route fixtures for the existing real RPC compatibility tests."""
from dataclasses import dataclass
from omni_flow.control_flow.sdk.transport import Endpoint, TransportWireCodec
from omni_flow.control_flow.sdk.role_transport import _NativeMetaAdapter, _AllocationInfoAdapter


class Resolver:
    def __init__(self, endpoints):
        self.endpoints, self.calls = endpoints, []
    async def resolve_candidate(self, request, node_key, ordinal):
        self.calls.append((request, node_key, ordinal))
        return self.endpoints[node_key]


@dataclass(frozen=True)
class RouteInstall:
    endpoint: Endpoint
    cancelled: bool = False


class DirectInstaller:
    async def install_route(self, request, route, candidate):
        return RouteInstall(candidate)


def memory_codec():
    return TransportWireCodec(adapters=(_NativeMetaAdapter(), _AllocationInfoAdapter()))


def _encode_boundary(native, encoded):
    from types import SimpleNamespace
    from omni_flow.control_flow.sdk.transport_zmq import ZmqTransport

    class Codec:
        # Intentionally the existing business-codec signature: the bridge must
        # not add a graph_call keyword to custom codecs.
        def encode(self, message, *, family, graph_id, target_node,
                   sender_boot_id, target_boot_id, origin, work_id):
            assert message is native['body']
            assert graph_id == native['graph_id']
            assert target_node == native['target_node']
            assert sender_boot_id == native['sender_boot_id']
            assert target_boot_id == native['target_boot_id']
            assert origin is None
            assert work_id == native.get('work_id')
            return encoded

    adapter = SimpleNamespace(codec=Codec(), _event_from_native=lambda event: event)
    return ZmqTransport._boundary(adapter, 'encode', native, None)


def _native_envelope():
    return dict(body={'request': 'payload-cannot-select-the-call'}, family='data',
        graph_id='graph', target_node='worker.interface.shared',
        sender_boot_id='sender', target_boot_id='receiver', origin=None,
        work_id='original-work')


def test_encode_boundary_preserves_native_call_without_changing_business_codec():
    native = _native_envelope()
    native['graph_call'] = 'entry.graph_call.inspect'
    encoded = dict(body={'business_encoded': True}, graph_id='graph')
    wire = _encode_boundary(native, encoded)
    assert wire['graph_call'] == native['graph_call']
    assert wire['body'] is encoded['body']
    assert 'graph_call' not in encoded  # No mutation of a business codec result.
    assert native['body'] == {'request': 'payload-cannot-select-the-call'}


def test_encode_boundary_legacy_envelope_does_not_invent_call_identity():
    native = _native_envelope()
    encoded = dict(body={'business_encoded': True})
    assert _encode_boundary(native, encoded) is encoded
    assert 'graph_call' not in encoded


def test_encode_boundary_rejects_business_codec_call_identity_change():
    import pytest
    native = _native_envelope()
    native['graph_call'] = 'entry.graph_call.inspect'
    with pytest.raises(ValueError, match='changed native graph_call identity'):
        _encode_boundary(native, dict(body={}, graph_call='entry.graph_call.run'))


def test_encode_boundary_rejects_business_codec_invented_call_identity():
    import pytest
    with pytest.raises(ValueError, match='changed native graph_call identity'):
        _encode_boundary(_native_envelope(), dict(body={}, graph_call='entry.graph_call.run'))
