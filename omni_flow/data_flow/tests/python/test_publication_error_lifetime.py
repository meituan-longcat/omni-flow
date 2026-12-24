"""Python boundary types; native cache/cancel/fence tests live in Rust."""
from types import SimpleNamespace
import pytest
from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
from omni_flow.data_flow.client.errors import detached_error

def test_detached_failures_preserve_actual_native_error_categories():
    native=pytest.importorskip("omni_flow_data_flow_v2_native")
    for name in ("NativeNotFound","NativeCapacity","NativeMetadata","NativeCancelled","NativeBusy","NativeStale","NativeQuarantined"):
        error=getattr(native,name)("failure detail")
        detached=detached_error(error)
        assert detached is not error and type(detached) is type(error)
        assert detached.args==error.args


@pytest.mark.parametrize("receipt", [None, False, {"state": "cancelled"}, {"state": "unknown"}])
def test_python_receipts_cannot_enter_native_publication_owner(receipt):
    provider = DataFlowV2Sequence(None, {})
    with pytest.raises(TypeError, match="native publication receipt"):
        provider._track_future(("request", "session"), SimpleNamespace(result=lambda: receipt))
    assert not provider._futures
