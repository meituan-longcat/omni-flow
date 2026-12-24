"""Native descriptor validation and sticky writer errors at the SDK boundary."""
import pytest


def test_native_descriptor_failure_is_ordered_and_sticky():
    import omni_flow_data_flow_v2_native as native
    registry = native.NativePublicationRegistry()
    first = registry.publish_kv("writer", "session", None, (), (), (), False)
    second = registry.publish_kv("writer", "session", None, (), (), (), True)
    failures = []
    for receipt in (first, second):
        with pytest.raises((TypeError, ValueError)) as raised:
            receipt.result(5)
        failures.append((type(raised.value), str(raised.value)))
    assert failures[0] == failures[1]
    registry.release(("writer", "session"))
