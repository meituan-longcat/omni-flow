"""Forward range projection and legacy publisher absence checks."""
import pytest


@pytest.mark.parametrize("retained", [None, {"existing": True}])
def test_long_forward_ranges_preserve_exact_coverage_and_partial_writer(retained):
    from omni_flow.data_flow.client.forward import forward_ranges
    slots = list(range(600))
    ranges = forward_ranges(7, (7 + 599) * 64 + 3, slots, 64, retained)
    assert [slot for _, _, part in ranges for slot in part] == slots
    assert all(0 < len(part) <= 256 for _, _, part in ranges)
    assert ranges[-1] == (606, 606 * 64 + 3, [599])
    assert all(end == (first + len(part)) * 64 for first, end, part in ranges[:-1])
    if retained:
        assert ranges[0] == (7, 8 * 64, [0])


def test_scheduler_finish_has_no_legacy_publisher():
    from omni_flow.compute_flow.llm.backends.sglang.request_cache import RequestCache
    assert not hasattr(RequestCache, "_kv_publish_worker")
    assert not hasattr(RequestCache, "enqueue_kv_chunk_publish")
