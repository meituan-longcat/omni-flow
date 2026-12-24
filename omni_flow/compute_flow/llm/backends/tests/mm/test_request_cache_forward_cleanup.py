"""Compact native publication ack validation."""
import pytest


@pytest.mark.parametrize("receipt", [
    {"state": "native_produced", "page_count": 0},
    {"state": "native_produced", "page_count": 4096},
    {"state": "native_produced", "pages": []},
])
def test_compact_publication_ack(receipt):
    from omni_flow.data_flow.client.forward import confirmed_publication
    assert confirmed_publication(receipt)


@pytest.mark.parametrize("count", [None, -1, True, 1.5, "2"])
def test_compact_publication_ack_rejects_invalid_count(count):
    from omni_flow.data_flow.client.forward import confirmed_publication
    with pytest.raises(RuntimeError, match="malformed"):
        confirmed_publication({"state": "native_produced", "page_count": count})
