"""Preprocessing affinity must preserve media, batch order and control identity."""
import pytest

from omni_flow.compute_flow.encoder.affinity import encoder_affinity_key


def test_affinity_is_stable_across_mapping_order_and_binary_containers():
    first = {"images": [b"first", b"second"], "controls": {"size": 224, "crop": True}}
    second = {"controls": {"crop": True, "size": 224}, "images": [bytearray(b"first"), memoryview(b"second")]}
    assert encoder_affinity_key(first) == encoder_affinity_key(second)
    for changed in (
        {**first, "images": [b"second", b"first"]},
        {**first, "images": [b"firstsecond"]},
        {**first, "controls": {"size": 448, "crop": True}},
    ):
        assert encoder_affinity_key(changed) != encoder_affinity_key(first)


def test_affinity_does_not_guess_identity_for_opaque_values():
    with pytest.raises(TypeError):
        encoder_affinity_key({"payload": object()})
    assert encoder_affinity_key(123) != encoder_affinity_key("123")
