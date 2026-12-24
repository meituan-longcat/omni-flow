from __future__ import annotations

import hashlib
import json

import pytest

import omni_flow.control_flow.protocol.ids as ids_module

from omni_flow.control_flow.protocol.ids import (
    PROTOCOL_VERSION,
    PathToken,
    ProtocolIdentityError,
    RequestKey,
    abc_activation_id,
    canonical_serialize,
    delivery_id,
    deterministic_id,
    direct_activation_id,
    event_id,
    occurrence_id,
    prefix_activation_id,
    terminal_delivery_id,
    terminal_event_id,
)


def test_request_key_is_strict_frozen_and_hashable() -> None:
    key = RequestKey("session", "gc")
    assert {key: "value"}[RequestKey("session", "gc")] == "value"
    with pytest.raises((AttributeError, TypeError)):
        key.gc_id = "other"  # type: ignore[misc]
    with pytest.raises(ProtocolIdentityError):
        RequestKey("", "gc")
    with pytest.raises(ProtocolIdentityError):
        RequestKey("session", "")


def test_path_token_validates_ordinal_and_identity() -> None:
    token = PathToken("A", "activation", 0, "event")
    assert token.yield_ordinal == 0
    for invalid in (-1, True, 1.5):
        with pytest.raises(ProtocolIdentityError):
            PathToken("A", "activation", invalid, "event")  # type: ignore[arg-type]


def test_canonical_serialization_is_order_independent_and_type_aware() -> None:
    assert canonical_serialize({"b": 2, "a": [1, 2]}) == canonical_serialize(
        {"a": [1, 2], "b": 2}
    )
    assert canonical_serialize([1, 2]) != canonical_serialize((1, 2))
    assert canonical_serialize(1) != canonical_serialize("1")
    assert canonical_serialize({"中文": "路径"}) == canonical_serialize({"中文": "路径"})
    with pytest.raises(ProtocolIdentityError):
        canonical_serialize(float("nan"))
    with pytest.raises(ProtocolIdentityError):
        canonical_serialize(object())


def test_orjson_canonical_encoder_preserves_legacy_bytes_and_id_golden() -> None:
    values = (
        {"b": {3, 1, 2}, "a": ['引号"', "反斜线\\", "\n", b"\x00\xff"]},
        RequestKey("会话/α", "图调用"),
        (None, False, -7, 0.125, frozenset({"β", "a"})),
    )
    for value in values:
        legacy = json.dumps(
            ids_module._canonical_value(value),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        assert canonical_serialize(value) == legacy
    assert deterministic_id("golden", *values) == "9731f5df1bf68e01c33fb24554746f54"


def test_deterministic_id_is_versioned_domain_separated_blake2b_128() -> None:
    material = canonical_serialize((PROTOCOL_VERSION, "domain-a", ("x", 1)))
    expected = hashlib.blake2b(material, digest_size=16).hexdigest()
    assert deterministic_id("domain-a", "x", 1) == expected
    assert len(expected) == 32
    assert deterministic_id("domain-a", "x", 1) != deterministic_id(
        "domain-b", "x", 1
    )
    assert deterministic_id("domain-a", "x", 1) != deterministic_id(
        "domain-a", "x", 1, version="token-path/v2"
    )


def test_all_identity_levels_are_distinct_and_stable() -> None:
    request = RequestKey("session", "gc")
    direct = direct_activation_id(request, "sink", "group", "delivery")
    prefix = prefix_activation_id(request, ("sink", "group", "occurrence"))
    abc = abc_activation_id(request, "sink")
    event = event_id(direct, "source", 0)
    delivery = delivery_id(event, "route", "sink", "group", "slot", 0)
    terminal_event = terminal_event_id(direct, "source")
    terminal_delivery = terminal_delivery_id(
        terminal_event, "route", "sink", "group", "slot", 0
    )
    values = {direct, prefix, abc, event, delivery, terminal_event, terminal_delivery}
    assert len(values) == 7
    assert delivery == delivery_id(event, "route", "sink", "group", "slot", 0)
    assert delivery != delivery_id(event, "route", "sink", "group", "slot", 1)
    assert terminal_event == terminal_event_id(direct, "source")
    assert terminal_delivery == terminal_delivery_id(
        terminal_event, "route", "sink", "group", "slot", 0
    )


def test_occurrence_identity_uses_full_hidden_token_identity() -> None:
    request = RequestKey("s", "g")
    activation_a = direct_activation_id(request, "A", "g", "d0")
    activation_b = direct_activation_id(request, "A", "g", "d1")
    event_a = event_id(activation_a, "A", 0)
    event_b = event_id(activation_b, "A", 0)
    path_a = (PathToken("A", activation_a, 0, event_a),)
    path_b = (PathToken("A", activation_b, 0, event_b),)
    assert occurrence_id("scope", path_a) != occurrence_id("scope", path_b)
