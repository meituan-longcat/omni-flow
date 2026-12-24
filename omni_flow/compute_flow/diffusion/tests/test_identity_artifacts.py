"""Unit tests for diffusion V2 identity and artifact data contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace, dataclass, InitVar
from typing import ClassVar
import json

import pytest

from omni_flow.control_flow.sdk.protocol import RequestKey as ProtocolRequestKey
from omni_flow.compute_flow.diffusion.artifacts import (
    ArtifactContractError,
    ArtifactKind,
    ArtifactSpec,
    FenceRef,
    LeaseRef,
    Ownership,
    PageRange,
    PagedKVAccess,
    PagedKVViewRef,
    TensorHandle,
    normalize_dtype,
)
from omni_flow.compute_flow.diffusion.identity import (
    BatchRowKey,
    ComponentIdentity,
    FrozenParams,
    IdentityContractError,
    RequestGeneration,
    RequestKey,
    canonical_json,
    stable_digest,
)


def test_request_key_is_the_control_flow_protocol_type() -> None:
    assert RequestKey is ProtocolRequestKey


def test_native_request_key_preserves_historical_canonical_bytes_and_digest() -> None:
    key = RequestKey("session-a", "graph-call-7")
    assert canonical_json(key) == (
        b'["dataclass","omni_flow.control_flow.protocol.ids.RequestKey",'
        b'[["session_id",["str","session-a"]],'
        b'["gc_id",["str","graph-call-7"]]]]'
    )
    # Captured from the historical RequestKey dataclass encoding.
    assert stable_digest("tests/request-key", key) == (
        "32ed6280df775dbe15b3208646edd07b0"
        "55ba80496b85f076ac33da0f105e4e0"
    )
    assert stable_digest("tests/request-key", key) != stable_digest(
        "tests/request-key", RequestKey("session-a", "graph-call-8")
    )
    nested = json.loads(canonical_json(RequestGeneration(key, 3)))
    assert nested[2][0] == ["request_key", json.loads(canonical_json(key))]


def test_stable_digest_is_canonical_and_domain_separated() -> None:
    left = {"b": [2], "a": 1}
    right = {"a": 1, "b": [2]}

    assert stable_digest("tests/golden", left) == (
        "84c71e8485a65eac09f913e8757f26d5"
        "c7d293911d448ea70fcf018e815cb088"
    )
    assert stable_digest("tests/golden", left) == stable_digest(
        "tests/golden", right
    )
    assert stable_digest("tests/other-domain", left) != stable_digest(
        "tests/golden", left
    )
    assert stable_digest("tests/golden", [1, 2]) != stable_digest(
        "tests/golden", (1, 2)
    )
    assert canonical_json(True) != canonical_json(1)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_float_is_never_canonical(bad: float) -> None:
    with pytest.raises(IdentityContractError, match="non-finite"):
        stable_digest("tests/non-finite", {"nested": [bad]})
    with pytest.raises(IdentityContractError, match="non-finite"):
        FrozenParams({"nested": [bad]})


def test_empty_digest_domain_is_rejected() -> None:
    with pytest.raises(IdentityContractError, match="namespace"):
        stable_digest(" ", 1)


def test_native_identity_preserves_mapping_precedence_integer_float_and_shared_values() -> None:
    params = FrozenParams({"large": 2**130, "signed_zero": -0.0, "nested": [True, None]})
    assert canonical_json(params) == canonical_json(dict(params.items()))
    assert json.loads(canonical_json(2**130)) == ["int", str(2**130)]
    for value in (0.0, -0.0, 5e-324, -5e-324, 1.5, 1.7976931348623157e308):
        assert json.loads(canonical_json(value)) == ["float", value.hex()]
    shared = [params, b"\x00\xff", "中文\n"]
    assert canonical_json([shared, shared]) == canonical_json([list(shared), list(shared)])
    cycle = []
    cycle.append(cycle)
    with pytest.raises(RecursionError, match="reference cycle"):
        canonical_json(cycle)
    # A failed traversal must not leave an ancestor marker in the shared codec.
    assert canonical_json(shared) == canonical_json(list(shared))


def test_native_identity_dataclass_fields_and_set_multiplicity() -> None:
    from enum import Enum

    @dataclass(eq=False)
    class Value:
        field: int
        constant: ClassVar[int] = 9
        input_only: InitVar[int] = 0

    first, second = Value(7), Value(7)
    encoded = json.loads(canonical_json(first))
    assert encoded[2] == [["field", ["int", "7"]]]
    assert json.loads(canonical_json({first, second})) == ["set", [encoded, encoded]]

    class Mode(Enum):
        DEFAULT = 1

    assert json.loads(canonical_json(Mode.DEFAULT)) == [
        "enum", f"{Mode.__module__}.{Mode.__qualname__}", "DEFAULT"
    ]


def test_frozen_params_defensively_freezes_nested_input() -> None:
    source = {"z": [1, {"answer": 42}], "a": 0.25}
    params = FrozenParams(source)
    original_digest = params.digest

    source["z"][1]["answer"] = 0  # type: ignore[index]
    source["z"].append(9)  # type: ignore[union-attr]

    nested = params["z"]
    assert isinstance(nested, tuple)
    assert isinstance(nested[1], FrozenParams)
    assert nested[1]["answer"] == 42
    assert params.digest == original_digest
    assert FrozenParams.from_dict(params.to_dict()) == params
    assert list(params) == ["a", "z"]
    assert hash(params)
    with pytest.raises(FrozenInstanceError):
        params._items = ()  # type: ignore[misc]


def test_frozen_params_rejects_bad_keys_values_and_cycles() -> None:
    with pytest.raises(IdentityContractError, match="keys"):
        FrozenParams({"": 1})
    with pytest.raises(IdentityContractError, match="unsupported"):
        FrozenParams({"bad": object()})
    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic
    with pytest.raises(IdentityContractError, match="cycle"):
        FrozenParams(cyclic)


def test_request_batch_and_component_identity_round_trip() -> None:
    request = RequestGeneration(RequestKey("session-a", "graph-call-7"), 3)
    row = BatchRowKey(request, "output-1", "cfg-cond")
    component = ComponentIdentity(
        "wan22-high-dit",
        "dit",
        "native",
        "checkpoint-revision-1",
        {"dtype": "bfloat16", "topology": {"tp": 2, "ep": 4}},
    )

    for value in (request, row, component):
        restored = type(value).from_dict(value.to_dict())
        assert restored == value
        assert restored.digest == value.digest
        json.dumps(value.to_dict(), allow_nan=False)

    assert row.request_key == request.request_key
    assert row.generation == 3
    assert row.digest != BatchRowKey(request, "output-1", "cfg-uncond").digest
    assert component.digest != ComponentIdentity(
        "wan22-high-dit",
        "dit",
        "native",
        "checkpoint-revision-2",
        component.params,
    ).digest


@pytest.mark.parametrize("generation", [-1, True, 1.5])
def test_invalid_request_generation_is_rejected(generation: object) -> None:
    with pytest.raises(IdentityContractError, match="generation"):
        RequestGeneration(RequestKey("session", "gc"), generation)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: BatchRowKey(
            RequestGeneration(RequestKey("s", "g")), "", "branch"
        ),
        lambda: BatchRowKey(
            RequestGeneration(RequestKey("s", "g")), "output", " "
        ),
        lambda: ComponentIdentity("", "dit", "native", "r1"),
        lambda: ComponentIdentity("dit", "", "native", "r1"),
        lambda: ComponentIdentity("dit", "dit", "", "r1"),
        lambda: ComponentIdentity("dit", "dit", "native", ""),
    ],
)
def test_empty_identity_fields_are_rejected(factory: object) -> None:
    with pytest.raises(IdentityContractError):
        factory()  # type: ignore[operator]


def test_identity_from_dict_fails_closed_on_unknown_fields() -> None:
    payload = RequestGeneration(RequestKey("s", "g"), 1).to_dict()
    payload["typo"] = True
    with pytest.raises(IdentityContractError, match="unknown"):
        RequestGeneration.from_dict(payload)


def _kv_objects(
    *, ownership: Ownership = Ownership.BORROWED
) -> tuple[ArtifactSpec, LeaseRef, FenceRef, TensorHandle]:
    spec = ArtifactSpec(
        name="backbone-kv",
        kind=ArtifactKind.KV_CACHE,
        shape=("num_pages", 2, "num_layers", "page_size", "head_dim"),
        dtype="bf16",
        layout="page-layer-kv-token-head",
        metadata={
            "quant": "none",
            "page_size": 16,
            "page_capacity": 64,
            "pool_layout_digest": stable_digest("tests/kv-pool-layout", "v1"),
        },
    )
    lease = LeaseRef("gp-lease-7", generation=2, expires_at_ns=123456789)
    fence = FenceRef("cuda-event-9", generation=5, producer="gp-rank-0")
    handle = TensorHandle(
        "gp-tensor-11",
        spec,
        "cuda:0",
        ownership=ownership,
        generation=4,
        lease=lease,
        ready_fence=fence,
        byte_offset=128,
        nbytes=4096,
    )
    return spec, lease, fence, handle


def test_artifact_spec_normalizes_shape_dtype_and_metadata() -> None:
    metadata = {"nested": {"axis": [0, 2]}}
    spec = ArtifactSpec(
        "latents",
        "latent",  # type: ignore[arg-type]
        [None, "channels", 64, 0],  # type: ignore[arg-type]
        "torch.float16",
        metadata=metadata,  # type: ignore[arg-type]
    )
    digest = spec.digest
    metadata["nested"]["axis"].append(3)  # type: ignore[index,union-attr]

    assert spec.kind is ArtifactKind.LATENT
    assert spec.shape == (None, "channels", 64, 0)
    assert spec.dtype == "float16"
    assert spec.metadata.to_dict() == {"nested": {"axis": [0, 2]}}
    assert spec.digest == digest
    assert ArtifactSpec.from_dict(spec.to_dict()) == spec
    assert normalize_dtype("FP32") == "float32"
    assert normalize_dtype("torch.float8_e4m3fn") == "float8_e4m3fn"


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ("not-a-shape", "float16"),
        ((-1,), "float16"),
        ((True,), "float16"),
        (("",), "float16"),
        ((1,), "made_up_dtype"),
    ],
)
def test_artifact_spec_rejects_bad_shape_or_dtype(
    shape: object, dtype: str
) -> None:
    with pytest.raises(ArtifactContractError):
        ArtifactSpec("x", ArtifactKind.TENSOR, shape, dtype)  # type: ignore[arg-type]


def test_fence_lease_and_tensor_handle_round_trip() -> None:
    spec, lease, fence, handle = _kv_objects()
    assert spec.dtype == "bfloat16"

    for value in (spec, lease, fence, handle):
        restored = type(value).from_dict(value.to_dict())
        assert restored == value
        assert restored.digest == value.digest
        json.dumps(value.to_dict(), allow_nan=False)

    with pytest.raises(ArtifactContractError, match="generation"):
        TensorHandle("bad", spec, "cuda:0", generation=-1)
    with pytest.raises(ArtifactContractError, match="byte_offset"):
        TensorHandle("bad", spec, "cuda:0", byte_offset=-1)
    with pytest.raises(ArtifactContractError, match="fence_id"):
        FenceRef("")
    with pytest.raises(ArtifactContractError, match="lease_id"):
        LeaseRef(" ")


def test_paged_kv_view_is_non_owning_and_round_trips() -> None:
    _, lease, fence, handle = _kv_objects()
    view = PagedKVViewRef(
        view_id="view-1",
        kv_handle=handle,
        rank=0,
        page_size=16,
        ranges=(
            PageRange(0, 32, (7, 8), PagedKVAccess.READ_ONLY),
            PageRange(48, 64, (13,), PagedKVAccess.READ_WRITE),
        ),
        layout_generation=6,
        lease=lease,
        ready_fence=fence,
        metadata={"kv_quant": "none", "namespace": "request-scratch"},
    )

    restored = PagedKVViewRef.from_dict(view.to_dict())
    assert restored == view
    assert restored.digest == view.digest
    assert view.ownership is Ownership.BORROWED
    assert view.access is PagedKVAccess.READ_WRITE
    assert view.ranges[0].access is PagedKVAccess.READ_ONLY
    assert view.ranges[1].access is PagedKVAccess.READ_WRITE
    assert view.page_capacity == 64
    assert view.kv_handle.ownership is Ownership.BORROWED
    assert view.to_dict()["ownership"] == "borrowed"
    assert not {
        "allocate",
        "cow",
        "publish",
        "free",
        "release",
        "renew",
    }.intersection(dir(view))
    with pytest.raises(FrozenInstanceError):
        view.rank = 1  # type: ignore[misc]


def test_paged_kv_view_rejects_owned_or_inconsistent_refs() -> None:
    spec, lease, fence, borrowed = _kv_objects()
    owned = TensorHandle(
        "owned-kv", spec, "cuda:0", ownership=Ownership.OWNED, lease=lease
    )
    arguments = dict(
        view_id="view",
        rank=0,
        page_size=16,
        ranges=(PageRange(0, 16, (1,), PagedKVAccess.READ_ONLY),),
        layout_generation=0,
        lease=lease,
    )
    with pytest.raises(ArtifactContractError, match="borrowed"):
        PagedKVViewRef(kv_handle=owned, **arguments)
    with pytest.raises(ArtifactContractError, match="lease"):
        PagedKVViewRef(
            kv_handle=borrowed,
            **{**arguments, "lease": LeaseRef("other")},
        )
    with pytest.raises(ArtifactContractError, match="fence"):
        PagedKVViewRef(
            kv_handle=borrowed,
            ready_fence=FenceRef("other"),
            **arguments,
        )
    inherited = PagedKVViewRef(kv_handle=borrowed, **arguments)
    assert inherited.ready_fence == fence
    assert borrowed.ready_fence == fence
    with pytest.raises(ArtifactContractError, match="authoritative ready_fence"):
        PagedKVViewRef(
            kv_handle=replace(borrowed, ready_fence=None),
            **arguments,
        )


def test_paged_kv_view_validates_ranges_and_page_coverage() -> None:
    _, lease, _, handle = _kv_objects()
    common = dict(
        view_id="view",
        kv_handle=handle,
        rank=0,
        page_size=16,
        layout_generation=0,
        lease=lease,
    )
    with pytest.raises(ArtifactContractError, match="cover"):
        PagedKVViewRef(
            ranges=(PageRange(0, 17, (1,), PagedKVAccess.READ_ONLY),),
            **common,
        )
    with pytest.raises(ArtifactContractError, match="exactly cover"):
        PagedKVViewRef(
            ranges=(PageRange(0, 16, (1, 2), PagedKVAccess.READ_ONLY),),
            **common,
        )
    with pytest.raises(ArtifactContractError, match="non-overlapping"):
        PagedKVViewRef(
            ranges=(
                PageRange(16, 32, (1,), PagedKVAccess.READ_ONLY),
                PageRange(24, 40, (2, 3), PagedKVAccess.READ_ONLY),
            ),
            **common,
        )
    with pytest.raises(ArtifactContractError, match="greater"):
        PageRange(8, 8, (1,), PagedKVAccess.READ_ONLY)
    with pytest.raises(ArtifactContractError, match="cannot alias"):
        PagedKVViewRef(
            ranges=(
                PageRange(0, 16, (1,), PagedKVAccess.READ_WRITE),
                PageRange(16, 32, (1,), PagedKVAccess.READ_WRITE),
            ),
            **common,
        )
    with pytest.raises(ArtifactContractError, match="multiple physical"):
        PagedKVViewRef(
            ranges=(
                PageRange(0, 8, (10,), PagedKVAccess.READ_ONLY),
                PageRange(8, 16, (11,), PagedKVAccess.READ_WRITE),
            ),
            **common,
        )
    split_residual = PagedKVViewRef(
        ranges=(
            PageRange(0, 8, (10,), PagedKVAccess.READ_ONLY),
            PageRange(8, 16, (10,), PagedKVAccess.READ_WRITE),
        ),
        **common,
    )
    assert split_residual.access is PagedKVAccess.READ_WRITE
    with pytest.raises(ArtifactContractError, match="capacity"):
        PagedKVViewRef(
            ranges=(
                PageRange(0, 16, (64,), PagedKVAccess.READ_ONLY),
            ),
            **common,
        )


def test_paged_kv_view_is_bound_to_pool_layout_metadata() -> None:
    spec, lease, _, handle = _kv_objects()
    common = dict(
        view_id="view",
        rank=0,
        page_size=16,
        ranges=(PageRange(0, 16, (1,), PagedKVAccess.READ_ONLY),),
        layout_generation=0,
        lease=lease,
    )
    with pytest.raises(ArtifactContractError, match="page_size must match"):
        PagedKVViewRef(kv_handle=handle, **{**common, "page_size": 8})

    missing_metadata = replace(spec, metadata={"quant": "none"})
    missing_handle = replace(handle, spec=missing_metadata)
    with pytest.raises(ArtifactContractError, match="must declare"):
        PagedKVViewRef(kv_handle=missing_handle, **common)

    invalid_layout = replace(
        spec,
        metadata={
            **spec.metadata.to_dict(),
            "pool_layout_digest": "weak",
        },
    )
    with pytest.raises(ArtifactContractError, match="BLAKE2b-256"):
        PagedKVViewRef(kv_handle=replace(handle, spec=invalid_layout), **common)


def test_artifact_from_dict_rejects_unknown_fields_and_owning_page_view() -> None:
    spec, lease, fence, handle = _kv_objects()
    spec_payload = spec.to_dict()
    spec_payload["typo"] = 1
    with pytest.raises(ArtifactContractError, match="unknown"):
        ArtifactSpec.from_dict(spec_payload)

    view = PagedKVViewRef(
        "view",
        handle,
        0,
        16,
        (PageRange(0, 16, (1,), PagedKVAccess.READ_ONLY),),
        0,
        lease,
        fence,
    )
    payload = view.to_dict()
    payload["ownership"] = "owned"
    with pytest.raises(ArtifactContractError, match="non-owning"):
        PagedKVViewRef.from_dict(payload)
