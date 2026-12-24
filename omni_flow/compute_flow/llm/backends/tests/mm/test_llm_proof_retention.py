"""Request-level metadata projection; resource retention is tested in native IO."""
import pytest
from omni_flow_data_flow_v2_native import parse_native_forward, prepare_native_forward


@pytest.mark.parametrize("field", ["pp_stage_extra_infos", "pp_forward_extra_infos", "tp_rank_extra_infos"])
def test_retired_stage_metadata_is_rejected(field):
    with pytest.raises(RuntimeError, match="stage-level publication metadata"):
        parse_native_forward({field: []}, 2, 2)


def test_request_receipts_advance_the_frontier_once():
    result = prepare_native_forward(dict(native_prefill_end=64,
        native_prefill_publications=[12, 13, 14]), 1, 1, (0, 64, 64, 64, 1, 1))
    assert result == [(64, 64, 1, 0, [12, 13, 14], [], [])]


@pytest.mark.parametrize("frontier, message", [
    ((0, 64, 64, 64, 0, 1), "prepared complete pages"),
    ((0, 64, 64, 64, 1, 0), "prepared content IDs"),
])
def test_missing_prepared_resources_reject_publication(frontier, message):
    with pytest.raises(RuntimeError, match=message):
        prepare_native_forward(dict(native_prefill_end=64,
            native_prefill_publications=[12]), 1, 1, frontier)


def test_metadata_projection_does_not_convert_unrelated_model_outputs():
    from omni_flow_data_flow_v2_native import parse_native_forward
    class Opaque:
        def __iter__(self):
            raise AssertionError("opaque output must not be serialized")
        def __str__(self):
            raise AssertionError("opaque output must not be converted")
    result = parse_native_forward({"opaque_model_output": Opaque(),
        "native_complete_proofs": [{"ticket": "writer", "end": 65,
                                    "extra_model_output": Opaque()}]}, 1, 1)
    assert result == [(0, [], [], [("writer", None, 65)])]


def test_complete_proof_slots_are_projected_without_stage_envelopes():
    from omni_flow_data_flow_v2_native import parse_native_forward
    result = parse_native_forward({"native_complete_proofs": [
        {"ticket": "writer", "slots": [7], "end": 65}]}, 1, 1)
    assert result == [(0, [], [], [("writer", [7], 65)])]
