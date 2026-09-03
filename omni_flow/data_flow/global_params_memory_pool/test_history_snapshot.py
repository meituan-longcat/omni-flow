"""Unit tests for typed history-session read normalization."""

from types import SimpleNamespace

import pytest

from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistoryAvailabilityError,
    HistoryPlanError,
    HistoryPrefixMatch,
    HistorySessionMissingError,
    HistorySessionPlan,
    HistorySnapshotError,
)


def _wire_plan(**updates):
    value = {
        "exists": True,
        "page_size": 4,
        "total_len": 10,
        "storage_page_ids": [901, 902],
        "resolved_start_len": 2,
        "resolved_end_len": 8,
        "start_in_page": 2,
        "end_in_page": 0,
        "extra_metadata": {"layout": "cond"},
    }
    value.update(updates)
    return value


def test_single_field_wire_value_is_normalized_to_mapping() -> None:
    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    snapshot = plan.snapshot("hash_ids".split(), [1, 2, 3, 4, 5, 6])

    assert plan.storage_page_ids == (901, 902)
    assert plan.param_name == "history_info"
    assert not hasattr(plan, "page_ids")
    assert snapshot.field("hash_ids") == [1, 2, 3, 4, 5, 6]
    assert snapshot.row_count == 6
    assert snapshot.extra_metadata == {"layout": "cond"}
    assert plan.storage_end_len == 8


def test_direct_storage_window_is_relative_to_the_selected_page_slice() -> None:
    plan = HistorySessionPlan.from_wire(
        "session-a",
        _wire_plan(
            page_size=64,
            total_len=100,
            storage_page_ids=[902],
            resolved_start_len=66,
            resolved_end_len=70,
            start_in_page=2,
            end_in_page=6,
        ),
    )

    assert plan.row_count == 4
    assert plan.start_in_page == 2
    assert plan.storage_end_len == 6


def test_multi_field_snapshot_requires_and_preserves_all_fields() -> None:
    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    values = {
        "input_ids": [1, 2, 3, 4, 5, 6],
        "hash_ids": [11, 12, 13, 14, 15, 16],
    }
    snapshot = plan.snapshot(("input_ids", "hash_ids"), values)
    assert snapshot.values == values


def test_page_tensor_views_are_counted_without_framework_import() -> None:
    class _TensorView:
        def __init__(self, rows):
            self.shape = (rows, 128)

    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    snapshot = plan.snapshot(
        ("embeddings",),
        [_TensorView(2), _TensorView(4)],
    )
    assert len(snapshot.field("embeddings")) == 2


def test_multi_field_non_mapping_and_omitted_field_fail_closed() -> None:
    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    with pytest.raises(HistorySnapshotError, match="must return a mapping"):
        plan.snapshot(("input_ids", "hash_ids"), [1, 2, 3, 4, 5, 6])
    with pytest.raises(HistorySnapshotError, match="omitted field 'hash_ids'"):
        plan.snapshot(
            ("input_ids", "hash_ids"),
            {"input_ids": [1, 2, 3, 4, 5, 6]},
        )


def test_short_or_scalar_field_fails_closed() -> None:
    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    with pytest.raises(HistorySnapshotError, match="actual=5 expected=6"):
        plan.snapshot(("hash_ids",), [1, 2, 3, 4, 5])
    with pytest.raises(HistorySnapshotError, match="is scalar"):
        plan.snapshot(("hash_ids",), SimpleNamespace(shape=()))


def test_missing_session_and_incomplete_required_prefix_are_typed() -> None:
    with pytest.raises(HistorySessionMissingError, match="session-a"):
        HistorySessionPlan.from_wire("session-a", {"exists": False})

    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    with pytest.raises(HistoryPlanError, match="required_end=9"):
        plan.require_end(9)
    assert plan.require_end(8) is plan


def test_history_plan_binds_the_storage_pool_name() -> None:
    plan = HistorySessionPlan.from_wire(
        "session-a",
        _wire_plan(),
        param_name="custom_history",
    )

    assert plan.param_name == "custom_history"
    with pytest.raises(ValueError, match="param_name"):
        HistorySessionPlan.from_wire("session-a", _wire_plan(), param_name="")


@pytest.mark.parametrize(
    "updates, message",
    [
        ({"page_size": 0}, "page_size"),
        ({"resolved_start_len": 9, "resolved_end_len": 8}, "logical range"),
        ({"start_in_page": 3}, "start_in_page does not match"),
        ({"end_in_page": 1}, "end_in_page does not match"),
        ({"storage_page_ids": [901]}, "page count"),
        ({"storage_page_ids": [True, 902]}, "integer IDs"),
        ({"extra_metadata": []}, "extra_metadata"),
    ],
)
def test_invalid_wire_plans_are_rejected(updates, message) -> None:
    with pytest.raises(HistoryPlanError, match=message):
        HistorySessionPlan.from_wire("session-a", _wire_plan(**updates))


@pytest.mark.parametrize("value", [False, 8.0, "8"])
def test_coercible_non_integer_wire_lengths_are_rejected(value) -> None:
    with pytest.raises(HistoryPlanError, match="total_len"):
        HistorySessionPlan.from_wire(
            "session-a", _wire_plan(total_len=value)
        )


def test_plan_revalidation_detects_same_length_storage_replacement() -> None:
    original = HistorySessionPlan.from_wire("session-a", _wire_plan())
    unchanged = HistorySessionPlan.from_wire("session-a", _wire_plan())
    original.require_unchanged(unchanged)

    replaced = HistorySessionPlan.from_wire(
        "session-a", _wire_plan(storage_page_ids=[901, 999])
    )
    with pytest.raises(HistorySnapshotError, match="changed during snapshot"):
        original.require_unchanged(replaced)


def test_typed_prefix_match_requires_complete_provider_coverage() -> None:
    plan = HistorySessionPlan.from_wire("session-a", _wire_plan())
    available = HistoryPrefixMatch.from_wire({
        "exists": True,
        "page_size": 4,
        "total_len": 10,
        "matched_count": 3,
        "matched_page_ids": [901, 902, 903],
        "session_page_count": 3,
        "truncated": False,
        "candidate_invalid_at": -1,
    })
    available.require_covers(plan)

    unavailable = HistoryPrefixMatch.from_wire({
        "exists": True,
        "page_size": 4,
        "total_len": 10,
        "matched_count": 1,
        "matched_page_ids": [901],
        "session_page_count": 3,
        "truncated": False,
        "candidate_invalid_at": 1,
    })
    with pytest.raises(HistoryAvailabilityError, match="provider prefix"):
        unavailable.require_covers(plan)


@pytest.mark.parametrize(
    "updates",
    [
        {"matched_count": 2, "matched_page_ids": [901]},
        {"candidate_invalid_at": 2},
        {"candidate_invalid_at": 0},
        {"total_len": 9},
    ],
)
def test_invalid_prefix_match_wire_is_rejected(updates) -> None:
    raw = {
        "exists": True,
        "page_size": 4,
        "total_len": 8,
        "matched_count": 2,
        "matched_page_ids": [901, 902],
        "session_page_count": 2,
        "truncated": False,
        "candidate_invalid_at": -1,
    }
    raw.update(updates)
    with pytest.raises(HistoryPlanError):
        HistoryPrefixMatch.from_wire(raw)
