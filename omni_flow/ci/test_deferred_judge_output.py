import json

import pytest

from omni_flow.ci.run_deferred_judges import (
    _check_result_destination,
    _sha256,
)


def test_separate_judge_kinds_cannot_overwrite_results(tmp_path):
    request = tmp_path / "deferred-evaluations.json"
    request.write_text('{"evaluators": [{"id": "vision"}, {"id": "asr"}]}')
    result = tmp_path / "deferred-evaluations-shared.json"
    original = json.dumps({
        "evaluations": [{"id": "vision", "passed": False}],
        "deferred_contract": {"request": {"sha256": _sha256(request)}},
    })
    result.write_text(original)
    with pytest.raises(ValueError, match="separate --tag"):
        _check_result_destination(result, request, [{"id": "asr"}])
    assert result.read_text() == original
    _check_result_destination(result, request, [{"id": "vision"}])


def test_changed_request_cannot_reuse_judge_result_tag(tmp_path):
    request = tmp_path / "deferred-evaluations.json"
    request.write_text("{}")
    result = tmp_path / "deferred-evaluations-vision.json"
    _check_result_destination(result, request, [{"id": "vision"}])
    result.write_text(json.dumps({
        "evaluations": [{"id": "vision"}],
        "deferred_contract": {"request": {"sha256": _sha256(request)}},
    }))
    request.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="different evaluators or request"):
        _check_result_destination(result, request, [{"id": "vision"}])
