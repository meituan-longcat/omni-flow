from __future__ import annotations

import socket

import pytest

from omni_flow.ci.manifest import Manifest
from omni_flow.ci.planner import build_execution_plan
from omni_flow.ci.preflight import _blocking_judge_preflight


def _plan(
    endpoint: str,
    *,
    revision: str | None,
    blocking: bool = True,
    kind: str = "vision_judge",
):
    evaluator = {
        "id": "vision",
        "kind": kind,
        "endpoint": endpoint,
        "model": "judge-model",
        "model_revision": revision,
        "blocking": blocking,
    }
    if kind == "vision_pairwise_judge":
        evaluator.update(
            baseline_manifest="artifacts/baseline/artifacts.json",
            all_media=True,
            pairwise_sample_count=1,
        )
    manifest = Manifest.model_validate(
        {
            "name": "judge-fixture",
            "runtime": {
                "accelerator_cleanup": False,
                "model_revision": "target-r1",
            },
            "deployments": {
                "local": {
                    "managed_redis": False,
                    "nodes": [{"id": "service", "start": "true"}],
                }
            },
            "suites": [
                {
                    "id": "quality",
                    "trigger": "nightly",
                    "level": "quality",
                    "deployment": "local",
                    "restart_policy": "never",
                    "runs": [
                        {
                            "id": "generated-image",
                            "command": (
                                "python3 omni_flow/examples/benchmark/command_stress.py "
                                "--requests 1 --concurrency 1 -- true"
                                if kind == "vision_pairwise_judge"
                                else "true"
                            ),
                            "case_type": "accuracy",
                            "assertions": {
                                "evaluators": [evaluator]
                            },
                        }
                    ],
                }
            ],
        }
    )
    return build_execution_plan(manifest, "quality").suites[0]


def test_blocking_judge_requires_revision_and_reachable_endpoint():
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    endpoint = f"http://127.0.0.1:{listener.getsockname()[1]}/v1/chat/completions"
    try:
        checks: list[dict] = []
        report = _blocking_judge_preflight(
            _plan(endpoint, revision="judge-sha-1"), "stage", checks
        )
        assert report[0]["passed"] is True
        assert all(item["passed"] for item in checks)

        with pytest.raises(RuntimeError, match="exact model_revision"):
            _blocking_judge_preflight(
                _plan(endpoint, revision="unconfigured"), "stage", []
            )
    finally:
        listener.close()


def test_report_only_judge_does_not_require_a_running_service():
    report = _blocking_judge_preflight(
        _plan(
            "http://127.0.0.1:1/v1/audio/transcriptions", revision=None, blocking=False
        ),
        "stage",
        [],
    )
    assert report == [
        {
            "id": "vision",
            "kind": "vision_judge",
            "blocking": False,
            "model": "judge-model",
            "model_revision": None,
            "endpoint": "http://127.0.0.1:1/v1/audio/transcriptions",
            "passed": True,
            "status": "report_only",
        }
    ]


def test_deferred_blocking_judge_requires_revision_but_not_live_endpoint():
    endpoint = "http://127.0.0.1:9/v1/chat/completions"
    report = _blocking_judge_preflight(
        _plan(endpoint, revision="judge-revision-123"),
        "stage",
        [],
        defer_judges=True,
    )

    assert report[0]["passed"] is True
    assert report[0]["status"] == "deferred"
    assert "endpoint checked in judge phase" in report[0]["endpoint_detail"]

    with pytest.raises(RuntimeError, match="exact model_revision"):
        _blocking_judge_preflight(
            _plan(endpoint, revision="unconfigured"),
            "stage",
            [],
            defer_judges=True,
        )


def test_deferred_pairwise_judge_is_preflighted_like_other_model_judges():
    report = _blocking_judge_preflight(
        _plan(
            "http://127.0.0.1:9/v1/chat/completions",
            revision="judge-revision-123",
            kind="vision_pairwise_judge",
        ),
        "stage",
        [],
        defer_judges=True,
    )

    assert report[0]["kind"] == "vision_pairwise_judge"
    assert report[0]["passed"] is True
    assert report[0]["status"] == "deferred"
