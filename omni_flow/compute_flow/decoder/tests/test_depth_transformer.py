from __future__ import annotations

import torch

from omni_flow.compute_flow.decoder.depth_transformer import (
    DepthTransformerBucket,
    DepthTransformerGraphRunner,
)
from omni_flow.compute_flow.decoder.graph import EagerDecoderGraphRunner


def test_depth_transformer_runner_has_portable_eager_fallback():
    runner = DepthTransformerGraphRunner(
        "cpu", enabled=True, graph_runner=EagerDecoderGraphRunner()
    )
    bucket = DepthTransformerBucket("test", "audio", 1)
    result = runner.run(bucket, {"hidden": torch.tensor([2])}, lambda x: x["hidden"] + 3)

    assert result.item() == 5
    assert not runner.is_captured(bucket)


def test_depth_transformer_bucket_rejects_dynamic_identity():
    try:
        DepthTransformerBucket("test", "audio", 0)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("zero-sized graph bucket must be rejected")


def test_depth_transformer_bucket_variant_participates_in_identity():
    greedy = DepthTransformerBucket("qwen3_tts", "audio", 1, variant="greedy")
    sampled = DepthTransformerBucket("qwen3_tts", "audio", 1, variant="sampled")

    assert greedy != sampled
    assert len({greedy, sampled}) == 2


def test_depth_transformer_inputs_must_be_named_tensors():
    runner = DepthTransformerGraphRunner(
        "cpu", enabled=False, graph_runner=EagerDecoderGraphRunner()
    )
    bucket = DepthTransformerBucket("test", "audio", 1)
    try:
        runner.run(bucket, {"hidden": [1]}, lambda x: x)  # type: ignore[dict-item]
    except TypeError as exc:
        assert "must be a tensor" in str(exc)
    else:
        raise AssertionError("non-tensor graph input must be rejected")
