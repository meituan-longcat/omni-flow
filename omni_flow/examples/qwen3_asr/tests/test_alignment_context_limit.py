import pytest
import torch

from omni_flow.examples.qwen3_asr.role_impl.forced_aligner_runtime import runtime_params


def test_alignment_defaults_fit_real_checkpoint_context():
    # ForcedAligner-0.6B has an 8192-token context, unlike common ASR settings.
    raw = {"thinker_config": {"text_config": {
        "hidden_size": 1024, "max_position_embeddings": 8192,
    }}}
    args = ("/models/aligner", raw, torch.device("cuda:0"), torch.bfloat16)
    params = runtime_params(*args)
    assert params["context_length"] == 8192
    with pytest.raises(ValueError, match="checkpoint limit"):
        runtime_params(*args, overrides={"context_length": 16384})
