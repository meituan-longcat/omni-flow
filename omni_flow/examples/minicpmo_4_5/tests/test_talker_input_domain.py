"""MiniCPM conditioning inputs use the shared model-owned input namespace."""
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.input_tokens import agreed_input_token_domain, model_input_token_domain
from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID as MARKER
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
from omni_flow.examples.minicpmo_4_5.role_impl.layout import (
    MINICPM_TALKER_INPUT_BOUNDARY, MINICPM_TALKER_INPUT_FEEDBACK,
    MINICPM_TALKER_INPUT_MODE_KEY, MINICPM_TALKER_INPUT_SEMANTIC,
    MINICPM_TALKER_TEXT_TOKEN_IDS_KEY, MINICPM_TALKER_THINKER_HIDDEN_KEY,
)
from omni_flow.examples.minicpmo_4_5.role_impl.modeling.talker import MiniCPMO45SglangTalker


def model_shell():
    model = object.__new__(MiniCPMO45SglangTalker)
    object.__setattr__(model, "config", SimpleNamespace(vocab_size=6562))
    return model


def test_actual_condition_marker_and_codec_vocabulary_use_shared_startup_contract():
    model = model_shell()
    domain = model_input_token_domain(model, model.config.vocab_size)
    assert MARKER == 2_000_000_001
    assert domain == {"ranges": [[0, 6562], [MARKER, MARKER + 1]]}
    assert agreed_input_token_domain([{"input_token_domain": domain}] * 2, 6562) == domain
    contains = lambda token: any(start <= token < end for start, end in domain["ranges"])
    assert all(contains(token) for token in [0, 12, 6561, MARKER])
    # Text IDs travel through their typed companion field, not codec input_ids.
    assert all(not contains(token) for token in [-1, 6562, 151692, 151747,
                                                152063, MARKER - 1, MARKER + 1, 2**31])
    with pytest.raises(ValueError, match="did not agree"):
        agreed_input_token_domain([{"input_token_domain": domain},
                                  {"input_token_domain": {"ranges": [[0, 6562]]}}], 6562)


def projection_fixture():
    model = model_shell()
    object.__setattr__(model, "tts_config", SimpleNamespace(
        llm_dim=2, hidden_size=2, normalize_projected_hidden=False))
    object.__setattr__(model, "emb_text", torch.nn.Embedding(152064, 2))
    object.__setattr__(model, "projector_semantic", torch.nn.Identity())
    base = torch.tensor([[0., 0.], [0., 0.], [20., 21.]])
    inputs = {
        SEQUENCE_INPUT_EMBS_KEY: base,
        MINICPM_TALKER_TEXT_TOKEN_IDS_KEY: torch.tensor([[151747], [151692], [0]]),
        MINICPM_TALKER_THINKER_HIDDEN_KEY: torch.tensor([[3., 4.], [0., 0.], [0., 0.]]),
        MINICPM_TALKER_INPUT_MODE_KEY: torch.tensor([
            [MINICPM_TALKER_INPUT_SEMANTIC], [MINICPM_TALKER_INPUT_BOUNDARY],
            [MINICPM_TALKER_INPUT_FEEDBACK]]),
    }
    return model, SimpleNamespace(request_cache_input=inputs), base


def test_condition_marker_uses_typed_text_semantic_embedding_and_preserves_codec_feedback():
    model, batch, base = projection_fixture()
    actual = model._history_input_embeddings(torch.tensor([MARKER, MARKER, 12]), batch, None)
    torch.testing.assert_close(actual[0], model.emb_text(torch.tensor(151747)) + torch.tensor([3., 4.]))
    torch.testing.assert_close(actual[1], model.emb_text(torch.tensor(151692)))
    torch.testing.assert_close(actual[2], base[2])


@pytest.mark.parametrize("bad_text", [-1, 152064])
def test_text_companion_outside_its_real_embedding_table_still_fails(bad_text):
    model, batch, _ = projection_fixture()
    batch.request_cache_input[MINICPM_TALKER_TEXT_TOKEN_IDS_KEY][0, 0] = bad_text
    with pytest.raises(RuntimeError, match="invalid text token"):
        model._history_input_embeddings(torch.tensor([MARKER, MARKER, 12]), batch, None)
