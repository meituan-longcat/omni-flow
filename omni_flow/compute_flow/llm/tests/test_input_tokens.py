from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.llm.input_tokens import (
    InputTokenDomain, agreed_input_token_domain, model_input_token_domain,
)


def test_default_domain_and_worker_agreement():
    domain = model_input_token_domain(object(), 3072)
    assert domain == {"ranges": [[0, 3072]]}
    assert agreed_input_token_domain([{"input_token_domain": domain}] * 2, 3072) == domain
    for rows in [[], [{}], [{"input_token_domain": domain}, {}],
                 [{"input_token_domain": domain}, {"input_token_domain": {"ranges": [[0, 4096]]}}]]:
        with pytest.raises(ValueError):
            agreed_input_token_domain(rows, 3072)


@pytest.mark.parametrize("ranges", [(), ((-1, 10),), ((0, 0),), ((0, 10), (9, 20)),
                                   ((0, 2**31 + 1),), ((False, 10),)])
def test_invalid_domain(ranges):
    with pytest.raises(ValueError):
        InputTokenDomain(ranges)


def test_untyped_or_incomplete_model_declarations_fail():
    for result, error in [({"ranges": [[0, 10]]}, TypeError),
                           (InputTokenDomain(((0, 9),)), ValueError)]:
        with pytest.raises(error):
            model_input_token_domain(SimpleNamespace(get_input_token_domain=lambda: result), 10)


def test_qwen_packed_domain_and_real_embedding_decode():
    import torch
    from omni_flow.examples.qwen3_tts.role_impl.modeling import Qwen3TTSTalker
    from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID as marker
    # Small actual model embedding tables make the pair mapping observable.
    codec = torch.nn.Embedding(3, 2)
    text = torch.nn.Embedding(5, 2)
    model = SimpleNamespace(config=SimpleNamespace(vocab_size=3, text_vocab_size=5),
                            get_input_embeddings=lambda: codec,
                            get_text_embeddings=lambda: text,
                            text_projection=torch.nn.Identity())
    domain = Qwen3TTSTalker.get_input_token_domain(model)
    ids = [Qwen3TTSTalker._encode_prompt_token(model, text_id=t, codec_id=c)
           for t in range(5) for c in [None, 0, 1, 2]]
    assert all(any(start <= token < end for start, end in domain.ranges) for token in ids)
    actual = Qwen3TTSTalker._native_prompt_embeddings(model, torch.tensor(ids + [marker, 2]))
    expected = torch.stack([text.weight[t] + (0 if c is None else codec.weight[c])
                            for t in range(5) for c in [None, 0, 1, 2]])
    torch.testing.assert_close(actual[:-2], expected)
    torch.testing.assert_close(actual[-2], torch.zeros(2))
    torch.testing.assert_close(actual[-1], codec.weight[2])
    assert not any(start <= 3 < end for start, end in domain.ranges)
    for components in [dict(text_id=-1), dict(text_id=5), dict(codec_id=-1),
                       dict(codec_id=3), dict(text_id=0, codec_id=4)]:
        with pytest.raises(ValueError):
            Qwen3TTSTalker._encode_prompt_token(model, **components)


def test_fish_domain_only_extends_for_conditioning():
    from omni_flow.examples.fish_speech_s2_pro.role_impl.modeling import S2ProSGLangTextModel
    from omni_flow.compute_flow.llm.tts.conditioning import TTS_CONDITION_TOKEN_ID as marker
    assert S2ProSGLangTextModel.get_input_token_domain(SimpleNamespace(vocab_size=4096)).ranges == (
        (0, 4096), (marker, marker + 1))
