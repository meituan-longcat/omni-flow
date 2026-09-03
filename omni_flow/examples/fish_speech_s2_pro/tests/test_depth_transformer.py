from types import SimpleNamespace

import torch

from omni_flow.examples.fish_speech_s2_pro.runtime.sglang_model import (
    S2ProSGLangTextModel,
)


class _FakeFastDecoder:
    def __init__(self, vocab_size: int, dim: int):
        self.vocab_size = vocab_size
        self.embeddings = torch.nn.Embedding(vocab_size, dim)
        self.reset_count = 0

    def reset_caches(self):
        self.reset_count += 1

    def project_in(self, hidden_states):
        return hidden_states

    def forward_kvcached(self, hidden, codebook_idx):
        logits = hidden.new_zeros(hidden.shape[0], 1, self.vocab_size)
        logits[:, :, codebook_idx % self.vocab_size] = 1
        return logits


def test_fish_residual_codebook_loop_is_tensor_only_and_deterministic():
    model = SimpleNamespace(
        _audio_decoder=_FakeFastDecoder(vocab_size=5, dim=4),
        _num_codebooks=3,
        _codebook_size=5,
        _semantic_begin_id=100,
        _im_end_token_id=999,
    )
    hidden = torch.randn(2, 4)
    semantic = torch.tensor([102, 104])

    output = S2ProSGLangTextModel._decode_residual_codebooks(
        model, hidden, semantic
    )

    assert output.shape == (2, 4)
    assert torch.equal(output[:, 0], semantic)
    assert torch.equal(output[:, 1], torch.tensor([2, 4]))
    assert torch.equal(output[:, 2], torch.ones(2, dtype=torch.long))
    assert torch.equal(output[:, 3], torch.full((2,), 2, dtype=torch.long))
    assert model._audio_decoder.reset_count == 1
