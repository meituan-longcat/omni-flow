from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_HASH_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.layout import (
    TALKER_MROPE_DECODE_BASE_KEY,
    TALKER_MROPE_POSITIONS_KEY,
    TALKER_THINKER_TOKEN_IDS_KEY,
)
from omni_flow.examples.qwen3_omni.role_impl.modeling.talker import (
    OmniQwen3OmniTalkerForCausalLM,
)


class _CodePredictor:
    def __init__(self, residual: torch.Tensor, hidden_size: int):
        self.residual = residual
        self.hidden_size = hidden_size

    def generate(self, **_kwargs):
        middle = [None]
        middle.extend(
            [(torch.zeros(self.residual.shape[0], 1, self.hidden_size),)]
            * (self.residual.shape[1] - 1)
        )
        return SimpleNamespace(
            sequences=self.residual,
            hidden_states=middle,
        )

    def get_input_embeddings(self):
        return [
            lambda ids: torch.zeros(*ids.shape, self.hidden_size)
            for _ in range(self.residual.shape[1])
        ]


class _IncrementalPredictor(nn.Module):
    def __init__(self, num_residual: int, hidden_size: int, vocab_size: int):
        super().__init__()
        self.embeddings = nn.ModuleList(
            [nn.Embedding(vocab_size, hidden_size) for _ in range(num_residual)]
        )
        for index, embedding in enumerate(self.embeddings):
            nn.init.constant_(embedding.weight, float(index + 1))
        self.num_residual = num_residual
        self.vocab_size = vocab_size

    def get_input_embeddings(self):
        return self.embeddings

    def forward(self, *, generation_steps, **_kwargs):
        logits = torch.full((2, 1, self.vocab_size), -100.0)
        logits[..., generation_steps + 1] = 100.0
        return SimpleNamespace(logits=logits, past_key_values=generation_steps)


def test_incremental_predictor_returns_all_codes_and_summed_feedback():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    nn.Module.__init__(model)
    model.num_codebooks = 4
    model.model = SimpleNamespace(
        embed_tokens=lambda ids: torch.full((*ids.shape, 3), 0.5)
    )
    model.code_predictor = _IncrementalPredictor(3, 3, 8)
    model._sample_predictor_logits = lambda logits: torch.argmax(logits, dim=-1)

    residual, feedback = model._code_predictor_forward_incremental(
        torch.tensor([[2], [3]]), torch.zeros(2, 1, 3)
    )

    torch.testing.assert_close(residual, torch.tensor([[1, 2, 3], [1, 2, 3]]))
    torch.testing.assert_close(feedback, torch.full((2, 3), 6.5))


def test_sample_hashes_every_talker_codebook_row():
    batch_size = 2
    hidden_size = 4
    num_codebooks = 16
    sampled = torch.tensor([2, 2], dtype=torch.int64)
    residual = torch.zeros(
        batch_size, num_codebooks - 1, dtype=torch.int64
    )
    residual[1, 7] = 9

    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    model.config = SimpleNamespace(vocab_size=32)
    model.codec_eos_token_id = 31
    model.num_codebooks = num_codebooks
    model.model = SimpleNamespace(
        embed_tokens=lambda ids: torch.zeros(ids.shape[0], hidden_size)
    )
    model.code_predictor = _CodePredictor(residual, hidden_size)
    model._code_predictor_forward_graphed = lambda _codes, _hidden: (
        residual,
        torch.zeros(batch_size, hidden_size),
    )
    model._request_text_feedback = lambda _req, step: (
        torch.zeros(3, hidden_size),
        torch.zeros(hidden_size),
        step,
        17 + step,
    )

    reqs = [
        SimpleNamespace(
            output_ids=[],
            input_extra_infos={
                "omni_flow": {
                    TALKER_MROPE_DECODE_BASE_KEY: [0, 0, 0],
                    "prefill_len": 0,
                }
            }
        )
        for _ in range(batch_size)
    ]
    batch = SimpleNamespace(
        batch_size=batch_size,
        reqs=reqs,
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        request_cache_input={
            TALKER_MROPE_POSITIONS_KEY: torch.zeros(
                batch_size, 3, dtype=torch.int64
            )
        },
        seq_lens_cpu=torch.zeros(batch_size, dtype=torch.int64),
    )
    logits_output = SimpleNamespace(
        next_token_logits=torch.zeros(batch_size, 32),
        hidden_states=torch.zeros(batch_size, hidden_size),
    )

    next_token_ids, outputs = model.sample(
        batch,
        lambda _logits, _batch: sampled,
        logits_output,
    )

    codes = torch.cat((sampled.unsqueeze(1), residual), dim=1)
    expected_hash = hash_audio_code_rows(sampled, codes)
    assert next_token_ids is sampled
    assert outputs["audio_codes"].shape == (batch_size, num_codebooks)
    torch.testing.assert_close(
        outputs[HISTORY_INPUT_HASH_IDS_KEY], expected_hash
    )
    assert outputs[HISTORY_INPUT_HASH_IDS_KEY].dtype == torch.int32
    assert outputs[HISTORY_INPUT_HASH_IDS_KEY].shape == (batch_size, 1)
    assert outputs[HISTORY_INPUT_HASH_IDS_KEY][0].item() != (
        outputs[HISTORY_INPUT_HASH_IDS_KEY][1].item()
    )
    assert outputs[TALKER_THINKER_TOKEN_IDS_KEY].tolist() == [[17], [17]]


def test_talker_sample_positions_use_request_counter_not_mixed_batch_rows():
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    reqs = [
        SimpleNamespace(
            output_ids=[],
            input_extra_infos={
                "omni_flow": {
                    TALKER_MROPE_DECODE_BASE_KEY: [256, 244, 197],
                    "prefill_len": 3203,
                }
            }
        ),
        SimpleNamespace(
            output_ids=[1] * 7,
            input_extra_infos={
                "omni_flow": {
                    TALKER_MROPE_DECODE_BASE_KEY: [80, 70, 60],
                    "prefill_len": 100,
                }
            }
        ),
    ]
    batch = SimpleNamespace(
        reqs=reqs,
    )
    # Reproduces the stale/padding row selected by the old MIXED token-layout
    # indexing. Request-level state must not inherit either zero row.
    packed = torch.zeros(12, 3, dtype=torch.int64)

    positions = model._positions_for_sample(batch, packed)
    steps = model._feedback_generation_steps(batch, positions)

    torch.testing.assert_close(
        positions,
        torch.tensor([[256, 244, 197], [87, 77, 67]], dtype=torch.int64),
    )
    assert steps == [0, 7]

    # The request-local counter advances even if the scheduler has not yet
    # appended the just-sampled token to output_ids.
    positions = model._positions_for_sample(batch, packed)
    steps = model._feedback_generation_steps(batch, positions)
    torch.testing.assert_close(
        positions,
        torch.tensor([[257, 245, 198], [88, 78, 68]], dtype=torch.int64),
    )
    assert steps == [1, 8]


def test_personaplex_hash_includes_temporal_codebooks():
    semantic = torch.tensor([5, 5], dtype=torch.int64)
    temporal = torch.zeros((2, 17), dtype=torch.int64)
    temporal[1, -1] = 9

    hashes = hash_audio_code_rows(semantic, temporal)

    assert hashes.dtype == torch.int32
    assert hashes.shape == (2, 1)
    assert hashes[0].item() != hashes[1].item()
