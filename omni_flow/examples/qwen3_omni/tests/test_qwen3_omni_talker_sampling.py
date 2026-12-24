from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from omni_flow.compute_flow.llm.tts.modeling import hash_audio_code_rows
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_HASH_IDS_KEY,
    SEQUENCE_INPUT_EMBS_KEY,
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


@pytest.mark.parametrize("dtype,large", [(torch.bfloat16, 256), (torch.float16, 2048)])
@pytest.mark.parametrize("groups", [4, 16])
def test_codebook_feedback_preserves_small_terms_across_cancellation(dtype, large, groups):
    model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
    nn.Module.__init__(model)
    model.num_codebooks = groups
    model.model = SimpleNamespace(
        embed_tokens=lambda ids: torch.full((*ids.shape, 3), large, dtype=dtype)
    )
    model.code_predictor = _IncrementalPredictor(groups - 1, 3, 32).to(dtype=dtype)
    with torch.no_grad():
        for embedding in model.code_predictor.embeddings[:-1]:
            embedding.weight.fill_(1)
        model.code_predictor.embeddings[-1].weight.fill_(-large)
    model._sample_predictor_logits = lambda logits: torch.argmax(logits, dim=-1)
    residual, feedback = model._code_predictor_forward_incremental(
        torch.tensor([[2], [3]]), torch.zeros(2, 1, 3, dtype=dtype)
    )
    assert residual.shape == (2, groups - 1)
    assert feedback.dtype == dtype
    # Exact algebraic result: large + (groups - 2) unit terms - large.
    torch.testing.assert_close(feedback, torch.full((2, 3), groups - 2, dtype=dtype), rtol=0, atol=0)


@pytest.mark.parametrize("different_text", [False, True])
def test_sample_hashes_every_talker_codebook_row(different_text):
    batch_size = 2
    hidden_size = 4
    num_codebooks = 16
    sampled = torch.tensor([2, 2], dtype=torch.int64)
    residual = torch.zeros(
        batch_size, num_codebooks - 1, dtype=torch.int64
    )
    if not different_text:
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
    model._live_codec_eos_allowed = lambda req: True
    model._request_text_feedback = lambda req, step: (
        torch.full((3, hidden_size), float(req.text_variant)),
        torch.zeros(hidden_size),
        step,
        17 + step + req.text_variant,
    )

    reqs = [
        SimpleNamespace(
            output_ids=[],
            text_variant=index if different_text else 0,
            input_extra_infos={
                "omni_flow": {
                    TALKER_MROPE_DECODE_BASE_KEY: [0, 0, 0],
                    "prefill_len": 0,
                }
            }
        )
        for index in range(batch_size)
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

    assert outputs[SEQUENCE_INPUT_HASH_IDS_KEY][0].item() != (
        outputs[SEQUENCE_INPUT_HASH_IDS_KEY][1].item()
    )
    codes = torch.cat((sampled.unsqueeze(1), residual), dim=1)
    text_ids = torch.tensor([17, 18 if different_text else 17])
    expected_hash = hash_audio_code_rows(text_ids, codes)
    assert next_token_ids is sampled
    assert outputs["audio_codes"].shape == (batch_size, num_codebooks)
    torch.testing.assert_close(
        outputs[SEQUENCE_INPUT_HASH_IDS_KEY], expected_hash
    )
    assert outputs[SEQUENCE_INPUT_HASH_IDS_KEY].dtype == torch.int32
    assert outputs[SEQUENCE_INPUT_HASH_IDS_KEY].shape == (batch_size, 1)
    # Decode persists the combined feedback embedding and its content hash;
    # typed Thinker token rows belong to prompt preparation, not sample output.
    expected_feedback = torch.tensor(
        [req.text_variant for req in reqs], dtype=torch.float32
    ).unsqueeze(1).expand(batch_size, hidden_size)
    torch.testing.assert_close(outputs[SEQUENCE_INPUT_EMBS_KEY], expected_feedback)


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


def test_forward_captures_local_last_states_without_requesting_ipc_hidden_states():
    from sglang.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
    from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
    from omni_flow.examples.qwen3_omni.role_impl.layout import (
        TALKER_CODEC_TOKEN_IDS_KEY, TALKER_INPUT_FEEDBACK, TALKER_INPUT_MODE_KEY,
        TALKER_THINKER_HIDDEN_KEY,
    )

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(2048, 2)

        def forward(self, _ids, _positions, _batch, input_embeds):
            return input_embeds * 2

    for mode, lengths in [(ForwardMode.EXTEND, [2, 3]), (ForwardMode.DECODE, [1, 1])]:
        model = object.__new__(OmniQwen3OmniTalkerForCausalLM)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(vocab_size=2048, hidden_size=2)
        model.codec_eos_token_id = 2047
        model.model = Backbone()
        model.lm_head = None
        # Keep native row pruning and LAST-state capture; only replace the
        # distributed LM-head kernel and the weight-heavy backbone/predictor.
        processor = object.__new__(LogitsProcessor)
        nn.Module.__init__(processor)
        processor.multi_item_delimiter = None
        processor.keep_last_hidden_states = False
        processor.expected_aux_hidden_states = None
        processor.sharded_verify = False
        processor.beam_trie_output_head = None
        processor._get_logits = lambda rows, *_: torch.zeros(len(rows), 2048)
        model.logits_processor = processor
        row_count = sum(lengths)
        inputs = torch.arange(row_count * 2, dtype=torch.float32).reshape(row_count, 2)
        expected_last = inputs[torch.tensor(lengths).cumsum(0) - 1] * 2
        residual = torch.tensor([[1, 2], [3, 4]])
        predictor_inputs = []

        def predict(codes, hidden):
            predictor_inputs.append(hidden.clone())
            return residual, hidden[:, 0]

        model._code_predictor_forward_graphed = predict
        model._live_codec_eos_allowed = lambda req: True
        model._request_text_feedback = lambda _req, _step: (
            torch.ones(1, 2), torch.zeros(2), 0, 17,
        )
        batch = LogitsMetadata(
            forward_mode=mode, capture_hidden_mode=CaptureHiddenMode.NULL,
            extend_seq_lens=torch.tensor(lengths),
        )
        batch.return_hidden_states = False
        batch.reqs = [SimpleNamespace(
            return_hidden_states=False, output_ids=[],
            input_extra_infos={'omni_flow': {
                TALKER_MROPE_DECODE_BASE_KEY: [10, 20, 30], 'prefill_len': length,
            }},
        ) for length in lengths]
        batch.request_cache_input = {
            SEQUENCE_INPUT_EMBS_KEY: inputs,
            TALKER_MROPE_POSITIONS_KEY: torch.zeros(row_count, 3, dtype=torch.int64),
            TALKER_INPUT_MODE_KEY: torch.full((row_count,), TALKER_INPUT_FEEDBACK),
            TALKER_THINKER_TOKEN_IDS_KEY: torch.zeros(row_count, dtype=torch.int32),
            TALKER_THINKER_HIDDEN_KEY: torch.zeros(row_count, 2),
            TALKER_CODEC_TOKEN_IDS_KEY: torch.zeros(row_count, dtype=torch.int32),
        }
        output = model.forward(torch.zeros(row_count, dtype=torch.long), None, batch)
        assert batch.capture_hidden_mode is CaptureHiddenMode.LAST
        torch.testing.assert_close(output.hidden_states, expected_last)
        _, typed_output = model.sample(
            batch, lambda *_: torch.tensor([2, 3]), output,
        )
        torch.testing.assert_close(predictor_inputs[0], expected_last.unsqueeze(1))
        torch.testing.assert_close(typed_output['audio_codes'], torch.tensor([[2, 1, 2], [3, 3, 4]]))
        torch.testing.assert_close(typed_output[SEQUENCE_INPUT_EMBS_KEY], expected_last + 1)
        assert not batch.return_hidden_states
        assert all(not req.return_hidden_states for req in batch.reqs)
