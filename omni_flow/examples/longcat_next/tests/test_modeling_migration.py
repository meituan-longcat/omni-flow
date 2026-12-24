"""LongCat heads use the common backend-neutral modeling foundation."""

from types import SimpleNamespace

import torch

from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_HASH_IDS_KEY
from omni_flow.compute_flow.utils.modeling import (
    ParallelModule,
    TensorParallelContext,
)
from omni_flow.examples.longcat_next.role_impl.modeling.longcat_next import (
    LongcatNextForCausalLM,
)
from omni_flow.examples.longcat_next.longcat_next_modules.image_head import (
    FlashVarLenAttention,
    OmniAudioHead,
    OmniImageHead,
    load_tp_state_dict,
)
from omni_flow.examples.longcat_next.longcat_next_modules.input_processor import (
    LongcatOOverEmbInputProcessor,
)


def test_longcat_heads_use_common_parallel_module_contract():
    assert issubclass(OmniImageHead, ParallelModule)
    assert issubclass(OmniAudioHead, ParallelModule)


def test_longcat_attention_accepts_dynamic_packed_sequence_length():
    attention = FlashVarLenAttention(
        8,
        2,
        causal=True,
        attention_backend="sdpa",
    )
    hidden = torch.randn(6, 8)
    output = attention(hidden, sequence_length=3)
    assert output.shape == hidden.shape


def test_longcat_attention_loads_full_checkpoint_into_rank_local_shards():
    context = TensorParallelContext(world_size=2, rank=1)
    attention = FlashVarLenAttention(
        8,
        4,
        enable_tp=True,
        tp_context=context,
        attention_backend="sdpa",
    )
    full = {
        "q_proj.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
        "q_proj.bias": torch.arange(8, dtype=torch.float32),
        "k_proj.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
        "v_proj.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
        "v_proj.bias": torch.arange(8, dtype=torch.float32),
        "out_proj.weight": torch.arange(64, dtype=torch.float32).reshape(8, 8),
        "out_proj.bias": torch.arange(8, dtype=torch.float32),
    }
    load_tp_state_dict(attention, full)

    torch.testing.assert_close(attention.q_proj.weight, full["q_proj.weight"][4:])
    torch.testing.assert_close(attention.q_proj.bias, full["q_proj.bias"][4:])
    torch.testing.assert_close(
        attention.out_proj.weight, full["out_proj.weight"][:, 4:]
    )
    torch.testing.assert_close(attention.out_proj.bias, full["out_proj.bias"])


def test_longcat_next_hash_includes_complete_multi_token_row():
    text_ids = torch.tensor([7, 7], dtype=torch.int64)
    multi_tokens = torch.zeros((2, 8), dtype=torch.int64)
    multi_tokens[1, -1] = 9
    embedding = torch.randn(2, 4)

    class _Sampler:
        def sample(self, *_args):
            return text_ids, {
                "output_multi_ids": multi_tokens,
                "input_embedding": embedding,
                "embedding_controls": torch.zeros((2, 2), dtype=torch.int64),
            }

    model = object.__new__(LongcatNextForCausalLM)
    model.sampler = _Sampler()
    sampled, outputs = model.sample(SimpleNamespace(), None, None)

    assert sampled is text_ids
    hashes = outputs[SEQUENCE_INPUT_HASH_IDS_KEY]
    assert hashes.dtype == torch.int32
    assert hashes.shape == (2, 1)
    assert hashes[0].item() != hashes[1].item()


def test_longcat_next_preserves_sampled_decode_embedding_feedback():
    model = object.__new__(LongcatNextForCausalLM)
    feedback = torch.randn(2, 4)

    result = model.fill_input_buffer_decode(
        buffers={"input_embs": feedback},
        req=object(),
        decode_offset=0,
        generation_step=2,
        history_offset=7,
        buffer_offset=0,
        length=2,
    )

    assert result == {}
    assert torch.count_nonzero(feedback).item() > 0


def test_batched_prompt_embedding_reconstruction_keeps_request_offsets():
    """Each packed request must read its own slice of normal embeddings."""

    class _WordEmbedder:
        def __call__(self, token_ids):
            return token_ids.to(torch.bfloat16).unsqueeze(-1)

    processor = object.__new__(LongcatOOverEmbInputProcessor)
    processor.hidden_size = 1
    processor.special_tokens_set = {99}
    processor.special_token_tensor = torch.tensor([99], dtype=torch.int64)
    processor.oe = SimpleNamespace(word_embeder=_WordEmbedder())
    processor.forward_ids_list = lambda chunks: torch.tensor(
        [token for chunk in chunks for token in chunk], dtype=torch.bfloat16
    ).unsqueeze(-1)

    result = processor.forward_2d_ids_with_sp(
        [[1, 2, 99, 3], [4, 99, 5, 6]]
    )

    torch.testing.assert_close(
        result.squeeze(-1),
        torch.tensor(
            [[1, 2, 99, 3], [4, 99, 5, 6]], dtype=torch.bfloat16
        ),
    )


def test_audio_control_changes_history_identity_without_changing_token_ids():
    tokens = torch.tensor([7, 7, 7])
    codes = torch.zeros((3, 8), dtype=torch.int64)
    embedding = torch.zeros((3, 4))
    model = object.__new__(LongcatNextForCausalLM)
    model.sampler = SimpleNamespace(sample=lambda *_: (tokens, {
        'output_multi_ids': codes, 'input_embedding': embedding,
        'embedding_controls': torch.tensor([[2, 100], [2, 101], [0, 0]])}))
    _, values = model.sample(SimpleNamespace(), None, None)
    assert len(set(values[SEQUENCE_INPUT_HASH_IDS_KEY].flatten().tolist())) == 3


def test_longcat_replay_preserves_generated_embeddings_on_ordinary_text_ids():
    from omni_flow.compute_flow.utils.request_inputs import overlay_generated_input_mask

    model = object.__new__(LongcatNextForCausalLM)
    text = torch.full((5, 4), 2.0)
    saved = torch.arange(20, dtype=torch.float32).reshape(5, 4) + 100
    mask = torch.zeros((5, 1), dtype=torch.bool)
    # A scheduled replay chunk spans logical rows 4..9. Generated audio/text
    # rows 5..8 carry ordinary text IDs, so pad-token detection alone is false.
    overlay_generated_input_mask(mask, {'history_output_ranges': [[5, 8]]},
        history_offset=4, buffer_offset=0, length=5)
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: False),
        request_cache_input={'input_embs': saved, 'multimodal_fill_mask': mask})
    model._joined_prefill_embeddings = lambda ids, batch: text.clone()
    model.model = lambda ids, positions, batch, *, input_embeds: input_embeds
    model.lm_head = None
    model.logits_processor = lambda ids, hidden, head, batch, aux: hidden
    actual = model.forward(torch.arange(10, 15), torch.arange(4, 9), batch)
    expected = text.clone()
    expected[1:4] = saved[1:4]
    torch.testing.assert_close(actual, expected)
