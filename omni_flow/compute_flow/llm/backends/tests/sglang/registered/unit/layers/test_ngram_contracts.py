from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch
from sglang.srt.layers.n_gram_embedding import (
    NgramEmbedding,
    compact_token_id_ranges,
    parse_ignore_token_ids,
    token_id_range_mask,
)


@pytest.mark.parametrize('name', ['model.ngram_embeddings.embedders.1.weight', 'model.oe_embed_tokens1.weight'])
def test_oe_weight_aliases_load_only_local_shard(name):
    module = NgramEmbedding.__new__(NgramEmbedding)
    torch.nn.Module.__init__(module)
    module.exclusive_oe_embedder_size_sums = torch.tensor([0, 4, 10])
    weight = torch.zeros(4, 2)
    module.oe_embeder = SimpleNamespace(weight=weight,
        shard_indices=SimpleNamespace(org_vocab_start_index=2, org_vocab_end_index=6))
    source = torch.arange(12).reshape(6, 2)
    module.load_weight(None, name, source)
    torch.testing.assert_close(weight[:2], torch.zeros(2, 2))
    torch.testing.assert_close(weight[2:], source[:2].float())


@pytest.mark.parametrize('name', ['model.ngram_embeddings.post_projs.0.weight', 'model.oe_embed_proj0.weight'])
def test_projection_aliases_preserve_transposed_checkpoint_layout(name):
    module = NgramEmbedding.__new__(NgramEmbedding)
    torch.nn.Module.__init__(module)
    module.oe_projection = torch.nn.Parameter(torch.zeros(1, 2, 3), requires_grad=False)
    source = torch.arange(6).reshape(3, 2)
    module.load_weight(None, name, source)
    torch.testing.assert_close(module.oe_projection[0], source.t().float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA constructor layout')
def test_padding_and_text_vocabulary_define_separate_embedding_geometry():
    class Embedding(torch.nn.Module):
        def __init__(self, num_embeddings, embedding_dim, **kwargs):
            super().__init__()
            self.num_embeddings = num_embeddings
    with patch('sglang.srt.layers.n_gram_embedding.VocabParallelEmbedding', Embedding), patch(
        'sglang.srt.layers.n_gram_embedding.is_dp_attention_enabled', return_value=False):
        module = NgramEmbedding(100, 8, 7, 2, 2, eos_token_id=2,
                                num_embeddings_text=50, oe_m_padding_size=4,
                                ignored_token_ids='2:4')
    # Each segment rounds to the next multiple, including already aligned 8.
    assert module.exclusive_oe_embedder_size_sums.tolist() == [0, 12, 24]
    assert module.oe_mods.tolist() == [[8, 10]]
    assert module.oe_weights[0, 0, 1].item() == 50 % 8
    assert module.ignored_token_mask(torch.tensor([1, 2, 3, 4])).tolist() == [False, True, True, False]


def test_parse_ignore_token_ids_supports_ranges_and_singletons():
    assert parse_ignore_token_ids("0:4,36:56,46,133:143") == (
        list(range(4)) + list(range(36, 56)) + list(range(133, 143))
    )


def test_ignored_tokens_use_word_embedding_only():
    input_ids = torch.tensor([46, 1101, 142])
    word = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    oe_mean = torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])

    ranges = compact_token_id_ranges(parse_ignore_token_ids("0:4,36:56,133:143"))
    actual = torch.where(
        token_id_range_mask(input_ids, ranges).unsqueeze(-1), word, oe_mean
    )

    torch.testing.assert_close(
        actual,
        torch.tensor([[1.0, 2.0], [30.0, 40.0], [5.0, 6.0]]),
    )


@pytest.mark.parametrize('ignored_id', [0, 7])
def test_actual_cuda_ignore_boundary_survives_prefill_and_decode(ignored_id):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from sglang.kernels.ops.embeddings.ngram_embedding import (
        update_token_table, compute_n_gram_ids,
    )
    def ints(data):
        return torch.tensor(data, device='cuda', dtype=torch.int32)
    history = torch.full((1, 16), -99, device='cuda', dtype=torch.int32)
    rows = torch.tensor([0], device='cuda', dtype=torch.int64)
    columns = ints([0])
    ids = ints([3, ignored_id, 4])
    update_token_table(ids, history, rows, columns, ints([3]), ints([ignored_id]))
    assert history[0, :3].tolist() == [3, -max(ignored_id, 1), 4]
    output = torch.empty((3, 1), device='cuda', dtype=torch.int32)
    common = dict(ne_n=2, ne_k=1, ne_weights=ints([[[1, 5]]]), ne_mods=ints([[6]]),
                  exclusive_ne_embedder_size_sums=ints([0, 8]),
                  ne_token_table=history, row_indices=rows, eos_token_id=15)
    compute_n_gram_ids(**common, tokens=ids, exclusive_req_len_sums=ints([0, 3]),
                      column_starts=columns, n_gram_ids=output)
    assert output[:, 0].tolist() == [3, 0, 4]
    # A subsequent forward starts beyond the ignored-token boundary and sees
    # only the immediately preceding live token, matching the TS OE contract.
    columns.fill_(3)
    update_token_table(ints([2]), history, rows, columns, ints([1]), ints([ignored_id]))
    decoded = torch.empty((1, 1), device='cuda', dtype=torch.int32)
    compute_n_gram_ids(**common, tokens=ints([2]), exclusive_req_len_sums=ints([0, 1]),
                      column_starts=columns, n_gram_ids=decoded)
    assert decoded.item() == 4


"""Mixed prefill must initialize OE history without touching live decode rows."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch


from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import NgramEmbeddingManager
from sglang.srt.model_executor.forward_batch_info import ForwardMode



class TestSchedulerNgramMixed(unittest.TestCase):
    def test_mixed_prefills_restore_context_and_preserve_decode(self):
        scheduler = NgramEmbeddingManager(enabled=True, n=4,
            ignored_token_ids=torch.tensor([2], dtype=torch.int32),
            table=torch.full((5, 20), -99, dtype=torch.int32))
        fresh = SimpleNamespace(rid='fresh', prefix_len=0, extend_end=3,
                                origin_input_ids=[10, 11, 2], output_ids=[])
        cached = SimpleNamespace(rid='cached', prefix_len=8, extend_end=10,
                                 origin_input_ids=list(range(10, 20)), output_ids=[])
        # Overlap decode can have an unresolved next token. Its table belongs
        # to the sampling/feedback path and must not be rebuilt from fill_ids.
        decode = SimpleNamespace(rid='decode', prefix_len=0, extend_end=1,
                                 origin_input_ids=[99], output_ids=[-5])
        batch = SimpleNamespace(forward_mode=ForwardMode.MIXED,
                                reqs=[decode, fresh, cached], decoding_reqs=[decode, SimpleNamespace(rid="filtered-out")],
                                req_pool_indices=torch.tensor([4, 3, 1]),
                                prefix_lens=[0, 0, 8], extend_lens=[1, 3, 2])
        with patch('sglang.srt.model_executor.model_runner_components.ngram_embedding_manager.update_token_table') as update:
            self.assertIs(scheduler.prepare_for_forward(batch, chunked_req=None), batch)
        self.assertIs(batch.ne_token_table, scheduler.table)
        update.assert_called_once()
        kwargs = update.call_args.kwargs
        self.assertEqual(kwargs['row_indices'].tolist(), [3, 1])
        self.assertEqual(kwargs['column_starts'].tolist(), [0, 5])
        self.assertEqual(kwargs['req_lens'].tolist(), [3, 5])
        self.assertEqual(kwargs['tokens'].tolist(), [10, 11, 2, 15, 16, 17, 18, 19])
        self.assertIs(kwargs['ignore_tokens'], scheduler.ignored_token_ids)

    def test_decode_does_not_reinitialize_history(self):
        scheduler = NgramEmbeddingManager(enabled=True, n=4, table=torch.empty((1, 4), dtype=torch.int32))
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        with patch('sglang.srt.model_executor.model_runner_components.ngram_embedding_manager.update_token_table') as update:
            self.assertIs(scheduler.prepare_for_forward(batch, chunked_req=None), batch)
        update.assert_not_called()
        self.assertIs(batch.ne_token_table, scheduler.table)


if __name__ == '__main__':
    unittest.main()
