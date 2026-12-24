"""Actual .21 manager and CUDA table writer preserve configured ignored IDs."""
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import NgramEmbeddingManager


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('chunked', [False, True])
def test_sampled_ignored_ids_reach_actual_cuda_table_writer(chunked):
    table = torch.full((3, 8), -99, dtype=torch.int32, device='cuda')
    ignored = torch.tensor([7], dtype=torch.int32, device='cuda')
    manager = NgramEmbeddingManager(enabled=True, table=table, n=2, ignored_token_ids=ignored)
    info = NS(token_table=table,
              out_column_starts=torch.empty(3, dtype=torch.int32, device='cuda'),
              out_req_lens=torch.empty(3, dtype=torch.int32, device='cuda'),
              skip_token_table_update=(torch.tensor([False, False, True], device='cuda') if chunked else None))
    batch = NS(ngram_embedding_info=info, batch_size=2 if not chunked else 3,
               req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64, device='cuda'),
               seq_lens=torch.tensor([2, 3, 4], dtype=torch.int64, device='cuda'))
    manager.update_after_decode(torch.tensor([7, 8, 9], device='cuda'), batch)
    torch.cuda.synchronize()
    expected = torch.full((3, 8), -99, dtype=torch.int32)
    expected[0, 2] = -7
    expected[1, 3] = 8
    torch.testing.assert_close(table.cpu(), expected)
