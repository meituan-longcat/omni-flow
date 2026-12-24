"""Shifted draft inputs retain the actual prompt successor across chunk cuts."""
import unittest
from types import SimpleNamespace as N

import torch


class AuxiliaryPrefillSuccessorTest(unittest.TestCase):
    def test_nonfinal_chunks_use_prompt_successor_without_mutating_sample(self):
        from sglang.srt.managers.schedule_batch import _compute_chunked_req_next_prompt_token
        from sglang.srt.speculative.eagle_utils import _eagle_prefill_tail_tokens
        req = N(extend_end=32, origin_input_ids=list(range(97)))
        sampled = torch.tensor([127])
        for end in (32, 64, 96):
            req.extend_end = end
            batch = N(input_ids=torch.arange(32), reqs=[req], chunked_req=req,
                chunked_req_next_prompt_token=_compute_chunked_req_next_prompt_token(req, 128))
            self.assertEqual(_eagle_prefill_tail_tokens(batch, sampled).tolist(), [end])
            self.assertEqual(sampled.tolist(), [127])
        req.extend_end = 97
        batch.chunked_req_next_prompt_token = _compute_chunked_req_next_prompt_token(req, 128)
        self.assertIsNone(batch.chunked_req_next_prompt_token)
        self.assertEqual(_eagle_prefill_tail_tokens(batch, sampled).tolist(), [127])


if __name__ == '__main__':
    unittest.main()
