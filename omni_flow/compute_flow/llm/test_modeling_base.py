import unittest
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.compute_flow.utils.gen_page_ids import (
    HISTORY_INPUT_EMBS_KEY,
    HISTORY_INPUT_IDS_KEY,
)


class _Model(MultimodalEmbeddingOverlayMixin):
    multimodal_pad_token_ids = (136, 142)


class TestMultimodalEmbeddingOverlayMixin(unittest.TestCase):
    def test_declares_request_cache_mask(self):
        self.assertEqual(
            _Model()._init_model_forward_input_buffers(),
            {MULTIMODAL_FILL_MASK_KEY: (1, torch.bool)},
        )

    def test_overlay_and_legacy_compatibility(self):
        model = _Model()
        native = torch.arange(12, dtype=torch.float32).view(3, 4)
        cached = torch.full_like(native, 99)
        mask = torch.tensor([False, True, False])
        batch = SimpleNamespace(request_cache_input={
            HISTORY_INPUT_EMBS_KEY: cached,
            MULTIMODAL_FILL_MASK_KEY: mask,
        })
        out = model.merge_request_cache_embeddings(native, batch)
        torch.testing.assert_close(out[0], native[0])
        torch.testing.assert_close(out[1], cached[1])
        torch.testing.assert_close(out[2], native[2])
        legacy = SimpleNamespace(request_cache_input={HISTORY_INPUT_EMBS_KEY: cached})
        self.assertIs(model.merge_request_cache_embeddings(native, legacy), cached)

    def test_decode_overwrites_only_active_rows(self):
        model = _Model()
        buffers = {
            HISTORY_INPUT_IDS_KEY: torch.full((4, 1), 9, dtype=torch.int32),
            HISTORY_INPUT_EMBS_KEY: torch.full((4, 2), 9.0),
            MULTIMODAL_FILL_MASK_KEY: torch.ones((4, 1), dtype=torch.bool),
        }

        model.fill_input_buffer_decode(
            buffers=buffers, req=None, decode_offset=0, history_offset=3,
            buffer_offset=1, length=2,
        )

        for value in (buffers[HISTORY_INPUT_IDS_KEY], buffers[HISTORY_INPUT_EMBS_KEY]):
            self.assertEqual(torch.count_nonzero(value[1:3]), 0)
            self.assertGreater(torch.count_nonzero(value[[0, 3]]), 0)
        self.assertTrue(buffers[MULTIMODAL_FILL_MASK_KEY].all())

    def test_graph_capture_overwrites_every_declared_field(self):
        model = _Model()
        buffers = {
            "configured": torch.full((2, 3), 7.0),
            MULTIMODAL_FILL_MASK_KEY: torch.ones((2, 1), dtype=torch.bool),
        }
        batch = SimpleNamespace(request_cache_input=buffers)

        model.capture_one_decode(batch, None)
        assert all(torch.count_nonzero(value) == 0 for value in buffers.values())


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_graph_capture_replay(self):
        model = _Model()
        native = torch.randn((16, 32), device="cuda", dtype=torch.float16)
        cached = torch.randn_like(native)
        mask = torch.zeros((16, 1), device="cuda", dtype=torch.bool)
        mask[::3] = True
        for _ in range(3):
            out = model.overlay_multimodal_embeddings(native, cached, mask)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = model.overlay_multimodal_embeddings(native, cached, mask)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.where(mask, cached, native))


if __name__ == "__main__":
    unittest.main()
