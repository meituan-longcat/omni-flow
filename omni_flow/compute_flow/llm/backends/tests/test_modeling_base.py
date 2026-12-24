import unittest
from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.modeling_base import (
    MULTIMODAL_FILL_MASK_KEY,
    MultimodalEmbeddingOverlayMixin,
)
from omni_flow.data_flow.client.sequence.identity import (
    SEQUENCE_INPUT_EMBS_KEY,
    SEQUENCE_INPUT_IDS_KEY,
)


class _Model(MultimodalEmbeddingOverlayMixin):
    multimodal_pad_token_ids = (136, 142)


class TestMultimodalEmbeddingOverlayMixin(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires a GPU")
    def test_additive_feature_selection_replays_changed_token_masks(self):
        ids = torch.tensor([136, 5, 142], device="cuda")
        features = torch.full((3, 4), 7., device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _Model.select_token_features(features, ids, (136, 142))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            selected = _Model.select_token_features(features, ids, (136, 142))
        ids.copy_(torch.tensor([5, 142, 6], device="cuda"))
        features[0].fill_(float("nan"))
        features[2].fill_(float("nan"))
        graph.replay()
        expected = torch.zeros_like(features)
        expected[1].fill_(7)
        torch.testing.assert_close(selected, expected)
        self.assertTrue(torch.isnan(features[[0, 2]]).all())

    def test_additive_features_ignore_stale_text_and_other_modality_rows(self):
        ids = torch.tensor([5, 136, 99, 142, 6])
        features = torch.full((5, 3), float("nan"))
        features[1] = torch.tensor([1., 2., 3.])
        features[3] = torch.tensor([4., 5., 6.])
        selected = _Model.select_token_features(features, ids, (136, 142))
        expected = torch.zeros_like(features)
        expected[1] = features[1]
        expected[3] = features[3]
        torch.testing.assert_close(selected, expected)
        self.assertTrue(torch.isnan(features[[0, 2, 4]]).all())
        self.assertIsNone(_Model.select_token_features(None, ids, (136,)))
        torch.testing.assert_close(
            _Model.select_token_features(features, ids, ()), torch.zeros_like(features))
        with self.assertRaises(ValueError):
            _Model.select_token_features(features[:2], ids, (136,))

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
            SEQUENCE_INPUT_EMBS_KEY: cached,
            MULTIMODAL_FILL_MASK_KEY: mask,
        })
        out = model.merge_request_cache_embeddings(native, batch)
        torch.testing.assert_close(out[0], native[0])
        torch.testing.assert_close(out[1], cached[1])
        torch.testing.assert_close(out[2], native[2])
        legacy = SimpleNamespace(request_cache_input={SEQUENCE_INPUT_EMBS_KEY: cached})
        self.assertIs(model.merge_request_cache_embeddings(native, legacy), cached)

    def test_decode_overwrites_only_active_rows(self):
        model = _Model()
        buffers = {
            SEQUENCE_INPUT_IDS_KEY: torch.full((4, 1), 9, dtype=torch.int32),
            SEQUENCE_INPUT_EMBS_KEY: torch.full((4, 2), 9.0),
            MULTIMODAL_FILL_MASK_KEY: torch.ones((4, 1), dtype=torch.bool),
        }

        model.fill_input_buffer_decode(
            buffers=buffers, req=None, decode_offset=0, history_offset=3,
            buffer_offset=1, length=2,
        )

        for value in (buffers[SEQUENCE_INPUT_IDS_KEY], buffers[SEQUENCE_INPUT_EMBS_KEY]):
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

    def test_resolve_prefill_embeddings_and_default_prefill_graph_body_inputs(self):
        class _EmbedModel(_Model):
            def __init__(self):
                self.config = SimpleNamespace(vocab_size=8)
                self.table = torch.arange(24, dtype=torch.float32).reshape(8, 3)
                self.model = SimpleNamespace(embed_tokens=lambda ids: self.table[ids])

        model = _EmbedModel()
        ids = torch.tensor([1, 99, 2], dtype=torch.long)
        cached = torch.full((3, 3), -5.0)
        mask = torch.tensor([[False], [True], [False]])

        # Pure-text without cached embeddings returns None / empty dict.
        empty_batch = SimpleNamespace(request_cache_input={})
        self.assertIsNone(model.resolve_prefill_embeddings(ids, empty_batch))
        self.assertEqual(model.prepare_prefill_graph_body_inputs(ids, None, empty_batch), {})

        # With cached embeddings + mask, clamps out-of-range markers and overlays only masked rows.
        batch = SimpleNamespace(
            request_cache_input={
                SEQUENCE_INPUT_EMBS_KEY: cached,
                MULTIMODAL_FILL_MASK_KEY: mask,
            }
        )
        expected = torch.stack([model.table[1], cached[1], model.table[2]], dim=0)
        out = model.prepare_prefill_graph_body_inputs(ids, None, batch)
        torch.testing.assert_close(out["input_embeds"], expected)

        # Custom native_embed_fn is always invoked even when cached embeddings are absent.
        custom = model.resolve_prefill_embeddings(
            ids, empty_batch, native_embed_fn=lambda t: torch.ones((t.numel(), 3))
        )
        torch.testing.assert_close(custom, torch.ones((3, 3)))


if __name__ == "__main__":
    unittest.main()
