"""Shared Thinker input semantics without importing either engine."""
from types import SimpleNamespace
import torch
from omni_flow.examples.qwen3_omni.role_impl.thinker_inputs import ThinkerRequestInputs


def test_mrope_samples_original_packed_rows_under_active_projection():
    packed = torch.arange(18).reshape(6, 3)
    context = SimpleNamespace(input_lengths=(3, 1, 2), sample_request_indices=(0, 2))
    actual = ThinkerRequestInputs._positions_for_sample(context, packed)
    torch.testing.assert_close(actual, packed[[2, 5]] + 1)


def test_mrope_sglang_decode_contract_is_preserved():
    packed = torch.arange(12).reshape(4, 3)
    context = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), batch_size=2)
    actual = ThinkerRequestInputs._positions_for_sample(context, packed)
    torch.testing.assert_close(actual, packed[:2] + 1)


def test_sample_hash_feedback_matches_declared_column_schema():
    from types import SimpleNamespace
    from omni_flow.examples.qwen3_omni.role_impl.thinker_inputs import ThinkerRequestInputs
    from omni_flow.examples.qwen3_omni.role_impl.layout import MROPE_POSITIONS_KEY
    from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_HASH_IDS_KEY
    model = ThinkerRequestInputs()
    model.model = SimpleNamespace(embed_tokens=torch.nn.Embedding(16, 8))
    model.num_deepstack_embeddings = 0
    context = SimpleNamespace(input_lengths=(2,),
        request_cache_input={MROPE_POSITIONS_KEY:torch.tensor([[0,0,0],[1,1,1]])})
    ids, feedback = model.sample(context, lambda *_: torch.tensor([7],dtype=torch.int64), None)
    assert feedback[SEQUENCE_INPUT_HASH_IDS_KEY].shape == (1,1)
    assert feedback[SEQUENCE_INPUT_HASH_IDS_KEY].dtype == torch.int32
    assert feedback[SEQUENCE_INPUT_HASH_IDS_KEY].item() == ids.item()


def test_prefill_body_layout_preserves_positions_and_masks_nonvisual_rows():
    # Execute the real pure-compute adapter without loading model weights.
    import ast
    from pathlib import Path
    import pytest
    from omni_flow.compute_flow.llm.modeling_base import MultimodalEmbeddingOverlayMixin
    from omni_flow.examples.qwen3_omni.role_impl.layout import MROPE_POSITIONS_KEY, deepstack_layer_keys
    path = Path(__file__).parents[1] / "role_impl/modeling/thinker.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "prepare_prefill_graph_body_inputs")
    scope = dict(torch=torch, MROPE_POSITIONS_KEY=MROPE_POSITIONS_KEY,
                 deepstack_layer_keys=deepstack_layer_keys)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    owner = SimpleNamespace(num_deepstack_embeddings=2,
        thinker_config=SimpleNamespace(image_token_id=7, video_token_id=8),
        select_token_features=MultimodalEmbeddingOverlayMixin.select_token_features)
    packed = torch.arange(9).reshape(3, 3)
    keys = deepstack_layer_keys(2)
    fields = {MROPE_POSITIONS_KEY: packed,
              keys[0]: torch.tensor([[float("nan"), 1.], [2., 3.], [4., 5.]]),
              keys[1]: torch.ones(3, 2)}
    batch = SimpleNamespace(request_cache_input=fields, mrope_positions=None)
    result = scope[method.name](owner, torch.tensor([1, 7, 8]), None, batch)
    torch.testing.assert_close(result["positions"], packed.T.contiguous())
    torch.testing.assert_close(result["input_deepstack_embeds"],
                              torch.tensor([[0., 0., 0., 0.], [2., 3., 1., 1.], [4., 5., 1., 1.]]))
    assert torch.isnan(fields[keys[0]][0, 0])  # input storage remains unchanged
    del fields[keys[1]]
    with pytest.raises(ValueError, match="incomplete"):
        scope[method.name](owner, torch.tensor([1, 7, 8]), None, batch)


def test_sample_publishes_initialized_deepstack_history_rows():
    from omni_flow.examples.qwen3_omni.role_impl.layout import MROPE_POSITIONS_KEY, deepstack_layer_keys
    from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY
    model = ThinkerRequestInputs()
    model.model = SimpleNamespace(embed_tokens=torch.nn.Embedding(16, 8, dtype=torch.bfloat16))
    model.num_deepstack_embeddings = 2
    context = SimpleNamespace(input_lengths=(2, 1),
        request_cache_input={MROPE_POSITIONS_KEY: torch.tensor([[0, 0, 0], [1, 1, 1], [4, 4, 4]])})
    ids, outputs = model.sample(context, lambda *_: torch.tensor([7, 9]), None)
    for name in deepstack_layer_keys(2):
        assert outputs[name].shape == (2, 8)
        assert outputs[name].dtype == outputs[SEQUENCE_INPUT_EMBS_KEY].dtype
        assert torch.count_nonzero(outputs[name]).item() == 0
    torch.testing.assert_close(outputs[MROPE_POSITIONS_KEY], torch.tensor([[2, 2, 2], [5, 5, 5]]))
    assert ids.tolist() == [7, 9]
