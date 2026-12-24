from types import SimpleNamespace

import torch

from omni_flow.compute_flow.llm.request_tensors import (FeedbackTensorSpec)
from omni_flow.compute_flow.llm.backends.sglang.request_cache import (RequestCache)
from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.examples.hunyuan_image3_pipeline.role_impl.modeling.hunyuan_image3 import (
    HunyuanImage3ForCausalLM,
    fill_hunyuan_input_buffer_decode,
    fill_hunyuan_input_buffer_prefill,
)


FORWARD_POSITIONS_KEY = "forward_positions"
ATTENTION_BLOCK_IDS_KEY = "attention_block_ids"


class _HunyuanDecodeInputs:
    def __init__(self):
        self.generation_steps = []

    def fill_input_buffer_decode(
        self, *, buffers, generation_step, history_offset, buffer_offset,
        length, **_kwargs
    ):
        self.generation_steps.append(generation_step)
        positions = buffers[FORWARD_POSITIONS_KEY][
            buffer_offset:buffer_offset + length
        ]
        positions.fill_(history_offset)
        buffers[ATTENTION_BLOCK_IDS_KEY][
            buffer_offset:buffer_offset + length
        ].fill_(-1)


def test_hunyuan_prefill_overwrites_and_publishes_every_model_field():
    buffers = {
        FORWARD_POSITIONS_KEY: torch.full((4, 3), 77, dtype=torch.long),
        ATTENTION_BLOCK_IDS_KEY: torch.full((4, 1), 77, dtype=torch.int64),
    }
    req = SimpleNamespace(input_extra_infos={"omni_flow": {"prefill_len": 5}})

    updates = fill_hunyuan_input_buffer_prefill(
        buffers=buffers, req=req, history_offset=2, buffer_offset=1, length=2
    )

    assert updates == {
        FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }
    assert buffers[FORWARD_POSITIONS_KEY][1:3].tolist() == [[2, 2, 2], [3, 3, 3]]
    assert buffers[ATTENTION_BLOCK_IDS_KEY][1:3].tolist() == [[-1], [-1]]
    assert torch.all(buffers[FORWARD_POSITIONS_KEY][[0, 3]] == 77)


def test_hunyuan_decode_overwrites_and_publishes_every_model_field():
    buffers = {
        FORWARD_POSITIONS_KEY: torch.full((4, 3), 77, dtype=torch.long),
        ATTENTION_BLOCK_IDS_KEY: torch.full((4, 1), 77, dtype=torch.int64),
    }

    updates = fill_hunyuan_input_buffer_decode(
        buffers=buffers, req=None, decode_offset=0, generation_step=3,
        history_offset=8, buffer_offset=1, length=2,
    )

    assert updates == {
        FORWARD_POSITIONS_KEY: True,
        ATTENTION_BLOCK_IDS_KEY: True,
    }
    assert buffers[FORWARD_POSITIONS_KEY][1:3].tolist() == [[8, 8, 8], [9, 9, 9]]
    assert buffers[ATTENTION_BLOCK_IDS_KEY][1:3].tolist() == [[-1], [-1]]
    assert torch.all(buffers[ATTENTION_BLOCK_IDS_KEY][[0, 3]] == 77)



def test_hunyuan_graph_capture_overwrites_all_model_inputs():
    model = object.__new__(HunyuanImage3ForCausalLM)
    buffers = {
        MULTIMODAL_FILL_MASK_KEY: torch.ones((3, 1), dtype=torch.bool),
        FORWARD_POSITIONS_KEY: torch.full((3, 3), 77, dtype=torch.long),
        ATTENTION_BLOCK_IDS_KEY: torch.full((3, 1), 77, dtype=torch.int64),
    }
    batch = SimpleNamespace(request_cache_input=buffers)

    model.capture_one_decode(batch, None)

    assert torch.count_nonzero(buffers[FORWARD_POSITIONS_KEY]) == 0
    assert torch.all(buffers[ATTENTION_BLOCK_IDS_KEY] == -1)
    assert not buffers[MULTIMODAL_FILL_MASK_KEY].any()


def test_hunyuan_model_mask_keeps_text_native_and_overlays_only_image_rows():
    model = object.__new__(HunyuanImage3ForCausalLM)
    model._omni_model_config = SimpleNamespace(image_token_id=128006)
    native = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    cached = torch.tensor([[0.0], [20.0], [0.0], [40.0]])
    batch = SimpleNamespace(request_cache_input={
        "input_embs": cached,
        MULTIMODAL_FILL_MASK_KEY: torch.tensor(
            [[False], [True], [False], [True]]
        ),
    })

    actual = model.merge_request_cache_embeddings(native, batch)

    assert actual.tolist() == [[1.0], [20.0], [3.0], [40.0]]
    assert model.get_multimodal_pad_token_ids() == (128006,)


def test_hunyuan_declares_multimodal_mask_alongside_position_inputs():
    model = object.__new__(HunyuanImage3ForCausalLM)
    specs = model._init_model_forward_input_buffers()
    assert specs[MULTIMODAL_FILL_MASK_KEY] == (1, torch.bool)
    assert specs[FORWARD_POSITIONS_KEY] == (3, torch.long)



def test_overlap_allocates_model_declared_decode_inputs():
    reqs = [
        SimpleNamespace(
            input_extra_infos={"omni_flow": {"prefill_len": 6}},
        ),
        SimpleNamespace(
            input_extra_infos={"omni_flow": {"prefill_len": 8}},
        ),
    ]
    model = _HunyuanDecodeInputs()
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (
        FeedbackTensorSpec(FORWARD_POSITIONS_KEY, torch.long, 3),
        FeedbackTensorSpec(
            ATTENTION_BLOCK_IDS_KEY, torch.int64, 1, fill_value=-1
        ),
    )
    cache.feedback_specs = ()
    cache.feedback_future_map = None
    cache.native_future_map = SimpleNamespace(
        output_tokens_buf=torch.tensor([0, 101, 102], dtype=torch.int64)
    )
    cache.model = model
    cache.run_device = torch.device("cpu")
    batch = SimpleNamespace(
        reqs=reqs,
        input_ids=None,
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([9, 12]),
        forward_mode=SimpleNamespace(
            is_decode=lambda: True,
            is_extend=lambda: False,
            is_mixed=lambda: False,
        ),
    )

    cache.prepare_request_cache_inputs(batch)
    restored = cache.resolve_request_cache_futures(batch)

    # Scheduler overlap owns relay storage only. The original native numerical
    # owner invokes model hooks on the compute thread before forward.
    assert model.generation_steps == []
    from omni_flow.compute_flow.llm.backends.tests.native_request_batch_fixture import NativeBatchFixture
    with NativeBatchFixture() as fixture:
        native_requests = [fixture.admit(dict(prefill_len=length, prefix_len=0,
            max_new_tokens=8, input_start_len=0)) for length in (6, 8)]
        fixture.require_ready(native_requests)
        fixture.forward(native_requests, [(8, 1), (11, 1)], restored,
                        decode=model.fill_input_buffer_decode)
        for request in native_requests:
            fixture.finish(request)

    assert restored[FORWARD_POSITIONS_KEY].tolist() == [
        [8, 8, 8],
        [11, 11, 11],
    ]
    assert restored[ATTENTION_BLOCK_IDS_KEY].tolist() == [[-1], [-1]]
    assert model.generation_steps == [3, 4]
    assert batch.request_cache_input is restored


def test_derived_field_does_not_read_req_owned_sample_view():
    sampled = torch.tensor([[7, 8, 9]], dtype=torch.long)
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (
        FeedbackTensorSpec(
            FORWARD_POSITIONS_KEY, torch.long, 3, fill_value=-1
        ),
    )
    cache.feedback_specs = ()
    cache.feedback_future_map = None
    cache.native_future_map = SimpleNamespace(
        output_tokens_buf=torch.tensor([0, 7], dtype=torch.int64)
    )
    cache.model = SimpleNamespace()
    cache.run_device = torch.device("cpu")
    req = SimpleNamespace(legacy_sample_view={FORWARD_POSITIONS_KEY: sampled})
    batch = SimpleNamespace(
        reqs=[req],
        input_ids=None,
        req_pool_indices=torch.tensor([1], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([1]),
        forward_mode=SimpleNamespace(
            is_decode=lambda: True,
            is_extend=lambda: False,
            is_mixed=lambda: False,
        ),
    )

    cache.prepare_request_cache_inputs(batch)
    restored = cache.resolve_request_cache_futures(batch)

    assert restored[FORWARD_POSITIONS_KEY].tolist() == [[-1, -1, -1]]
