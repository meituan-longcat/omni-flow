from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.request_cache import FeedbackTensorSpec, RequestCache
from omni_flow.compute_flow.preprocess.preprocess import JoinModalitySegment
from omni_flow.data_flow.memory_manager_client import MemoryManagerClient
from omni_flow.examples.qwen3_vl.role_impl.sglang_backend import (
    Qwen3VLSglangBackend,
)
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
)
from omni_flow.examples.qwen3_vl.role_impl.modeling.qwen3_vl import (
    MROPE_DECODE_BASE_KEY,
    MROPE_POSITIONS_KEY,
    OmniQwen3VLSplitForConditionalGeneration,
)


class _Mode:
    def __init__(self, *, decode: bool):
        self._decode = decode

    def is_decode(self):
        return self._decode


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, CaptureHiddenMode.LAST),
        (CaptureHiddenMode.NULL, CaptureHiddenMode.LAST),
        (CaptureHiddenMode.LAST, CaptureHiddenMode.LAST),
        (CaptureHiddenMode.FULL, CaptureHiddenMode.FULL),
    ],
)
def test_qwen_forward_never_downgrades_full_hidden_state_capture(
    requested, expected
):
    assert (
        OmniQwen3VLSplitForConditionalGeneration._capture_mode_for_forward(
            requested
        )
        == expected
    )


def test_mixed_visual_facets_keep_every_deepstack_in_prompt_order():
    backend = object.__new__(Qwen3VLSglangBackend)
    image_deepstack = torch.full((2, 12), 1.0)
    video_deepstack = torch.full((3, 12), 2.0)

    def segment(*, offset, embedding, deepstack, group_index):
        group = {DEEPSTACK_EMBEDS_KEY: deepstack}
        return JoinModalitySegment(
            source_offset=offset,
            source_length=int(embedding.shape[0]),
            pad_token_id_or_ids=0,
            hash_id_or_ids=0,
            embedding=embedding,
            group_index=group_index,
            item_index=0,
            item_count=1,
            item_embedding_lengths=(int(embedding.shape[0]),),
            group=group,
        )

    values = backend._join_segment_companions(
        [
            segment(
                offset=2,
                embedding=torch.zeros(2, 4),
                deepstack=image_deepstack,
                group_index=1,
            ),
            segment(
                offset=10,
                embedding=torch.zeros(3, 4),
                deepstack=video_deepstack,
                group_index=0,
            ),
        ],
        field=DEEPSTACK_EMBEDS_KEY,
    )
    assert len(values) == 2
    torch.testing.assert_close(values[0], image_deepstack)
    torch.testing.assert_close(values[1], video_deepstack)


class _JoinMemoryManager:
    """Small shared-buffer stand-in for join-time mRoPE tests."""

    def __init__(self, *, fail_create=False, previous_mrope=None):
        self.buffer = torch.empty(32768, dtype=torch.int64)
        self.fail_create = fail_create
        self.previous_mrope = previous_mrope
        self.allocations = []
        self.match_calls = []

    def create_output(self, name, **kwargs):
        if self.fail_create:
            raise RuntimeError("synthetic allocation failure")
        assert name == MROPE_POSITIONS_KEY
        assert kwargs["dtype"] == torch.int64
        assert kwargs["device"] == "cpu"
        shape = tuple(kwargs["shape"])
        count = 1
        for dim in shape:
            count *= dim
        tensor = self.buffer[:count].view(shape)
        self.allocations.append((name, kwargs, tensor))
        return tensor

    def match_session_prefix(
        self, name, session_id, _unused, *, truncate_len=None,
    ):
        self.match_calls.append((name, session_id, truncate_len))
        return {"total_len": 0 if self.previous_mrope is None else 7}

    def get_global_params(self, name, **kwargs):
        assert name == "history_info"
        kwargs["tensor_buffer"][MROPE_POSITIONS_KEY].copy_(
            self.previous_mrope
        )


def _join_backend(memory_manager, *, has_history=False):
    backend = object.__new__(Qwen3VLSglangBackend)
    backend.memory_manager = memory_manager
    backend.all_cache_info = ()
    backend._has_history_info = has_history
    backend.model_config = {
        "image_token_id": 10,
        "video_token_id": 11,
        "vision_start_token_id": 12,
        "vision_config": {"spatial_merge_size": 2},
    }
    return backend


def _assert_pool_backed(memory_manager, tensor):
    client = object.__new__(MemoryManagerClient)
    client.local_mem_pool_dict = {"cpu": memory_manager.buffer}
    allocation = client.wrap_output_for_return(
        {MROPE_POSITIONS_KEY: tensor}
    )[MROPE_POSITIONS_KEY][0]
    assert allocation.tensor_name == "cpu"
    assert allocation.value is None


def test_join_text_mrope_is_written_directly_to_shared_pool():
    memory_manager = _JoinMemoryManager()
    backend = _join_backend(memory_manager)

    result = backend._build_join_aux_inputs(
        input_params={},
        final_ids=[101, 102, 103, 104],
        final_ranges=[],
        req_id="request",
        session_id="session",
    )

    packed = result[MROPE_POSITIONS_KEY]
    assert packed is memory_manager.allocations[0][2]
    assert packed.dtype == torch.int64
    assert tuple(packed.shape) == (4, 3)
    assert packed.tolist() == [
        [0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]
    ]
    _assert_pool_backed(memory_manager, packed)


def test_join_image_mrope_preserves_packed_axes_in_shared_pool(monkeypatch):
    from sglang.srt.layers.rotary_embedding import MRotaryEmbedding

    def fake_get_rope_index(**kwargs):
        assert kwargs["image_grid_thw"].tolist() == [[1, 2, 2]]
        positions = torch.tensor(
            [[[1, 4]], [[2, 5]], [[3, 6]]], dtype=torch.int64
        )
        return positions, torch.tensor([0])

    monkeypatch.setattr(
        MRotaryEmbedding,
        "get_rope_index",
        staticmethod(fake_get_rope_index),
    )
    memory_manager = _JoinMemoryManager()
    backend = _join_backend(memory_manager)

    result = backend._build_join_aux_inputs(
        input_params={
            IMAGE_GRID_THW_KEY: torch.tensor([[1, 2, 2]], dtype=torch.int32),
        },
        final_ids=[10, 10],
        final_ranges=[],
        req_id="image-request",
        session_id="image-session",
    )

    packed = result[MROPE_POSITIONS_KEY]
    assert packed.tolist() == [[1, 2, 3], [4, 5, 6]]
    assert packed.dtype == torch.int64
    assert tuple(packed.shape) == (2, 3)
    _assert_pool_backed(memory_manager, packed)


def test_join_history_shift_updates_the_shared_mrope_tensor():
    previous = torch.tensor([[7, 11, 9]], dtype=torch.int64)
    memory_manager = _JoinMemoryManager(previous_mrope=previous)
    backend = _join_backend(memory_manager, has_history=True)

    result = backend._build_join_aux_inputs(
        input_params={"request_step": torch.tensor(5)},
        final_ids=[101, 102, 103],
        final_ranges=[],
        req_id="history-request",
        session_id="history-session",
    )

    packed = result[MROPE_POSITIONS_KEY]
    assert packed.tolist() == [[12, 12, 12], [13, 13, 13], [14, 14, 14]]
    assert memory_manager.match_calls == [
        ("history_info", "history-session", 5)
    ]
    _assert_pool_backed(memory_manager, packed)


def test_join_mrope_falls_back_to_regular_tensor_when_pool_allocation_fails():
    memory_manager = _JoinMemoryManager(fail_create=True)
    backend = _join_backend(memory_manager)

    result = backend._build_join_aux_inputs(
        input_params={},
        final_ids=[101, 102],
        final_ranges=[],
        req_id="fallback-request",
        session_id="fallback-session",
    )

    packed = result[MROPE_POSITIONS_KEY]
    assert packed.tolist() == [[0, 0, 0], [1, 1, 1]]
    assert packed.dtype == torch.int64
    assert tuple(packed.shape) == (2, 3)


def test_join_mrope_falls_back_when_memory_manager_has_no_create_output():
    backend = _join_backend(SimpleNamespace())

    result = backend._build_join_aux_inputs(
        input_params={},
        final_ids=[101, 102],
        final_ranges=[],
        req_id="legacy-request",
        session_id="legacy-session",
    )

    packed = result[MROPE_POSITIONS_KEY]
    assert packed.tolist() == [[0, 0, 0], [1, 1, 1]]
    assert packed.dtype == torch.int64
    assert tuple(packed.shape) == (2, 3)


def test_decode_sample_reads_live_request_cache_mrope_and_ignores_padding():
    packed = torch.tensor(
        [[32, 32, 32], [40, 40, 40], [0, 0, 0], [0, 0, 0]],
        dtype=torch.int64,
    )
    batch = SimpleNamespace(
        request_cache_input={MROPE_POSITIONS_KEY: packed},
        forward_mode=_Mode(decode=True),
        batch_size=2,
    )

    current = OmniQwen3VLSplitForConditionalGeneration._mrope_input_for_sample(batch)
    advanced = OmniQwen3VLSplitForConditionalGeneration._positions_for_sample(
        batch, current
    )

    assert current is packed
    assert advanced.tolist() == [[33, 33, 33], [41, 41, 41]]


def test_decode_sample_fails_when_request_cache_mrope_is_missing():
    batch = SimpleNamespace(request_cache_input={})

    with pytest.raises(RuntimeError, match="request_cache_input"):
        OmniQwen3VLSplitForConditionalGeneration._mrope_input_for_sample(batch)


def test_prefill_sample_selects_each_request_last_position():
    packed = torch.tensor(
        [
            [0, 0, 0],
            [3, 4, 5],
            [8, 8, 8],
            [10, 11, 12],
            [13, 14, 15],
        ],
        dtype=torch.int64,
    )
    batch = SimpleNamespace(
        forward_mode=_Mode(decode=False),
        extend_start_loc=torch.tensor([0, 2]),
        extend_seq_lens=torch.tensor([2, 3]),
    )

    advanced = OmniQwen3VLSplitForConditionalGeneration._positions_for_sample(
        batch, packed
    )

    assert advanced.tolist() == [[4, 5, 6], [14, 15, 16]]


def test_decode_mrope_is_rebuilt_from_prefill_tail_and_absolute_offset():
    decode_base = torch.tensor([82, 82, 82], dtype=torch.int64)

    rebuilt = OmniQwen3VLSplitForConditionalGeneration._decode_mrope_positions(
        decode_base,
        generated_offset=5,
        length=3,
        device=torch.device("cpu"),
    )

    assert rebuilt.tolist() == [
        [87, 87, 87],
        [88, 88, 88],
        [89, 89, 89],
    ]


def test_decode_hook_overwrites_every_active_qwen_vl_field():
    model = object.__new__(OmniQwen3VLSplitForConditionalGeneration)
    req = SimpleNamespace(input_extra_infos={"omni_flow": {
        "prefill_len": 10,
        MROPE_DECODE_BASE_KEY: [20, 30, 40],
    }})
    buffers = {
        "history_input_embs": torch.full((4, 5), 9.0),
        DEEPSTACK_EMBEDS_KEY: torch.full((4, 12), 7.0),
        MULTIMODAL_FILL_MASK_KEY: torch.ones((4, 1), dtype=torch.bool),
        MROPE_POSITIONS_KEY: torch.full((4, 3), -1, dtype=torch.int64),
    }

    model.fill_input_buffer_decode(
        buffers=buffers, req=req, decode_offset=3, history_offset=13,
        buffer_offset=1, length=2,
    )

    assert torch.count_nonzero(buffers["history_input_embs"][1:3]) == 0
    assert torch.count_nonzero(buffers[DEEPSTACK_EMBEDS_KEY][1:3]) == 0
    assert buffers[MULTIMODAL_FILL_MASK_KEY].all()
    assert buffers[MROPE_POSITIONS_KEY][1:3].tolist() == [
        [23, 33, 43], [24, 34, 44]
    ]
    assert torch.count_nonzero(buffers["history_input_embs"][[0, 3]]) > 0
    assert buffers[MULTIMODAL_FILL_MASK_KEY][[0, 3]].all()



def test_overlap_restore_rebuilds_mrope_instead_of_using_stale_sample_state():
    stale = torch.tensor([[1, 1, 1]], dtype=torch.int64)
    stale_deepstack = torch.full((1, 12), 7.0)
    req = SimpleNamespace(
        input_extra_infos={
            "omni_flow": {
                "prefill_len": 2770,
                MROPE_DECODE_BASE_KEY: [82, 82, 82],
                "output_tensors": {MROPE_POSITIONS_KEY: stale.clone()},
            }
        },
        legacy_sample_view={
            MROPE_POSITIONS_KEY: stale,
            DEEPSTACK_EMBEDS_KEY: stale_deepstack,
        },
    )
    model = object.__new__(OmniQwen3VLSplitForConditionalGeneration)
    cache = RequestCache.__new__(RequestCache)
    cache.input_tensor_specs = (
        FeedbackTensorSpec(MROPE_POSITIONS_KEY, torch.int64, 3),
        FeedbackTensorSpec(DEEPSTACK_EMBEDS_KEY, torch.float32, 12),
        FeedbackTensorSpec(
            MULTIMODAL_FILL_MASK_KEY, torch.bool, 1, fill_value=False
        ),
    )
    cache.feedback_specs = ()
    cache.feedback_future_map = None
    cache.native_future_map = SimpleNamespace(
        token_ids_buf=torch.tensor([0, 123], dtype=torch.int64)
    )
    cache.model = model
    cache.run_device = torch.device("cpu")
    batch = SimpleNamespace(
        reqs=[req],
        input_ids=torch.tensor([-1]),
        seq_lens_cpu=torch.tensor([2776]),
        forward_mode=SimpleNamespace(
            is_decode=lambda: True,
            is_extend=lambda: False,
            is_mixed=lambda: False,
        ),
    )

    cache.prepare_request_cache_inputs(batch)
    restored = cache.resolve_request_cache_futures(batch)

    assert restored[MROPE_POSITIONS_KEY].tolist() == [[87, 87, 87]]
    assert torch.count_nonzero(restored[DEEPSTACK_EMBEDS_KEY]) == 0
    assert restored[MULTIMODAL_FILL_MASK_KEY].dtype == torch.bool
    assert not restored[MULTIMODAL_FILL_MASK_KEY].any()
    assert batch.request_cache_input is restored


def test_chunked_prefill_copies_the_matching_packed_mrope_slice():
    packed = torch.arange(4100, dtype=torch.int64).view(-1, 1).expand(-1, 3)
    destination = torch.full((4, 3), -1, dtype=torch.int64)
    cache = SimpleNamespace(
        input_cache_init_info_list=[SimpleNamespace(name=MROPE_POSITIONS_KEY)],
        _direct_input_slice=RequestCache._direct_input_slice,
    )

    RequestCache._copy_request_inputs(
        cache,
        omni_flow_info={
            "request_cache_input_tensors": {MROPE_POSITIONS_KEY: packed}
        },
        session_id="session",
        rid="request",
        to_tensor_dict={MROPE_POSITIONS_KEY: destination},
        from_offset=4094,
        to_offset=1,
        length=3,
    )

    assert destination.tolist() == [
        [-1, -1, -1],
        [4094, 4094, 4094],
        [4095, 4095, 4095],
        [4096, 4096, 4096],
    ]


def test_qwen_join_keeps_dense_embedding_edge_for_text_only_requests():
    assert Qwen3VLSglangBackend._always_dense_join_emb is True
