from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

from omni_flow.compute_flow.llm.modeling_base import MULTIMODAL_FILL_MASK_KEY
from omni_flow.compute_flow.llm.request_tensors import (FeedbackTensorSpec)
from omni_flow.compute_flow.llm.backends.sglang.request_cache import (RequestCache)
from omni_flow.examples.qwen3_vl.role_impl.sglang_backend import (
    Qwen3VLSglangBackend,
)
from omni_flow.examples.qwen3_vl.role_impl.vision_encoder import (
    DEEPSTACK_EMBEDS_KEY,
    IMAGE_GRID_THW_KEY,
    VIDEO_GRID_THW_KEY,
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


def _native_join(tmp_path, **kwargs):
    from .native_join_fixture import native_join
    return native_join(tmp_path, **kwargs)


def _rows(value):
    if isinstance(value, torch.Tensor):
        return value
    assert value["segments"], value
    return torch.cat([segment["tensor"] for segment in value["segments"]])


def test_mixed_visual_facets_keep_every_deepstack_in_prompt_order(tmp_path):
    from .native_join_fixture import tensor
    def facet(offset, length, token, fill):
        return dict(modality_offset=offset, modality_source_length=1, pad_token_id=token, hash_id=offset,
                    modality_emb=tensor(torch.zeros(length, 4), "torch.float32"),
                    **{DEEPSTACK_EMBEDS_KEY: tensor(torch.full((length, 12), fill), "torch.float32"),
                       (IMAGE_GRID_THW_KEY if token == 10 else VIDEO_GRID_THW_KEY): [[1, 2, length * 2]]})
    with _native_join(tmp_path) as join:
        join.open([facet(5, 3, 11, 2.), facet(2, 2, 10, 1.),
                   dict(full_text_ids=[101, 12, 10, 102, 12, 11, 103], max_new_tokens=1)])
        join.receive()
        with join.field(DEEPSTACK_EMBEDS_KEY) as value:
            assert [segment["offset"] for segment in value["segments"]] == [2, 6]
            assert [segment["tensor"].shape[0] for segment in value["segments"]] == [2, 3]
            torch.testing.assert_close(_rows(value), torch.cat([torch.ones(2, 12), torch.full((3, 12), 2.)]))


def test_join_text_mrope_is_written_to_native_shared_pool(tmp_path):
    with _native_join(tmp_path) as join:
        join.open(dict(full_text_ids=[101, 102, 103, 104], max_new_tokens=1))
        flow = join.receive()
        descriptor = flow["native_input_views"][MROPE_POSITIONS_KEY]["segments"][0]["tensor"]
        assert "__native_consumers__" in descriptor
        with join.field(MROPE_POSITIONS_KEY) as value:
            packed = _rows(value)
            assert packed.dtype == torch.int64
            assert tuple(packed.shape) == (4, 3)
            assert packed.tolist() == [[i] * 3 for i in range(4)]
            assert value["segments"][0]["tensor"].untyped_storage().data_ptr() != 0
            del packed


def test_join_image_mrope_preserves_native_packed_axes(tmp_path):
    with _native_join(tmp_path) as join:
        join.open(dict(full_text_ids=[12, 10, 10, 10, 10], image_grid_thw=[[1, 4, 4]], max_new_tokens=1))
        join.receive()
        with join.field(MROPE_POSITIONS_KEY) as value:
            packed = _rows(value)
            assert packed.dtype == torch.int64
            assert tuple(packed.shape) == (5, 3)
            assert packed.tolist() == [[0, 0, 0], [1, 1, 1], [1, 1, 2], [1, 2, 1], [1, 2, 2]]
            del packed


def test_join_requires_registered_native_pool_instead_of_inline_allocation(tmp_path):
    with _native_join(tmp_path, devices={}) as join:
        join.open(dict(full_text_ids=[101, 102], max_new_tokens=1))
        result = join.join()
        assert result["error"] is not None
        assert "device has no registered resource pools" in result["error"], result
        assert join.incoming.poll(0) == 0


def test_join_native_contract_computes_positions_for_preassembled_text_ids(tmp_path):
    # Preassembled text-only input_ids without explicit position rows run the
    # native prompt hook and materialize default 1D mrope positions.
    with _native_join(tmp_path) as join:
        join.open(dict(input_ids=[101, 102], max_new_tokens=1))
        join.receive()
        with join.field(MROPE_POSITIONS_KEY) as value:
            assert _rows(value).tolist() == [[0, 0, 0], [1, 1, 1]]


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
        "input_embs": torch.full((4, 5), 9.0),
        DEEPSTACK_EMBEDS_KEY: torch.full((4, 12), 7.0),
        MULTIMODAL_FILL_MASK_KEY: torch.ones((4, 1), dtype=torch.bool),
        MROPE_POSITIONS_KEY: torch.full((4, 3), -1, dtype=torch.int64),
    }

    model.fill_input_buffer_decode(
        buffers=buffers, req=req, decode_offset=3, history_offset=13,
        buffer_offset=1, length=2,
    )

    assert torch.count_nonzero(buffers["input_embs"][1:3]) == 0
    assert torch.count_nonzero(buffers[DEEPSTACK_EMBEDS_KEY][1:3]) == 0
    assert buffers[MULTIMODAL_FILL_MASK_KEY].all()
    assert buffers[MROPE_POSITIONS_KEY][1:3].tolist() == [
        [23, 33, 43], [24, 34, 44]
    ]
    assert torch.count_nonzero(buffers["input_embs"][[0, 3]]) > 0
    assert buffers[MULTIMODAL_FILL_MASK_KEY][[0, 3]].all()


@pytest.mark.parametrize("length", [1, 3])
def test_decode_base_cache_is_request_local_and_invalidates_changed_metadata(length):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    model = object.__new__(OmniQwen3VLSplitForConditionalGeneration)
    req = Req("qwen-vl-cache-contract", "", [1] * 10,
              SamplingParams(max_new_tokens=8), input_extra_infos={"omni_flow": {
                  "prefill_len": 10, MROPE_DECODE_BASE_KEY: [20, 30, 40],
              }})
    destination = torch.full((5, 3), -1, dtype=torch.int64)
    def fill(request, offset):
        model.fill_input_buffer_decode(
            buffers={MROPE_POSITIONS_KEY: destination}, req=request,
            decode_offset=offset, history_offset=10 + offset,
            buffer_offset=1, length=length,
        )
    fill(req, 0)
    base = req._omni_qwen3_vl_device_mrope_base[1]
    fill(req, 4)
    assert req._omni_qwen3_vl_device_mrope_base[1] is base
    assert base.tolist() == [20, 30, 40]  # never advanced in place
    assert destination[1:1 + length].tolist() == [
        [24 + i, 34 + i, 44 + i] for i in range(length)
    ]
    assert destination[0].tolist() == [-1, -1, -1]
    assert destination[-1].tolist() == [-1, -1, -1]
    other = SimpleNamespace(input_extra_infos={"omni_flow": {
        "prefill_len": 10, MROPE_DECODE_BASE_KEY: [100, 200, 300],
    }})
    fill(other, 2)
    assert destination[1].tolist() == [102, 202, 302]
    fill(req, 5)
    assert destination[1].tolist() == [25, 35, 45]
    req.input_extra_infos["omni_flow"][MROPE_DECODE_BASE_KEY] = [1, 2, 3]
    fill(req, 2)
    assert req._omni_qwen3_vl_device_mrope_base[1] is not base
    assert destination[1].tolist() == [3, 4, 5]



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
        output_tokens_buf=torch.tensor([0, 123], dtype=torch.int64)
    )
    cache.model = model
    cache.run_device = torch.device("cpu")
    batch = SimpleNamespace(
        reqs=[req],
        input_ids=None,
        req_pool_indices=torch.tensor([1]),
        seq_lens_cpu=torch.tensor([2776]),
        forward_mode=SimpleNamespace(
            is_decode=lambda: True,
            is_extend=lambda: False,
            is_mixed=lambda: False,
        ),
    )

    cache.prepare_request_cache_inputs(batch)
    restored = cache.resolve_request_cache_futures(batch)
    model.fill_input_buffer_decode(
        buffers=restored,
        req=req,
        decode_offset=0,
        history_offset=int(batch.seq_lens_cpu[0].item()) - 1,
        buffer_offset=0,
        length=1,
    )

    assert restored[MROPE_POSITIONS_KEY].tolist() == [[87, 87, 87]]
    assert torch.count_nonzero(restored[DEEPSTACK_EMBEDS_KEY]) == 0
    assert restored[MULTIMODAL_FILL_MASK_KEY].dtype == torch.bool
    assert not restored[MULTIMODAL_FILL_MASK_KEY].any()
    assert batch.request_cache_input is restored


def test_qwen_join_keeps_dense_embedding_edge_for_text_only_requests():
    assert Qwen3VLSglangBackend._always_dense_join_emb is True


def test_native_join_waits_for_shared_pool_capacity(tmp_path):
    from .native_join_fixture import query
    with _native_join(tmp_path, output_slots=1) as join:
        blocker = query(join.client, "begin_request", name="capacity-blocker", session="capacity-blocker")
        handles = query(join.resources, "create_outputs", request=blocker,
                        names=["occupied"], specs_json='[{"shape":[8,1],"dtype":"i64"}]',
                        device_name="cpu", participants=1)
        join.open(dict(full_text_ids=[101, 102], max_new_tokens=1))
        join.wait_capacity()
        handles.clear()
        query(join.resources, "release_tmp", request=blocker, streams_json="{}")
        query(join.client, "end_request_named", name="capacity-blocker", session="capacity-blocker")
        join.receive()
        with join.field(MROPE_POSITIONS_KEY) as value:
            assert _rows(value).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_native_join_cancellation_does_not_fall_back_to_inline_rows(tmp_path):
    from .native_join_fixture import query
    import json
    with _native_join(tmp_path, output_slots=1) as join:
        blocker = query(join.client, "begin_request", name="capacity-blocker", session="capacity-blocker")
        handles = query(join.resources, "create_outputs", request=blocker,
                        names=["occupied"], specs_json='[{"shape":[8,1],"dtype":"i64"}]',
                        device_name="cpu", participants=1)
        join.open(dict(full_text_ids=[101, 102], max_new_tokens=1))
        join.wait_capacity()
        join.cancel()
        result = join.join()
        assert result["error"] is not None, result
        assert join.incoming.poll(0) == 0
        handles.clear()
        query(join.resources, "release_tmp", request=blocker, streams_json="{}")
        query(join.client, "end_request_named", name="capacity-blocker", session="capacity-blocker")
        assert json.loads(query(join.client, "call_json", request='{"method":"health"}'))["tmp_used_bytes"] == 0


def test_native_zero_facet_retains_explicit_sparse_embedding_layout(tmp_path):
    from omni_flow.compute_flow.llm.llm_backend import LlmBackend
    fields = [dict(name="input_embs", dtype="f32", post_shape=[4])]
    with _native_join(tmp_path, backend=object.__new__(LlmBackend),
                      direct_fields=fields, with_history=False) as join:
        join.open(dict(full_text_ids=[101, 102, 103], modality_count=0, max_new_tokens=0))
        flow = join.receive()
        assert "native_input_views" in flow, flow
        assert flow["native_input_views"]["input_embs"] == dict(rows=3, dtype="f32", post_shape=[4], segments=[])
