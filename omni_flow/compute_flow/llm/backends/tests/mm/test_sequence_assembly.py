import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.llm.sequence_assembly import PreprocessMixin
from omni_flow.data_flow.client.protocol.sequence import PreparedSequence, sequence_io
from omni_flow.control_flow.sdk.role import RequestMeta
from omni_flow.data_flow.client.errors import NativeMetadata
from omni_flow.data_flow.client.protocol.sequence_schema import (
    SequenceFieldSpec,
    SequenceSchemaError,
    PersistedSequenceSchema,
)


class _MM:
    get_real_tensor = staticmethod(lambda value: value)
    wrap_output_for_return = staticmethod(lambda value: value)

    @classmethod
    def create_outputs(cls, outputs):
        return [cls.create_output(item["param_name"], **{
            key: value for key, value in item.items() if key != "param_name"
        }) for item in outputs]

    @staticmethod
    async def get_real_tensor_async(value):
        return value

    @staticmethod
    async def wrap_output_for_return_async(value):
        return value

    @staticmethod
    def create_output(_name, **kwargs):
        return torch.empty(kwargs["shape"], dtype=kwargs["dtype"], device=kwargs["device"])

    @classmethod
    async def create_outputs_async(cls, outputs):
        return [cls.create_output(item["param_name"], **{
            key: value for key, value in item.items() if key != "param_name"
        }) for item in outputs]


from omni_flow.data_flow.tests.python.test_compute_api import Provider as NativeLifecycle


class _HistoryProvider(NativeLifecycle):
    def __init__(self, storage):
        super().__init__()
        self.storage = storage

    def prepare(self, request):
        result = self.storage.match_session_prefix_strict(
            "history_info", request.session_id, None, truncate_len=request.truncate_len,
        )
        if result["candidate_invalid_at"] >= 0 or (
            result["exists"] and result["matched_count"] * result["page_size"] < result["total_len"]
        ):
            raise NativeMetadata("history provider availability is incomplete")
        return PreparedSequence("lease", 1, result["total_len"],
                                history_hit_len=result["total_len"], exists=result["exists"],
                                metadata=self.storage.extra_metadata)


class _HistoryMM(_MM):
    page_size = 4

    def __init__(self):
        self.sequence_provider = _HistoryProvider(self)
        self.total_len = 0
        self.extra_metadata = {}
        self.appended_metadata = None

    def match_session_prefix_strict(
        self,
        _name,
        _session_id,
        _value,
        *,
        truncate_mismatch=False,
        truncate_len=None,
        check_candidate_groups=True,
    ):
        assert truncate_mismatch is False
        assert check_candidate_groups is True
        old_len = self.total_len
        if truncate_len is not None:
            self.total_len = min(self.total_len, int(truncate_len))
        page_count = (
            (self.total_len + self.page_size - 1) // self.page_size
            if self.total_len > 0 else 0
        )
        return {
            "exists": self.total_len > 0,
            "page_size": self.page_size if self.total_len > 0 else 0,
            "total_len": self.total_len,
            "matched_count": page_count,
            "matched_page_ids": list(range(page_count)),
            "session_page_count": page_count,
            "truncated": self.total_len != old_len,
            "candidate_invalid_at": -1,
        }

    def append_to_global_parameters(
        self, _name, _session_id, _req_id, update, *, start_idx, session_metadata=None,
    ):
        assert all(torch.is_tensor(value) for value in update.values())
        assert int(start_idx) == self.total_len
        self.total_len += int(next(iter(update.values())).shape[0])
        self.appended_metadata = session_metadata
        if session_metadata is not None:
            namespace, value = session_metadata
            self.extra_metadata[str(namespace)] = value

    def get_session_metadata(self, _session_id, start_len=0, end_len=-1):
        if self.total_len <= 0:
            return {
                "exists": False,
                "page_size": 0,
                "total_len": 0,
                "storage_page_ids": [],
                "extra_metadata": {},
            }
        resolved_end = (
            self.total_len
            if end_len in (-1, None)
            else min(int(end_len), self.total_len)
        )
        resolved_start = max(0, min(int(start_len), resolved_end))
        first_page = resolved_start // self.page_size
        end_page = (resolved_end + self.page_size - 1) // self.page_size
        return {
            "exists": True,
            "page_size": self.page_size,
            "total_len": self.total_len,
            "storage_page_ids": list(range(first_page, end_page)),
            "resolved_start_len": resolved_start,
            "resolved_end_len": resolved_end,
            "start_in_page": resolved_start % self.page_size,
            "end_in_page": resolved_end % self.page_size,
            "extra_metadata": dict(self.extra_metadata),
        }



class _Host(PreprocessMixin):
    def __init__(self, prompt_ids, image_data=None, video_data=None, step=-1):
        self.prompt_ids = prompt_ids
        self.image_data = image_data or []
        self.video_data = video_data or []
        self.step = step
        self.memory_manager = _MM()
        self._timeline = SimpleNamespace(mark=lambda *_: None)

    # Synchronous test functions enter the async-only business API explicitly.
    # These runners are test harnesses, never MM runtime compatibility paths.
    def _match_history_session(self, *args, **kwargs):
        import asyncio
        return asyncio.run(self._match_history_session_async(*args, **kwargs))

    def _assemble_generate_input(self, *args, **kwargs):
        import asyncio
        async def collect():
            return [frame async for frame in self._assemble_generate_input_async(*args, **kwargs)]
        return iter(asyncio.run(collect()))

    async def _parse_request(self, _input):
        params = {
            "max_new_tokens": 7,
            "sampling_params": {"max_new_tokens": 7, "temperature": 0.5},
            "input_extra_infos": {"foo": "bar"},
        }
        return (
            self.step,
            self.prompt_ids,
            self.image_data,
            self.video_data,
            [],
            params,
            {},
        )

    def _resolve_modality_token_ids(self):
        return {"image": {99}, "video": {98}, "audio": set()}


def _frames(host):
    meta = RequestMeta(session_id="s", gc_id="r", config_from_graph={"join_mode": True})
    return _collect_frames(host._parse_request_item(meta, {}))




def test_history_author_fails_fast_without_persisted_schema():
    host = _Host([10])
    with pytest.raises(RuntimeError, match="schema"):
        host._author_history_tensor("ids", torch.tensor([10]), 1,
                                    req_id="r", session_id="s", output_name="ids")


@pytest.mark.parametrize("source,target", [(torch.int64, torch.int32), (torch.float32, torch.bfloat16)])
def test_history_author_normalizes_transport_dtype(source, target):
    host = _Host([10])
    host._history_schema = PersistedSequenceSchema.from_specs((
        SequenceFieldSpec("values", target, (1,)),
    ))
    values = torch.tensor([10, 11], dtype=source)
    authored = host._author_history_tensor("values", values, 2,
                                           req_id="r", session_id="s", output_name="values")
    assert authored.dtype == target
    assert authored.tolist() == [10, 11]


def test_history_author_rejects_cross_category_conversion():
    host = _Host([10])
    host._history_schema = PersistedSequenceSchema.from_specs((
        SequenceFieldSpec("values", torch.float32, (1,)),
    ))
    with pytest.raises(SequenceSchemaError, match="cannot author"):
        host._author_history_tensor("values", torch.tensor([10]), 1,
                                    req_id="r", session_id="s", output_name="values")




def test_join_mode_emits_modality_then_full_control_frame():
    modality, full = _frames(_Host([10, 99, 99, 20], ["img"], step=3))
    assert modality["image"] == "img"
    assert modality["pad_token_id"] == 99
    assert modality["modality_offset"] == 1
    assert modality["modality_source_length"] == 2
    for key in ("full_text_ids", "max_new_tokens", "sampling_params", "input_extra_infos", "only_prefill"):
        assert key not in modality
    assert set(full) == {
        "full_text_ids", "modality_count", "image_count", "video_count",
        "audio_count",
        "request_step", "max_new_tokens", "sampling_params",
        "input_extra_infos",
    }
    assert full["full_text_ids"] == [10, 99, 99, 20]
    assert full["modality_count"] == 1
    assert full["image_count"] == 1
    assert full["video_count"] == 0
    assert full["audio_count"] == 0
    assert full["request_step"] == 3
    assert full["max_new_tokens"] == 7


def test_join_mode_pure_text_emits_only_full_frame():
    frames = _frames(_Host([10, 20]))
    assert len(frames) == 1
    assert frames[0]["modality_count"] == 0
    assert frames[0]["image_count"] == 0
    assert frames[0]["video_count"] == 0
    assert frames[0]["full_text_ids"] == [10, 20]


def test_join_input_preserves_groups_and_broadcasts_shared_scalars():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    first = torch.tensor([[1.0, 2.0]])
    second = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    grouped = [
        {
            "modality_emb": [first, second],
            "modality_offset": [0, 3],
            "modality_source_length": [2, 1],
            "pad_token_id": torch.tensor([99, 88]),
            "hash_id": 7,
        },
        {
            "full_text_ids": [99, 99, 10, 88],
            "modality_count": 2,
            "max_new_tokens": 0,
        },
    ]

    output = list(host._assemble_generate_input(meta, grouped))[0]

    assert "kv_prefix_len" not in output
    assert output["joined_input_ids"].tolist() == [99, 10, 88, 88]
    assert output["joined_modality_mask"].tolist() == [True, False, True, True]
    assert torch.equal(output["joined_emb"][[0, 2, 3]], torch.cat([first, second]))




def test_stateless_full_modality_join_reuses_published_embedding():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    embedding = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    output = list(host._assemble_generate_input(meta, {
        "modality_emb": embedding,
        "modality_offset": 0,
        "modality_source_length": 1,
        "pad_token_id": 10,
        "hash_id": 7,
        "full_text_ids": [10],
        "modality_count": 1,
        "max_new_tokens": 1,
    }))[0]

    assert output["joined_emb"].data_ptr() == embedding.data_ptr()
    assert output["joined_modality_mask"].tolist() == [True, True]


def test_join_input_orders_embeddings_by_prompt_offset_not_encoder_arrival():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    earlier = torch.tensor([[1.0, 2.0]])
    later = torch.tensor([[3.0, 4.0], [5.0, 6.0]])
    # Parallel encoder facets may arrive visual-first even when the reference
    # audio placeholder occurs first in the chat template.
    grouped = [
        {
            "image_emb": later,
            "modality_offset": 3,
            "modality_source_length": 1,
            "pad_token_id": 88,
            "hash_id": 8,
        },
        {
            "audio_emb": earlier,
            "modality_offset": 0,
            "modality_source_length": 2,
            "pad_token_id": 99,
            "hash_id": 7,
        },
        {
            "full_text_ids": [99, 99, 10, 88],
            "modality_count": 2,
            "max_new_tokens": 0,
        },
    ]

    output = list(host._assemble_generate_input(meta, grouped))[0]

    assert output["joined_input_ids"].tolist() == [99, 10, 88, 88]
    assert output["joined_modality_mask"].tolist() == [True, False, True, True]
    torch.testing.assert_close(output["joined_emb"][0], earlier[0])
    torch.testing.assert_close(output["joined_emb"][2:4], later)


def test_join_input_accepts_sequence_aligned_encoder_ids_and_hashes():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    dense = torch.tensor([
        [0.0, 0.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [0.0, 0.0],
    ])
    encoder_ids = torch.tensor([140, 142, 142, 141])
    encoder_hashes = torch.tensor([140, 901, 902, 141])
    grouped = [
        {
            "image_emb": [dense],
            "modality_offset": [1],
            "modality_source_length": [3],
            # LongCat maps its encoder-aligned vectors onto these legacy join
            # field names. They are per token, not per modality item.
            "pad_token_id": encoder_ids,
            "hash_id": encoder_hashes,
        },
        {
            "full_text_ids": [[10, 140, 142, 141, 20]],
            "modality_count": [1],
            "max_new_tokens": [0],
        },
    ]

    output = list(host._assemble_generate_input(meta, grouped))[0]

    assert output["joined_input_ids"].tolist() == [10, 140, 142, 142, 141, 20]
    assert output["joined_hash_ids"].tolist() == [10, 140, 901, 902, 141, 20]
    torch.testing.assert_close(output["joined_emb"][1:5], dense)


def test_join_input_accepts_transported_flat_sequence_ids_and_hashes():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    dense = torch.tensor([
        [0.0, 0.0],
        [1.0, 2.0],
        [3.0, 4.0],
        [0.0, 0.0],
    ])
    grouped = [
        {
            "image_emb": [dense],
            "modality_offset": [1],
            "modality_source_length": [3],
            # CPU tensors cross the control-flow boundary as flat lists.
            "pad_token_id": [140, 142, 142, 141],
            "hash_id": [140, 901, 902, 141],
        },
        {
            "full_text_ids": [[10, 140, 142, 141, 20]],
            "modality_count": [1],
            "max_new_tokens": [0],
        },
    ]

    output = list(host._assemble_generate_input(meta, grouped))[0]

    assert output["joined_input_ids"].tolist() == [10, 140, 142, 142, 141, 20]
    assert output["joined_hash_ids"].tolist() == [10, 140, 901, 902, 141, 20]
    torch.testing.assert_close(output["joined_emb"][1:5], dense)


def test_join_input_does_not_treat_single_row_scalar_as_aligned():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    grouped = [
        {
            "image_emb": [torch.ones(1, 2)],
            "modality_offset": [0],
            "modality_source_length": [2],
            "pad_token_id": [99],
            "hash_id": [7],
        },
        {
            "full_text_ids": [[98, 99]],
            "modality_count": [1],
            "max_new_tokens": [0],
        },
    ]

    with pytest.raises(ValueError, match="source span contains token other"):
        list(host._assemble_generate_input(meta, grouped))


def test_join_mode_emits_image_and_video_counts_for_mixed_request():
    image, video, full = _frames(
        _Host(
            [10, 99, 20, 98, 98, 30],
            image_data=["img"],
            video_data=["vid"],
        )
    )

    assert image["image"] == "img"
    assert "video" not in image
    assert video["video"] == "vid"
    assert "image" not in video
    assert full["modality_count"] == 2
    assert full["image_count"] == 1
    assert full["video_count"] == 1

def test_join_input_derives_prefill_flags_from_max_new_tokens():
    host = _Host([10])
    meta = RequestMeta(session_id="s", gc_id="r")
    base = {"full_text_ids": [10], "modality_count": 0}
    no_decode = list(host._assemble_generate_input(meta, {**base, "max_new_tokens": [0]}))[0]
    decode = list(host._assemble_generate_input(meta, {**base, "max_new_tokens": torch.tensor(7)}))[0]
    assert no_decode["only_prefill"] is True
    assert "need_decode" not in no_decode
    assert "max_new_tokens" not in no_decode
    assert "sampling_params" not in no_decode
    assert "only_prefill" not in decode
    assert decode["need_decode"] is True
    assert torch.equal(decode["max_new_tokens"], torch.tensor(7))


def test_join_input_emits_model_specific_dense_aux_axis():
    class _AuxHost(_Host):
        def _build_join_aux_inputs(
            self, *, input_params, final_ids, final_ranges, join_segments,
            req_id, session_id,
        ):
            del input_params, join_segments, req_id, session_id
            dense = torch.zeros(len(final_ids), 2)
            for start, end in final_ranges:
                dense[start:end] = 7
            return {"model_aux": dense}

    host = _AuxHost([10, 99, 99, 20])
    meta = RequestMeta(session_id="s", gc_id="r")
    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 99, 99, 20],
        "modality_count": 1,
        "modality_offset": 1,
        "modality_source_length": 2,
        "pad_token_id": 99,
        "hash_id": 123,
        "image_emb": torch.ones(3, 4),
        "max_new_tokens": 1,
    }))[0]

    assert tuple(frame["model_aux"].shape) == (5, 2)
    assert torch.equal(frame["model_aux"][[0, 4]], torch.zeros(2, 2))
    assert torch.equal(frame["model_aux"][1:4], torch.full((3, 2), 7.0))


def test_join_input_applies_model_sequence_finalizer_before_publication():
    class _FinalizeHost(_Host):
        def _finalize_join_sequence(
            self, *, input_params, input_ids, hash_ids, modality_ranges,
            join_segments,
        ):
            del input_params, modality_ranges, join_segments
            return input_ids, list(input_ids)

    host = _FinalizeHost([10, 99, 20])
    frame = list(host._assemble_generate_input(RequestMeta(session_id="s", gc_id="r"), {
        "full_text_ids": [10, 99, 20],
        "modality_count": 1,
        "modality_offset": 1,
        "modality_source_length": 1,
        "pad_token_id": 99,
        "hash_id": 123,
        "image_emb": torch.ones(2, 4),
        "max_new_tokens": 1,
    }))[0]

    assert torch.equal(frame["joined_input_ids"], frame["joined_hash_ids"])


def test_join_input_rejects_sequence_finalizer_length_change():
    class _BadFinalizeHost(_Host):
        def _finalize_join_sequence(
            self, *, input_params, input_ids, hash_ids, modality_ranges,
            join_segments,
        ):
            del input_params, modality_ranges, join_segments
            return input_ids[:-1], hash_ids

    host = _BadFinalizeHost([10])
    with pytest.raises(ValueError, match="must preserve sequence length"):
        list(host._assemble_generate_input(RequestMeta(session_id="s", gc_id="r"), {
            "full_text_ids": [10],
            "modality_count": 0,
            "max_new_tokens": 1,
        }))




def test_join_input_accepts_generic_visual_encoder_output_name():
    host = _Host([10, 99, 99, 20])
    meta = RequestMeta(session_id="s", gc_id="r")
    visual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 99, 99, 20],
        "modality_count": 1,
        "modality_offset": 1,
        "modality_source_length": 2,
        "pad_token_id": 99,
        "hash_id": 123,
        "visual_emb": visual,
        "max_new_tokens": 1,
    }))[0]

    assert frame["joined_input_ids"].tolist() == [10, 99, 99, 99, 20]
    torch.testing.assert_close(frame["joined_emb"][1:4], visual)


def test_join_input_splits_concatenated_conditioning_spans():
    host = _Host([10, 99, 20, 99, 99, 30])
    meta = RequestMeta(session_id="s", gc_id="r")
    conditioning = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    )
    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 99, 20, 99, 99, 30],
        "modality_count": 2,
        "modality_offset": [1, 3],
        "modality_source_length": [1, 2],
        "pad_token_id": [99, 99],
        "hash_id": [123, 456],
        "modality_emb": conditioning,
        "max_new_tokens": 1,
    }))[0]

    assert frame["joined_input_ids"].tolist() == [10, 99, 20, 99, 99, 30]
    assert frame["joined_modality_mask"].tolist() == [
        False, True, False, True, True, False,
    ]
    torch.testing.assert_close(frame["joined_emb"][1], conditioning[0])
    torch.testing.assert_close(frame["joined_emb"][3:5], conditioning[1:])


def test_join_input_can_stage_dense_zeros_for_text_only_overlay_model():
    host = _Host([10, 20])
    host._always_dense_join_emb = True
    host.input_embs_key = "input_embs"
    host.all_cache_info = [("input_embs", torch.float32, 3)]
    meta = RequestMeta(session_id="s", gc_id="r")

    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 20],
        "modality_count": 0,
        "max_new_tokens": 1,
    }))[0]

    assert frame["joined_emb"].shape == (2, 3)
    assert torch.count_nonzero(frame["joined_emb"]) == 0
    assert not frame["joined_modality_mask"].any()


def test_join_input_ignores_transported_empty_modality_tensors():
    host = _Host([10, 20])
    host._always_dense_join_emb = True
    host.input_embs_key = "input_embs"
    host.all_cache_info = [("input_embs", torch.float32, 3)]
    meta = RequestMeta(session_id="s", gc_id="r")

    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 20],
        "modality_count": torch.tensor(0),
        "modality_offset": [torch.empty(0, dtype=torch.int64)],
        "modality_source_length": [torch.empty(0, dtype=torch.int64)],
        "pad_token_id": [torch.empty(0, dtype=torch.int64)],
        "hash_id": [torch.empty(0, dtype=torch.int64)],
        "modality_emb": torch.empty(0, 3),
        "max_new_tokens": 1,
    }))[0]

    assert frame["joined_input_ids"].tolist() == [10, 20]
    assert frame["joined_emb"].shape == (2, 3)
    assert not frame["joined_modality_mask"].any()


def test_join_input_flattens_tensor_modality_metadata():
    host = _Host([10, 99, 20, 99, 99, 30])
    meta = RequestMeta(session_id="s", gc_id="r")
    conditioning = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    )

    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 99, 20, 99, 99, 30],
        "modality_count": torch.tensor(2),
        "modality_offset": [torch.tensor([1, 3])],
        "modality_source_length": [torch.tensor([1, 2])],
        "pad_token_id": [torch.tensor([99, 99])],
        "hash_id": [torch.tensor([123, 456])],
        "modality_emb": conditioning,
        "max_new_tokens": 1,
    }))[0]

    assert frame["joined_input_ids"].tolist() == [10, 99, 20, 99, 99, 30]
    torch.testing.assert_close(frame["joined_emb"][1], conditioning[0])
    torch.testing.assert_close(frame["joined_emb"][3:5], conditioning[1:])


def test_join_segments_recover_packed_companions_in_prompt_order():
    class _AuxHost(_Host):
        def _build_join_aux_inputs(
            self, *, input_params, final_ids, final_ranges, join_segments,
            req_id, session_id,
        ):
            del input_params, final_ids, final_ranges, req_id, session_id
            self.token_aux = self._join_segment_companions(
                join_segments, field="token_aux"
            )
            return {}

    template = [10, 10, 99, 99, 99, 10, 10, 10, 99, 99]
    template.extend([10] * 10)
    template.extend([98] * 4)
    host = _AuxHost(template)
    first = torch.full((2, 3), 1.0)
    second = torch.full((3, 3), 2.0)
    meta = RequestMeta(session_id="s", gc_id="r")
    list(
        host._assemble_generate_input(
            meta,
            [
            {
                "full_text_ids": template,
                "modality_count": 3,
                "max_new_tokens": 1,
                "visual_emb": torch.cat((first, second), dim=0),
                "modality_offset": torch.tensor([8, 2]),
                "modality_source_length": torch.tensor([2, 3]),
                "pad_token_id": [99, 99],
                "hash_id": [81, 21],
                "token_aux": torch.cat((first + 10, second + 10), dim=0),
            },
            {
                "audio_emb": torch.zeros(4, 3),
                "modality_offset": 20,
                "modality_source_length": 4,
                "pad_token_id": 98,
                "hash_id": 201,
            },
            ],
        )
    )

    values = host.token_aux
    assert [tuple(value.shape) for value in values] == [(3, 3), (2, 3)]
    torch.testing.assert_close(values[0], second + 10)
    torch.testing.assert_close(values[1], first + 10)


def test_join_segments_reject_ambiguous_companion_item_coverage():
    class _AuxHost(_Host):
        def _build_join_aux_inputs(
            self, *, input_params, final_ids, final_ranges, join_segments,
            req_id, session_id,
        ):
            del input_params, final_ids, final_ranges, req_id, session_id
            self._join_segment_companions(join_segments, field="token_aux")
            return {}

    host = _AuxHost([10, 99, 99, 10, 10, 99])
    with pytest.raises(ValueError, match="companion value/item count mismatch"):
        list(
            host._assemble_generate_input(
                RequestMeta(session_id="s", gc_id="r"),
                {
                    "full_text_ids": [10, 99, 99, 10, 10, 99],
                    "modality_count": 2,
                    "max_new_tokens": 1,
                    "visual_emb": [torch.zeros(2, 3), torch.zeros(1, 3)],
                    "modality_offset": [1, 5],
                    "modality_source_length": [2, 1],
                    "pad_token_id": [99, 99],
                    "hash_id": [11, 51],
                    "token_aux": [torch.zeros(2, 4)],
                },
            )
        )




@pytest.mark.parametrize("boundary", [None, 0, 1])
def test_join_preserves_explicit_kv_reuse_boundary(boundary):
    host = _Host([10, 11])
    result = list(host._assemble_generate_input(RequestMeta(session_id="s", gc_id="r"), {
        "full_text_ids": [10, 11], "modality_count": 0, "max_new_tokens": 1,
        "kv_prefix_len": boundary,
    }))[0]
    assert result["prefill_len"] == 2
    assert result.get("kv_prefix_len") == boundary

@pytest.mark.parametrize('hook', ['_prepare_input_impl', '_join_input_values'])
def test_async_assembly_preserves_async_inner_override_and_close(hook):
    import asyncio
    import threading
    events = []
    host = _Host([1])
    async def override(meta, inputs):
        events.append(('next', threading.get_ident()))
        try:
            yield {'custom': True}
        finally:
            events.append(('close', threading.get_ident()))
    setattr(host, hook, override)
    async def exercise():
        caller = threading.get_ident()
        iterator = host._assemble_generate_input_async(RequestMeta(session_id='s', gc_id='r'), {})
        try:
            assert await anext(iterator) == {'custom': True}
        finally:
            await iterator.aclose()
        assert events[0][1] == caller
    asyncio.run(exercise())
    assert [kind for kind, _ in events] == ['next', 'close']
    assert len({worker for _, worker in events}) == 1


def _collect_frames(iterator):
    import asyncio
    async def collect():
        return [frame async for frame in iterator]
    return asyncio.run(collect())


@pytest.mark.parametrize("export_aux", [False, True])
@pytest.mark.parametrize("export_contract", ["sequence_output_fields", "terminal_output_fields"])
def test_join_auxiliary_graph_exports_have_owned_buffers(export_aux, export_contract):
    created = []
    local = []
    class Manager(_MM):
        @staticmethod
        def create_output(name, **kwargs):
            result = _MM.create_output(name, **kwargs)
            created.append((name, result))
            return result
    class Host(_Host):
        def _build_join_aux_inputs(self, *, final_ids, **kwargs):
            value = torch.arange(len(final_ids) * 3).reshape(len(final_ids), 3)
            local.append(value)
            return {"auxiliary": value}
    host = Host([10, 20])
    host.memory_manager = Manager()
    meta = RequestMeta(session_id="s", gc_id="r", config_from_graph={
        export_contract: {"auxiliary": "axis"} if export_aux else {}})
    frame = list(host._assemble_generate_input(meta, {
        "full_text_ids": [10, 20], "modality_count": 0, "max_new_tokens": 0}))[0]
    torch.testing.assert_close(frame["auxiliary"], local[0])
    outputs = [value for name, value in created if name == "auxiliary"]
    if export_aux:
        assert len(outputs) == 1 and frame["auxiliary"] is outputs[0]
        assert frame["auxiliary"] is not local[0]
    else:
        assert not outputs and frame["auxiliary"] is local[0]


















def test_compute_engine_getter_reuses_native_tokenizer_across_callers():
    from concurrent.futures import ThreadPoolExecutor
    from omni_flow.compute_flow.entry.preprocess.tests.test_native_tokenizer import tokenizer
    from omni_flow.compute_flow.llm.sequence_assembly import PreprocessMixin

    source = tokenizer()
    role = object.__new__(PreprocessMixin)
    role.engine = SimpleNamespace(tokenizer_manager=SimpleNamespace(tokenizer=source))
    with ThreadPoolExecutor(max_workers=4) as pool:
        wrappers = list(pool.map(lambda _: role._get_tokenizer(), range(16)))
    wrapper = wrappers[0]
    try:
        assert all(value is wrapper for value in wrappers)
        assert wrapper.encode("hello world", add_special_tokens=False) == source.encode(
            "hello world", add_special_tokens=False)
        assert wrapper.convert_tokens_to_ids("user") == source.convert_tokens_to_ids("user")
    finally:
        wrapper.close()


@pytest.mark.parametrize("text_only", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sparse_join_preserves_encoder_views_and_logical_text_offsets(text_only, dtype):
    host = _Host([10, 99, 20])
    host.input_embs_key = "input_embs"
    host._always_dense_join_emb = True
    host.all_cache_info = [("input_embs", dtype, 3)]
    host.request_cache_config = {"request_cache_sparse_input_names": ["input_embs"]}
    encoder = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    inputs = {"full_text_ids": [10, 20] if text_only else [10, 99, 20],
              "modality_count": 0 if text_only else 1, "max_new_tokens": 1}
    if not text_only:
        inputs.update(image_emb=encoder, modality_offset=1, modality_source_length=1,
                      pad_token_id=99, hash_id=7)
    frame = list(host._assemble_generate_input(RequestMeta(session_id="s", gc_id="r"), inputs))[0]
    value = frame["joined_emb"]
    assert value["rows"] == (2 if text_only else 4)
    assert value["post_shape"] == [3]
    assert value["dtype"] == str(dtype).removeprefix("torch.")
    if text_only:
        assert value["segments"] == []
        assert not frame["joined_modality_mask"].any()
    else:
        assert len(value["segments"]) == 1
        assert value["segments"][0]["offset"] == 1
        segment = value["segments"][0]["tensor"]
        torch.testing.assert_close(segment, encoder.to(dtype))
        if dtype == encoder.dtype:
            assert segment.data_ptr() == encoder.data_ptr()
        assert frame["joined_modality_mask"].tolist() == [False, True, True, False]


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_auxiliary_segments_preserve_offsets_and_dense_equivalence(sparse, dtype):
    from omni_flow.utils.native_runtime.calls import run
    from omni_flow.compute_flow.utils.request_inputs import input_segments
    host = _Host([])
    host.compute_device = "cpu"
    host.request_cache_config = {"request_cache_sparse_input_names": ["aux"] if sparse else []}
    values = [torch.arange(6, dtype=torch.float32).reshape(2, 3), torch.zeros(1, 3)]
    result = run(host._assemble_offset_input_steps(
        name="aux", rows=9, dtype=dtype, post_shape=(3,),
        ranges=[(2, 4), (7, 8)], values=values, req_id="r", session_id="s"))
    expected = torch.zeros(9, 3, dtype=dtype)
    expected[2:4] = values[0]
    if sparse:
        for index, value in enumerate(values):
            torch.testing.assert_close(result["segments"][index]["tensor"], value.to(dtype))
            if dtype == value.dtype:
                assert result["segments"][index]["tensor"] is value
        restored = torch.full_like(expected, 93)
        for left, right, tensor in input_segments({"aux": result}, 0, "aux", 0, 9):
            restored[left:right].copy_(tensor)
        torch.testing.assert_close(restored, expected)
    else:
        torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("boundary", [None, 0, 1, 9])
def test_fresh_join_respects_kv_prefix_boundary(boundary):
    host = _Host([10, 20])
    host._has_history_info = False
    meta = RequestMeta(session_id="s", gc_id="r")
    output = list(host._assemble_generate_input(meta, [{
        "full_text_ids": [10, 20], "modality_count": 0, "max_new_tokens": 0,
        "kv_prefix_len": boundary,
    }]))[0]
    assert output["joined_input_ids"].tolist() == [10, 20]
    assert output.get("kv_prefix_len") == (None if boundary is None else min(2, boundary))


@pytest.mark.parametrize("contract", ["sequence_output_fields", "terminal_output_fields"])
@pytest.mark.parametrize("text_only", [False, True])
def test_sparse_join_graph_export_materializes_dense_tensor(contract, text_only):
    host = _Host([10, 99, 20])
    host.input_embs_key = "input_embs"
    host._always_dense_join_emb = True
    host.all_cache_info = [("input_embs", torch.float32, 3)]
    host.request_cache_config = {"request_cache_sparse_input_names": ["input_embs"]}
    encoder = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    inputs = {"full_text_ids": [10, 20] if text_only else [10, 99, 20],
              "modality_count": 0 if text_only else 1, "max_new_tokens": 0}
    if not text_only:
        inputs.update(image_emb=encoder, modality_offset=1, modality_source_length=1,
                      pad_token_id=99, hash_id=7)
    meta = RequestMeta(session_id="s", gc_id="r", config_from_graph={contract: {"joined_emb": "condition"}})
    frame = list(host._assemble_generate_input(meta, inputs))[0]
    value = frame["joined_emb"]
    assert isinstance(value, torch.Tensor), "nested tensor descriptors cannot cross graph JSON publication"
    expected = torch.zeros((2 if text_only else 4, 3))
    if not text_only:
        expected[1:3] = encoder
    torch.testing.assert_close(value, expected)
    assert value.data_ptr() != encoder.data_ptr()
