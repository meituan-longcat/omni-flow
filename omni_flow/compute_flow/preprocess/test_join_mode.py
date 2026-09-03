import json
from types import SimpleNamespace

import pytest
import torch

from omni_flow.compute_flow.preprocess.preprocess import PreprocessMixin
from omni_flow.control_flow.roles.role import RequestMeta
from omni_flow.data_flow.global_params_memory_pool.history_snapshot import (
    HistoryAvailabilityError,
    HistoryPlanError,
    HistorySessionPlan,
)
from omni_flow.data_flow.global_params_memory_pool.history_schema import (
    HistoryFieldSpec,
    HistorySchemaError,
    PersistedHistorySchema,
)


class _MM:
    get_real_tensor = staticmethod(lambda value: value)
    wrap_output_for_return = staticmethod(lambda value: value)

    @staticmethod
    def create_output(_name, **kwargs):
        return torch.empty(kwargs["shape"], dtype=kwargs["dtype"], device=kwargs["device"])


class _HistoryMM(_MM):
    page_size = 4

    def __init__(self):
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

    def get_history_page_plan(self, _session_id, start_len=0, end_len=-1):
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

    def get_history_plan_strict(self, session_id, start_len=0, end_len=-1):
        return HistorySessionPlan.from_wire(
            session_id,
            self.get_history_page_plan(
                session_id,
                start_len=start_len,
                end_len=end_len,
            ),
        )


class _Host(PreprocessMixin):
    def __init__(self, prompt_ids, image_data=None, video_data=None, step=-1):
        self.prompt_ids = prompt_ids
        self.image_data = image_data or []
        self.video_data = video_data or []
        self.step = step
        self.memory_manager = _MM()
        self._timeline = SimpleNamespace(mark=lambda *_: None)

    def _parse_request(self, _input):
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
    return list(host.parse_request(meta, {}))


def test_history_session_plan_treats_missing_session_as_new_append():
    host = _Host([10])
    host.memory_manager = _HistoryMM()

    plan, matched = host._match_history_session("new-session")

    assert plan is None
    assert matched.total_len == 0


def test_history_session_plan_normalizes_range_pages_and_metadata_after_rollback():
    host = _Host([10])
    host.memory_manager = _HistoryMM()
    host.memory_manager.total_len = 7
    host.memory_manager.extra_metadata = {"layout": {"version": 1}}

    plan, matched = host._match_history_session(
        "existing-session", truncate_len=5
    )

    assert plan is not None
    assert matched.total_len == 5
    assert plan.total_len == 5
    assert plan.resolved_start_len == 0
    assert plan.resolved_end_len == 5
    assert plan.storage_page_ids == (0, 1)
    assert plan.extra_metadata == {"layout": {"version": 1}}


def test_history_session_plan_does_not_hide_malformed_existing_plan():
    class _MalformedHistoryMM(_HistoryMM):
        def get_history_page_plan(self, _session_id, start_len=0, end_len=-1):
            del start_len, end_len
            return {
                "exists": True,
                "page_size": self.page_size,
                "total_len": self.total_len,
                "resolved_start_len": 0,
                "resolved_end_len": self.total_len,
                "start_in_page": 0,
                "end_in_page": self.total_len % self.page_size,
                "storage_page_ids": [],
                "extra_metadata": {},
            }

        def get_history_plan_strict(self, session_id, start_len=0, end_len=-1):
            return HistorySessionPlan.from_wire(
                session_id,
                self.get_history_page_plan(
                    session_id,
                    start_len=start_len,
                    end_len=end_len,
                ),
            )

    host = _Host([10])
    host.memory_manager = _MalformedHistoryMM()
    host.memory_manager.total_len = 5

    with pytest.raises(HistoryPlanError, match="page count"):
        host._match_history_session("broken-session")


def test_history_writer_fails_fast_without_persisted_schema():
    host = _Host([10])
    host.memory_manager = _HistoryMM()
    host.history_input_ids_key = "history_input_ids"
    host.history_input_hash_ids_key = "history_input_hash_ids"
    host.history_input_embs_key = "history_input_embs"
    host.input_keys = []

    with pytest.raises(RuntimeError, match="no persisted history schema"):
        host._write_one_page(
            session_id="session",
            req_id="request",
            round_hash=0,
            prefix_len=0,
            text_ids=torch.tensor([1, 2], dtype=torch.int32),
            emb=None,
            pad_token_id=None,
            input_params={},
            frame_index=0,
        )


def test_history_writer_authors_sglang_int64_ids_in_schema_dtype():
    class _CaptureHistoryMM(_HistoryMM):
        def __init__(self):
            super().__init__()
            self.created = []
            self.last_update = None

        def create_output(self, name, **kwargs):
            self.created.append((name, kwargs["dtype"], kwargs["shape"]))
            return super().create_output(name, **kwargs)

        def append_to_global_parameters(self, *args, **kwargs):
            self.last_update = args[3]
            return super().append_to_global_parameters(*args, **kwargs)

    host = _Host([10])
    host.memory_manager = _CaptureHistoryMM()
    host.history_input_ids_key = "history_input_ids"
    host.history_input_hash_ids_key = "history_input_hash_ids"
    host.history_input_embs_key = "history_input_embs"
    host.input_keys = []
    host._emit_recompute_frame = False
    host.request_cache_input_defaults = {}
    host._history_schema = PersistedHistorySchema.from_specs((
        HistoryFieldSpec(host.history_input_ids_key, torch.int32, (1,)),
        HistoryFieldSpec(host.history_input_hash_ids_key, torch.int32, (1,)),
    ))
    sglang_ids = torch.tensor([17, 23], dtype=torch.int64)

    appended = host._write_one_page(
        session_id="session",
        req_id="request",
        round_hash=0,
        prefix_len=0,
        text_ids=sglang_ids,
        emb=None,
        pad_token_id=None,
        input_params={},
        frame_index=0,
    )

    assert appended == 2
    assert sglang_ids.dtype == torch.int64
    assert host.memory_manager.created == [
        ("history_text_input_ids_0", torch.int32, (2,))
    ]
    update = host.memory_manager.last_update
    assert update[host.history_input_ids_key].dtype == torch.int32
    assert update[host.history_input_hash_ids_key].dtype == torch.int32
    assert update[host.history_input_ids_key].tolist() == [17, 23]
    assert update[host.history_input_hash_ids_key].tolist() == [17, 23]


def test_history_writer_authors_float_transport_embs_in_schema_dtype():
    class _CaptureHistoryMM(_HistoryMM):
        def __init__(self):
            super().__init__()
            self.created = []
            self.last_update = None

        def create_output(self, name, **kwargs):
            self.created.append((name, kwargs["dtype"], kwargs["shape"]))
            return super().create_output(name, **kwargs)

        def append_to_global_parameters(self, *args, **kwargs):
            self.last_update = args[3]
            return super().append_to_global_parameters(*args, **kwargs)

    host = _Host([10])
    host.memory_manager = _CaptureHistoryMM()
    host.history_input_ids_key = "history_input_ids"
    host.history_input_hash_ids_key = "history_input_hash_ids"
    host.history_input_embs_key = "history_input_embs"
    host.input_keys = []
    host._emit_recompute_frame = True
    host.request_cache_input_defaults = {}
    host._history_schema = PersistedHistorySchema.from_specs((
        HistoryFieldSpec(host.history_input_ids_key, torch.int32, (1,)),
        HistoryFieldSpec(host.history_input_hash_ids_key, torch.int32, (1,)),
        HistoryFieldSpec(host.history_input_embs_key, torch.bfloat16, (3,)),
    ))
    encoder_emb = torch.tensor(
        [[1.25, -2.5, 3.75], [4.5, 5.25, -6.0]], dtype=torch.float16,
    )

    appended = host._write_one_page(
        session_id="session",
        req_id="request",
        round_hash=91,
        prefix_len=0,
        text_ids=None,
        emb=encoder_emb,
        pad_token_id=99,
        input_params={},
        frame_index=4,
    )

    assert appended == 2
    assert encoder_emb.dtype == torch.float16
    assert host.memory_manager.created[-1] == (
        "history_input_embs_4", torch.bfloat16, (2, 3),
    )
    persisted = host.memory_manager.last_update[host.history_input_embs_key]
    assert persisted.dtype == torch.bfloat16
    assert persisted.data_ptr() != encoder_emb.data_ptr()
    assert torch.equal(persisted, encoder_emb.to(torch.bfloat16))
    # The shared validator stays strict outside this explicit authoring edge.
    with pytest.raises(HistorySchemaError, match="dtype=torch.float16"):
        host._complete_history_tensors(
            {host.history_input_embs_key: encoder_emb}, 2,
        )


def test_history_writer_rejects_cross_category_embedding_conversion():
    host = _Host([10])
    host.memory_manager = _HistoryMM()
    host.history_input_ids_key = "history_input_ids"
    host.history_input_hash_ids_key = "history_input_hash_ids"
    host.history_input_embs_key = "history_input_embs"
    host.input_keys = []
    host._emit_recompute_frame = True
    host.request_cache_input_defaults = {}
    host._history_schema = PersistedHistorySchema.from_specs((
        HistoryFieldSpec(host.history_input_ids_key, torch.int32, (1,)),
        HistoryFieldSpec(host.history_input_hash_ids_key, torch.int32, (1,)),
        HistoryFieldSpec(host.history_input_embs_key, torch.bfloat16, (3,)),
    ))

    with pytest.raises(HistorySchemaError, match="cannot author torch.int32"):
        host._write_one_page(
            session_id="session",
            req_id="request",
            round_hash=91,
            prefix_len=0,
            text_ids=None,
            emb=torch.ones(2, 3, dtype=torch.int32),
            pad_token_id=99,
            input_params={},
            frame_index=0,
        )


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"matched_count": 1, "matched_page_ids": [0]}, "does not cover"),
        (
            {
                "matched_count": 1,
                "matched_page_ids": [0],
                "candidate_invalid_at": 1,
            },
            "availability is incomplete",
        ),
    ],
)
def test_history_session_plan_fails_closed_on_incomplete_availability(
    patch, message,
):
    class _UnavailableHistoryMM(_HistoryMM):
        def match_session_prefix_strict(self, *args, **kwargs):
            result = super().match_session_prefix_strict(*args, **kwargs)
            result.update(patch)
            return result

    host = _Host([10])
    host.memory_manager = _UnavailableHistoryMM()
    host.memory_manager.total_len = 5

    with pytest.raises(HistoryAvailabilityError, match=message):
        host._match_history_session("unavailable-session")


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

    output = list(host.join_input(meta, grouped))[0]

    assert output["kv_prefix_len"] == 0
    assert output["joined_input_ids"].tolist() == [99, 10, 88, 88]
    assert output["joined_modality_mask"].tolist() == [True, False, True, True]
    assert torch.equal(output["joined_emb"][[0, 2, 3]], torch.cat([first, second]))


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

    output = list(host.join_input(meta, grouped))[0]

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

    output = list(host.join_input(meta, grouped))[0]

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

    output = list(host.join_input(meta, grouped))[0]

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
        list(host.join_input(meta, grouped))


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
    no_decode = list(host.join_input(meta, {**base, "max_new_tokens": [0]}))[0]
    decode = list(host.join_input(meta, {**base, "max_new_tokens": torch.tensor(7)}))[0]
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
    frame = list(host.join_input(meta, {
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
    frame = list(host.join_input(RequestMeta(session_id="s", gc_id="r"), {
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
        list(host.join_input(RequestMeta(session_id="s", gc_id="r"), {
            "full_text_ids": [10],
            "modality_count": 0,
            "max_new_tokens": 1,
        }))


def test_join_input_reuses_history_metadata_hooks_for_compact_block_layout():
    class _MetadataHost(_Host):
        _has_history_info = True
        history_input_ids_key = "history_input_ids"
        history_input_hash_ids_key = "history_input_hash_ids"
        history_input_embs_key = "history_input_embs"
        input_keys = [
            history_input_ids_key,
            history_input_hash_ids_key,
            history_input_embs_key,
            "model_aux",
        ]

        def __init__(self):
            super().__init__([10, 99, 20])
            self.memory_manager = _HistoryMM()
            self.request_cache_input_defaults = {}
            self._history_schema = PersistedHistorySchema.from_specs((
                HistoryFieldSpec(
                    self.history_input_ids_key, torch.int32, (1,)
                ),
                HistoryFieldSpec(
                    self.history_input_hash_ids_key, torch.int32, (1,)
                ),
                HistoryFieldSpec(
                    self.history_input_embs_key, torch.float32, (4,)
                ),
                HistoryFieldSpec("model_aux", torch.float32, (1,)),
            ))

        def _build_join_aux_inputs(
            self, *, input_params, final_ids, final_ranges, join_segments,
            req_id, session_id,
        ):
            del input_params, final_ranges, join_segments, req_id, session_id
            return {"model_aux": torch.zeros(len(final_ids), 1)}

        def _build_history_session_metadata(
            self, *, prefix_len, extend_len, is_text, assembled_input_ids,
            modality_ranges, **kwargs,
        ):
            del kwargs
            assert not is_text
            assert extend_len == len(assembled_input_ids)
            previous = self.memory_manager.get_history_page_plan("s")[
                "extra_metadata"
            ]
            blocks = list((previous.get("mot") or {}).get("blocks") or [])
            blocks.extend(
                {
                    "start": prefix_len + start,
                    "end": prefix_len + end,
                    "attention": "joint_full",
                }
                for start, end in modality_ranges
            )
            return "mot", {"blocks": blocks}

    host = _MetadataHost()
    meta = RequestMeta(session_id="s", gc_id="r")
    frame = list(host.join_input(meta, {
        "full_text_ids": [10, 99, 20],
        "modality_count": 1,
        "modality_offset": 1,
        "modality_source_length": 1,
        "pad_token_id": 99,
        "hash_id": 123,
        "image_emb": torch.ones(2, 4),
        "max_new_tokens": 1,
    }))[0]

    assert frame["kv_prefix_len"] == 0
    expected = {"mot": {"blocks": [
        {"start": 1, "end": 3, "attention": "joint_full"}
    ]}}
    assert host.memory_manager.appended_metadata == (
        "mot", expected["mot"]
    )
    assert "history_extra_metadata" not in frame


def test_join_input_accepts_generic_visual_encoder_output_name():
    host = _Host([10, 99, 99, 20])
    meta = RequestMeta(session_id="s", gc_id="r")
    visual = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    frame = list(host.join_input(meta, {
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
    frame = list(host.join_input(meta, {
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
    host.history_input_embs_key = "history_input_embs"
    host.all_cache_info = [("history_input_embs", torch.float32, 3)]
    meta = RequestMeta(session_id="s", gc_id="r")

    frame = list(host.join_input(meta, {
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
    host.history_input_embs_key = "history_input_embs"
    host.all_cache_info = [("history_input_embs", torch.float32, 3)]
    meta = RequestMeta(session_id="s", gc_id="r")

    frame = list(host.join_input(meta, {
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

    frame = list(host.join_input(meta, {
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
        host.join_input(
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
            host.join_input(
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
