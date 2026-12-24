"""Original MM/Entry numerical input contract, including real Qwen buffer specs.

No model/checkpoint or fake resource owner is used. These CPU cases do not
validate CUDA stream loss, actual TP collectives or a full Qwen model forward.
"""
from array import array
from types import SimpleNamespace as NS

import pytest
import torch

from .native_request_batch_fixture import NativeBatchFixture, NumericalRequest
from omni_flow.data_flow.client.sequence.identity import SEQUENCE_INPUT_EMBS_KEY as EMB
from omni_flow.examples.qwen3_omni.role_impl.thinker_inputs import ThinkerRequestInputs
from omni_flow.examples.qwen3_omni.role_impl.layout import MROPE_POSITIONS_KEY as POS

MASK = "multimodal_fill_mask"


def thinker_buffers(rows):
    # The actual default model-only declaration; mask is deliberately absent
    # from the persistent input resource schema, just as in Qwen config.yaml.
    model = NS(num_deepstack_embeddings=0, config=NS(hidden_size=2))
    specs = ThinkerRequestInputs._init_model_forward_input_buffers(model)
    buffers = {name: torch.zeros((rows, width), dtype=dtype)
               for name, (width, dtype) in specs.items()}
    buffers[EMB] = torch.full((rows, 2), float("nan"))
    assert "sequence_input_ids" not in buffers and MASK in buffers
    return buffers


@pytest.mark.parametrize("generated,sample_embedding", [(False, False), (True, False), (True, True)])
def test_actual_thinker_derived_mask_uses_cpu_array_ids_without_history_column(generated, sample_embedding):
    with NativeBatchFixture() as fixture:
        persistent = {EMB: torch.tensor([[3., 4.], [5., 6.], [7., 8.]]),
                      POS: torch.arange(9).reshape(3, 3)}
        metadata = dict(prefill_len=3, max_new_tokens=0,
                        native_input_views=fixture.current(persistent))
        if generated:
            metadata["history_extra_metadata"] = {"history_output_ranges": [[1, 2]]}
        request = fixture.admit(metadata, ids=[1, 99, 2])
        fixture.require_ready([request])
        request.origin_input_ids = array("q", [1, 99, 2])
        buffers = thinker_buffers(3)
        calls = []

        def model_prefill(**kwargs):
            calls.append(kwargs["req"])
            kwargs["buffers"][MASK].fill_(True)  # framework derivation must run afterwards
            return {}

        fixture.forward([request], [(0, 3)], buffers, prefill=model_prefill,
                        resource_input_names=[EMB, POS], pad_ids=[99],
                        sample_embedding=sample_embedding)
        assert calls == [request], "derived fields must not fail the original history preparation"
        expected = torch.tensor([[False], [sample_embedding if generated else True], [False]])
        torch.testing.assert_close(buffers[MASK], expected)
        torch.testing.assert_close(buffers[EMB], persistent[EMB])
        assert request.native_prepared_request.accepted_end == 3
        fixture.finish(request)
        assert fixture.control.active_requests == 0


def test_complete_direct_mask_is_reapplied_after_model_hook_and_before_generated_overlay():
    with NativeBatchFixture() as fixture:
        persistent = {EMB: torch.ones((2, 2)), POS: torch.zeros((2, 3), dtype=torch.int64),
                      MASK: torch.tensor([[False], [True]])}
        request = fixture.admit(dict(prefill_len=2, max_new_tokens=0,
            native_input_views=fixture.current(persistent)), ids=[99, 1])
        fixture.require_ready([request])
        request.origin_input_ids = array("q", [99, 1])
        buffers = thinker_buffers(2)
        def prefill(**kwargs):
            kwargs["buffers"][MASK].fill_(True)
            return {}
        fixture.forward([request], [(0, 2)], buffers, prefill=prefill,
            resource_input_names=[EMB, POS, MASK], pad_ids=[99])
        torch.testing.assert_close(buffers[MASK], persistent[MASK])
        fixture.finish(request)


def test_hook_scalar_metadata_can_change_between_packed_rows_but_tensor_schema_is_checked():
    with NativeBatchFixture() as fixture:
        requests = fixture.admit_many([
            (dict(prefill_len=1, max_new_tokens=0,
                  native_input_views=fixture.current({EMB: torch.ones((1, 2))})), [1], None)
            for _ in range(2)])
        fixture.require_ready(requests)
        buffers = {EMB: torch.zeros((2, 2))}
        def model_prefill(**kwargs):
            return {"numerical_width": 1000 + kwargs["buffer_offset"], EMB: kwargs["buffers"][EMB]}
        fixture.forward(requests, [(0, 1)] * 2, buffers, prefill=model_prefill)
        assert buffers["numerical_width"] == 1001
        assert [request.native_prepared_request.accepted_end for request in requests] == [1, 1]
        for request in requests:
            fixture.finish(request)


def test_undeclared_hook_tensor_fails_original_row_after_numeric_fence():
    with NativeBatchFixture() as fixture:
        request = fixture.admit(dict(prefill_len=1, max_new_tokens=0,
            native_input_views=fixture.current({EMB: torch.ones((1, 2))})), ids=[1])
        fixture.require_ready([request])
        buffers = {EMB: torch.empty((1, 2))}
        fixture.forward([request], [(0, 1)], buffers,
            prefill=lambda **kwargs: {"undeclared_tensor": torch.ones((1, 2))})
        assert request.native_prepared_request.accepted_end == 0
        assert "undeclared_tensor" not in buffers
        torch.testing.assert_close(buffers[EMB], torch.zeros((1, 2)))
        fixture.finish(request)
        assert fixture.control.active_requests == 0


def test_invalid_metadata_rejects_one_original_intake_row_and_keeps_healthy_row():
    with NativeBatchFixture() as fixture:
        bad = NumericalRequest(rid="invalid-input", input_extra_infos={"omni_flow": 1},
            origin_input_ids=array("q", [1]), session_id=None, session_params=None,
            finished_reason=None, finished_output=False, output_extra_info={}, return_logprob=False)
        good = NumericalRequest(rid="healthy-input", input_extra_infos={"omni_flow": {
            "prefill_len": 1, "max_new_tokens": 0}}, origin_input_ids=array("q", [2]),
            session_id=None, session_params=None, finished_reason=None,
            finished_output=False, output_extra_info={}, return_logprob=False)
        fixture.requests.extend([bad, good])
        fixture.scheduler.admit_batch([bad, good])
        fixture.wait(lambda: bad in fixture.engine.delivered and good in fixture.engine.ready)
        fixture.scheduler.borrow(good, good)
        assert fixture.control.active_requests == 1
        assert bad.finished_reason["status_code"] == 400
        assert not hasattr(bad, "native_prepared_request")
        fixture.finish(good, cancelled=True)
        assert fixture.control.active_requests == 0


def test_capacity_rejects_only_overflow_and_accepted_request_stays_cancellable():
    with NativeBatchFixture(capacity=1) as fixture:
        requests = fixture.admit_many([(dict(prefill_len=1, max_new_tokens=0), [1], None),
                                      (dict(prefill_len=1, max_new_tokens=0), [2], None)])
        fixture.require_ready([requests[0]])
        assert requests[1] in fixture.engine.delivered
        assert requests[1].finished_reason["status_code"] == 503
        assert fixture.control.active_requests == 1
        fixture.finish(requests[0], cancelled=True)
        assert fixture.control.active_requests == 0


def test_original_two_state_group_placements_fill_actual_engine_translation_before_forward():
    from .native_checkpoint_batch_fixture import NativeCheckpointFixture
    from omni_flow.compute_flow.llm.backends.sglang.padding import project_padding
    import json
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    class TwoGroups(NativeCheckpointFixture):
        state_padding_count = 2
        state_group_by_field = dict(zip(NativeCheckpointFixture.field_names,
                                       ["target_state"] * 2 + ["draft_state"] * 2))

    with TwoGroups() as fixture:
        info, _ = fixture.writer(prefill=1)
        request = fixture.admit(info, ids=[1])
        fixture.require_ready([request])
        prepared = fixture.prepared[-1][1]
        groups = {group["resource_group"]["group_id"]: group
                  for group in json.loads(prepared.lease.forward_groups_json)}
        source = groups["target_state"]["slots"][0]
        destination = groups["draft_state"]["slots"][0]
        padding = project_padding(fixture.manifest, fixture.padding, rank=0)
        pairs = [(padding["target_state"].parent_slot, padding["draft_state"].parent_slot),
                 (padding["target_state"].discard_parent_slot, padding["draft_state"].discard_parent_slot)]
        table = torch.full((fixture.state_page_count + 1,), -1, dtype=torch.int32)
        for left, right in pairs:
            table[left] = right
        request.kv = NS(mamba_pool_idx=torch.tensor(source), req_pool_idx=0)
        layout = fixture.native.NativeNumericalLayout([
            (name, "draft_state", None, tensor) for name, tensor in fixture.planes.items()
            if fixture.state_group_by_field[name] == "draft_state"], None)
        seen = []
        def kernel(batch):
            assert table[source].item() == destination
            assert [table[left].item() for left, _ in pairs] == [right for _, right in pairs]
            seen.append(True)
        driver = fixture.native.NativeNumericalDriver(fixture.scheduler, kernel, lambda batch: None,
            layout, 0, "cpu", fixture.page_size, True, state_group="draft_state",
            translate_state=lambda index: table[index],
            state_translation=(table, "target_state", 0, pairs, fixture.state_page_count))
        fixture.drivers.append(driver)
        batch = NS(reqs=[request], forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[0], extend_seq_lens_cpu=[1], encoder_lens_cpu=None,
            encoder_cached=None, request_cache_input={}, seq_lens_cpu=torch.tensor([1]))
        driver.forward(batch, (), {})
        batch._omni_numerical_invocation.finish_without_sample(None)
        assert seen == [True] and request.native_prepared_request.accepted_end == 1
        fixture.finish(request)
        assert fixture.control.active_requests == 0
        # Model-pool close must wait for real DLPack plane users. Release the
        # test's numerical layout references before leaving the pool owner.
        del driver, layout, batch
