"""Real Host-MM checkpoint source reuse and native restore on another allocation.

These migrate the copy/restore assertions of native_sglang_checkpoint's two
legacy-helper cases to the actual driver/Entry path. They do not substitute
for the legacy cases' separate real-CUDA standard/envelope pool coverage.
"""
import pytest
import torch

from .native_checkpoint_batch_fixture import NativeCheckpointFixture


def values(fixture, resident, *, sentinel=None):
    result = {}
    for ordinal, (name, plane) in enumerate(fixture.planes.items()):
        tensor = plane[resident]
        if sentinel is None:
            tensor.copy_(torch.arange(tensor.numel(), dtype=tensor.dtype).view(tensor.shape) + ordinal)
        else:
            tensor.fill_(sentinel)
        result[name] = tensor.clone()
    return result


def assert_state(fixture, resident, expected):
    assert set(expected) == set(fixture.field_names)
    for name, tensor in fixture.planes.items():
        torch.testing.assert_close(tensor[resident], expected[name], rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["position", "slot"])
def test_native_numerical_projection_rejects_changed_coordinates_and_drains_owner(mutation):
    with NativeCheckpointFixture() as fixture:
        info, resident = fixture.writer()
        request = fixture.admit(info)
        fixture.require_ready([request])
        original_end = request.native_prepared_request.accepted_end
        assert original_end == 0
        if mutation == "slot":
            # Change only the actual numerical table after native admission;
            # the original worker placement/guard remains untouched.
            metadata = request.input_extra_infos["omni_flow"]
            metadata["slots"] = [slot + 1 for slot in metadata["slots"]]
        calls = []
        with pytest.raises(Exception) as failure:
            fixture.forward_state(request, resident, int(mutation == "position"), 1,
                                  kernel=lambda batch: calls.append(batch))
        assert any("prepared request authority/slot/position changed" in str(error)
                   for error in _exception_graph(failure.value))
        assert calls == []
        assert request.native_prepared_request.accepted_end == original_end
        # Tracebacks retain driver/layout mapped tensor arguments. Dispose of
        # this observer before asking the original model pools to close.
        del failure
        # A failed numerical projection must still use the same controller's
        # terminal, including producer release; no fake success/forced ACK.
        fixture.finish(request, cancelled=True)
        assert fixture.control.active_requests == 0
    assert all(producer.closed for producer in fixture.producers)


def test_minimal_state_roundtrip_across_original_native_allocations():
    with NativeCheckpointFixture() as fixture:
        info, source = fixture.writer()
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint)
        request = fixture.admit(info)
        assert request in fixture.engine.ready, request.finished_reason
        expected = {}
        def first(batch):
            expected.update(values(fixture, source))
        batch, _ = fixture.forward_state(request, source, 0, 64, kernel=first)
        assert request.native_prepared_request.accepted_end == 64
        def second(batch):
            values(fixture, source, sentinel=17)
        batch, _ = fixture.forward_state(request, source, 64, 1, kernel=second)
        assert request.native_prepared_request.accepted_end == 65
        # Source reuse happens only after both invocation-owned copy receipts
        # and original publication agreement have completed, never after a
        # staged Python notification or object Drop.
        values(fixture, source, sentinel=91)
        request.output_ids, request.finished_len = [101], None
        fixture.finish(request)
        snapshot = fixture.read_output(wire)
        assert set(snapshot) == {*fixture.field_names, "__endpoint__"}
        assert snapshot["__endpoint__"].tolist() == [[64, 0], [65, 1]]
        total = 0
        for name in fixture.field_names:
            torch.testing.assert_close(snapshot[name][0], expected[name], rtol=0, atol=0)
            assert torch.all(snapshot[name][1] == 17).item()
            total += expected[name].numel() * expected[name].element_size()
        assert total == 4 * 2 * 3 * torch.empty((), dtype=torch.float32).element_size()
        assert not any("intermediate" in name for name in snapshot)
        # Keep the original first allocation alive, so the next real admitted
        # resident cannot accidentally make this a same-slot alias roundtrip.
        next_info, target = fixture.writer()
        assert target != source
        values(fixture, target, sentinel=-3)
        next_info.update(prefix_len=64, native_state_restore=fixture.restore_descriptor(wire, 64, 0))
        next_request = fixture.admit(next_info)
        assert next_request in fixture.engine.ready, next_request.finished_reason
        seen = []
        def restored(batch):
            assert_state(fixture, target, expected)
            for tensor in fixture.planes.values():
                assert torch.all(tensor[source] == 91).item()
            seen.append(True)
        restored_batch, _ = fixture.forward_state(next_request, target, 64, 1, kernel=restored)
        assert seen == [True]
        next_request.output_ids, next_request.finished_len = [201], None
        fixture.finish(next_request)
        # Exact header and field contents survive real source reuse; no scratch
        # state or rejected suffix is introduced by the numerical projection.
        assert request.output_extra_info["native_state_checkpoint"]["end"] == 65
        del batch, restored_batch


def test_retained_terminal_restores_exact_saved_row_before_slot_reuse():
    with NativeCheckpointFixture() as fixture:
        info, source = fixture.writer(prefill=64)
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint)
        request = fixture.admit(info)
        assert request in fixture.engine.ready, request.finished_reason
        expected = {}
        def first(batch):
            expected.update(values(fixture, source))
        batch, _ = fixture.forward_state(request, source, 0, 64, kernel=first)
        values(fixture, source, sentinel=79)
        batch, _ = fixture.forward_state(request, source, 64, 1, kernel=lambda batch: None)
        request.output_ids, request.finished_len = [101, 102], 1
        fixture.finish(request)
        assert request.output_extra_info["native_state_checkpoint"] == dict(end=64, rank=0, row=0)
        original = fixture.read_output(wire)
        assert original["__endpoint__"].tolist() == [[64, 0], [65, 1]]
        # The restored endpoint is the exact saved historical row, not the
        # later resident/terminal state and not an overlap scratch candidate.
        target_info, target = fixture.writer()
        assert target != source
        target_info.update(prefix_len=64, native_state_restore=fixture.restore_descriptor(wire, 64, 0))
        target_request = fixture.admit(target_info)
        assert target_request in fixture.engine.ready, target_request.finished_reason
        values(fixture, target, sentinel=-3)
        values(fixture, source, sentinel=97)
        called = []
        def kernel(batch):
            assert_state(fixture, target, expected)
            for tensor in fixture.planes.values():
                assert torch.all(tensor[source] == 97).item()
            called.append(True)
        target_batch, _ = fixture.forward_state(target_request, target, 64, 1, kernel=kernel)
        assert called == [True]
        assert target_request.native_prepared_request.accepted_end == 65
        target_request.output_ids, target_request.finished_len = [201], None
        fixture.finish(target_request)
        assert target_request.output_extra_info.get("native_state_checkpoint") is None
        del batch, target_batch


def test_cancel_after_real_capture_does_not_emit_a_successful_checkpoint_receipt():
    with NativeCheckpointFixture() as fixture:
        info, resident = fixture.writer(prefill=64)
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint)
        request = fixture.admit(info)
        assert request in fixture.engine.ready, request.finished_reason
        expected = {}
        def kernel(batch):
            expected.update(values(fixture, resident))
        batch, _ = fixture.forward_state(request, resident, 0, 64, kernel=kernel)
        values(fixture, resident, sentinel=91)
        fixture.finish(request, cancelled=True)
        assert request.output_extra_info.get("native_state_checkpoint") is None
        assert fixture.control.active_requests == 0
        snapshot = fixture.read_output(wire)
        for name in fixture.field_names:
            torch.testing.assert_close(snapshot[name][0], expected[name], rtol=0, atol=0)
        assert snapshot["__endpoint__"][0].tolist() == [64, 0]
        # Explicit cancellation remains a cancellation even when every test
        # assertion succeeds and the context exits without a Python exception.
        assert fixture.cancelled_producer_tickets == {
            producer.ticket_json for producer in fixture.producers}
        # Fixture exit still joins original parent/producer/model closes and
        # checks zero reserved/quarantined pages; no cancellation force-free.
        del batch
    assert all(producer.closed for producer in fixture.producers)


def _exception_graph(error):
    # Diagnostic inspection only. It cannot classify physical completion or
    # authorize cleanup; original Entry/receipts do that in the actual fixture.
    seen, result, pending = set(), [], [error]
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        result.append(current)
        pending.extend(getattr(current, "exceptions", ()))
        pending.extend((current.__cause__, current.__context__))
    return result


def test_restore_rejects_incomplete_rank_schema_before_numerical_state_is_touched():
    import pytest
    for invalid in ("missing_field", "same_bytes_wrong_shape"):
        with NativeCheckpointFixture() as fixture:
            info, source = fixture.writer(prefill=64)
            wire, checkpoint = fixture.checkpoint_output()
            info.update(checkpoint)
            request = fixture.admit(info)
            assert request in fixture.engine.ready, request.finished_reason
            expected = {}
            def kernel(batch):
                expected.update(values(fixture, source))
            batch, _ = fixture.forward_state(request, source, 0, 64, kernel=kernel)
            request.output_ids, request.finished_len = [101], None
            fixture.finish(request)
            target_info, target = fixture.writer()
            restore = fixture.restore_descriptor(wire, 64, 0)
            if invalid == "missing_field":
                restore["fields"].pop()
                required = "restore does not cover the complete rank state"
            else:
                restore["fields"][0]["spec"]["shape"] = [3, 2]
                required = "checkpoint payload geometry differs from backend state"
            target_info.update(prefix_len=64, native_state_restore=restore)
            target_request = fixture.admit(target_info)
            assert target_request in fixture.engine.ready, target_request.finished_reason
            before = values(fixture, target, sentinel=-3)
            called = []
            with pytest.raises(Exception) as captured:
                fixture.forward_state(target_request, target, 64, 1,
                    kernel=lambda batch: called.append(True))
            errors = _exception_graph(captured.value)
            assert any(required in str(error) for error in errors), [str(error) for error in errors]
            assert not any(isinstance(error, fixture.native.NativeRpcUnconfirmed) for error in errors)
            assert called == []
            assert_state(fixture, target, before)
            assert_state(fixture, source, expected)
            fixture.finish(target_request, cancelled=True)
            assert target_request.output_extra_info.get("native_state_checkpoint") is None
            assert fixture.control.active_requests == 0
            # The expected restore exception retains forward_state's numerical
            # driver/layout in its traceback until these observations go away.
            del batch, captured, errors


@pytest.mark.parametrize("finished_len", [True, -1, 2, 1 << 100])
def test_invalid_terminal_token_count_records_primary_and_drains_without_manual_abort(finished_len):
    with NativeCheckpointFixture() as fixture:
        info, resident = fixture.writer(prefill=64)
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint)
        request = fixture.admit(info)
        assert request in fixture.engine.ready, request.finished_reason
        expected = {}
        def kernel(batch):
            expected.update(values(fixture, resident))
        batch, _ = fixture.forward_state(request, resident, 0, 64, kernel=kernel)
        request.output_ids, request.finished_len = [101], finished_len
        # No fixture cancellation/abort: production ready_outputs must record
        # its own pure DTO failure and start the same original terminal.
        fixture.finish(request)
        assert fixture.control.active_requests == 0
        rejections = fixture.engine.failure_outputs
        assert len(rejections) == 1 and rejections[0].rid == request.rid
        assert rejections[0].finished_reason["status_code"] == 503
        assert "finished token count" in rejections[0].finished_reason["message"]
        assert "native_state_checkpoint" not in request.output_extra_info
        assert fixture.cancelled_producer_tickets == {
            producer.ticket_json for producer in fixture.producers}
        snapshot = fixture.read_output(wire)
        assert snapshot["__endpoint__"][0].tolist() == [64, 0]
        for name in fixture.field_names:
            torch.testing.assert_close(snapshot[name][0], expected[name], rtol=0, atol=0)
        del batch


@pytest.mark.parametrize("visible_tokens", [1, 2])
def test_held_overlap_restores_real_selected_state_before_next_activation(visible_tokens):
    import copy
    from array import array
    from .native_held_checkpoint_fixture import NativeHeldCheckpointFixture
    with NativeHeldCheckpointFixture() as fixture:
        info, resident = fixture.writer(prefill=64)
        wire, checkpoint = fixture.checkpoint_output()
        info.update(checkpoint)
        request = fixture.admit(info)
        fixture.require_ready([request])
        expected = {}
        batch, _ = fixture.forward_state(request, resident, 0, 64,
            kernel=lambda batch: expected.update(values(fixture, resident)))
        # Compute one position past the visible terminal endpoint, just as
        # overlap/accepted verification can advance before stop is observed.
        for offset in range(visible_tokens):
            if offset:
                expected.update({name: plane[resident].clone() for name, plane in fixture.planes.items()})
            batch, _ = fixture.forward_state(request, resident, 64 + offset, 1,
                kernel=lambda batch, offset=offset: values(fixture, resident, sentinel=70 + offset))
        physical_end = 64 + visible_tokens
        logical_end = physical_end - 1
        request.output_ids, request.finished_len = array("q", [101] * (visible_tokens + 1)), visible_tokens
        fixture.finish(request)
        assert_state(fixture, resident, expected)
        assert request.native_prepared_request.accepted_end == physical_end, "physical accepted computation stays independently bounded"
        assert request.output_extra_info["native_state_checkpoint"]["end"] == logical_end
        guards = [fixture.client.held_forward_worker(ticket, 0) for ticket in fixture.held_tickets]
        assert all(guard is not None and guard.cursor == logical_end and not guard.recorded for guard in guards)
        assert all(not grant.closed for guard in guards for grant in guard.grants)
        # The next real activation uses the same held owners and resident;
        # there is no external restore descriptor or Python cleanup hook.
        again = copy.deepcopy(info)
        next_wire, checkpoint = fixture.checkpoint_output()
        again.update(checkpoint, prefix_len=logical_end, prefill_len=logical_end + 1)
        following = fixture.admit(again)
        fixture.require_ready([following])
        observed = []
        def next_kernel(batch):
            assert_state(fixture, resident, expected)
            observed.append(True)
        next_batch, _ = fixture.forward_state(following, resident, logical_end, 1, kernel=next_kernel)
        following.output_ids, following.finished_len = array("q"), None
        fixture.finish(following)
        assert observed == [True]
        assert all(guard.cursor == logical_end + 1 and not guard.recorded for guard in guards)
        assert fixture.control.active_requests == 0
        del batch, next_batch
