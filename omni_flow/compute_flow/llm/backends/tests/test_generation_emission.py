"""Public output contracts shared by native generate and the compute adapter."""
import itertools

import pytest
import omni_flow_data_flow_v2_native as native


def observe(emission, *args):
    frame, text, step, merged, trigger, completion = emission.observe(*args)
    if frame is not None and completion is not None:
        frame.update(completion)
    return frame, text, step, merged, trigger


@pytest.mark.parametrize("prefill_role,intermediate,suppress", list(itertools.product([False, True], repeat=3)))
@pytest.mark.parametrize("budget", [0, 1, 5])
def test_emission_keeps_prefill_decode_and_zero_sample_contract(prefill_role, intermediate, suppress, budget):
    emission = native.NativeGenerationEmission(7, budget, prefill_role, intermediate, suppress)
    ids = [] if suppress else [11]
    step = 7 + len(ids)
    frame, text, actual_step, merged, triggered = observe(emission,ids, step, "你🙂", True)
    assert text == "你🙂"
    assert actual_step == step
    assert emission.tokens() == ids
    if suppress:
        assert frame is None
        assert not merged
    else:
        assert frame["output_tokens"] == ids
        assert frame["step"] == [8]
        assert frame["output_text"] == "你🙂"
        assert frame["full_output_tokens"] == ids
        assert frame["full_output_text"] == "你🙂"
        if prefill_role:
            assert frame["prefill_len"] == 8
            assert "kv_prefix_len" not in frame
            assert ("max_new_tokens" in frame) == (budget > 1)
            if budget > 1:
                assert frame["max_new_tokens"] == budget - 1
            assert frame["finish"] is True
            assert not merged
        else:
            assert frame["max_new_tokens"] == max(0, budget - 1)
            assert frame.get("finish", False) == (not intermediate)
            assert merged == (not intermediate)
    terminal = emission.terminal()
    assert terminal["step"] == step
    assert terminal["finish"] is True
    if prefill_role:
        assert terminal["prefill_len"] == step
        assert "kv_prefix_len" not in terminal
    else:
        assert terminal["full_output_tokens"] == ids
        assert terminal["full_output_text"] == "你🙂"


def test_emission_delayed_text_and_token_only_callbacks_preserve_unicode_cursor():
    emission = native.NativeGenerationEmission(20, 10, False, False, False)
    first, _, _, _, _ = observe(emission,[1, 2], 22, "你🙂", False)
    assert first["step"] == [21, 22]
    second, text, _, _, _ = observe(emission,[3], 23, None, False)
    assert second["output_text"] == ""
    assert text == "你🙂"
    tail, _, step, merged, _ = observe(emission,[], 23, "你🙂好", True)
    assert tail == {"output_text": "好"}
    assert step == 23
    assert not merged
    assert emission.terminal() == {
        "finish": True, "step": 23,
        "full_output_tokens": [1, 2, 3], "full_output_text": "你🙂好",
    }


def test_emission_rejection_does_not_advance_and_returned_fields_do_not_alias_owner():
    emission = native.NativeGenerationEmission(3, 5, False, False, False)
    with pytest.raises(RuntimeError, match="accepted token boundaries"):
        emission.observe([1], 5, "invalid", False)
    assert emission.tokens() == []
    frame, text, step, _, _ = observe(emission,[1], 4, "ok", False)
    frame["output_tokens"].append(99)
    assert emission.tokens() == [1]
    tokens = emission.tokens()
    tokens.clear()
    assert emission.complete_fields(False, True)[0] == {"full_output_tokens": [1], "full_output_text": "ok"}
    assert text == "ok" and step == 4


@pytest.mark.parametrize("field", ["handoff", "finish", "step"])
def test_default_trigger_selects_first_batch_hit_and_preserves_field_collisions(field):
    emission = native.NativeGenerationEmission(2, 20, False, False, False, {7: field, 9: "later"})
    frame, _, step, merged, trigger, completion = emission.observe([3,7,9], 5, None, False)
    assert trigger == (field, 7)
    assert step == 5 and not merged
    # Mirror production compute field order: server tensors, trigger, completion.
    frame[field] = "server value"
    frame[trigger[0]] = trigger[1]
    frame.update(completion)
    assert frame[field] == 7
    assert frame["full_output_tokens"] == [3,7,9]
    assert "later" not in frame
    assert frame.get("finish", False) == (7 if field == "finish" else False)
