"""Numerical result DTO keeps failed rows at their original packed indices."""
from types import SimpleNamespace as NS

import torch

from omni_flow.compute_flow.llm.backends.sglang.auxiliary_state_compute import finish_accepted_auxiliary_logits


def test_failed_middle_row_keeps_sampling_and_hidden_coordinates(monkeypatch):
    import sglang.srt.runtime_context as context
    import sglang.srt.speculative.spec_utils as spec_utils
    import sglang.srt.utils.common as common
    monkeypatch.setattr(context, "get_spec", lambda: NS(
        speculative_use_rejection_sampling=False, speculative_eagle_topk=1))
    sampling = object()
    seen = []

    def renorm(logits, actual_sampling, unused):
        assert actual_sampling is sampling
        seen.append(logits.clone())
        return logits

    monkeypatch.setattr(spec_utils, "renorm_draft_probs", renorm)
    monkeypatch.setattr(common, "fast_topk", lambda values, k, dim: torch.topk(values, k, dim=dim))
    left = NS(next_token_logits=torch.tensor([[1., 4.]]), hidden_states=torch.tensor([[11., 12.]]))
    right = NS(next_token_logits=torch.tensor([[8., 2.]]), hidden_states=torch.tensor([[21., 22.]]))
    result = NS(next_draft_input=NS())
    finish_accepted_auxiliary_logits(NS(sampling_info=sampling), result, [left, None, right])
    torch.testing.assert_close(seen[0], torch.tensor([[1., 4.], [0., 0.], [8., 2.]]))
    torch.testing.assert_close(result.next_draft_input.hidden_states,
        torch.tensor([[11., 12.], [0., 0.], [21., 22.]]))
    assert result.next_draft_input.topk_index[[0, 2]].tolist() == [[1], [0]]


def test_all_failed_rows_do_not_invent_an_auxiliary_output(monkeypatch):
    import sglang.srt.runtime_context as context
    monkeypatch.setattr(context, "get_spec", lambda: NS(speculative_use_rejection_sampling=False))
    original = object()
    result = NS(next_draft_input=original)
    finish_accepted_auxiliary_logits(NS(), result, [None, None])
    assert result.next_draft_input is original
