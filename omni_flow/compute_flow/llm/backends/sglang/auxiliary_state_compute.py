"""Final numerical proposal projection after native accepted recurrence.

Endpoint selection, scratch restoration, checkpoint copies and fences are Rust.
This function consumes only actual model outputs and SG sampling parameters.
"""


def finish_accepted_auxiliary_logits(batch, result, outputs):
    import torch
    from sglang.srt.speculative.spec_utils import renorm_draft_probs
    from sglang.srt.utils.common import fast_topk
    from sglang.srt.runtime_context import get_spec
    settings = get_spec()
    if settings.speculative_use_rejection_sampling:
        raise ValueError('accepted auxiliary proposal needs its explicit rejection-sampling adapter')
    # Native row failures keep their original batch position. They do not run
    # accepted recurrence or authorize new resources; numerical zero placeholders
    # keep sampling parameters and healthy result rows aligned until SG consumes
    # the original failed-row outcome.
    first = next((output for output in outputs if output is not None), None)
    if first is None:
        return
    logits = torch.cat([output.next_token_logits if output is not None
                        else torch.zeros_like(first.next_token_logits)
                        for output in outputs], dim=0)
    probabilities = renorm_draft_probs(logits, batch.sampling_info, False)
    topk_p, topk_index = fast_topk(probabilities, settings.speculative_eagle_topk, dim=-1)
    result.next_draft_input.topk_p = topk_p
    result.next_draft_input.topk_index = topk_index
    result.next_draft_input.hidden_states = torch.cat([output.hidden_states if output is not None
        else torch.zeros_like(first.hidden_states) for output in outputs], dim=0)
