"""One accepted recurrence step using the ordinary eager EXTEND contract."""
import copy

import torch


def build_accepted_state_forward(runner, batch, req, *, token_id, target_hidden, base_end):
    """Build independent metadata; caller owns the state and native compute fence.

    `token_id` and `target_hidden` already describe the same accepted shifted
    input. `base_end` is the cursor before this step. No sampling, allocation,
    sequence advance, or mutation of the scheduler batch happens here.
    """
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

    parallel = get_parallel()
    if any(getattr(parallel, name) != 1 for name in ('dp_size', 'attn_dp_size', 'pp_size', 'attn_cp_size', 'attn_dcp_size')):
        raise NotImplementedError('accepted state EXTEND currently requires TP-only execution')
    if not runner.is_draft_worker:
        raise ValueError('accepted state EXTEND requires an auxiliary compute runner')
    graph_runner = getattr(runner, 'prefill_cuda_graph_runner', None)
    if graph_runner is not None and graph_runner is not getattr(runner, 'eager_runner', None):
        raise NotImplementedError('accepted state EXTEND requires eager prefill execution')
    if (getattr(runner.model_config, 'model_is_mrope', False)
            or getattr(runner.model_config, 'is_encoder_decoder', False)
            or getattr(runner.ngram_embedding_manager, 'enabled', False)
            or runner.lora_manager is not None):
        raise NotImplementedError('accepted state EXTEND requires plain token/hidden-state inputs')
    rows = [index for index, item in enumerate(batch.reqs) if item is req]
    if len(rows) != 1:
        raise ValueError('accepted state request must occur exactly once in the source batch')
    typed = getattr(getattr(getattr(runner, 'request_cache', None), 'target', None),
                    'speculative_feedback_contract', None)
    if ((batch.request_cache_input and typed is None) or batch.input_embeds is not None
            or batch.replace_embeds is not None or batch.encoder_lens is not None
            or (batch.multimodal_inputs and batch.multimodal_inputs[rows[0]] is not None)):
        raise NotImplementedError('accepted state EXTEND does not accept typed or multimodal overlays')
    if type(base_end) is not int or base_end < 0:
        raise ValueError('accepted state base cursor must be a nonnegative integer')
    row = req.kv.req_pool_idx
    table = runner.req_to_token_pool.req_to_token
    if type(row) is not int or not 0 <= row < len(table) or base_end >= table.shape[1]:
        raise ValueError('accepted state write lies outside the admitted request table')
    device = runner.device
    if isinstance(token_id, torch.Tensor):
        if token_id.numel() != 1 or token_id.dtype not in (torch.int32, torch.int64):
            raise ValueError('accepted state requires one integer token')
        token = token_id.reshape(1).to(device=device, dtype=torch.int64).clone()
    else:
        if type(token_id) is not int or not 0 <= token_id < runner.model_config.vocab_size:
            raise ValueError('accepted state token is outside the model vocabulary')
        token = torch.tensor([token_id], dtype=torch.int64, device=device)
    if not isinstance(target_hidden, torch.Tensor) or target_hidden.ndim not in (1, 2):
        raise ValueError('accepted state requires one target hidden-state row')
    hidden = target_hidden.reshape(1, -1) if target_hidden.ndim == 1 else target_hidden
    if hidden.shape[0] != 1 or hidden.shape[1] == 0 or not hidden.is_floating_point():
        raise ValueError('accepted state requires one nonempty floating hidden-state row')
    hidden = hidden.to(device=device).clone()
    seq_lens_cpu = torch.tensor([base_end + 1], dtype=torch.int64)
    req_indices_cpu = torch.tensor([row], dtype=torch.int64)
    position = torch.tensor([base_end], dtype=torch.int64, device=device)
    single = ScheduleBatch(
        reqs=[req], req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        model_config=runner.model_config, device=device,
        forward_mode=ForwardMode.EXTEND, input_ids=token,
        req_pool_indices=req_indices_cpu.to(device), req_pool_indices_cpu=req_indices_cpu,
        seq_lens=seq_lens_cpu.to(device), seq_lens_cpu=seq_lens_cpu,
        seq_lens_sum=base_end + 1,
        out_cache_loc=table[row, base_end:base_end + 1].clone(),
        prefix_lens=[base_end], extend_lens=[1], extend_num_tokens=1,
        extend_logprob_start_lens=[1], multimodal_inputs=[None],
        spec_algorithm=runner.spec_algorithm,
        spec_info=EagleDraftExtendInput(hidden_states=hidden, positions=position,
            num_tokens_per_req=1, num_tokens_for_logprob_per_req=1),
        sampling_info=copy.copy(batch.sampling_info),
    )
    single._omni_numerical_invocation = getattr(batch, "_omni_numerical_invocation", None)
    return ForwardBatch.init_new(single, runner, capture_hidden_mode=CaptureHiddenMode.LAST,
        return_hidden_states_before_norm=True,
        extend_position_info=(position, torch.zeros(1, dtype=torch.int32, device=device), None))
