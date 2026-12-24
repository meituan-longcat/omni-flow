"""PP numerical scheduling has no external publication relay."""
from types import SimpleNamespace as NS

import pytest


def test_non_spec_output_updates_the_original_batch():
    import torch
    from sglang.srt.managers.scheduler_pp_mixin import (
        PPBatchMetadata, SchedulerPPMixin, _pp_snapshot_forward_batch,
    )
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    target = NS(spec_algorithm=NS(is_none=lambda: True, is_dspark=lambda: False, is_dflash=lambda: False),
                return_logprob=False, req_pool_indices=torch.tensor([5, 9]),
                input_ids=torch.tensor([99, 99]))
    snapshot = _pp_snapshot_forward_batch(target)
    assert snapshot is None
    scheduler = SchedulerPPMixin()
    scheduler.pp_group = NS(world_size=2, is_first_rank=False)
    scheduler._pp_spec_relay = False
    stashed = []
    scheduler.future_map = NS(stash=lambda *args: stashed.append(args))
    result = scheduler._pp_prep_batch_result(target, PPBatchMetadata(False),
        PPProxyTensors({'next_token_ids': torch.tensor([7, 8])}))
    assert stashed[0][0].tolist() == [5, 9]
    assert result.next_token_ids.tolist() == [7, 8]
    assert target.input_ids is None


@pytest.mark.parametrize("pp_size", [1, 2, 4])
def test_external_adapter_uses_the_same_resource_binding_for_every_pp_size(pp_size):
    from omni_flow.compute_flow.llm.backends.sglang.request_bridge import validate_generation_readiness
    scheduler = NS(
        pp_group=NS(world_size=pp_size),
        server_args=NS(async_rpc_adapter="omni_flow.compute_flow.llm.backends.sglang.async_rpc:NATIVE_ASYNC_RPC_ADAPTER"),
    )
    validate_generation_readiness(scheduler)
    if pp_size > 1:
        no_adapter = NS(pp_group=NS(world_size=pp_size), server_args=NS(async_rpc_adapter=None))
        with pytest.raises(ValueError, match="pipeline resource-ready protocol"):
            validate_generation_readiness(no_adapter)


def test_output_metadata_does_not_collect_stage_state():
    from sglang.srt.integration.metadata import output_metadata
    request = NS(output_extra_info={'answer': 1})
    assert output_metadata([request]) == [{'answer': 1}]
    assert vars(request) == {'output_extra_info': {'answer': 1}}
