"""Four-process CPU validation of actual SRT request-group lifecycle.

Run with CUDA_VISIBLE_DEVICES='' SGLANG_USE_CPU_ENGINE=1 and
python -m torch.distributed.run --standalone --nproc-per-node=4 <this file>.
This checks control collectives, not GPU kernels or model accuracy.
"""
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from sglang.srt.distributed import parallel_state as state
from sglang.srt.distributed.request_parallel import request_group_ranks
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.test.test_utils import publish_build_topology
from omni_flow.compute_flow.llm.backends.sglang.adapter import (
    kv_pipeline_membership, kv_replica_participants, kv_resource_group,
)
from omni_flow.compute_flow.llm.backends.sglang.request_bridge import validate_generation_readiness


def main():
    rank = int(os.environ['RANK'])
    state.init_distributed_environment(
        backend='gloo', world_size=4, rank=rank, local_rank=rank,
        distributed_init_method='env://',
    )
    try:
        # Attention DP x CP; PP x attention DP; PP with one DP replica.
        for tp, pp, dp, cp, replicas in [
            (4, 1, 2, 2, [[0, 1], [2, 3]]),
            (2, 2, 2, 1, [[0, 2], [1, 3]]),
            (2, 2, 1, 1, [[0, 1, 2, 3]]),
        ]:
            publish_build_topology(world_rank=rank, tp_size=tp, pp_size=pp,
                                   attn_dp_size=dp, attn_cp_size=cp, device='cpu')
            state.initialize_model_parallel(backend='gloo')
            parallel = get_parallel()
            stages = request_group_ranks(tp, pp, dp)
            group = parallel.request_stage_group
            expected = next(members for members in stages if rank in members)
            assert group.ranks == expected, (rank, group.ranks, expected)
            value = torch.tensor([rank + 1], dtype=torch.int64)
            dist.all_reduce(value, group=group.cpu_group)
            assert value.item() == sum(member + 1 for member in expected)
            assert kv_resource_group() is parallel.request_stage_group
            members = next(members for members in replicas if rank in members)
            if dp > 1 or pp > 1:
                assert kv_replica_participants() == tuple(members)
            if pp > 1:
                membership = kv_pipeline_membership()
                assert membership['stages'] == [stage for stage in stages if set(stage) <= set(members)]
                # Stage-local RPC topology remains valid. Generation's old
                # ready-only inline resource path is not an async PP contract.
                try:
                    validate_generation_readiness(SimpleNamespace(pp_group=parallel.pp_group))
                except ValueError as error:
                    assert 'pipeline resource-ready protocol' in str(error)
                else:
                    raise AssertionError('PP generation resource readiness must fail before admission')
            dist.barrier()
            state.destroy_model_parallel()
            assert state._REQUEST_STAGE is None
            dist.barrier()
        if rank == 0:
            print('request groups: 3 topologies, 4 ranks, collective and rebuild passed', flush=True)
    finally:
        state.destroy_distributed_environment()
        reset_context()


if __name__ == '__main__':
    main()
