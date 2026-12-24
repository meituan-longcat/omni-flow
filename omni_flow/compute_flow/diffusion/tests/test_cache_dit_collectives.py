"""Two-rank fault injection: different local cache state must not diverge."""
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from ..backends.torch.cache_dit_state import TorchCacheDitState
from omni_flow.compute_flow.utils.modeling.parallel import TensorParallelContext


def _worker(rank, path):
    dist.init_process_group('gloo', init_method='file://' + path, rank=rank,
                            world_size=2, timeout=timedelta(seconds=20))
    try:
        group = TensorParallelContext.from_torch_distributed()
        state = TorchCacheDitState(1, 0, .1, 0)
        x = torch.ones(2, 3)
        for step, kind in enumerate(('initial', 'reuse', 'miss', 'layout', 'forced', 'nan')):
            if kind == 'miss' and rank == 0:
                state.clear_features()
            probe = torch.ones(1 if kind == 'layout' and rank == 0 else 2, 3)
            if kind == 'nan' and rank == 1:
                probe.fill_(float('nan'))
            decision = state.observe(probe, step_index=step,
                                     force_refresh=kind == 'forced' and rank == 1, reducer=group)
            assert decision.skip == (kind == 'reuse')
            if not decision.skip:
                state.publish(probe, probe + 2)
        invalid = TensorParallelContext(world_size=3, rank=rank, process_group=dist.group.WORLD)
        try:
            invalid.all_reduce(x)
        except ValueError:
            pass
        else:
            raise AssertionError('mismatched TP group accepted')
    finally:
        dist.destroy_process_group()


def test_cache_dit_refresh_consensus_on_asymmetric_rank_state(tmp_path):
    mp.spawn(_worker, args=(str(tmp_path / 'cache-dit-init'),), nprocs=2, join=True)
