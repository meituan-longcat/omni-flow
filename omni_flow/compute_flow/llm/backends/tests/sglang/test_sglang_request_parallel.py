"""Resource groups include cooperative CP/PP ranks and isolate DP requests."""
import pytest

from sglang.srt.distributed.request_parallel import request_group_ranks


@pytest.mark.parametrize('tp,pp,dp,stages,replicas', [
    (4, 1, 2, [[0, 1], [2, 3]], [[0, 1], [2, 3]]),
    (2, 2, 2, [[0], [1], [2], [3]], [[0, 2], [1, 3]]),
    (4, 2, 2, [[0, 1], [2, 3], [4, 5], [6, 7]], [[0, 1, 4, 5], [2, 3, 6, 7]]),
    (2, 2, 1, [[0, 1], [2, 3]], [[0, 1, 2, 3]]),
])
def test_request_partition_preserves_cp_and_pipeline_peers(tp, pp, dp, stages, replicas):
    assert request_group_ranks(tp, pp, dp) == stages
    for groups in (stages, replicas):
        assert sorted(rank for group in groups for rank in group) == list(range(tp * pp))
    for stage in stages:
        assert sum(set(stage) <= set(replica) for replica in replicas) == 1


@pytest.mark.parametrize('dimensions', [(0, 1, 1), (2, -1, 1), (3, 1, 2), (2, 1, 0), (True, 1, 1)])
def test_request_partition_rejects_invalid_dimensions(dimensions):
    with pytest.raises(ValueError):
        request_group_ranks(*dimensions)
