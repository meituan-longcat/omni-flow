"""Startup binding of an existing SGLang CPU ProcessGroup; no runtime polling."""


def bind_original_cpu_group(group):
    import torch.distributed as dist
    import omni_flow_data_flow_v2_native as native
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    if type(group) is not GroupCoordinator or group.cpu_group is None:
        raise TypeError("native control requires the actual GroupCoordinator CPU group")
    members = list(dist.get_process_group_ranks(group.cpu_group))
    rank = dist.get_rank(group.cpu_group)
    if (members != list(group.ranks) or rank != group.rank_in_group
            or len(members) != group.world_size):
        raise ValueError("native control original group membership/rank/topology differs")
    service = None
    if len(members) > 1:
        provider = getattr(native, "NativeCollectiveGroup", None)
        if provider is None:
            raise RuntimeError("multi-rank control requires a torch-collective matched native build")
        service = provider(group.cpu_group, members, rank).export_service()
    return members, rank, service
