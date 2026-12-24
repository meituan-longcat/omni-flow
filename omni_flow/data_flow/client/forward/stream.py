"""Request-prepared output mappings; callbacks only describe completed rows."""
import json

from omni_flow.data_flow.client.forward.external import grant_tensor
from omni_flow.data_flow.client.resources import _spec

class PreparedOutputTensors(dict):
    """Tensor mapping plus cross-process allocation descriptors; no owner state."""
    def __init__(self, tensors, allocations_by_rank, transport_tensors=None):
        super().__init__(tensors)
        self.allocations_by_rank = allocations_by_rank
        # Only an actual business override needs adaptation into its targets.
        self.transport_tensors = transport_tensors


def plan_output_grant_groups(manager, authorities, rank, info):
    """Claim admitted output grants without exporting views that block native copies.

    Returned field descriptors borrow the same request-owned workspace claims
    as ordinary output tensors. Native preparation and cleanup remain shared.
    """
    groups = {}
    for group, authority in authorities.items():
        value = json.loads(authority)
        if value.get("format") != "prepared_stream_v1":
            raise ValueError("output stream requires a prepared request allocation")
        groups[group] = value["allocations_by_rank"][rank]
    capabilities = list({json.dumps(field["capability"], sort_keys=True): field["capability"]
                         for fields in groups.values() for field in fields.values()}.values())
    retained_groups = set(info.get("native_output_retained_groups", ()))
    retained, transient = {}, {}
    for group, fields in groups.items():
        destination = retained if group in retained_groups else transient
        for field in fields.values():
            capability = field["capability"]
            destination[json.dumps(capability, sort_keys=True)] = capability
    if retained.keys() & transient.keys():
        raise ValueError("retained and activation output groups share an allocation")
    # Retain partial imports before the first await. All group views belong to
    # this one existing request cleanup scope, not to independent writer claims.
    info["native_output_capabilities"] = json.dumps(capabilities)
    info["native_output_close_capabilities"] = json.dumps(list(transient.values()))
    info["native_output_claims"] = claims = []
    info["native_output_grant_groups"] = grants_by_group = {}
    bindings = [(info["native_output_capabilities"], 0, True, 0, False)] if capabilities else []
    def resolve_prepared():
        by_capability = {}
        for capability in capabilities:
            key = json.dumps(capability, sort_keys=True)
            claim = manager._native_client.claim_workspace_grant(
                key, ordinal=0, host=True, stream=0)
            claims.append(claim)
            by_capability[key] = claim.grant
        for group, fields in groups.items():
            grants_by_group[group] = descriptors = {}
            for name, field in fields.items():
                grant = by_capability[json.dumps(field["capability"], sort_keys=True)]
                descriptors[name] = dict(grant=grant, index=field["index"], spec=field["spec"])
        return grants_by_group
    return bindings, resolve_prepared


def plan_compute_buffer_groups(manager, authorities, rank, info, *, tensor_groups=None):
    """Claim all groups once; map only fields consumed through Tensor views.

    Unmapped groups remain in native_output_grant_groups for native copies.
    They share preparation, ownership and cleanup with the mapped groups.
    """
    selected = set(authorities) if tensor_groups is None else set(tensor_groups)
    if not selected <= set(authorities):
        raise ValueError("tensor output group is not declared")
    # Reservation is allocation-wide: even a view of a different field prevents
    # native copying. Admission must put copy targets in a separate allocation.
    if selected and selected != set(authorities):
        mapped, copied = set(), set()
        for group, authority in authorities.items():
            target = mapped if group in selected else copied
            fields = json.loads(authority)["allocations_by_rank"][rank]
            target.update(json.dumps(field["capability"], sort_keys=True) for field in fields.values())
        if mapped & copied:
            raise ValueError("native copy outputs must not share mapped output grants")
    bindings, resolve_grants = plan_output_grant_groups(manager, authorities, rank, info)
    info["native_output_tensor_groups"] = tensors_by_group = {}
    def resolve_prepared():
        for group, fields in resolve_grants().items():
            if group not in selected:
                continue
            tensors_by_group[group] = tensors = {}
            for name, field in fields.items():
                tensors[name] = grant_tensor(field["grant"], field["index"], field["spec"])
        return tensors_by_group
    return bindings, resolve_prepared


def plan_compute_buffers(manager, authority, rank, info):
    bindings, resolve = plan_compute_buffer_groups(manager, {"outputs": authority}, rank, info)
    def resolve_prepared():
        tensors = resolve()["outputs"]
        info["output_tensors"] = tensors
        return tensors
    return bindings, resolve_prepared


def prepare_compute_buffers_steps(manager, authority, rank, info):
    from omni_flow.utils.native_runtime.calls import native_call
    bindings, resolve = plan_compute_buffers(manager, authority, rank, info)
    if bindings:
        yield native_call(manager._native_client, "prepare_workspace_grants_batch", bindings=bindings)
    return resolve()


def close_compute_buffers_steps(manager, info):
    from omni_flow.utils.native_runtime.calls import native_call
    capabilities = info.get("native_output_capabilities")
    if capabilities is None:
        return
    info.get("output_tensors", {}).clear()
    for tensors in info.get("native_output_tensor_groups", {}).values():
        tensors.clear()
    info.pop("native_output_tensor_groups", None)
    for fields in info.get("native_output_grant_groups", {}).values():
        fields.clear()
    info.pop("native_output_grant_groups", None)
    for claim in info.get("native_output_claims", ()):
        claim.finish()
    info["native_output_claims"] = []
    close_capabilities = info.pop("native_output_close_capabilities", capabilities)
    if json.loads(close_capabilities):
        yield native_call(manager._native_client, "finish_workspace_grants", capabilities=close_capabilities)
    info.pop("native_output_capabilities", None)


def export_stream(manager, request, tensors, session_id=None):
    rows = {len(value) for value in tensors.values()}
    if len(rows) != 1:
        raise ValueError("output stream fields require identical row budgets")
    count = rows.pop()
    if count == 0:
        return None
    if not isinstance(tensors, PreparedOutputTensors):
        raise ValueError("output tensors must be prepared before stream export")
    return json.dumps(dict(format="prepared_stream_v1", names=list(tensors),
        specs=[_spec(t.shape, t.dtype) for t in tensors.values()],
        max_rows=count, allocations_by_rank=tensors.allocations_by_rank))


def publish_rows_batch(manager, items):
    results = []
    for authority, _tensors, start, end in items:
        try:
            value = authority if isinstance(authority, dict) else json.loads(authority)
            if value.get("format") != "prepared_stream_v1":
                raise ValueError("output callback requires a prepared request allocation")
            if not 0 <= start < end <= value["max_rows"]:
                raise ValueError("prepared output callback outside declared schema/range")
            results.append(dict(format="prepared_stream_v1", start=start, end=end,
                                names=value["names"]))
        except Exception as error:
            results.append(error)
    return results


async def consume_rows_async(manager, packet, tensors):
    return await consume_rows_batch_async(manager, [packet], tensors)


async def consume_rows_batch_async(manager, packets, tensors, *, expected_start=None):
    """Validate one callback natively; adapt custom targets once on compute."""
    import omni_flow_data_flow_v2_native as native
    if not packets:
        return 0 if expected_start is None else expected_start
    if not isinstance(tensors, PreparedOutputTensors):
        raise ValueError("prepared output notification does not match original request buffers")
    start, end = native.plan_output_rows(packets,
        [(name, len(tensor)) for name, tensor in tensors.items()], expected_start)
    if start != end and tensors.transport_tensors is not None:
        from omni_flow.utils.native_runtime.calls import run_async
        from omni_flow.compute_flow.utils.resource_program import capture_compute_context, compute_call
        def copy():
            yield compute_call(_copy_prepared_rows, tensors.transport_tensors, tensors, start, end)
        with capture_compute_context(reuse_existing=True):
            await run_async(copy(), native)
    return end


def _copy_prepared_rows(source, targets, start, end):
    for name, target in targets.items():
        target[start:end].copy_(source[name][start:end])


def prepare_output_groups_steps(manager, request, session, groups, participants, *, field_producers=None):
    """Allocate independent output schemas in one request-owned native batch."""
    from omni_flow.utils.native_runtime.calls import adapter_call
    if type(participants) is not int or participants < 1:
        raise ValueError("output worker count must be a positive integer")
    names = {name for fields, _ in groups.values() for name, _, _ in fields}
    if field_producers is not None and set(field_producers) != names:
        raise ValueError("output producer declaration must cover every field exactly")
    producers = {}
    for name in names:
        ranks = tuple(range(participants)) if field_producers is None else tuple(field_producers[name])
        if (not ranks or any(type(rank) is not int or not 0 <= rank < participants for rank in ranks)
                or len(set(ranks)) != len(ranks)):
            raise ValueError("output producers must be distinct valid worker ranks")
        producers[name] = tuple(sorted(ranks))
    specs, locations = [], {}
    for group, (fields, rows) in groups.items():
        locations[group] = []
        for name, dtype, shape in fields:
            locations[group].append((name, len(specs)))
            specs.append(dict(param_name=name, req_id=request, session_id=session,
                shape=(rows, *shape), dtype=dtype, device="cpu", participants=len(producers[name]) + 1,
                producer_ranks=producers[name]))
    if len({spec["param_name"] for spec in specs}) != len(specs):
        raise ValueError("output groups require distinct allocation names")
    tensors = (yield adapter_call(manager, "create_outputs", specs)) if specs else []
    if len(tensors) != len(specs) or any(tensor is None for tensor in tensors):
        raise RuntimeError("native output batch returned incomplete tensor coverage")
    result = {}
    for group, fields in locations.items():
        layouts = []
        for rank in range(participants):
            layout = {}
            for name, index in fields:
                if rank not in producers[name]:
                    continue
                allocation = tensors[index].__data_flow_v2_peer_allocation__
                layout[name] = dict(capability=allocation["capabilities"][producers[name].index(rank)],
                    index=allocation["index"], spec=allocation["spec"])
            layouts.append(layout)
        result[group] = PreparedOutputTensors(
            {name: tensors[index] for name, index in fields}, layouts)
    return result


def prepare_output_tensors_steps(manager, request, session, fields, rows, participants, *, field_producers=None):
    groups = yield from prepare_output_groups_steps(manager, request, session,
        {"outputs": (fields, rows)}, participants, field_producers=field_producers)
    return groups["outputs"]


async def prepare_output_groups_async(manager, request, session, groups, participants, *, field_producers=None):
    from omni_flow.utils.native_runtime.calls import run_async
    import omni_flow_data_flow_v2_native as native
    return await run_async(prepare_output_groups_steps(manager, request, session, groups, participants,
        field_producers=field_producers), native)
