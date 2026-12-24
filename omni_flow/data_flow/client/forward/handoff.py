"""Parameter adapters for the native request producer and worker guards.

The guards retain preparation outcomes before notifying an observer. Python
holds borrowed handles only; native ownership survives a cancelled await.
"""
import json
import torch

from omni_flow.data_flow.client.resources import _device
from omni_flow.utils.native_runtime.calls import native_call, run_async
from ._accelerator import current_stream_handle, stream_handle


class PreparedForwardAccess:
    """Compute-side stream adapter over an already authorized native guard."""

    def __init__(self, guard, device):
        self.guard = guard
        self.device = torch.device(_device(device))

    @property
    def recorded(self):
        return self.guard.recorded

    def bind_stream(self):
        stream = current_stream_handle(self.device)
        self.guard.bind_stream(stream)

    def record_completion(self, stream=None, *, async_completion=False):
        # This records an event/submits native completion; it never joins IO.
        self.guard.record_completion(stream_handle(stream))

    def poll(self):
        return self.guard.poll()

    async def wait_async(self, timeout=None):
        import omni_flow_data_flow_v2_native as native
        if timeout is not None:
            raise ValueError("prepared forward completion requires an unbounded physical drain")
        def steps():
            yield native_call(self.guard, "wait_completion")
        await run_async(steps(), native)


def _worker_descriptors(omni, pools):
    """Select locally registered pools from native writer-group descriptors."""
    held = bool(omni.get("session_hold", False))
    descriptor = omni.get("native_forward_handoff")
    if isinstance(descriptor, dict) and descriptor.get("version") == 2:
        groups = descriptor.get("groups")
        if not isinstance(groups, list) or not groups:
            raise ValueError("grouped forward requires native writer groups")
        result, seen = [], set()
        for group in groups:
            local = [pool for pool in group["pools"] if pool in pools]
            if not local:
                continue
            schema = group["resource_group"]
            if len(set(local)) != len(local) or (seen.intersection(local) and not (held and schema["kind"] == "token_pages")):
                raise ValueError("native writer groups overlap worker pools")
            if schema["kind"] not in ("token_pages", "state_slots", "window_pages"):
                raise NotImplementedError("engine tables for this resource kind are not connected")
            result.append((group["handoff"], local, schema))
            seen.update(local)
        if seen != set(pools):
            raise ValueError("native writer groups do not cover worker pools")
        if len({schema["group_id"] for _, _, schema in result if schema["kind"] == "token_pages"}) != 1:
            raise NotImplementedError("page-forward requires exactly one local token-page writer")
        return result
    descriptors = omni.get("native_forward_handoffs") if held else (
        [descriptor] if descriptor is not None else [])
    if not descriptors:
        raise RuntimeError("external KV request lacks a prepared producer handoff")
    return [(item, pools, None) for item in descriptors]


def token_page_pools(omni, pools):
    """Select the token table's pool domain before projecting transport slots.

    State/window assignments remain in their own native group descriptors.
    An aligned handoff retains its existing all-component table contract.
    """
    descriptor = omni.get('native_forward_handoff')
    if not isinstance(descriptor, dict) or descriptor.get('version') != 2:
        return list(pools)
    groups = _worker_descriptors(omni, pools)
    return next(local for _, local, schema in groups if schema['kind'] == 'token_pages')


def plan_worker(runner, request, omni, workspace_bindings=()):
    """Describe original worker borrows locally, before submitting any MM IO."""
    request_rank = getattr(runner, "request_rank", runner.tp_rank)
    device = torch.device(_device(getattr(runner, "run_device", "cpu")))
    descriptors = omni.get("native_activation_fences", [])
    if not isinstance(descriptors, list) or any(not isinstance(item, dict)
            or set(item) != {"capabilities"} or not isinstance(item["capabilities"], str)
            for item in descriptors):
        raise ValueError("activation fences require native capability descriptors")
    omni["native_activation_accesses"] = request.native_activation_accesses = []
    native = dict(device=device, ordinal=device.index or 0, host=device.type == "cpu",
        stream=current_stream_handle(device, default=0),
        rank=request_rank, activation_capabilities=[item["capabilities"] for item in descriptors],
        bindings=list(workspace_bindings), guards=[])
    if not runner._kv_pool_enabled():
        return native, None
    held_session = bool(omni.get("session_hold", False))
    client = runner.params_manager._native_client
    pools = [row["pool"] for row in runner.params_manager.model_manifests["kv_cache"]["components"]]
    guards, accesses, activations = [], [], []
    omni["native_forward_guards"] = request.native_forward_guards = guards
    omni["native_request_accesses"] = request.native_request_accesses = accesses
    omni["native_worker_activations"] = request.native_worker_activations = activations
    omni["native_component_placements"] = []
    request.native_forward_accesses = []
    request.native_forward_producers = []
    request.native_session_hold = held_session
    prefix = int(omni["prefix_len"])
    request.native_request_end = prefix
    omni["native_handoff_prepared"] = request.native_handoff_prepared = False
    previous_stop, records = {}, []
    for descriptor, group_pools, schema in _worker_descriptors(omni, pools):
        publishable = schema is None or schema["kind"] == "token_pages"
        first = int(descriptor["first"]) if held_session else prefix // runner.page_size
        slots = list(descriptor["slots"]) if held_session else list(omni["slots"])[first:]
        key = tuple(group_pools)
        if held_session and publishable:
            if not slots or first < 0 or (key in previous_stop and first != previous_stop[key]):
                raise RuntimeError("held writer spans must cover contiguous original slots")
            previous_stop[key] = first + len(slots)
        guard = client.held_forward_worker(descriptor["ticket"], request_rank) if held_session else None
        newly_created = guard is None
        if newly_created:
            delegate = json.loads(descriptor["ticket"]).get("publication_delegate") if omni["sequence_has_history"] else request_rank
            if type(delegate) is not int or delegate < 0:
                raise ValueError("history producer lacks its publication delegate")
            guard = client.forward_worker_guard(descriptor["authority"], descriptor["ticket"],
                descriptor["capabilities"], group_pools, rank=request_rank, ordinal=device.index or 0,
                host=device.type == "cpu", sequence_has_history=bool(omni["sequence_has_history"]),
                import_lease=request_rank == delegate, resources=runner.params_manager._resources)
            guards.append(guard)
            omni["native_forward_guard"] = request.native_forward_guard = guards[0]
            native["guards"].append(guard)
        records.append((descriptor, group_pools, schema, publishable, first, slots, guard, newly_created))
    return native, records


def finish_worker(runner, request, omni, records):
    """Bind ready native handles and slot projections; never imports or waits."""
    if records is None:
        return
    held_session = bool(omni.get("session_hold", False))
    request_rank = getattr(runner, "request_rank", runner.tp_rank)
    prefix = int(omni["prefix_len"])
    guards = request.native_forward_guards
    accesses = request.native_request_accesses
    activations = request.native_worker_activations
    for descriptor, group_pools, schema, publishable, first, slots, guard, newly_created in records:
        if newly_created and held_session:
            guard.prepare_checkpoints()
            guard.retain()
        if held_session:
            if publishable:
                guard.bind_span(first, runner.page_size, slots)
                slots = list(guard.slots)
                if list(omni["slots"])[first:first + len(slots)] != slots:
                    raise RuntimeError("held writer local slots differ from engine slots")
                activation = guard.begin_activation(max(first * runner.page_size,
                    min(prefix, (first + len(slots)) * runner.page_size)))
            else:
                guard.bind_resource_group(schema["group_id"])
                slots = list(guard.slots)
                activation = guard.begin_activation(prefix)
            activations.append(activation)
        if not newly_created:
            # Lookup only borrows the session's writer. Until begin_activation
            # succeeds this request owns no activation and must not close the
            # writer on a conflicting span/cursor or concurrent-use failure.
            # These local bindings do not suspend; the original native owner
            # establishes exclusion before entering our cleanup list.
            guards.append(guard)
            omni["native_forward_guard"] = request.native_forward_guard = guards[0]
        component_placements = guard.component_placements(group_pools, request_rank)
        omni["native_component_placements"].append(component_placements)
        if schema is not None and any(
                row.resource_group != schema["group_id"] or row.resource_kind != schema["kind"]
                for row in component_placements):
            raise ValueError("prepared component resource group differs from native handoff")
        # This page-forward adapter still exposes one engine token table.
        # Keep independent component identities, but never silently project
        # incompatible groups onto the first component's physical slots.
        if component_placements:
            first_component = component_placements[0]
            if any((row.slots, row.canonical_positions, row.position_space) !=
                   (first_component.slots, first_component.canonical_positions,
                    first_component.position_space) for row in component_placements[1:]):
                raise NotImplementedError("page-forward requires separate engine tables for independent component placements")
        if publishable:
            guard.bind_completion_templates(int(descriptor["first"]),
                descriptor["completion_templates"])
        access = PreparedForwardAccess(guard, runner.run_device)
        omni["participant_rank"] = guard.participant_rank
        if not publishable:
            first, slots = 0, list(guard.slots)
        elif not held_session and not omni["sequence_has_history"]:
            # Non-held guards expose the complete local table. A held guard
            # already projected its producer span above; preserve the request's
            # full table and do not apply its absolute offset a second time.
            omni["slots"] = list(guard.slots)
            slots = list(omni["slots"])[first:]
        accesses.append(dict(
            access=access, guard=guard, activation=activation if held_session else None,
            producer=guard.producer if guard.publication_delegate else None,
            publication=guard.publication if guard.publication_delegate else None,
            first=first, end=prefix, slots=slots, rank=guard.participant_rank,
            component_placements=component_placements,
            resource_group=None if schema is None else schema["group_id"],
            resource_kind="token_pages" if schema is None else schema["kind"],
            publishable=publishable, device=str(runner.run_device)))
        request.native_forward_accesses.append(access)
        if accesses[-1]["producer"] is not None:
            request.native_forward_producers.append(accesses[-1]["producer"])
    primary = next(span for span in accesses if span["publishable"])
    omni["native_request_access"] = primary
    omni["native_forward_guard"] = primary["guard"]
    omni["native_handoff_prepared"] = True
    borrow_worker_handoff(request, omni)



def prepare_worker_steps(runner, request, omni, workspace_bindings=()):
    """Single-row adapter over the same native batch contract used by serving."""
    from omni_flow.data_flow.client.forward import NativeForwardAccess
    native, records = plan_worker(runner, request, omni, workspace_bindings)
    if native["guards"] or native["bindings"] or native["activation_capabilities"]:
        outcomes = yield native_call(runner.params_manager._native_client, "prepare_compute_borrows", rows=[native])
        views, errors = outcomes[0][:2]
        request.native_activation_accesses.extend(view for view in views if not isinstance(view, BaseException))
        NativeForwardAccess._check_errors([*errors, *(view for view in views if isinstance(view, BaseException))])
    finish_worker(runner, request, omni, records)


def borrow_worker_handoff(request, omni):
    """Transfer only local references from the transport object to Req."""
    request.native_activation_accesses = omni.get("native_activation_accesses", [])
    request.native_worker_activations = omni.get("native_worker_activations", [])
    guard = omni.get("native_forward_guard")
    if guard is None:
        return
    request.native_handoff_prepared = bool(omni.get("native_handoff_prepared", False))
    request.native_forward_guard = guard
    request.native_forward_guards = omni.get("native_forward_guards", [guard])
    held = omni.get("native_request_access")
    if held is not None:
        accesses = omni.get("native_request_accesses", [held])
        request.native_request_access = held
        request.native_request_accesses = accesses
        request.native_request_end = int(omni["prefix_len"])
        request.native_session_hold = bool(omni.get("session_hold", False))
        request.native_forward_accesses = [item["access"] for item in accesses]
        request.native_forward_producers = [item["producer"] for item in accesses
                                            if item["producer"] is not None]
        request.native_publication = guard.publication if held["producer"] is not None else None


async def native_guard_call(guard, operation, **kwargs):
    import omni_flow_data_flow_v2_native as native
    def steps():
        return (yield native_call(guard, operation, **kwargs))
    return await run_async(steps(), native)


def close_producer_steps(guard, *, cancel=False, discard_private=False):
    """Drain a terminal writer, optionally retiring its unpublished private tail.

    The caller must first join the scheduler/compute owner. Ephemeral requests
    have no backend publication to retire that tail; finish_private supplies the
    same native completion fence without making private KV reusable.
    """
    from omni_flow.utils.native_runtime.calls import completion_call
    if discard_private and not cancel:
        receipt = yield native_call(guard.producer, "finish_private")
        yield completion_call(receipt)
    yield native_call(guard, "close", cancel=cancel)


def preserves_resource_group(request, group_id):
    """Query the original native activation; never infer reuse from session IDs."""
    spans = [span for span in getattr(request, "native_request_accesses", ())
             if span.get("resource_group") == group_id]
    if not spans:
        return False
    if len(spans) != 1:
        raise ValueError("state preservation requires one original resource-group writer")
    activation = spans[0].get("activation")
    return activation is not None and activation.preserves_state(group_id)
