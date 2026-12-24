"""Request-owned native input view mappings for Data Flow workers."""

import json

def plan_request_input_views(manager, packet_values, rank, info):
    """Retain native reader mappings through the scheduler's terminal fence."""
    import torch
    from omni_flow.data_flow.client.forward.external import CONSUMERS, select_consumer, grant_tensor
    from ._accelerator import current_stream_handle
    groups, selected = {}, {}

    def collect(value):
        if isinstance(value, dict):
            if "__native_inline_tensor__" in value:
                return
            if "native_sharded_tmp" in value:
                sharded = value["native_sharded_tmp"]
                for entry in sharded.get("shards", ()):
                    meta = select_consumer(entry, rank)
                    device = torch.device(meta["device"])
                    key = (str(device), bool(meta["native_tmp"]["read_only"]))
                    cap = meta["native_tmp"]["capability"]
                    groups.setdefault(key, {})[json.dumps(cap, sort_keys=True)] = cap
                    selected[id(entry)] = meta
                return
            if "native_tmp" in value or CONSUMERS in value:
                meta = select_consumer(value, rank)
                device = torch.device(meta["device"])
                key = (str(device), bool(meta["native_tmp"]["read_only"]))
                cap = meta["native_tmp"]["capability"]
                groups.setdefault(key, {})[json.dumps(cap, sort_keys=True)] = cap
                selected[id(value)] = meta
            else:
                for child in value.values(): collect(child)
        elif isinstance(value, (tuple, list)):
            for child in value: collect(child)
    collect(packet_values)
    info["native_input_bindings"] = bindings = []
    info["native_input_claims"] = claims = []
    preparations = []
    for (name, read_only), capabilities in groups.items():
        device = torch.device(name)
        stream = current_stream_handle(device, default=0)
        wire = json.dumps(list(capabilities.values()))
        bindings.append(wire)
        preparations.append((wire, device.index or 0, device.type == "cpu", stream, read_only))

    def resolve_prepared():
        by_capability = {}
        info["native_input_checkpoints"] = checkpoints = []
        for ((name, _), capabilities), (_, ordinal, host, stream, read_only) in zip(groups.items(), preparations):
            # This stream identifies the prepared registry binding, not the
            # current compute thread. Consumer completion is fenced by the
            # caller before releasing this retained claim.
            for key in capabilities:
                claim = manager._native_client.claim_workspace_grant(key, ordinal=ordinal,
                    host=host, stream=stream, read_only=read_only)
                claims.append(claim)
                if info.get("native_input_retained") and not host:
                    checkpoints.append((claim.grant, name))
                by_capability[key] = claim
        views = []
        info["native_input_views_held"] = views
        import base64
        dtype_map = {
            "bool": torch.bool, "u8": torch.uint8, "i8": torch.int8,
            "i16": torch.int16, "i32": torch.int32, "i64": torch.int64,
            "f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32,
            "f64": torch.float64,
        }
        def resolve(value):
            if isinstance(value, dict):
                inline = value.get("__native_inline_tensor__")
                if inline is not None:
                    dtype = dtype_map[inline["dtype"]]
                    shape = tuple(int(dim) for dim in inline["shape"])
                    raw = base64.b64decode(inline["b64"])
                    if not raw:
                        return torch.empty(shape, dtype=dtype)
                    return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)
                sharded = value.get("native_sharded_tmp")
                if sharded is not None:
                    from omni_flow.data_flow.client.sharded_tmp import (
                        ShardSpec,
                        ShardedTmpHandle,
                        ShardedTmpMeta,
                    )
                    specs = []
                    buffers = []
                    for entry in sharded.get("shards", ()):
                        meta = selected[id(entry)]
                        descriptor = meta["native_tmp"]
                        claim = by_capability[json.dumps(descriptor["capability"], sort_keys=True)]
                        tensor = grant_tensor(claim.grant, descriptor["index"], descriptor["spec"])
                        views.append(tensor)
                        row_start = int(entry["row_start"])
                        row_end = int(entry["row_end"])
                        valid_rows = row_end - row_start
                        padded_rows = int(entry.get("padded_rows", valid_rows))
                        specs.append(ShardSpec(
                            shard_index=int(entry.get("shard_index", len(specs))),
                            device=str(entry.get("device", meta["device"])),
                            row_start=row_start,
                            row_end=row_end,
                            padded_rows=padded_rows,
                            pad_rows=max(0, padded_rows - valid_rows),
                            pool=entry.get("pool"),
                            name=entry.get("name"),
                            cache_key=entry.get("cache_key"),
                        ))
                        buffers.append(tensor)
                    sharded_meta = ShardedTmpMeta(
                        shape=tuple(int(d) for d in sharded.get("shape", ())),
                        dtype=str(sharded.get("dtype", "")),
                        shards=tuple(specs),
                        axis=int(sharded.get("axis", 0)),
                        row_bytes=int(sharded.get("row_bytes", 0)),
                        base_cache_key=sharded.get("base_cache_key"),
                    )
                    return ShardedTmpHandle(specs, buffers, meta=sharded_meta)
                meta = selected.get(id(value))
                if meta is not None:
                    descriptor = meta["native_tmp"]
                    claim = by_capability[json.dumps(descriptor["capability"], sort_keys=True)]
                    tensor = grant_tensor(claim.grant, descriptor["index"], descriptor["spec"])
                    views.append(tensor)
                    return tensor
                return {key: resolve(child) for key, child in value.items()}
            if isinstance(value, list): return [resolve(child) for child in value]
            if isinstance(value, tuple): return tuple(resolve(child) for child in value)
            return value
        return resolve(packet_values), None

    return preparations, resolve_prepared


def prepare_request_input_views_steps(manager, packet_values, rank, info):
    from omni_flow.utils.native_runtime.calls import native_call
    bindings, resolve = plan_request_input_views(manager, packet_values, rank, info)
    if bindings:
        yield native_call(manager._native_client, "prepare_workspace_grants_batch", bindings=bindings)
    return resolve()


def close_request_input_views_steps(manager, info):
    from omni_flow.utils.native_runtime.calls import native_call
    if "native_input_bindings" not in info:
        return
    if info.get("native_input_checkpoint_recorded"):
        for grant, _ in info.get("native_input_checkpoints", ()):
            yield native_call(grant, "wait_checkpoint")
    info.pop("native_input_checkpoints", None)
    info.get("request_cache_input_tensors", {}).clear()
    info.get("native_input_views_held", []).clear()
    for claim in info.get("native_input_claims", ()):
        claim.finish()
    info["native_input_claims"] = []
    if info.get("native_input_retained"):
        info.pop("native_input_bindings", None)
        return
    failures = []
    for wire in info["native_input_bindings"]:
        try:
            yield native_call(manager._native_client, "finish_workspace_grants", capabilities=wire)
        except BaseException as error:
            failures.append(error)
    if failures:
        raise BaseExceptionGroup("prepared input mappings did not drain", failures)
    info.pop("native_input_bindings", None)


def close_history_ranges_steps(manager, info):
    from omni_flow.utils.native_runtime.calls import native_call
    info.pop("history_read_ranges", None)
    for claim in info.get("native_history_claims", {}).values():
        claim.finish()
    info["native_history_claims"] = {}
    failures = []
    for wire in info.get("native_history_bindings", ()):
        try:
            yield native_call(manager._native_client, "finish_workspace_grants", capabilities=wire)
        except BaseException as error:
            failures.append(error)
    if failures:
        raise BaseExceptionGroup("history page mappings did not drain", failures)
    # Export creates reader jobs even for fields/ranges this worker never imports.
    # The original Rust request ledger owns revocation and physical completion.
    capabilities = [batch["capability"]
        for value in info.get("history_read_descriptors", {}).values()
        if isinstance(value, dict) and value.get("native_history")
        for batch in value["grants"]]
    if capabilities:
        yield native_call(manager._native_client, "release_native_readers",
            capabilities=json.dumps(capabilities))
    info.pop("history_read_descriptors", None)
    info.pop("native_history_bindings", None)
