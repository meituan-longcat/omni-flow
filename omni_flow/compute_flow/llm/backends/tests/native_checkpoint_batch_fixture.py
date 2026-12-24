"""Actual model pools, generation Entry and native checkpoint copy receipts.

This fixture constructs request data/startup numerical planes only. The driver
selects resident slots, capture rows, restore grants and all physical fences.
The optional standalone SDK prefix preparation is offline test-data creation;
it supplies static ResourceDemand, never a Python resource callback.
"""
import asyncio
import gc
import json
from types import SimpleNamespace

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from .native_request_batch_fixture import NativeBatchFixture, native_spec
from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
from omni_flow.data_flow.client.protocol.sequence import PrepareRequest, ResourceDemand


class NativeCheckpointFixture(NativeBatchFixture):
    token_page_count = 8
    state_page_count = 8
    window_page_count = 8
    window_size = 0
    state_workspace_slots = 1
    state_group_by_field = {}
    state_padding_count = 1
    page_size = 128  # Endpoints 64/65 do not manufacture a token-page publication.
    field_names = ("layer.2.conv.0", "layer.2.temporal.0",
                   "layer.7.conv.0", "layer.7.temporal.0")

    def __init__(self):
        super().__init__(generation_startup=self._startup)
        self.handles, self.planes, self.prepared, self.producers = [], {}, [], []
        self.drivers = []
        self.cancelled_producer_tickets = set()
        self.request_producer_metadata = {}

    def _startup(self, fixture):
        assert fixture is self
        resource = dict(name="checkpoint-layout", parameter="checkpoint-layout", revision="v1",
            schema="f32", layout="native-checkpoint-test", components=[])
        self.model = self.client.model_pools(json.dumps(dict(resource=resource)))
        for field in ("tokens", *self.field_names):
            state = field != "tokens"
            group_id = self.state_group_by_field.get(field, "linear_state") if state else "full"
            layout = dict(version=2, sub_axes=[[field]], slice_axes=[["0"]],
                tensor=dict(page_size=1 if state else self.page_size, mid_shape=[],
                    post_shape=[2, 3] if state else [1], dtype="f32",
                    dummy_prefix_rows=1 if state else self.page_size, sliding_window=None),
                codec=dict(kind="l1_block"))
            handle = self.model.add_component(json.dumps(dict(layout=layout, canonical_layout=layout,
                page_count=self.state_page_count if state else self.token_page_count,
                device=None, slot_group=(group_id if self.state_group_by_field else "linear") if state else "tokens",
                resource_group=dict(group_id=group_id,
                    kind="state_slots" if state else "token_pages", same_slots=state))))
            self.handles.append(handle)
            if state:
                self.planes[field] = torch.utils.dlpack.from_dlpack(handle.dlpack())
        self.window_plane = None
        if self.window_size:
            layout = dict(version=2, sub_axes=[["window"]], slice_axes=[["0"]],
                tensor=dict(page_size=self.page_size, mid_shape=[], post_shape=[1], dtype="f32",
                    dummy_prefix_rows=self.page_size, sliding_window=self.window_size),
                codec=dict(kind="l1_block"))
            handle = self.model.add_component(json.dumps(dict(layout=layout, canonical_layout=layout,
                page_count=self.window_page_count, device=None, slot_group="window",
                resource_group=dict(group_id=f"window:{self.window_size}", kind="window_pages", same_slots=False))))
            self.handles.append(handle)
            self.window_plane = torch.utils.dlpack.from_dlpack(handle.dlpack())
        from test_native_client import seal_model
        self.manifest = json.loads(seal_model(self.model))
        self.padding = asyncio.run(self._call(self.model, "reserve_padding",
            counts_json=json.dumps({handle.pool: self.state_padding_count if index else 1
                                    for index, handle in enumerate(self.handles)})))
        self.kv = dict(resource=self.manifest["resource"]["name"], component="unused", pool=None,
            rank=None, independent_groups=True,
            components=[dict(component=handle.component, pool=handle.pool,
                rank=dict(rank=0, component=index)) for index, handle in enumerate(self.handles)],
            resource_groups=[dict(group_id="full", kind="token_pages", components=[0]),
                *[dict(group_id=group_id, kind="state_slots", components=[index + 1
                       for index, field in enumerate(self.field_names)
                       if self.state_group_by_field.get(field, "linear_state") == group_id])
                  for group_id in dict.fromkeys(self.state_group_by_field.get(field, "linear_state")
                                                for field in self.field_names)]])
        if self.window_size:
            self.kv["resource_groups"].append(dict(group_id=f"window:{self.window_size}",
                kind="window_pages", components=[len(self.handles) - 1]))
        manager = SimpleNamespace(parameter_name=lambda name: "checkpoint:" + name,
            _native_client=self.client, resolve_request=self.client.resolve_request)
        self.provider = DataFlowV2Sequence(manager, dict(kv=self.kv, kv_page_size=self.page_size))
        return dict(kv_pools=[handle.pool for handle in self.handles], kv_enabled=True,
            page_size=self.page_size)

    def writer(self, *, prefill=65):
        name = f"checkpoint-parent-{len(self.prepared)}"
        self.client.begin_request(name, name)
        async def create():
            prepared = await self.provider.prepare_async(PrepareRequest(name, name,
                history=False, input_ids=tuple(range(prefill)), history_output_len=0,
                metadata={"allocation_output_tokens": 0},
                resource_demands=tuple([ResourceDemand("full", (prefill + self.page_size - 1) // self.page_size)] +
                    [ResourceDemand(group["group_id"], 1, self.state_workspace_slots)
                     for group in self.kv["resource_groups"] if group["kind"] == "state_slots"] +
                    ([ResourceDemand(f"window:{self.window_size}", 3, 4)] if self.window_size else []))))
            self.prepared.append((name, prepared))
            groups = []
            resident = None
            for group in json.loads(prepared.lease.forward_groups_json):
                pools = [component["pool"] for component in group["components"]]
                producer = self.client.forward_producer_guard(prepared.lease, group["slots"], pools[0])
                self.producers.append(producer)
                await self._call(producer, "prepare")
                # Match production Span handoffs: held requests select each
                # original group's local span, including state/window groups.
                # Top-level slots is only the engine token table projection.
                handoff = dict(authority=prepared.lease.export_forward(), ticket=producer.ticket_json,
                    capabilities=producer.capabilities_json, first=0, slots=list(group["slots"]))
                if group["resource_group"]["kind"] == "token_pages":
                    handoff.update(completion_templates=await self._call(producer, "completion_templates"))
                    token_slots = list(group["slots"])
                elif group["resource_group"]["kind"] == "state_slots":
                    # ResourceDemand makes the first logical state position
                    # resident. The actual integer is from the native receipt.
                    if group["resource_group"]["group_id"] == self.state_group_by_field.get(self.field_names[0], "linear_state"):
                        resident = group["slots"][0]
                schema = next(schema for schema in self.kv["resource_groups"]
                    if schema["group_id"] == group["resource_group"]["group_id"])
                groups.append(dict(pools=pools,
                    resource_group={key: schema[key] for key in ("group_id", "kind")}, handoff=handoff))
            assert resident is not None and resident > 0
            return dict(prefix_len=0, prefill_len=prefill, slots=token_slots,
                sequence_has_history=False, native_forward_handoff=dict(version=2, groups=groups)), resident
        return asyncio.run(create())

    def checkpoint_output(self, *, rows=2, schema=None):
        schema = schema or {name: native_spec(plane[1]) for name, plane in self.planes.items()}
        fields = {name: torch.zeros((rows, *spec["shape"]), dtype=self.planes[name].dtype)
                  for name, spec in schema.items()}
        fields["__endpoint__"] = torch.zeros((rows, 2), dtype=torch.int64)
        wire = self.outputs(fields)
        return wire, dict(native_state_output_stream=wire,
            native_state_output_names=[{name: name for name in fields}],
            native_state_checkpoint_rows=rows, native_state_checkpoint_terminal_slots=rows)

    def layout(self):
        return self.native.NativeNumericalLayout([
            (name, self.state_group_by_field.get(name, "linear_state"), None, value) for name, value in self.planes.items()], None)

    def forward_state(self, request, resident, begin, count, *, kernel, layout=None, finish=True):
        request.kv = SimpleNamespace(mamba_pool_idx=torch.tensor(resident), req_pool_idx=0)
        batch = SimpleNamespace(reqs=[request], forward_mode=ForwardMode.EXTEND,
            extend_prefix_lens_cpu=[begin], extend_seq_lens_cpu=[count], encoder_lens_cpu=None,
            encoder_cached=None, request_cache_input={}, seq_lens_cpu=torch.tensor([begin + count]))
        driver = self.native.NativeNumericalDriver(self.scheduler, kernel, lambda batch: None,
            layout or self.layout(), 0, "cpu", self.page_size, True, state_group="linear_state")
        self.drivers.append(driver)
        result = driver.forward(batch, (), {})
        if finish:
            batch._omni_numerical_invocation.finish_without_sample(None)
        return batch, result

    def restore_descriptor(self, wire, end, row):
        bundle = next(bundle for value, bundle in self.output_bundles if value == wire)
        async def export():
            reader = json.loads(await self._call(self.resources._resources,
                "prepare_external_readers", bundle_json=json.dumps(bundle)))
            self.bundles.append(reader)
            fields = []
            for index, name in enumerate(reader["logical_names"]):
                if name == "__endpoint__":
                    continue
                tensor = self.planes[name][0]
                spec = native_spec(tensor)
                size = tensor.numel() * tensor.element_size()
                fields.append(dict(key=dict(field=name, rank=0), bytes=size, spec=spec,
                    capability=reader["capability"], segments=[dict(index=index, offset=row * size, bytes=size)]))
            return dict(kind="checkpoint_restore", end=end, fields=fields)
        return asyncio.run(export())

    def admit_many(self, rows):
        rows = list(rows)
        # Admission transfers these wire fields out of the numerical DTO.
        # Preserve immutable test observations before that original handoff.
        captured = [(
            frozenset(group["handoff"]["ticket"]
                for group in metadata.get("native_forward_handoff", {}).get("groups", [])),
            bool(metadata.get("session_hold", False))) for metadata, _, _ in rows]
        begin = len(self.requests)
        try:
            return super().admit_many(rows)
        finally:
            # Also keep identities if admission raises after creating rows, so
            # exception cleanup still cancels precisely their original guards.
            for request, metadata in zip(self.requests[begin:], captured):
                self.request_producer_metadata[id(request)] = metadata

    def _request_producer_tickets(self, request):
        return self.request_producer_metadata[id(request)][0]

    def finish(self, request, *, cancelled=False):
        # Explicit cancellation may be a successful test outcome, so __exit__
        # receives no exception. Preserve that original controller decision for
        # precisely the request's original producers; close still joins real IO.
        if cancelled:
            self.cancelled_producer_tickets.update(self._request_producer_tickets(request))
        super().finish(request, cancelled=cancelled)
        # Pure terminal DTO errors also arrive through the real abort wire.
        # A failed held activation can be followed by a healthy activation on
        # the same original owner; its session endpoint owns final retirement.
        if (not self.request_producer_metadata[id(request)][1]
                and any(output.rid == request.rid for output in self.engine.failure_outputs)):
            self.cancelled_producer_tickets.update(self._request_producer_tickets(request))

    def __exit__(self, kind, error, traceback):
        try:
            # Original generation terminal joins before any numerical planes or
            # model registrations disappear. Unknown failure propagates here;
            # no force-free/ACK path exists in this fixture.
            for request in self.requests:
                self.finish(request, cancelled=error is not None)
                # Consume the real terminal receipt as the production
                # controller does; selection does not replace the IO fence.
                cancelled = (error is not None or bool(self._request_producer_tickets(request)
                             & self.cancelled_producer_tickets))
                tickets = [] if cancelled else list(request.output_extra_info.get("native_private_producers", []))
                # This numerical fixture does not publish KV to a public cache.
                # Explicitly discard the actual successful private tail through
                # its original producer; this is not a publication assertion.
                if not cancelled and request.output_extra_info.get("native_sequence_producer"):
                    tickets.append(request.output_extra_info["native_sequence_producer"])
                for ticket in tickets:
                    matches = [producer for producer in self.producers
                               if producer.defer_private_retirement(ticket)]
                    assert len(matches) == 1, "private receipt must identify one original producer"
            self.drivers.clear()
            self.planes.clear()
            self.window_plane = None
            gc.collect()
            async def close():
                for producer in reversed(self.producers):
                    await self._call(producer, "close", cancel=(error is not None or
                        producer.ticket_json in self.cancelled_producer_tickets))
                for name, prepared in reversed(self.prepared):
                    await self.provider.close_prepared_async(prepared)
                    await self._call(self.client, "finish_request_named", name=name, session=name)
                for handle in self.handles:
                    await self._call(handle, "close")
                await self._call(self.model, "close", streams_json="{}")
            asyncio.run(close())
            from test_native_client import call
            assert call(self.client, "health")["global_private_reserved_pages"] == 0
            assert call(self.client, "health")["global_private_quarantined_pages"] == 0
        finally:
            # Existing base fixture also checks no tmp/quarantined resources.
            # A failing close stays a failure; process teardown is not success.
            super().__exit__(kind, error, traceback)
