"""V2 SDK double for the existing deterministic diffusion storage test fixtures.

This is test-only translation; production clients never select a V1 provider.
It models ACK/failure propagation, not native transaction atomicity or CUDA I/O.
"""

from concurrent.futures import Future
import json

from omni_flow.data_flow.client.protocol.sequence import PreparedSequence
from omni_flow.data_flow.client.allocation import (
    PageSlotAssignment,
)


class NativeClientDouble:
    def prepare_forward(self, operations, *, attach=True, **kwargs):
        results = []
        for lease, slots, pool, rank in operations:
            producers = [lease.begin_kv(slots[offset:offset + 256])
                         for offset in range(0, len(slots), 256)]
            grants = [grant for producer in producers
                      for grant in self.attach_owned_grants(producer.capabilities_json, rank=rank)] if attach else []
            results.append((producers, grants))
        return results

    def grant_batch(self, grants):
        from omni_flow.compute_flow.llm.backends.tests.mm.test_page_forward_lifetime import FakeGrantBatch
        return FakeGrantBatch(grants)

    def attach_owned_grant(self, capability, **kwargs):
        return GrantDouble()

    def attach_owned_grants(self, capabilities, *, rank, **kwargs):
        return [self.attach_owned_grant(json.dumps(capability), **kwargs)
                for capability in json.loads(capabilities)
                if rank is None or capability["participant"]["rank"] == rank]


class GrantDouble:
    def authorize_pool_access(self):
        self.authorized = True

    def close(self):
        assert self.authorized
        self.closed = True

    def wait_completion(self, timeout=None):
        assert self.closed


class LeaseDouble:
    def __init__(self, owner=None, close=None):
        self.owner, self._close = owner, close

    def close(self):
        if self._close is not None:
            self._close()
            self._close = None

    async def close_async(self):
        self.close()

    def begin_kv(self, slots):
        assert slots
        return ProducerDouble()


class ProducerDouble:
    capabilities_json = json.dumps([{"participant": {"rank": 0}}])

    def finish_private(self):
        future = Future()
        future.set_result(True)
        return future


class NativeScopeDouble:
    _native_client = NativeClientDouble()

    def resolve_request(self, req_id, session_id=None):
        return req_id

    def finish_request(self, req_id, session_id, cancel=False):
        return {"released": True}

    def cancel_resource_waiters(self, req_id, session_id):
        return {"cancelled": True}


class SequenceProviderDouble:
    def __init__(self, storage):
        self.storage = storage
        self.prepares = []
        self.publications = []

    def prepare(self, request):
        self.prepares.append(request)
        intent = request.allocation_intent
        owner = request.metadata.get("allocation_label", request.request_id)
        if request.metadata.get("allow_prefix_miss"):
            result = self.storage.allocate_pages(
                request.binding,
                list(intent.read_page_ids),
                intent.private_pages,
                req_id=owner,
                session_id=request.session_id,
                blocking=True,
            )
            assignment = PageSlotAssignment(
                tuple(result.matched), None, tuple(result.new)
            )
        else:
            assignment = self.storage.allocate_pages(
                request.binding,
                intent,
                req_id=owner,
                session_id=request.session_id,
                blocking=True,
            )
        return PreparedSequence(
            LeaseDouble(owner, lambda: self.storage.release_tmp_cache(owner, request.session_id)),
            1, request.extend_len, assignment=assignment
        )

    async def prepare_async(self, request):
        return self.prepare(request)

    async def release_async(self, request_id, session_id):
        return self.release(request_id, session_id)

    def publish(self, request):
        assert isinstance(request.proof, ProducerDouble)
        self.publications.append(request)
        completion = Future()
        try:
            ack = self.storage.publish_global_params(
                request.binding,
                request.session_id,
                request.lease.owner,
                list(request.page_ids),
                list(request.slots),
                request.kv_start,
                request.kv_end,
                retain_session_mapping=False,
            )
            if ack is not True:
                raise RuntimeError("test KV commit was not acknowledged")
            if request.history:
                ack = self.storage.append_to_global_parameters(
                    request.history_binding,
                    request.session_id,
                    request.request_id,
                    request.history,
                    start_idx=request.history_start,
                    session_metadata=request.history_metadata,
                )
                if ack is not True:
                    raise RuntimeError("test history commit was not acknowledged")
            completion.set_result(True)
        except BaseException as exc:
            completion.set_exception(exc)
        return completion

    async def wait_ready_async(self, prepared):
        pass

    def wait_ready(self, prepared):
        pass

    def release(self, request_id, session_id):
        self.storage.release_tmp_cache(request_id, session_id)


class SequenceIODouble:
    """Adapter-policy fixture only; real publication fences use daemon tests."""
    _provider_async = False

    def __init__(self, provider):
        self.provider = provider
        self.pending = []

    async def prepare_async(self, request):
        return await self.provider.prepare_async(request)

    async def match_alloc_many_async(self, request):
        from omni_flow.data_flow.client.protocol.sequence import PrepareRequest
        result = {}
        try:
            for item in request.lists:
                result[item.list_id] = await self.prepare_async(PrepareRequest(
                    request.session_id, request.request_id, purpose="allocation", history=False,
                    binding=item.binding, page_size=item.page_size,
                    allocation_intent=item.allocation_intent, metadata=item.metadata))
        except BaseException:
            for prepared in result.values():
                await self.close_prepared_async(prepared)
            raise
        return result

    def _provider_call(self, name, *args):
        from omni_flow.utils.native_runtime.calls import adapter_call
        return adapter_call(self.provider, name, *args)

    async def publish_async(self, request):
        future = self.provider.publish(request)
        self.pending.append(future)
        return future

    async def drain_async(self, session_id):
        import asyncio
        pending, self.pending = self.pending, []
        failures = []
        for future in pending:
            try:
                await asyncio.wrap_future(future)
            except BaseException as error:
                failures.append(error)
        if failures:
            raise failures[0]

    async def close_prepared_async(self, prepared):
        await prepared.lease.close_async()

    async def wait_ready_async(self, prepared):
        await self.provider.wait_ready_async(prepared)

    async def wait_all_ready_async(self, prepared_items):
        import asyncio
        items = tuple(prepared_items)
        if len(items) == 1:
            await self.provider.wait_ready_async(items[0])
        elif items:
            await asyncio.gather(*(self.provider.wait_ready_async(item) for item in items))


class ForwardDouble:
    def __init__(self, lease, slots):
        self.producer = lease.begin_kv(slots)
        self.producers = [self.producer]
        self.recorded = False
        self.grants = []
        self.capabilities = json.loads(self.producer.capabilities_json)
        self.remote = True

    def record_completion(self):
        self.recorded = True

    async def wait_async(self):
        assert self.recorded

    async def finish_private_async(self):
        # Remote fixture completion is fenced by its endpoint.
        pass


def install_adapter_doubles(monkeypatch):
    """Keep policy unit fixtures explicit; never install a production fallback."""
    from ..cache import global_param
    from ..backends.sglang import paged_kv
    from omni_flow.data_flow.client import forward
    monkeypatch.setattr(global_param, "SequenceIO", SequenceIODouble)
    monkeypatch.setattr(paged_kv, "SequenceIO", SequenceIODouble)
    def prepare(client, operations, **kwargs):
        results = client._native_client.prepare_forward(operations, attach=False, **kwargs)
        outputs = []
        for (lease, slots, _, _), (producers, grants) in zip(operations, results):
            error = next((p for p in producers if isinstance(p, BaseException)), None)
            outputs.append(error if error is not None else ForwardDouble(lease, slots))
        return outputs
    monkeypatch.setattr(forward, "prepare_forward_accesses", prepare)
    async def prepare_async(client, operations, **kwargs):
        results = forward.prepare_forward_accesses(client, operations, **kwargs)
        for access in results:
            if not isinstance(access, BaseException) and not hasattr(access, "finish_private_async"):
                async def finish(owner=access):
                    return owner.finish_private()
                access.finish_private_async = finish
        return results
    monkeypatch.setattr(forward, "prepare_forward_accesses_async", prepare_async)


class AsyncEndpointDouble:
    async def prepare_workspace_async(self, *args, **kwargs):
        return self.prepare_workspace(*args, **kwargs)

    async def release_workspace_async(self, *args, **kwargs):
        return self.release_workspace(*args, **kwargs)

    async def release_native_kv_async(self, *args, **kwargs):
        return self.release_native_kv(*args, **kwargs)
