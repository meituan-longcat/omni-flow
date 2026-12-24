"""Before-forward native authority for already mapped model KV tensors.

This adapter owns only imported grants. Matching, page ownership, scheduling,
event tracking and publication remain native; a Python label is never a fence.
"""
import json

import torch
from omni_flow.utils.native_runtime.calls import run, run_async, native_call, business_call
from omni_flow.data_flow.client.resources import _device
from ._accelerator import (
    current_stream,
    current_stream_handle,
    is_accelerator_device,
    stream_handle,
)


def confirmed_publication(value):
    """Accept only native completion ACKs that identify a completed publish."""
    if value is True:
        return True
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (TypeError, ValueError) as error:
            raise RuntimeError("malformed native publication ACK") from error
    def valid(receipt):
        if not isinstance(receipt, dict) or receipt.get("state") != "native_produced":
            return False
        if "page_count" in receipt:
            count = receipt["page_count"]
            return isinstance(count, int) and not isinstance(count, bool) and count >= 0
        return isinstance(receipt.get("pages"), list)

    if not valid(value):
        raise RuntimeError("malformed native publication ACK")
    results = value.get("results")
    if results is not None and (not isinstance(results, list) or not results
                                or any(not valid(row) for row in results)):
        raise RuntimeError("malformed native publication ACK")
    return True


class NativeForwardAccess:
    remote = False
    @property
    def recorded(self):
        """Native completion submission; physical completion still requires join."""
        return self._batch.forward_recorded

    @property
    def grants(self):
        """Project individual handles only for explicit low-level consumers."""
        return self._batch.grants

    def __init__(self, client, lease, slots, *, device, rank=None):
        result = prepare_forward_accesses(client, [(lease, slots, None, rank)], device=device)[0]
        if isinstance(result, BaseException):
            raise result
        self.__dict__.update(result.__dict__)

    @classmethod
    def from_capabilities(cls, client, capabilities, *, device, rank):
        result = prepare_forward_accesses(client, [(capabilities, None, None, rank)], device=device)[0]
        if isinstance(result, BaseException):
            raise result
        return result

    @classmethod
    def from_grants(cls, client, grants, *, device, rank):
        """Adopt every original grant through the same native rollback path."""
        import omni_flow_data_flow_v2_native as native
        device = torch.device(_device(device))
        stream = current_stream_handle(device, default=0)
        result = native.adopt_forward_grants(grants=grants, device=device,
            host=device.type == "cpu", stream=stream)[0]
        if isinstance(result, BaseException):
            raise result
        return result

    @staticmethod
    def _check_errors(errors):
        if len(errors) == 1:
            raise errors[0]
        if errors:
            # Preserve the scalar failure's type. A top-level exception group
            # denotes unconfirmed physical cleanup in forward preparation;
            # operation errors alone must not acquire that meaning.
            raise errors[0] from BaseExceptionGroup("additional native grant failures", errors[1:])

    def bind_stream(self):
        """Project the compute context; the original native batch checks reuse."""
        stream_object = current_stream(self.device)
        stream = stream_handle(stream_object)
        self._batch.bind_forward_stream(stream, stream_object)

    def record_completion(self, stream=None, *, async_completion=False):
        """Call after forward, including a failed forward that enqueued work.

        Auxiliary streams must have joined this stream. No publication is
        implied: callers may retain the producer for later boundary selection.
        """
        fallback = current_stream_handle(self.device)
        self._check_errors(self._batch.record_forward_completion(
            stream_handle(stream), fallback, async_completion))

    async def wait_async(self, timeout=None):
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        self._check_errors(await call_native(self._batch.wait_forward_completion_async,
            native.NativeCompletionPort, timeout=timeout))

    async def close_async(self):
        """Drain every original grant through its native batch owner."""
        from omni_flow.utils.native_runtime.asyncio import call_native
        import omni_flow_data_flow_v2_native as native
        self._check_errors(await call_native(self._batch.close_async,
                                            native.NativeCompletionPort))

    def poll(self):
        return self._batch.poll_forward()

    def finish_private(self):
        return run(self._finish_private_steps())

    async def finish_private_async(self):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._finish_private_steps(), native)

    def _finish_private_steps(self):
        self._batch.check_forward_private()
        import omni_flow_data_flow_v2_native as native
        yield native_call(native, "finish_forward_private", producers=self.producers, grants=self.grants)

    async def record_completion_async(self):
        import omni_flow_data_flow_v2_native as native
        def steps():
            # Capture CUDA TLS on the existing compute worker. CPU submission
            # is also native and nonblocking; only its owned close Future waits.
            yield business_call(self.record_completion)
            failures = yield native_call(self._batch, "observe_forward_submission")
            self._check_errors(failures)
        return await run_async(steps(), native)


def forward_ranges(first, end, slots, page_size, retained):
    """Bound each original native grant; retain a partial page separately."""
    ranges = []
    if retained is not None:
        ranges.append((first, min(end, (first + 1) * page_size), slots[:1]))
        first += 1
        slots = slots[1:]
    complete = end // page_size
    if slots:
        if end % page_size and complete > first:
            ranges.extend(((first, complete * page_size, slots[:-1]), (complete, end, slots[-1:])))
        else:
            ranges.append((first, end, slots))
    bounded = []
    for begin, finish, part in ranges:
        for offset in range(0, len(part), 256):
            chunk = part[offset:offset + 256]
            bounded.append((begin + offset,
                            min(finish, (begin + offset + len(chunk)) * page_size), chunk))
    return bounded

class NativeWorkerForward:
    """A collective worker's own rank fence, never the controller's stream."""
    def __init__(self, client, capabilities, *, device, rank, retained=False, prepared_capability=None, native_completion_scope=None):
        client = getattr(client, "_native_client", client)
        self.retained = retained
        self.native_completion_scope = native_completion_scope
        if retained and (prepared_capability is not None or capabilities):
            import omni_flow_data_flow_v2_native as native
            if type(native_completion_scope) is not native.NativeEndpointScope:
                raise TypeError("retained forward requires an explicit native completion scope")
        if prepared_capability is not None:
            if not retained or capabilities:
                raise ValueError("prepared forward requires retained ownership without repeated capabilities")
            device = torch.device(_device(device))
            stream = current_stream_handle(device, default=0)
            anchors = prepared_capability if isinstance(prepared_capability, list) else [prepared_capability]
            native_completion_scope.claim_forward(client, "[]", rank,
                device.index or 0, device.type == "cpu", stream, prepared=json.dumps(anchors))
            self.access = native_completion_scope
            return
        if retained:
            device = torch.device(_device(device))
            stream = current_stream_handle(device, default=0)
            if capabilities:
                native_completion_scope.claim_forward(client, json.dumps(capabilities), rank,
                    device.index or 0, device.type == "cpu", stream)
            self.access = native_completion_scope if capabilities else None
            return
        if capabilities:
            raise TypeError("nonretained forward requires NativeWorkerForward.create_async and async with")
        self.access = None

    @classmethod
    async def create_async(cls, client, capabilities, *, device, rank):
        """Acquire original grants before entering synchronous model compute.

        The async exit joins their native physical completion. The synchronous
        context supports only retained local claims, whose original owner joins
        at its terminal boundary; it never blocks on MM IO at compute exit.
        """
        access = cls.__new__(cls)
        access.retained = False
        access.access = None
        if capabilities:
            client = getattr(client, "_native_client", client)
            result = (await prepare_forward_accesses_async(client,
                [(capabilities, None, None, rank)], device=device))[0]
            if isinstance(result, BaseException):
                raise result
            access.access = result
        return access

    def __enter__(self):
        if self.access is not None and not self.retained:
            raise TypeError("nonretained forward computation requires async with")
        return self

    def __exit__(self, *exception):
        if self.access is not None and not self.retained:
            raise TypeError("nonretained forward completion requires async with")
        return False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exception):
        if self.retained:
            return self.__exit__(*exception)
        if self.access is not None:
            # Nonblocking submission on the thread that just ran compute;
            # CUDA TLS must not move to a different business worker at exit.
            self.access.record_completion()
            await self.access.wait_async()
        return False


def prepare_forward_accesses(client, operations, *, device, remote=False, request_scope=False):
    return run(_prepare_forward_steps(client, operations, device=device, remote=remote, request_scope=request_scope))


async def prepare_forward_accesses_async(client, operations, *, device, remote=False, request_scope=False):
    import omni_flow_data_flow_v2_native as native
    return await run_async(_prepare_forward_steps(client, operations, device=device,
        remote=remote, request_scope=request_scope), native)


def _prepare_forward_steps(client, operations, *, device, remote=False, request_scope=False):
    """Only compute device/stream adaptation precedes the native transaction."""
    import omni_flow_data_flow_v2_native as native
    client = getattr(client, "_native_client", client)
    device = torch.device(_device(device))
    stream = 0
    if is_accelerator_device(device) and not remote:
        stream = yield business_call(lambda: current_stream_handle(device, default=0))
    return (yield native_call(native, "prepare_forward_views", client=client,
        operations=operations, device=device, ordinal=device.index or 0,
        host=device.type == "cpu", remote=remote, request_scope=request_scope, stream=stream))


class NativeRemoteForward:
    """Controller holds authority only; workers attach and fence their ranks."""
    remote = True

    def __init__(self, client, lease, slots):
        result = prepare_forward_accesses(client, [(lease, slots, None, None)],
                                          device="cpu", remote=True)[0]
        if isinstance(result, BaseException):
            raise result
        self.__dict__.update(result.__dict__)

    def finish_private(self):
        return run(self._finish_private_steps())

    async def finish_private_async(self):
        import omni_flow_data_flow_v2_native as native
        return await run_async(self._finish_private_steps(), native)

    def _finish_private_steps(self):
        import omni_flow_data_flow_v2_native as native
        yield native_call(native, "finish_forward_private", producers=self.producers, grants=[])
