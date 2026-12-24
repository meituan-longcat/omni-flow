"""Test endpoint with persistent native owners and cached KV storage."""
import asyncio
import gc
import json
import multiprocessing
from pathlib import Path

import test_native_client as harness
from test_native_forward_handoff import native_call
from omni_flow.utils.native_runtime.hook_adapters import async_implementation


def configure_workspace(config, device="cpu"):
    config["pools"].append(dict(name="planner-workspace", slots=64, page_bytes=64,
        storage=dict(medium="host") if device == "cpu" else dict(medium="device", ordinal=0)))
    config.setdefault("pool_domains", {})["planner-workspace"] = "tmp"


class Worker:
    def __init__(self, client, pool, device, size, page_bytes):
        import torch
        self.client, self.device, self.page_bytes = client, device, page_bytes
        if device != "cpu":
            torch.cuda.set_device(device)
        request = client.begin_request("prepared-planner-worker")
        self.mapping = client.map_pool(request, client.next_id(), pool)
        self.tensor = torch.utils.dlpack.from_dlpack(self.mapping.dlpack(json.dumps(
            dict(dtype="u8", shape=[size]))))

    async def command(self, operation, **values):
        import torch
        host = self.device == "cpu"
        stream = 0 if host else torch.cuda.current_stream(self.device).cuda_stream
        if operation == "prepare":
            await native_call(self.client, "prepare_retained_forward",
                capabilities=json.dumps(values["capabilities"]), rank=0, ordinal=0, host=host, stream=stream)
            await native_call(self.client, "prepare_workspace_grants",
                capabilities=json.dumps(values["peer_caps"]), ordinal=0, host=host, stream=stream)
            self.client.bind_workspace_forward(json.dumps(values["anchor"]),
                json.dumps(values["capabilities"]), 0)
        elif operation == "forward":
            from omni_flow.data_flow.client.forward import NativeWorkerForward
            from omni_flow.data_flow.client.forward.external import NativeTensorSession
            import omni_flow_data_flow_v2_native as native
            import traceback
            scope = native.NativeEndpointScope()
            session = NativeTensorSession(self.client, self.device, prepared_only=True)
            session._grant(dict(native_tmp=dict(capability=values["anchor"],
                prepared=True, read_only=False)))
            primary = None
            try:
                with NativeWorkerForward(self.client, None, device=self.device, rank=0,
                        retained=True, prepared_capability=values["anchor"],
                        native_completion_scope=scope):
                    for slot in values["slots"]:
                        self.tensor[slot*self.page_bytes:(slot+1)*self.page_bytes].fill_(values["value"])
                    if values.get("fail"):
                        raise RuntimeError("actual forward failed after write")
            except BaseException as error:
                primary = error
                traceback.clear_frames(error.__traceback__)
            receipt = session.finish(primary=primary, native_completion_scope=scope)
            await native_call(receipt, "wait")
        elif operation == "release_kv":
            await native_call(self.client, "finish_retained_forward",
                capabilities=json.dumps(values["capabilities"]), rank=0)
        elif operation == "release_workspace":
            await native_call(self.client, "finish_workspace_grants",
                capabilities=json.dumps(values["peer_caps"]))
        else:
            raise AssertionError(operation)

    def close(self):
        self.tensor = None
        gc.collect()
        self.mapping.close()
        asyncio.run(native_call(self.client, "finish_request_named", name="prepared-planner-worker"))
        self.client.close()


def _serve(library, socket, pool, device, size, page_bytes, connection):
    native = harness.load_extension(Path(library))
    harness.native = native
    worker = Worker(native.Client(socket), pool, device, size, page_bytes)
    connection.send(None)
    try:
        while True:
            command = connection.recv()
            if command is None:
                break
            operation, values = command
            try:
                asyncio.run(worker.command(operation, **values))
                connection.send(None)
            except BaseException as error:
                connection.send(str(error))
    finally:
        worker.close()
        connection.close()


class PreparedPlannerEndpoint:
    supports_native_kv_capabilities = supports_retained_native_kv = True

    def __init__(self, client, socket, pool, device, size, page_bytes, external=False):
        from omni_flow.data_flow.client.resources import DataFlowV2Resources
        self.device = device
        self.executor = harness.native.NativeBusinessSession().export_native_executor()
        self.resources = DataFlowV2Resources(client, {device: dict(weight=pool, tmp="planner-workspace")},
                                            model="planner-test", revision="prepared")
        self.process = None
        if external:
            context = multiprocessing.get_context("spawn")
            self.connection, child = context.Pipe()
            self.process = context.Process(target=_serve, args=(harness.native.__file__, socket,
                pool, device, size, page_bytes, child))
            self.process.start()
            assert self.connection.poll(30)
            assert self.connection.recv() is None
        else:
            self.worker = Worker(harness.native.Client(socket), pool, device, size, page_bytes)

    def command(self, operation, **values):
        if self.process is None:
            return asyncio.run(self.worker.command(operation, **values))
        self.connection.send((operation, values))
        if not self.connection.poll(30):
            raise RuntimeError("prepared planner worker did not physically reply")
        error = self.connection.recv()
        if error is not None:
            raise RuntimeError(error)

    def prepare_workspace(self, context, input_bytes, output_bytes, capabilities, **kwargs):
        return asyncio.run(self.prepare_workspace_async(context, input_bytes, output_bytes, capabilities, **kwargs))

    @async_implementation(prepare_workspace)
    async def prepare_workspace_async(self, context, input_bytes, output_bytes, capabilities, **kwargs):
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace
        workspace = await PreparedForwardWorkspace.create_async(
            (self.resources, context[1]), (self.device,), input_bytes, output_bytes, 0,
            executor=self.executor, slot_bindings=kwargs["native_kv_slot_bindings"])
        await self.command_async("prepare", capabilities=capabilities,
                                 peer_caps=workspace.peer_caps[0], anchor=workspace.input_caps[0])
        return workspace

    async def command_async(self, operation, **values):
        if self.process is None:
            return await self.worker.command(operation, **values)
        # Test actor control only; production transport is the native RPC actor.
        return self.command(operation, **values)

    def forward(self, *, prepared_workspace, slots, value, fail=False,
                native_kv_retained, native_kv_slot_bindings):
        assert native_kv_retained and native_kv_slot_bindings
        self.command("forward", anchor=prepared_workspace.input_caps[0], slots=slots, value=value, fail=fail)

    async def forward_async(self, *, prepared_workspace, slots, value, fail=False,
                            native_kv_retained, native_kv_slot_bindings):
        assert native_kv_retained and native_kv_slot_bindings
        await self.command_async("forward", anchor=prepared_workspace.input_caps[0],
                                 slots=slots, value=value, fail=fail)

    def release_native_kv(self, capabilities):
        return asyncio.run(self.release_native_kv_async(capabilities))

    @async_implementation(release_native_kv)
    async def release_native_kv_async(self, capabilities):
        await self.command_async("release_kv", capabilities=capabilities)

    def release_workspace(self, workspace):
        return asyncio.run(self.release_workspace_async(workspace))

    @async_implementation(release_workspace)
    async def release_workspace_async(self, workspace):
        await self.command_async("release_workspace", peer_caps=workspace.peer_caps[0])
        await workspace.close_async()

    def close(self):
        if self.process is None:
            self.worker.close()
        else:
            self.connection.send(None)
            self.process.join(30)
            assert self.process.exitcode == 0
            self.connection.close()
        self.resources.close_resources()
