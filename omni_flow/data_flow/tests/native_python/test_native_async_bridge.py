"""Real MM contracts for owned native async calls and shared loop delivery."""
import argparse
import asyncio
import json
from pathlib import Path
import threading
import unittest

import test_native_client as harness
from omni_flow.utils.native_runtime.asyncio import await_native, completion_scope


class NativeAsyncBridge(unittest.TestCase):
    def test_compute_program_observer_cancel_joins_receipt_and_pinned_finalizer(self):
        from concurrent.futures import Future
        from omni_flow.utils.native_runtime.calls import run_async, completion_call
        async def main():
            receipt = Future()
            entered = threading.Event()
            threads = []
            def program():
                try:
                    threads.append(threading.get_ident())
                    entered.set()
                    yield completion_call(receipt)
                    threads.append(threading.get_ident())
                finally:
                    threads.append(threading.get_ident())
            pending = asyncio.create_task(run_async(program(), harness.native, business_steps=True))
            try:
                while not entered.is_set():
                    await asyncio.sleep(.001)
                pending.cancel()
                await asyncio.sleep(.02)
                self.assertFalse(pending.done(), "observer cancellation skipped physical receipt")
                self.assertFalse(receipt.cancelled())
                receipt.set_result(None)
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 3)
                self.assertEqual(len(threads), 3)
                self.assertEqual(len(set(threads)), 1)
            finally:
                if not receipt.done():
                    receipt.set_result(None)
                await asyncio.gather(pending, return_exceptions=True)
        asyncio.run(main())

    def test_role_default_initialization_admits_c32_through_original_native_client(self):
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
        with harness.fixture() as (client, _):
            class Memory:
                global_params_scope = "request"
                def native_request_service(self):
                    return client.export_native_service()
                native_control_service = native_request_service
                def native_cleanup_service(self):
                    return NullMemoryManager().native_cleanup_service()
                def native_shutdown_service(self):
                    return None
                def native_session_shutdown_service(self):
                    return None
                def begin_request(self, *args):
                    raise AssertionError("native initialization re-entered Python admission")
            async def main():
                seen = []
                async def business(inputs):
                    i = inputs["request"]
                    seen.append(client.resolve_request("g" + str(i), "s" + str(i)))
                    return {"value": i}
                role = RoleImpl("entry", "", _test_mode=True,
                    _compiled_plans={"run": GraphParser("benchmark/control_flow/graph.py").compile()},
                    memory_manager=Memory(), _stub_forward_fns={"worker.interface.constant": business},
                    config={"max_running_requests": 32})
                role.start()
                async def one(i):
                    handle = await role.start_graph_call("run", "s" + str(i), {"request": i},
                                                        gc_id="g" + str(i), cancel_pre_call=False)
                    await handle.drain()
                try:
                    await asyncio.wait_for(asyncio.gather(*(one(i) for i in range(32))), 10)
                    self.assertEqual(len(set(seen)), 32)
                finally:
                    await role.stop_async()
                self.assertEqual(role._resources.generation_count, 0)
                self.assertEqual(role._resources.physical_count, 0)
                self.assertEqual(role._gp_leases.active_count, 0)
            asyncio.run(main())
            for i in range(32):
                client.end_request_named("g" + str(i), "s" + str(i))

    def test_role_cancelled_start_waits_for_native_mm_initialization(self):
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
        with harness.fixture() as (_, config):
            entered, release = threading.Event(), threading.Event()
            def barrier(request):
                if request.get("request", {}).get("operation") == "begin_request":
                    entered.set()
                    if not release.wait(10):
                        raise TimeoutError("native initialization was not released")
            with harness.rpc_barrier_proxy(config["socket"], barrier) as socket:
                client = harness.native.Client(socket)
                class Memory:
                    global_params_scope = "request"
                    def native_request_service(self): return client.export_native_service()
                    native_control_service = native_request_service
                    def native_cleanup_service(self): return NullMemoryManager().native_cleanup_service()
                    def native_shutdown_service(self): return None
                    def native_session_shutdown_service(self): return None
                    def begin_request(self, *args): raise AssertionError("Python initialization")
                async def main():
                    role = RoleImpl("entry", "", _test_mode=True,
                        _compiled_plans={"run": GraphParser("benchmark/control_flow/graph.py").compile()},
                        memory_manager=Memory(),
                        _stub_forward_fns={"worker.interface.constant": lambda inputs: {"value": 1}})
                    role.start()
                    task = asyncio.create_task(role.start_graph_call("run", "s", {"request": 0},
                                                                     gc_id="g", cancel_pre_call=False))
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                        task.cancel("first")
                        await asyncio.sleep(.01)
                        task.cancel("second")
                        await asyncio.sleep(.01)
                        self.assertFalse(task.done())
                        # Native admission owns the in-flight MM initialization.
                        # A resource generation is installed only after its ACK.
                        self.assertEqual(role._admission.retained_count, 1)
                        release.set()
                        with self.assertRaises(asyncio.CancelledError):
                            await asyncio.wait_for(task, 5)
                    finally:
                        release.set()
                        await role.stop_async()
                    self.assertEqual(role._resources.generation_count, 0)
                    self.assertEqual(role._resources.physical_count, 0)
                    self.assertEqual(role._admission.retained_count, 0)
                try:
                    asyncio.run(main())
                    client.end_request_named("g", "s")
                finally:
                    release.set()
                    client.close()

    def test_role_shutdown_joins_remote_native_initialization(self):
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow.sdk.role import RoleImpl, NullMemoryManager
        with harness.fixture() as (_, config):
            entered, release = threading.Event(), threading.Event()
            def barrier(request):
                if request.get("request", {}).get("operation") == "begin_request":
                    entered.set()
                    if not release.wait(10): raise TimeoutError("remote begin not released")
            with harness.rpc_barrier_proxy(config["socket"], barrier) as socket:
                client = harness.native.Client(socket)
                class Memory:
                    global_params_scope = "request"
                    def native_request_service(self): return client.export_native_service()
                    native_control_service = native_request_service
                    def native_cleanup_service(self): return NullMemoryManager().native_cleanup_service()
                    def native_shutdown_service(self): return None
                    def native_session_shutdown_service(self): return None
                async def main():
                    role = RoleImpl("worker", "", _test_mode=True,
                        _compiled_plans={"g": GraphParser("benchmark/control_flow/graph.py").compile()},
                        memory_manager=Memory(),
                        _stub_forward_fns={"worker.interface.constant": lambda inputs: {"value": 1}})
                    role.start()
                    from omni_flow.control_flow.sdk.execution import ControlFlowEngine
                    engine = ControlFlowEngine(role.plans["g"], graph_id="g", local_role="worker")
                    role._engines["g"] = engine
                    role._configure_native_engine(engine, "g")
                    key = RequestKey("remote", "g")
                    await await_native(role._admission.admit(key, "g"))
                    starting = asyncio.create_task(engine.attach_remote_graph_call(key, "worker.interface.constant", "g"))
                    stopping = None
                    try:
                        self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                        self.assertEqual(role._shutdown.admissions, 1)
                        stopping = asyncio.create_task(role.stop_async())
                        await asyncio.sleep(.02)
                        self.assertFalse(stopping.done())
                        self.assertFalse(starting.done())
                        release.set()
                        await asyncio.wait_for(starting, 5)
                        await asyncio.wait_for(stopping, 5)
                    finally:
                        release.set()
                        if stopping is None: await role.stop_async()
                        else: await stopping
                    self.assertEqual(role._shutdown.admissions, 0)
                    self.assertEqual(role._resources.generation_count, 0)
                    self.assertEqual(role._admission.retained_count, 0)
                try:
                    asyncio.run(main())
                    client.end_request_named("g", "remote")
                finally:
                    release.set()
                    client.close()

    def test_control_flow_c32_cancels_the_original_native_client_without_python_hook(self):
        self._control_flow_c32_native_cancel(False)

    def test_control_flow_native_cancel_composes_with_user_hook(self):
        self._control_flow_c32_native_cancel(True)

    def _control_flow_c32_native_cancel(self, additional_hook):
        from omni_flow.control_flow.sdk.execution import ControlFlowEngine
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow import native as control_native
        with harness.fixture() as (client, _):
            owner = client.owner
            requests = [RequestKey(f"native-service-{i}", "request") for i in range(32)]
            identities = [client.begin_request(key.gc_id, key.session_id) for key in requests]
            async def main():
                entered = set()
                ready = asyncio.Event()
                async def business(inputs):
                    entered.add(inputs["request"])
                    if len(entered) == 32:
                        ready.set()
                    await asyncio.Event().wait()
                engine = ControlFlowEngine(GraphParser("benchmark/control_flow/graph.py").compile(),
                    {"worker.interface.constant": business})
                active = control_native().ActiveCancelInterfaces("native-service", None)
                hooks = []
                async def user_hook(key):
                    await asyncio.sleep(0)
                    hooks.append(key)
                engine.configure_resource_callbacks(resource_cancel_fn=user_hook if additional_hook else None,
                    native_service=client.export_native_service(), active_interfaces=active)
                handles = [engine.start_graph_call(key, "run", {"request": i}) for i, key in enumerate(requests)]
                try:
                    await asyncio.wait_for(ready.wait(), 5)
                    await asyncio.gather(*(handle.request_cancel("native system cancel") for handle in handles))
                    await asyncio.wait_for(asyncio.gather(*(handle.drain() for handle in handles)), 10)
                    self.assertEqual(client.owner, owner)
                    self.assertEqual(set(hooks), set(requests) if additional_hook else set())
                    self.assertEqual(len(hooks), 32 if additional_hook else 0)
                    with completion_scope(harness.native.NativeCompletionPort) as port:
                        for key, identity in zip(requests, identities):
                            self.assertTrue(active.probe(key))
                            self.assertEqual(client.cleanup_request_id(key.gc_id, key.session_id), identity)
                            # Cancellation retains the original identity until
                            # the explicit physical cleanup receipt retires it.
                            with self.assertRaises(harness.native.NativeCancelled):
                                client.resolve_request(key.gc_id, key.session_id)
                            receipt = json.loads(await await_native(client.end_request_named_async(
                                key.gc_id, asyncio.get_running_loop(), port, key.session_id, True)))
                            self.assertTrue(receipt["released"])
                            with self.assertRaises(harness.native.NativeNotFound):
                                client.resolve_request(key.gc_id, key.session_id)
                finally:
                    await engine.close()
            asyncio.run(main())

    def test_cross_extension_cancel_waits_for_original_inflight_begin_and_mm_ack(self):
        from omni_flow.control_flow.sdk.execution import ControlFlowEngine
        from omni_flow.control_flow.sdk.graph import GraphParser
        from omni_flow.control_flow.sdk.protocol import RequestKey
        from omni_flow.control_flow import native as control_native
        with harness.fixture() as (_, config):
            entered, release = threading.Event(), threading.Event()
            def barrier(request):
                if request.get("request", {}).get("operation") == "begin_request":
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("test did not release original begin")
            with harness.rpc_barrier_proxy(config["socket"], barrier) as socket:
                client = harness.native.Client(socket)
                async def main():
                    business_entered = asyncio.Event()
                    async def business(inputs):
                        business_entered.set()
                        await asyncio.Event().wait()
                    engine = ControlFlowEngine(GraphParser("benchmark/control_flow/graph.py").compile(),
                        {"worker.interface.constant": business})
                    active = control_native().ActiveCancelInterfaces("native-service", None)
                    engine.configure_resource_callbacks(native_service=client.export_native_service(), active_interfaces=active)
                    key = RequestKey("original-index", "pending")
                    try:
                        with completion_scope(harness.native.NativeCompletionPort) as port:
                            loop = asyncio.get_running_loop()
                            begin = client.begin_request_async(key.gc_id, loop, port, key.session_id)
                            self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                            handle = engine.start_graph_call(key, "run", {"request": 0})
                            await asyncio.wait_for(business_entered.wait(), 3)
                            await handle.request_cancel("cancel pending native begin")
                            draining = asyncio.create_task(handle.drain())
                            for _ in range(20):
                                await asyncio.sleep(0)
                            self.assertFalse(draining.done(), "native cancellation lost the original pending begin")
                            release.set()
                            identity = await await_native(begin)
                            await asyncio.wait_for(draining, 5)
                            self.assertEqual(client.cleanup_request_id(key.gc_id, key.session_id), identity)
                            with self.assertRaises(harness.native.NativeCancelled):
                                client.resolve_request(key.gc_id, key.session_id)
                            receipt = json.loads(await await_native(client.end_request_named_async(
                                key.gc_id, loop, port, key.session_id, True)))
                            self.assertTrue(receipt["released"])
                            with self.assertRaises(harness.native.NativeNotFound):
                                client.resolve_request(key.gc_id, key.session_id)
                    finally:
                        release.set()
                        await engine.close()
                try:
                    asyncio.run(main())
                finally:
                    release.set()
                    client.close()

    def test_c32_operation_observation_preserves_real_copy_receipts(self):
        def configure(config):
            config["pools"][0]["slots"] = 64
            config["pools"].append(dict(name="target", slots=64, page_bytes=32, storage=dict(medium="host")))
        with harness.fixture(configure=configure) as (client, _):
            for index in range(32):
                harness.call(client, "initialize", resource="state", component="data", page_id=index + 1,
                             pool="cpu", bytes=[index] * 32)
            async def main():
                with completion_scope(harness.native.NativeCompletionPort) as port:
                    loop = asyncio.get_running_loop()
                    async def call(value):
                        return json.loads(await await_native(client.call_json_async(json.dumps(value), loop, port)))
                    async def copy(index):
                        name = f"copy-{index}"
                        request = await await_native(client.begin_request_async(name, loop, port))
                        owner = harness.owner(client)
                        await call(dict(method="transfer", request=dict(operation="submit_request", owner=owner,
                            request=request, items=[dict(operation=1, transfer=dict(resource="state", component="data",
                            page_id=index + 1, source="cpu", target="target", kind="demand", retire_source=False))])))
                        while True:
                            response = await call(dict(method="observe_operations", owner=owner, request=request,
                                                       operations=[1], wait_ms=500))
                            status = response["operations"][0]["status"]
                            if status["state"] == "complete":
                                break
                            self.assertIn(status["state"], ("queued", "waiting_capacity", "waiting_dependencies", "running"))
                        result = await call(dict(method="read", resource="state", component="data", page_id=index + 1, pool="target"))
                        self.assertEqual(result["bytes"], [index] * 32)
                        await await_native(client.end_request_named_async(name, loop, port, None, True))
                    await asyncio.wait_for(asyncio.gather(*(copy(i) for i in range(32))), 15)
            asyncio.run(main())

    def test_invalid_json_preserves_value_error(self):
        with harness.fixture() as (client, _):
            async def main():
                with completion_scope(harness.native.NativeCompletionPort) as port:
                    with self.assertRaises(ValueError):
                        await await_native(client.call_json_async("{", asyncio.get_running_loop(), port))
            asyncio.run(main())

    def test_c32_named_request_lifecycle(self):
        self._c32_named_request_lifecycle(asyncio.run)

    def test_uvloop_c32_named_request_lifecycle(self):
        try:
            import uvloop
        except ImportError:
            self.skipTest("uvloop is not installed")
        def run(coroutine):
            loop = uvloop.new_event_loop()
            try:
                return loop.run_until_complete(coroutine)
            finally:
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.close()
        self._c32_named_request_lifecycle(run)

    def _c32_named_request_lifecycle(self, run):
        with harness.fixture() as (client, _):
            async def request(index):
                name = f"async-{index}"
                with completion_scope(harness.native.NativeCompletionPort) as port:
                    loop = asyncio.get_running_loop()
                    request_id = await await_native(client.begin_request_async(name, loop, port, "session"))
                    self.assertEqual(client.resolve_request(name, "session"), request_id)
                    health = json.loads(await await_native(client.call_json_async(
                        '{"method":"health"}', loop, port)))
                    self.assertTrue(health["ready"])
                    await await_native(client.cancel_named_request_async(name, loop, port, "session"))
                    result = json.loads(await await_native(client.end_request_named_async(
                        name, loop, port, "session", True)))
                    self.assertTrue(result["released"])
                    self.assertIsNone(client.cleanup_request_id(name, "session"))
                return request_id

            async def main():
                ids = await asyncio.wait_for(asyncio.gather(*(request(i) for i in range(32))), 10)
                self.assertEqual(len(set(ids)), 32)
            run(main())

    def test_cancelled_begin_observer_keeps_native_admission_and_cleanup(self):
        with harness.fixture() as (_, config):
            entered, release = threading.Event(), threading.Event()
            requests = []

            def barrier(request):
                if request.get("request", {}).get("operation") == "begin_request":
                    requests.append(request)
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("test did not release begin")

            with harness.rpc_barrier_proxy(config["socket"], barrier) as socket:
                client = harness.native.Client(socket)
                try:
                    async def main():
                        with completion_scope(harness.native.NativeCompletionPort) as port:
                            future = client.begin_request_async("owned", asyncio.get_running_loop(), port, "session")
                            async def wait_entered():
                                while not entered.is_set():
                                    await asyncio.sleep(.001)
                            await asyncio.wait_for(wait_entered(), 3)
                            self.assertTrue(future.cancel())
                        # Port is closed; the native operation still owns its
                        # response and request-index bookkeeping.
                        release.set()
                        async def wait_admitted():
                            while True:
                                try:
                                    return client.resolve_request("owned", "session")
                                except harness.native.NativeNotFound:
                                    await asyncio.sleep(.001)
                        request_id = await asyncio.wait_for(wait_admitted(), 3)
                        self.assertGreater(request_id, 0)
                        self.assertEqual(len(requests), 1)
                        with completion_scope(harness.native.NativeCompletionPort) as port:
                            reply = json.loads(await await_native(client.end_request_named_async(
                                "owned", asyncio.get_running_loop(), port, "session", True)))
                            self.assertTrue(reply["released"])
                    asyncio.run(main())
                finally:
                    release.set()
                    client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library.resolve(strict=True))
    harness.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
