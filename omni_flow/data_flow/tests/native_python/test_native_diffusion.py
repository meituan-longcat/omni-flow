"""Diffusion planner against a real MM, native grants and shared Host mapping."""
import asyncio
import argparse
import gc
import json
from pathlib import Path
import unittest
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, TimeoutError

import test_native_client as harness


def _host_worker(library, socket, pool_name, capabilities, slots, value, fail, result):
    import torch
    from omni_flow.data_flow.client.forward import NativeWorkerForward
    native = harness.load_extension(Path(library))
    client = native.Client(socket)
    request = client.begin_request("worker-map")
    pool = client.map_pool(request, client.next_id(), pool_name)
    tensor = torch.utils.dlpack.from_dlpack(pool.dlpack('{"dtype":"u8","shape":[512]}'))
    try:
        async def forward():
            worker = await NativeWorkerForward.create_async(client, capabilities, device="cpu", rank=0)
            async with worker:
                for slot in slots:
                    tensor[slot * 32:(slot + 1) * 32].fill_(value)
                if fail:
                    raise RuntimeError("actual forward failed after write")
        asyncio.run(forward())
        result.put(None)
    except BaseException as exc:
        result.put(str(exc))
    finally:
        del tensor
        gc.collect()
        pool.close()
        client.end_request_named("worker-map")
        client.close()


def _cuda_rank_worker(library, socket, capabilities, rank, ready, drain, result):
    import torch
    from omni_flow.data_flow.client.forward import NativeWorkerForward
    native = harness.load_extension(Path(library))
    client = native.Client(socket)
    torch.cuda.set_device(rank)
    request = client.begin_request("rank-map")
    pool = client.map_pool(request, client.next_id(), f"rank-{rank}", ordinal=rank)
    tensor = torch.utils.dlpack.from_dlpack(pool.dlpack('{"dtype":"f32","shape":[16]}'))
    try:
        model = torch.nn.Linear(4, 4, bias=False, device=f"cuda:{rank}")
        with torch.no_grad():
            model.weight.copy_(torch.eye(4, device=f"cuda:{rank}") * (rank + 2))
            async def forward():
                worker = await NativeWorkerForward.create_async(client, capabilities, device=f"cuda:{rank}", rank=rank)
                async with worker:
                    tensor.copy_(model(torch.arange(16, device=f"cuda:{rank}", dtype=torch.float32).reshape(4, 4)).flatten())
                    ready.set()
                    if not drain.wait(20):
                        raise RuntimeError("rank completion gate was not released")
            asyncio.run(forward())
        result.put((rank, tensor.cpu().tolist(), None))
    except BaseException as exc:
        result.put((rank, None, str(exc)))
    finally:
        del tensor
        gc.collect()
        pool.close()
        client.end_request_named("rank-map")
        client.close()


class DiffusionNativeTest(unittest.TestCase):
    def test_tp2_actual_worker_forward_cancel_waits_for_both_rank_fences(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required; reserves GPU 0 and 1")
        import torch
        self.assertGreaterEqual(torch.cuda.device_count(), 2)
        with harness.fixture() as (client, service):
            request = client.begin_request("tp2")
            pools = [dict(config=dict(name=f"rank-{rank}", slots=1, page_bytes=64,
                                      storage=dict(medium="device", ordinal=rank)),
                          domain="global", aligned_group="tp2") for rank in range(2)]
            harness.call(client, "register", request=dict(owner=harness.owner(client), request=request, pools=pools))
            harness.call(client, "register_aligned_group", request=dict(owner=harness.owner(client),
                         request=request, name="tp2", pools=["rank-0", "rank-1"]))
            binding = json.dumps(dict(resource="state", component="data", pool=None, rank=None,
                components=[dict(component="data", pool=f"rank-{rank}",
                                 rank=dict(rank=rank, component=0)) for rank in range(2)]))
            lease = client.kv_sequence_prepare(binding, request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(lease.summary_json)["assignment"]["private_slots"]
            producer = lease.begin_kv(slots)
            context = multiprocessing.get_context("spawn")
            ready, drain = [context.Event() for _ in range(2)], [context.Event() for _ in range(2)]
            result = context.Queue()
            workers = [context.Process(target=_cuda_rank_worker, args=(harness.native.__file__, service["socket"],
                json.loads(producer.capabilities_json), rank, ready[rank], drain[rank], result)) for rank in range(2)]
            try:
                for worker in workers:
                    worker.start()
                for event in ready:
                    self.assertTrue(event.wait(30), "rank did not reach actual forward")
                client.cancel_named_request("tp2")
                with ThreadPoolExecutor(max_workers=1) as executor:
                    closing = executor.submit(lease.close)
                    try:
                        with self.assertRaises(TimeoutError):
                            closing.result(0.1)
                        drain[0].set()
                        rank, values, error = result.get(timeout=20)
                        self.assertEqual(rank, 0)
                        self.assertIsNone(error)
                        self.assertEqual(values, [float(i * 2) for i in range(16)])
                        with self.assertRaises(TimeoutError):
                            closing.result(0.1)
                    finally:
                        drain[1].set()
                    closing.result(20)
                rank, values, error = result.get(timeout=20)
                self.assertEqual(rank, 1)
                self.assertIsNone(error)
                self.assertEqual(values, [float(i * 3) for i in range(16)])
                client.end_request_named("tp2", None, True)
            finally:
                for event in drain:
                    event.set()
                for worker in workers:
                    if worker.pid is not None:
                        worker.join(25)
                        if worker.is_alive():
                            worker.terminate()
                            worker.join(5)

    def test_parent_cancel_wakes_scratch_capacity_wait_and_reclaims_allocation(self):
        from omni_flow.data_flow.client.sequence import DataFlowV2Sequence
        from omni_flow.data_flow.client.diffusion import NativeDiffusionScratch
        from omni_flow.data_flow.client.allocation import PageAllocationIntent
        with harness.fixture() as (client, config):
            registration = client.begin_request("scratch-model")
            harness.call(client, "register", request=dict(owner=harness.owner(client), request=registration,
                pools=[dict(config=dict(name="scratch", slots=1, page_bytes=32,
                                        storage=dict(medium="host")),
                            domain="global", aligned_group="scratch-group")]))
            harness.call(client, "register_aligned_group", request=dict(owner=harness.owner(client),
                request=registration, name="scratch-group", pools=["scratch"]))
            class Scope:
                _native_client = client
                def parameter_name(self, name):
                    return "resource:" + name
                def begin_request(self, req_id, session_id=None):
                    return client.resolve_request(req_id, session_id)
                def resolve_request(self, req_id, session_id=None):
                    return client.resolve_request(req_id, session_id)
            facade = Scope()
            facade.sequence_provider = DataFlowV2Sequence(facade, dict(kv=dict(resource="state",
                component="data", pool="scratch", rank=None, components=[]), kv_page_size=4))
            resources = NativeDiffusionScratch(facade)
            parent = client.begin_request("parent", "session")
            resources.bind_parent("parent", "session")
            async def capacity_wait():
                from omni_flow.utils.native_runtime.asyncio import call_native
                await resources.allocate_async("state", PageAllocationIntent(private_pages=1), req_id="branch-a", session_id="session")
                waiting = asyncio.create_task(resources.allocate_async("state", PageAllocationIntent(private_pages=1),
                    req_id="branch-b", session_id="session"))
                await asyncio.sleep(.15)
                self.assertFalse(waiting.done(), "capacity wait must remain native and pending")
                await call_native(client.cancel_named_request_async, harness.native.NativeCompletionPort,
                                  name="parent", session="session")
                with self.assertRaises(Exception) as caught:
                    await asyncio.wait_for(waiting, 5)
                self.assertNotIsInstance(caught.exception, TimeoutError)
                await resources.release_async("branch-a", "session")
            asyncio.run(capacity_wait())
            client.end_request_named("parent", "session", True)
            self.assertIsNone(client.cleanup_request_id("parent", "session"))
            client.begin_request("next", "session")
            resources.bind_parent("next", "session")
            asyncio.run(resources.allocate_async("state", PageAllocationIntent(private_pages=1), req_id="next-branch", session_id="session"))
            asyncio.run(resources.release_async("next-branch", "session"))
            client.end_request_named("next", "session")
            client.end_request_named("scratch-model")

    def test_async_cold_prefix_scratch_and_failure_cleanup(self):
        self._exercise("cpu")

    def test_async_remote_scratch_and_failure_cleanup(self):
        self._exercise("cpu", external=True)

    def test_async_cuda_cold_prefix_scratch_and_failure_cleanup(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self._exercise("cuda:0")

    def test_async_cuda_two_branches_share_original_publication_owner(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self._exercise("cuda:0", fail=False, multi=True)

    def test_async_cuda_unused_alias_remains_zero_expected(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self._exercise("cuda:0", fail=False, unused=True)

    def test_async_cuda_missing_branch_publication_drains_original_generation(self):
        if not harness.cuda:
            self.skipTest("explicit --cuda required")
        self._exercise("cuda:0", fail=False, multi=True, unused=True, omit_publish=True)

    def test_async_registered_planner_success_finishes_original_context(self):
        self._exercise("cpu", fail=False)

    def test_async_two_branches_share_original_publication_owner(self):
        self._exercise("cpu", fail=False, multi=True)

    def test_async_unused_registered_alias_remains_zero_expected(self):
        self._exercise("cpu", fail=False, unused=True)

    def test_async_one_branch_cannot_cover_another_missing_publication(self):
        self._exercise("cpu", fail=False, multi=True, omit_publish=True)

    def test_async_missing_prefix_publication_fails_original_finish(self):

        self._exercise("cpu", fail=False, omit_publish=True)

    def _exercise(self, device, external=False, fail=True, multi=False,
                  unused=False, omit_publish=False):

        import torch
        def invoke(target, operation, *args, **kwargs):
            return asyncio.run(getattr(target, operation + "_async")(*args, **kwargs))
        from omni_flow.data_flow.client.manager import NativeDataFlowManager
        from omni_flow.compute_flow.diffusion.backends.sglang.paged_kv import SglangPagedKVPlanner, PagedKVBranch
        from omni_flow.compute_flow.diffusion.identity import RequestGeneration
        from omni_flow.control_flow.sdk.protocol import RequestKey

        # Cold causal prefixes are optional cache entries. Declare that same
        # resource capability as production instead of the required-page fixture.
        from prepared_planner_endpoint import PreparedPlannerEndpoint, configure_workspace
        from test_native_forward_handoff import native_call
        with harness.kv_fixture(device=device != "cpu",
                configure=lambda config: configure_workspace(config, device)) as (client, config):

            from omni_flow.compute_flow.utils.kv_resource_projection import KvResourceProjection
            # Use the same original model registration/discovery authority as startup.
            # No synthetic manifests or per-request discovery bypass is supplied.
            model = client.model_pools(json.dumps(dict(resource=dict(name="diffusion-kv",
                parameter="cleanup-fixture:state", revision="v1", schema="u8",
                layout="kv", components=[]))))
            layout = dict(version=2, sub_axes=[["data"]], slice_axes=[["0"]],
                tensor=dict(page_size=4, mid_shape=[1], post_shape=[8], dtype="u8",
                            dummy_prefix_rows=4, sliding_window=None), codec=dict(kind="l1_block"))
            component = model.add_component(json.dumps(dict(layout=layout, canonical_layout=layout,
                page_count=16, device=None if device == "cpu" else 0,
                resource_group=dict(group_id="full", kind="token_pages", same_slots=True))))
            harness.seal_model(model)
            pool = component.pool
            registration = client.begin_request("diffusion-model")
            mapping = client.map_pool(registration, client.next_id(), pool)
            tensor = torch.utils.dlpack.from_dlpack(mapping.dlpack('{"dtype":"u8","shape":[512]}'))
            self.assertEqual(tensor.is_cuda, device != "cpu")
            # Construct the actual startup owner. Its sequence_provider is a
            # read-only, single-flight property and performs original registry
            # registration itself; do not replace it or use a partial __new__.
            mapping_client = client
            devices = {"cpu": dict(weight="weights", tmp="cpu")}
            if device != "cpu":
                devices[device] = dict(weight=pool, tmp="planner-workspace")
            registered = harness.call(client, "describe_models",
                parameter="cleanup-fixture:state", revision="v1")["models"]
            kv, page_size, ranks = KvResourceProjection.kv_config_from_manifests(registered)
            self.assertEqual(page_size, 4)
            facade = NativeDataFlowManager(config=dict(socket=config["socket"],
                model="cleanup-fixture", revision="v1", devices=devices,
                sequence=dict(kv=kv, kv_page_size=page_size, participants=ranks)))
            client = facade._native_client
            resources = facade._resources
            facade.configure_sequence_resource_projection(KvResourceProjection)
            manifests = facade.discover_model("state", visible_only=False)
            self.assertEqual(KvResourceProjection.kv_config_from_manifests(manifests),
                             (kv, page_size, ranks))
            provider = facade.sequence_provider
            self.assertIs(provider, facade.sequence_provider)
            unused_model = unused_component = None
            if unused:
                unused_model = client.model_pools(json.dumps(dict(resource=dict(name="diffusion-unused",
                    parameter="cleanup-fixture:unused", revision="v1", schema="u8",
                    layout="kv", components=[]))))
                unused_component = unused_model.add_component(json.dumps(dict(layout=layout, canonical_layout=layout,
                    page_count=4, device=None, resource_group=dict(group_id="full", kind="token_pages", same_slots=True))))
                harness.seal_model(unused_model)
            if unused:
                facade.sequence_provider.configure_publication_roster(
                    ("state", "unused"),
                    history_bindings=())
            planner = SglangPagedKVPlanner(facade, param_name="state", page_size=4,
                                           page_capacity=16, device=device)
            generation = RequestGeneration(RequestKey("session", "diffusion"), 0)
            parent = client.begin_request("diffusion", "session")
            plan = invoke(planner, "allocate", generation, session_id="session", branches=(
                PagedKVBranch("cond", 4, cacheable_causal_prefix_hash_ids=(1, 2, 3, 4)),
                *((PagedKVBranch("other", 4, cacheable_causal_prefix_hash_ids=(5, 6, 7, 8)),) if multi else ())))
            if multi:
                self.assertEqual(len(plan.prefix_misses), 2)
                self.assertNotEqual(plan.prefix_misses[0].page_ids, plan.prefix_misses[1].page_ids)
                operations = [json.loads(planner._prepared[miss.owner_id].lease.summary_json)["operation"]
                              for miss in plan.prefix_misses]
                self.assertEqual(len(set(operations)), 2)

                self.assertEqual(set(planner._parents.values()), {("diffusion", "session")})

            class ExternalRuntime:
                supports_native_kv_capabilities = True
                def forward(self, *, native_kv_capabilities, slots, value, fail=False, native_tensor_context=None, native_kv_slot_bindings=None):
                    if native_kv_slot_bindings is not None:
                        from omni_flow.compute_flow.utils.paged_kv_slots import remap_token_locations
                        locations = torch.tensor(slots) * 4
                        slots = (remap_token_locations(locations, native_kv_slot_bindings, 0) // 4).tolist()
                    context = multiprocessing.get_context("spawn")
                    queue = context.Queue()
                    worker = context.Process(target=_host_worker, args=(harness.native.__file__,
                        config["socket"], pool, native_kv_capabilities, slots, value, fail, queue))
                    worker.start()
                    outcome = queue.get(timeout=30)
                    worker.join(30)
                    if worker.exitcode != 0:
                        raise RuntimeError("native worker did not exit cleanly")
                    if outcome is not None:
                        raise RuntimeError(outcome)
            runtime = PreparedPlannerEndpoint(client, config["socket"], pool, device,
                                              512, 32, external=external)
            invoke(planner, "prepare_workspace", generation, runtime, 64, 64, plan)
            def prefill(miss, **kwargs):
                return runtime.forward(slots=list(miss.page_slots), value=17, **kwargs)
            if omit_publish:
                # Execute the original accepted prefix writer and its actual
                # Host/CUDA fence, then deliberately omit only the publish call.
                if multi:
                    self.assertTrue(invoke(planner, "ensure_prefix_materialized", plan, "cond", prefill))
                miss = plan.prefix_misses[1 if multi else 0]

                workspace, _, _ = planner._prefix_workspaces[miss.owner_id]
                prefill(miss, prepared_workspace=workspace, native_kv_retained=True,
                        native_kv_slot_bindings=planner._slot_bindings([miss.owner_id]))
                # PreparedPlannerEndpoint's Worker.command awaits the original
                # native completion receipt, including its CUDA stream fence,
                # before returning. No manual synchronize or fabricated ACK.
            else:
                for branch in (("cond", "other") if multi else ("cond",)):
                    self.assertTrue(invoke(planner, "ensure_prefix_materialized", plan, branch, prefill))
                    self.assertFalse(invoke(planner, "ensure_prefix_materialized", plan, branch, prefill))
            scratch = int(plan.slot_ids[0]) // 4
            for value in (() if omit_publish else (31, 32, 33)):
                invoke(planner, "forward", [plan], runtime.forward_async, slots=[scratch], value=value)
                self.assertEqual(tensor[scratch * 32:(scratch + 1) * 32].tolist(), [value] * 32)
            if fail:
                with self.assertRaisesRegex(RuntimeError, "actual forward"):
                    invoke(planner, "forward", [plan], runtime.forward_async, slots=[scratch], value=99, fail=True)
            invoke(planner, "release_request", generation)
            runtime.close()
            self.assertEqual(client.resolve_request("diffusion", "session"), parent)
            # Success and deliberately failed forward both use the original native
            # cleanup, including owner barrier and provider drain; it is not direct ACK.
            if omit_publish:
                with self.assertRaisesRegex(Exception, "publication coverage gap"):
                    invoke(facade, "finish_request", "diffusion", "session", cancel=False)
                # Logical failure is still reported, but original cancellation
                # and physical request retirement must complete before return.
                self.assertIsNone(client.cleanup_request_id("diffusion", "session"))
            elif fail:
                # Cancellation is a typed terminal outcome, returned only after
                # the original cleanup has joined accepted physical work.
                with self.assertRaises(harness.native.NativeCancelled):
                    invoke(facade, "finish_request", "diffusion", "session", cancel=True)
            else:
                invoke(facade, "finish_request", "diffusion", "session", cancel=False)

            self.assertIsNone(client.cleanup_request_id("diffusion", "session"))
            if external:
                from omni_flow.data_flow.client.diffusion import NativeDiffusionScratch, NativeScratchBackbone
                from omni_flow.data_flow.client.allocation import PageAllocationIntent
                resources = NativeDiffusionScratch(facade)
                stage = client.begin_request("stage-request", "session")
                assignment = invoke(resources, "allocate", "state", PageAllocationIntent(private_pages=1),
                    req_id="stage-request", session_id="session")
                backbone = NativeScratchBackbone(ExternalRuntime(), resources, lambda: [("stage-request", "session")])
                for value in (61, 62):
                    invoke(backbone, "forward", slots=list(assignment.writable_slots), value=value)
                slot = assignment.writable_slots[0]
                self.assertEqual(tensor[slot * 32:(slot + 1) * 32].tolist(), [62] * 32)
                invoke(resources, "release", "stage-request", "session")
                self.assertEqual(client.resolve_request("stage-request", "session"), stage)
                invoke(facade, "finish_request", "stage-request", "session")
            del tensor
            gc.collect()
            mapping.close()
            asyncio.run(native_call(mapping_client, "finish_request_named", name="diffusion-model"))
            self.assertEqual(harness.call(client, "health")["global_private_reserved_pages"], 0)
            async def retire_registration(registration, original_component):
                # Registration retirement does not close installed ModelTensor
                # mappings. Retire their original handle, then join its real
                # mapping fence/ACK before requiring registration retirement.
                # All exported tensor aliases were dropped above; close must
                # fail if any live alias was accidentally retained.
                await native_call(original_component, "retire")
                await native_call(original_component, "close")
                # Retire is a checked try operation, not a drain Future:
                # even another pool with active scheduler work can return False.
                # Keep the original handle and require actual retirement within
                # the existing native-model test bounded observation window.
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 3.0
                attempts = 0
                while not await native_call(registration, "retire"):
                    attempts += 1
                    if loop.time() >= deadline:
                        health = await native_call(client, "call_value", request={"method": "health"})
                        self.fail(f"original registration did not physically retire: pool={original_component.pool} attempts={attempts} health={health}")
                    await asyncio.sleep(0.005)
                self.assertTrue(await native_call(registration, "retire"))
                await native_call(registration, "close")

            if unused_model is not None:
                asyncio.run(retire_registration(unused_model, unused_component))
            asyncio.run(retire_registration(model, component))
            invoke(facade, "stop")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--daemon", type=Path, required=True)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    harness.native = harness.load_extension(args.library)
    harness.daemon_binary = args.daemon
    harness.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
