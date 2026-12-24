"""Physical mixed-request batching consumes original prepared arenas only."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_native_client as base
from test_native_forward_handoff import native_call


class CompositeWorkspaceTest(unittest.TestCase):
    def test_scatter_gather_across_original_request_arenas(self):
        self.exercise(False)

    def test_cuda_scatter_gather_across_original_request_arenas(self):
        if not base.cuda:
            self.skipTest("CUDA not requested")
        self.exercise(True)

    def test_cross_gpu_strided_scatter_reuses_original_prepared_arenas(self):
        if not base.cuda:
            self.skipTest("CUDA not requested")
        self.exercise(True, remote=True)

    def test_host_escaped_original_segment_keeps_unknown_until_explicit_retirement(self):
        self.exercise(False, escaped=True)

    def test_host_wrapped_unknown_keeps_original_registry_exclusion(self):
        self.exercise(False, cause_unknown=True)

    def exercise(self, device, remote=False, escaped=False, cause_unknown=False):
        import torch
        from omni_flow.data_flow.client.resources import DataFlowV2Resources
        from omni_flow.data_flow.client.forward.workspace import PreparedForwardWorkspace, CompositeForwardWorkspace
        from prepared_external_fixture import PreparedWorkerProbe, join_receipt, bind_stream_reader
        name = ('cuda:1' if remote else 'cuda:0') if device else 'cpu'
        ordinal = 1 if remote else 0
        source_device = 'cuda:0' if remote else name
        pool = 'gpu' if device else 'cpu'
        def configure(config):
            config['pools'].append(dict(name='workspace', slots=64, page_bytes=64, storage=dict(medium='device', ordinal=ordinal) if device else dict(medium='host')))
            config.setdefault('pool_domains', {})['workspace'] = 'tmp'
        with base.kv_fixture(device=device, configure=configure) as (client, config):
            worker = base.native.Client(config['socket'])
            bind_stream_reader(base.native, worker, name)
            manager = DataFlowV2Resources(client, {name:dict(weight=pool, tmp='workspace')}, model='test', revision='v1')
            requests = [client.begin_request(f'composite-{index}', 'session') for index in range(2)]
            async def scenario():
                executor = base.native.NativeBusinessSession().export_native_executor()
                workspaces = [await PreparedForwardWorkspace.create_async((manager, request), (name,), 256, 256, 0, executor=executor)
                              for request in requests]
                for workspace in workspaces:
                    await native_call(worker, 'prepare_workspace_grants', capabilities=json.dumps(workspace.peer_caps[0]),
                                      ordinal=ordinal, host=not device, stream=torch.cuda.current_stream(name).cuda_stream if device else 0)
                composite = CompositeForwardWorkspace(workspaces, {})
                self.assertEqual(composite.forward_layouts, [])
                # Packing uses the same original MM allocations on every call.
                # Direct device/peer transfers have no full-size Host staging.
                original_caps = [workspace.peer_caps for workspace in workspaces]
                source_stream = torch.cuda.Stream(device=source_device) if device else None
                computed = []
                def multiply(values, output):
                    computed.append(True)
                    output.copy_(values["value"] * 3)
                probe = PreparedWorkerProbe(base.native, worker, name, 0, multiply)
                await probe.prepare(workspaces[0])
                for iteration in range(4):
                    from contextlib import nullcontext
                    with torch.cuda.stream(source_stream) if device else nullcontext():
                        source = torch.arange(180, dtype=torch.float32, device=source_device)[::2]
                        if device:
                            torch.cuda._sleep(5_000_000)
                        source.add_(iteration)
                        if device:
                            producer_done = torch.cuda.Event()
                            producer_done.record(source_stream)
                        values, output_meta = await composite.pack_async({'value':source}, (90,), torch.float32)
                    if device:
                        self.assertTrue(producer_done.query(), 'packing ignored the actual source numerical stream')
                    if iteration == 0:
                        import copy
                        wire = probe.wire(workspaces[0], values, output_meta, "value")
                        # A later original segment fails physical index bounds
                        # in preflight, before any earlier leaf can be claimed.
                        late = copy.deepcopy(wire)
                        selected = late["model_extras"]["value"]["__native_consumers__"][0]
                        selected["native_composite"]["segments"][-1]["native_tmp"]["index"] = 9999
                        with self.assertRaises(ValueError) as caught:
                            await join_receipt(base.native, probe.forward_endpoint(spec=late))
                        self.assertNotIsInstance(caught.exception, base.native.NativeRpcUnconfirmed)
                        self.assertEqual(computed, [])
                        invalid = copy.deepcopy(wire)
                        invalid["model_extras"]["value"]["__native_consumers__"][0]["native_composite"]["segments"][-1]["native_tmp"]["prepared"] = False
                        with self.assertRaises(ValueError):
                            await join_receipt(base.native, probe.forward_endpoint(spec=invalid))
                        self.assertEqual(computed, [])
                        conflict = copy.deepcopy(wire)
                        direct = copy.deepcopy(conflict["model_extras"]["value"]["__native_consumers__"][0]["native_composite"]["segments"][0])
                        direct["native_tmp"]["read_only"] = True
                        conflict["model_extras"]["alias"] = direct
                        with self.assertRaisesRegex(ValueError, "conflicting"):
                            await join_receipt(base.native, probe.forward_endpoint(spec=conflict))
                        self.assertEqual(computed, [])
                    await probe.forward(workspaces[0], values, output_meta, "value")
                    actual = await composite.result_async((90,), torch.float32, name)
                    torch.testing.assert_close(actual, (source * 3).to(name))
                    self.assertEqual([workspace.peer_caps for workspace in workspaces], original_caps)
                self.assertEqual(len(computed), 4)
                with self.assertRaisesRegex(ValueError, 'prepared workspace capacities'):
                    await composite.pack_async({'value':torch.zeros(129, device=name)}, (90,), torch.float32)
                # A settled numerical failure must neither scatter an empty
                # output buffer nor retain an otherwise drained local claim.
                def ordinary_failure(values, output):
                    raise ValueError("settled numerical failure")
                failing = PreparedWorkerProbe(base.native, worker, name, 0, ordinary_failure)
                receipt = failing.forward_endpoint(spec=failing.wire(workspaces[0], values, output_meta, "value"))
                with self.assertRaisesRegex(ValueError, "settled numerical failure"):
                    await join_receipt(base.native, receipt)
                unchanged = await composite.result_async((90,), torch.float32, name)
                torch.testing.assert_close(unchanged, (source * 3).to(name))
                del unchanged, receipt
                await probe.forward(workspaces[0], values, output_meta, "value")
                if cause_unknown:
                    import gc
                    from test_native_external_release import rpc_request
                    def unknown_failure(values, output):
                        raise ValueError("numerical wrapper") from base.native.NativeQuarantined("actual unknown fence")
                    failing = PreparedWorkerProbe(base.native, worker, name, 0, unknown_failure)
                    receipt = failing.forward_endpoint(spec=failing.wire(workspaces[0], values, output_meta, "value"))
                    with self.assertRaisesRegex(ValueError, "numerical wrapper") as caught:
                        await join_receipt(base.native, receipt)
                    self.assertIsInstance(caught.exception.__cause__, base.native.NativeQuarantined)
                    queue = base.native.NativeRpcCompletions([0], 0)
                    queue.submit(rpc_request("external_forward", {}), receipt)
                    with self.assertRaises(base.native.NativeRpcUnconfirmed):
                        queue.ready()
                    with self.assertRaises(base.native.NativeRpcUnconfirmed):
                        queue.close()
                    with self.assertRaises(RuntimeError):
                        worker.claim_workspace_grant(json.dumps(workspaces[0].peer_caps[0][0]), 0, True, 0)
                    # The isolated test tears down the Unknown observer without
                    # delivering any row; original finish below still performs
                    # physical retirement before the parent arena is closed.
                    del queue, receipt;gc.collect()
                if escaped:
                    import gc
                    aliases = []
                    def escape(values, output):
                        aliases.append(values["raw"])
                        output.copy_(values["value"] * 3)
                    escaped_probe = PreparedWorkerProbe(base.native, worker, name, 0, escape)
                    # The composite gather itself is an owned dense tensor.
                    # Deliberately escape a real original segment view instead.
                    values["raw"] = values["value"]["__native_consumers__"][0]["native_composite"]["segments"][0]
                    receipt = escaped_probe.forward_endpoint(spec=escaped_probe.wire(workspaces[0], values, output_meta, "value"))
                    with self.assertRaises(base.native.NativeRpcUnconfirmed):
                        await join_receipt(base.native, receipt)
                    with self.assertRaises(RuntimeError):
                        worker.claim_workspace_grant(json.dumps(workspaces[0].peer_caps[0][0]), 0, True, 0)
                    # No peer ACK is manufactured. Explicit isolated-fixture
                    # cleanup drops the escaped numerical alias, then the
                    # Unknown observer; actual original retirement below is
                    # still required before parent arenas can be released.
                    aliases.clear();gc.collect();del receipt;gc.collect()
                for workspace in workspaces:
                    await native_call(worker, 'finish_workspace_grants', capabilities=json.dumps(workspace.peer_caps[0]))
                    await workspace.close_async()
            asyncio.run(asyncio.wait_for(scenario(), 15))
            for index in range(2):
                client.end_request_named(f'composite-{index}', 'session')
            worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    base.cuda = args.cuda
    base.native = base.load_extension(args.library.resolve(strict=True))
    base.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
