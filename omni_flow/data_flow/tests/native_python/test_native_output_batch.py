"""Prepared request outputs preserve cancellation, capacity and compute fences."""
import argparse
import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import test_native_resources as resources
from omni_flow.utils.native_runtime.calls import run_async, native_call
from omni_flow.data_flow.client.forward import stream
h = resources.harness


class OutputBatchTest(unittest.TestCase):
    def test_later_group_failure_does_not_pin_earlier_views_in_traceback(self):
        import weakref
        import torch
        import omni_flow.data_flow.client.resources as module
        with h.fixture(configure=resources.configure) as (client, _):
            manager = resources.adapter(client)
            first = client.begin_request('adapt-first-group')
            second = client.begin_request('adapt-second-group')
            original, views, errors = module._adapt_output, [], []
            def adapt(resource, request, name):
                if name == 'second-failure':
                    raise RuntimeError('injected later group failure')
                value = original(resource, request, name)
                views.append(weakref.ref(value))
                return value
            async def exercise():
                specs = [dict(param_name=name, req_id=request, shape=(2, 1),
                              dtype=torch.int64, device='cpu') for name, request in
                         [('first-success', first), ('second-failure', second)]]
                with patch.object(module, '_adapt_output', adapt):
                    try:
                        await manager.create_outputs_async(specs)
                    except RuntimeError as error:
                        self.assertIn('injected later group failure', str(error))
                        errors.append(error)  # Keep the real traceback reachable.
                    else:
                        self.fail('expected later group failure')
                self.assertEqual(len(views), 1)
                self.assertTrue(all(view() is None for view in views),
                                'earlier batch views retained by failure traceback')
                await manager.release_tmp_cache_async(first)
                await manager.release_tmp_cache_async(second)
            try:
                asyncio.run(asyncio.wait_for(exercise(), 10))
                self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
            finally:
                errors.clear()
                client.end_request_named('adapt-first-group')
                client.end_request_named('adapt-second-group')

    def test_output_adaptation_failure_releases_completed_sibling_views(self):
        import weakref
        import torch
        import omni_flow.data_flow.client.resources as module
        with h.fixture(configure=resources.configure) as (client, _):
            manager = resources.adapter(client)
            request = client.begin_request('adapt-failure')
            original, views = module._adapt_output, []
            def adapt(resource, request, name):
                if name == 'f-2':
                    raise RuntimeError('injected output adaptation failure')
                result = original(resource, request, name)
                views.append(weakref.ref(result))
                return result
            async def exercise():
                specs = [dict(param_name=f'f-{i}', req_id=request, shape=(2, 1),
                              dtype=torch.int64, device='cpu') for i in range(4)]
                with patch.object(module, '_adapt_output', adapt):
                    with self.assertRaisesRegex(RuntimeError, 'injected output adaptation failure'):
                        await manager.create_outputs_async(specs)
                self.assertEqual(len(views), 2)
                self.assertTrue(all(view() is None for view in views))
                await manager.release_tmp_cache_async(request)
            asyncio.run(asyncio.wait_for(exercise(), 10))
            self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
            client.end_request_named('adapt-failure')

    def test_output_adaptation_cancellation_joins_accepted_batch(self):
        import weakref
        import torch
        import omni_flow.data_flow.client.resources as module
        with h.fixture(configure=resources.configure) as (client, _):
            manager = resources.adapter(client)
            request = client.begin_request('adapt-cancel')
            original, views = module._adapt_output, []
            entered, release = threading.Event(), threading.Event()
            observed = {}
            def adapt(resource, request, name):
                observed['thread'] = threading.get_ident()
                if name == 'f-1':
                    entered.set()
                    if not release.wait(5):
                        raise RuntimeError('adaptation release deadline')
                result = original(resource, request, name)
                views.append(weakref.ref(result))
                return result
            async def exercise():
                specs = [dict(param_name=f'f-{i}', req_id=request, shape=(2, 1),
                              dtype=torch.int64, device='cpu') for i in range(4)]
                with patch.object(module, '_adapt_output', adapt):
                    task = asyncio.create_task(manager.create_outputs_async(specs))
                    while not entered.is_set():
                        await asyncio.sleep(.001)
                    self.assertNotEqual(observed['thread'], threading.get_ident())
                    task.cancel()
                    await asyncio.sleep(.02)
                    self.assertFalse(task.done(), 'accepted adaptation must physically drain')
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                self.assertTrue(all(view() is None for view in views))
                await manager.release_tmp_cache_async(request)
            try:
                asyncio.run(asyncio.wait_for(exercise(), 10))
                self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
                client.end_request_named('adapt-cancel')
            finally:
                release.set()

    async def prepare(self, client, worker, name, source):
        if not hasattr(self, 'manager'):
            self.manager = resources.adapter(client)
        manager = self.manager
        manager._native_client = client
        request = client.begin_request(name)
        rows = len(next(iter(source.values())))
        outputs = await run_async(stream.prepare_output_tensors_steps(manager, request, None,
            [(key, value.dtype, tuple(value.shape[1:])) for key, value in source.items()], rows, 1), h.native)
        authority = stream.export_stream(manager, request, outputs)
        info = {}
        info['output_tensors'] = await run_async(stream.prepare_compute_buffers_steps(
            SimpleNamespace(_native_client=worker), authority, 0, info), h.native)
        for key, value in source.items():
            info['output_tensors'][key].copy_(value)
        return manager, request, outputs, authority, info

    async def drain(self, worker, prepared):
        manager, request, outputs, _, info = prepared
        await run_async(stream.close_compute_buffers_steps(SimpleNamespace(_native_client=worker), info), h.native)
        outputs.clear()
        await manager.release_tmp_cache_async(request)

    def run_cancelled_copy(self, cuda=False, inherited=False):
        import torch
        from omni_flow.compute_flow.utils.resource_program import capture_compute_context
        with h.fixture(configure=resources.configure) as (client, config):
            worker = h.native.Client(config['socket'])
            source = {'ids': torch.arange(8, dtype=torch.int64).reshape(2, 4)}
            entered, release = threading.Event(), threading.Event()
            original = stream._copy_prepared_rows
            observed = {}
            cuda_stream = torch.cuda.Stream() if cuda else None
            def copy(*args):
                observed['thread'] = threading.get_ident()
                if cuda: observed['stream'] = torch.cuda.current_stream().cuda_stream
                entered.set()
                if not release.wait(5): raise RuntimeError('copy release deadline')
                original(*args)
            async def exercise():
                prepared = await self.prepare(client, worker, 'cancel-copy', source)
                manager, _, outputs, authority, _ = prepared
                target = stream.PreparedOutputTensors({key: torch.zeros_like(value,
                    device='cuda' if cuda else 'cpu') for key, value in source.items()}, outputs.allocations_by_rank, outputs)
                packet, = stream.publish_rows_batch(None, [(authority, {}, 0, 1)])
                owner_thread = threading.get_ident()
                with patch.object(stream, '_copy_prepared_rows', copy):
                    if inherited:
                        with capture_compute_context():
                            task = asyncio.create_task(stream.consume_rows_async(manager, packet, target))
                    else:
                        task = asyncio.create_task(stream.consume_rows_async(manager, packet, target))
                    while not entered.is_set(): await asyncio.sleep(.001)
                    task.cancel()
                    await asyncio.sleep(.02)
                    self.assertFalse(task.done(), 'accepted compute must physically drain before cancellation')
                    self.assertNotEqual(observed['thread'], owner_thread)
                    self.assertGreater(h.call(client, 'health')['tmp_used_bytes'], 0)
                    release.set()
                    with self.assertRaises(asyncio.CancelledError): await asyncio.wait_for(task, 5)
                if cuda: cuda_stream.synchronize()
                for key in source: torch.testing.assert_close(target[key][:1].cpu(), source[key][:1])
                target.clear()
                await self.drain(worker, prepared)
            try:
                if cuda:
                    with torch.cuda.stream(cuda_stream): asyncio.run(exercise())
                    self.assertEqual(observed['stream'], cuda_stream.cuda_stream)
                else: asyncio.run(exercise())
                self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
                client.end_request_named('cancel-copy')
            finally:
                release.set()
                worker.close()

    def test_cancelled_cpu_copy_observer_drains_before_release(self):
        self.run_cancelled_copy()

    def test_cuda_target_preserves_stream_and_cancelled_copy_drain(self):
        if not h.cuda: self.skipTest('explicit --cuda required')
        self.run_cancelled_copy(cuda=True)

    def test_cuda_entry_snapshot_reuses_existing_compute_context(self):
        if not h.cuda: self.skipTest('explicit --cuda required')
        self.run_cancelled_copy(cuda=True, inherited=True)

    def test_mixed_request_cancellation_preserves_other_outputs_and_reclaims_all(self):
        import torch
        def configure(config):
            resources.configure(config)
            for pool in config['pools']:
                if pool['name'] == 'cpu': pool['slots'] = 64
        with h.fixture(configure=configure) as (client, config):
            worker = h.native.Client(config['socket'])
            async def exercise():
                prepared = []
                for index in range(8):
                    source = {'flag': torch.arange(8, dtype=torch.uint8).reshape(4, 2)[:, :1],
                              'ids': torch.arange(8, dtype=torch.int64).reshape(4, 2) + index,
                              'scores': torch.arange(12, dtype=torch.float32).reshape(4, 3) + index}
                    prepared.append(await self.prepare(client, worker, f'output-{index}', source))
                def cancel():
                    yield native_call(client, 'cancel_named_request', name='output-3')
                await run_async(cancel(), h.native)
                # Notification is pure local metadata, not a cancellation authority.
                results = stream.publish_rows_batch(None, [(row[3], {}, 1, 4) for row in prepared])
                for index, (row, packet) in enumerate(zip(prepared, results)):
                    if index != 3:
                        await stream.consume_rows_async(None, packet, row[2])
                        torch.testing.assert_close(row[2]['ids'][1:],
                            (torch.arange(8).reshape(4, 2) + index)[1:])
                    await self.drain(worker, row)
                await self.manager.close_resources_async()
                for index in range(8): client.end_request_named(f'output-{index}')
            asyncio.run(asyncio.wait_for(exercise(), 20))
            self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
            worker.close()

    def test_invalid_notification_does_not_change_capacity_or_prevent_next_rows(self):
        import torch
        with h.fixture(configure=resources.configure) as (client, config):
            worker = h.native.Client(config['socket'])
            async def exercise():
                row = await self.prepare(client, worker, 'payload', {'value': torch.arange(24, dtype=torch.uint8).reshape(3, 8)})
                used = h.call(client, 'health')['tmp_used_bytes']
                failed, packet = stream.publish_rows_batch(None, [(row[3], {}, 0, 4), (row[3], {}, 0, 1)])
                self.assertIsInstance(failed, ValueError)
                self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], used)
                await stream.consume_rows_async(None, packet, row[2])
                torch.testing.assert_close(row[2]['value'][0], torch.arange(8, dtype=torch.uint8))
                await self.drain(worker, row)
            asyncio.run(exercise())
            client.end_request_named('payload')
            self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
            worker.close()

    def run_capacity_wait(self, cancel=False):
        import torch
        with h.fixture(configure=resources.configure) as (client, _):
            manager = resources.adapter(client)
            holding = client.begin_request('holding')
            waiting = client.begin_request('waiting')
            async def exercise():
                held = await manager.create_outputs_async([dict(param_name='held', req_id=holding,
                    shape=(512,), dtype=torch.uint8, device='cpu')])
                task = asyncio.create_task(run_async(stream.prepare_output_tensors_steps(manager, waiting,
                    None, [('value', torch.uint8, (8,))], 1, 1), h.native))
                await asyncio.sleep(.03)
                self.assertFalse(task.done(), 'native preparation must await physical capacity')
                if cancel:
                    def cancel_request():
                        yield native_call(client, 'cancel_named_request', name='waiting')
                    await run_async(cancel_request(), h.native)
                    with self.assertRaises(h.native.NativeCancelled): await asyncio.wait_for(task, 5)
                    self.assertGreater(h.call(client, 'health')['tmp_used_bytes'], 0)
                held.clear()
                await manager.release_tmp_cache_async(holding)
                if not cancel:
                    outputs = await asyncio.wait_for(task, 5)
                    # No worker claims are needed for an unused allocation.
                    outputs.clear()
                    await manager.release_tmp_cache_async(waiting)
                await manager.close_resources_async()
            asyncio.run(asyncio.wait_for(exercise(), 10))
            client.end_request_named('holding'); client.end_request_named('waiting')
            self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)

    def test_capacity_wait_leaves_owner_loop_free_to_release_existing_output(self):
        self.run_capacity_wait()

    def test_cancel_while_waiting_capacity_preserves_other_request(self):
        self.run_capacity_wait(cancel=True)

    def test_transport_size_boundary_preserves_exact_values_and_reclaims_capacity(self):
        import torch
        with h.fixture(configure=resources.configure) as (client, config):
            worker = h.native.Client(config['socket'])
            async def exercise():
                for width in [255, 256, 257]:
                    source = {'bytes': torch.arange(width).to(torch.uint8).reshape(1, width)}
                    row = await self.prepare(client, worker, f'boundary-{width}', source)
                    await run_async(stream.close_compute_buffers_steps(SimpleNamespace(_native_client=worker), row[4]), h.native)
                    packet, = stream.publish_rows_batch(None, [(row[3], {}, 0, 1)])
                    await stream.consume_rows_async(None, packet, row[2])
                    torch.testing.assert_close(row[2]['bytes'], source['bytes'])
                    await self.drain(worker, row)
                    client.end_request_named(f'boundary-{width}')
                    self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
                await self.manager.close_resources_async()
            asyncio.run(exercise())
            worker.close()

    def test_cuda_computed_rows_preserve_exact_shared_host_values(self):
        if not h.cuda: self.skipTest('explicit --cuda required')
        import torch
        with h.fixture(configure=resources.configure) as (client, config):
            worker = h.native.Client(config['socket'])
            source = {'values': torch.arange(12, device='cuda', dtype=torch.bfloat16).reshape(3, 4),
                      'flags': torch.arange(3, device='cuda', dtype=torch.uint8).reshape(3, 1)}
            async def exercise():
                row = await self.prepare(client, worker, 'cuda-output', source)
                packet, = stream.publish_rows_batch(None, [(row[3], {}, 1, 3)])
                await stream.consume_rows_async(None, packet, row[2])
                for name, value in source.items():
                    torch.testing.assert_close(row[2][name][1:], value[1:].cpu())
                await self.drain(worker, row)
                await self.manager.close_resources_async()
            asyncio.run(exercise())
            client.end_request_named('cuda-output')
            self.assertEqual(h.call(client, 'health')['tmp_used_bytes'], 0)
            worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    h.cuda = args.cuda
    h.native = h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary = args.daemon.resolve(strict=True)
    unittest.main(argv=[__file__], verbosity=2)
