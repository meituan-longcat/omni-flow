"""Native grant copy ownership against private MM and actual CUDA streams."""
import argparse
import asyncio
import gc
import json
from pathlib import Path
import unittest
import weakref

import test_native_client as h
from test_native_resources import adapter, configure
from omni_flow.data_flow.client.forward.external import grant_tensor
from omni_flow.utils.native_runtime.asyncio import call_native


async def call(owner, name, **kwargs):
    return await call_native(getattr(owner, name + '_async'), h.native.NativeCompletionPort, **kwargs)


async def workspace(resources, request):
    return await call(resources._resources, 'prepare_external_workspace', request=request,
                      names=['checkpoint'], specs_json=json.dumps([dict(dtype='u8', shape=[64])]),
                      device_name='cpu', participants=1)


class TensorCopyTest(unittest.TestCase):
    def test_compute_receipt_keeps_dma_source_after_observer_cancel_and_drains_batch(self):
        import torch
        if not h.cuda:
            self.skipTest('requires --cuda')
        with h.fixture(configure=configure) as (client, _):
            async def run():
                source = torch.full((4096,), 73, dtype=torch.int32, pin_memory=True)
                reference = weakref.ref(source)
                destination = torch.empty_like(source, device='cuda')
                streams = [torch.cuda.Stream(), torch.cuda.Stream()]
                events = []
                for index, stream in enumerate(streams):
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(300_000_000)
                        if index == 0:
                            destination.copy_(source, non_blocking=True)
                        event = torch.cuda.Event()
                        event.record(stream)
                        events.append(event)
                receipt = h.native.record_compute_completion(
                    [(0, stream.cuda_stream) for stream in streams], [source])
                del source
                waiter = asyncio.create_task(call(receipt, 'result'))
                await asyncio.sleep(0)
                waiter.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiter
                if not all(event.query() for event in events):
                    self.assertIsNotNone(reference(), 'DMA source outlives a cancelled observer')
                row = dict(compute=[receipt], batches=[], waits=[], activations=[], checkpoints=[],
                           private=[], claims=[], capabilities=[], closes=[])
                outcomes = await call(client, 'finish_compute_borrows', rows=[row, row])
                self.assertEqual(outcomes, [([], False, []), ([], False, [])])
                self.assertTrue(all(event.query() for event in events))
                gc.collect()
                self.assertIsNone(reference())
                self.assertTrue(torch.equal(destination.cpu(), torch.full((4096,), 73, dtype=torch.int32)))
            asyncio.run(asyncio.wait_for(run(), 20))

    def roundtrip(self, device):
        import torch
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request('copy-roundtrip')
            async def run():
                owner = await workspace(resources, request)
                grant = owner.grant
                tensor = grant_tensor(grant, 0, dict(dtype='u8', shape=[64]))
                tensor.fill_(93)
                del tensor
                stream = torch.cuda.Stream() if device == 'cuda' else None
                for value in (2, 7, 19):
                    source = torch.empty((2, 3), dtype=torch.int32, device=device).t()
                    destination = torch.full((8, 8), -71, dtype=torch.int32, device=device)
                    target = destination[2:5, 3:5]
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            source.fill_(value)
                        stream.wait_stream(torch.cuda.current_stream())
                    else:
                        source.fill_(value)
                    kwargs = dict(index=0, offset=8, stream=None if stream is None else stream.cuda_stream)
                    await call(grant, 'copy_from_tensor', tensor=source, **kwargs)
                    await call(grant, 'copy_to_tensor', tensor=target, **kwargs)
                    expected = torch.full((8, 8), -71, dtype=torch.int32)
                    expected[2:5, 3:5] = value
                    self.assertTrue(torch.equal(destination.cpu(), expected))
                    tensor = grant_tensor(grant, 0, dict(dtype='u8', shape=[64]))
                    self.assertEqual(tensor[:8].tolist(), [93] * 8)
                    self.assertEqual(tensor[32:].tolist(), [93] * 32)
                    del tensor
                    self.assertFalse(grant.closed)
                await call(owner, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_cpu_transposed_capture_and_padded_restore(self):
        self.roundtrip('cpu')

    def test_cuda_capture_restore_and_buffer_reuse(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        self.roundtrip('cuda')

    def test_rejection_preserves_data_and_releases_reservation(self):
        import torch
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request('copy-reject')
            async def run():
                owner = await workspace(resources, request)
                grant = owner.grant
                tensor = grant_tensor(grant, 0, dict(dtype='u8', shape=[64]))
                tensor.fill_(37)
                with self.assertRaisesRegex(RuntimeError, 'exported views'):
                    await call(grant, 'copy_from_tensor', tensor=torch.zeros(4), index=0, offset=0, stream=None)
                del tensor
                for index, offset, tensor in [(1, 0, torch.zeros(4)), (0, 60, torch.zeros(4))]:
                    with self.assertRaises(ValueError):
                        await call(grant, 'copy_from_tensor', tensor=tensor, index=index, offset=offset, stream=None)
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    await call(grant, 'copy_to_tensor', tensor=torch.zeros(1).expand(4), index=0, offset=0, stream=None)
                if h.cuda:
                    with self.assertRaisesRegex(ValueError, 'overlaps'):
                        await call(grant, 'copy_to_tensor', tensor=torch.zeros(1, device='cuda').expand(4),
                                   index=0, offset=0, stream=torch.cuda.current_stream().cuda_stream)
                tensor = grant_tensor(grant, 0, dict(dtype='u8', shape=[64]))
                self.assertEqual(tensor.tolist(), [37] * 64)
                del tensor
                await call(grant, 'copy_from_tensor', tensor=torch.zeros(4), index=0, offset=0, stream=None)
                await call(owner, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_cancelled_observer_close_waits_for_actual_cuda_and_keeps_loop_live(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        import torch
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            request = client.begin_request('copy-cancel')
            async def run():
                owner = await workspace(resources, request)
                stream = torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    source = torch.empty(8, dtype=torch.int32, device='cuda')
                    source.fill_(0)
                # Warm Torch's first-use kernel dispatch before constructing
                # the actual delayed producer; no native copy is prewarmed.
                stream.synchronize()
                done = torch.cuda.Event()
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(300_000_000)
                    source.fill_(23)
                    done.record(stream)
                self.assertFalse(done.query(), 'delay must leave an actual pending producer')
                weak = weakref.ref(source)
                task = asyncio.create_task(call(owner.grant, 'copy_from_tensor', tensor=source,
                    index=0, offset=0, stream=stream.cuda_stream))
                del source
                await asyncio.sleep(0)  # Native submission reserves the grant.
                self.assertFalse(task.done())
                self.assertIsNotNone(weak())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                closing = asyncio.create_task(call(owner, 'close'))
                ticks = 0
                while not closing.done():
                    ticks += 1
                    await asyncio.sleep(.001)
                await closing
                self.assertGreater(ticks, 1, 'owner loop did not run during CUDA drain')
                self.assertTrue(done.query(), 'close escaped the actual producer fence')
                gc.collect()
                self.assertIsNone(weak(), 'completed copy retained framework storage')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_worker_drains_staged_fields_before_source_completion(self):
        self.worker_copies('cpu')

    def test_worker_cancelled_observer_keeps_source_until_cuda_capture_finishes(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        self.worker_copies('cuda')

    def worker_copies(self, device):
        from test_native_forward_handoff import make_parent
        from test_native_resources import Resources
        import torch
        def pools(config):
            config['metadata_domain'] = 'checkpoint-copy-integration'
            config['pools'].append(dict(name='staging', slots=8, page_bytes=32, storage=dict(medium='host')))
            config.setdefault('pool_domains', {})['staging'] = 'tmp'
        with h.kv_fixture(configure=pools) as (client, _):
            resources = Resources(client, {'cpu': dict(tmp='staging', weight='staging')}, model='checkpoint', revision='r1')
            parent, slots = make_parent(client, 'worker-output-copy')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            async def run():
                request = client.begin_request('output-copy')
                output = await workspace(resources, request)
                await call(producer, 'prepare')
                worker = client.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await call(worker, 'prepare')
                first = torch.arange(6, dtype=torch.int32, device=device).reshape(2, 3).t()
                second = torch.tensor([31, 41], dtype=torch.int64, device=device)
                stream = torch.cuda.Stream() if device == 'cuda' else None
                stream_id = None if stream is None else stream.cuda_stream
                with self.assertRaisesRegex(ValueError, 'overlap'):
                    worker.stage_output_copies(output.grant, [(first, 0, 0, stream_id), (second, 0, 8, stream_id)])
                # Rejection must leave neither a reservation nor staged work.
                if stream is not None:
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(300_000_000)
                        first.add_(10)
                worker.stage_output_copies(output.grant, [(first, 0, 0, stream_id), (second, 0, 32, stream_id)])
                worker.record_completion(None)
                self.assertFalse(worker.poll(), 'source completed before staged copies')
                with self.assertRaisesRegex(RuntimeError, 'reserved'):
                    grant_tensor(output.grant, 0, dict(dtype='u8', shape=[64]))
                if stream is not None:
                    waiting = asyncio.create_task(call(worker, 'wait_completion'))
                    await asyncio.sleep(0)
                    self.assertTrue(all(not grant.closed for grant in worker.grants))
                    waiting.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await waiting
                await call(worker, 'wait_completion')
                captured = grant_tensor(output.grant, 0, dict(dtype='u8', shape=[64]))
                self.assertEqual(captured[:24].view(torch.int32).tolist(), first.reshape(-1).tolist())
                self.assertEqual(captured[32:48].view(torch.int64).tolist(), second.tolist())
                del captured
                done = await call(worker.producer, 'finish_private')
                await call(done, 'result', timeout=None)
                await call(worker, 'close')
                await call(output, 'close')
                await call(producer, 'close')
                await call(parent, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_interval_capture_drains_without_retiring_live_writer(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        from test_native_forward_handoff import make_parent
        from test_native_resources import Resources
        import torch
        def pools(config):
            config['metadata_domain'] = 'interval-copy-integration'
            config['pools'].append(dict(name='staging', slots=8, page_bytes=32, storage=dict(medium='host')))
            config.setdefault('pool_domains', {})['staging'] = 'tmp'
        with h.kv_fixture(configure=pools) as (client, _):
            resources = Resources(client, {'cpu': dict(tmp='staging', weight='staging')}, model='interval', revision='r1')
            parent, slots = make_parent(client, 'interval-output-copy')
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            async def run():
                output = await workspace(resources, client.begin_request('interval-output'))
                await call(producer, 'prepare')
                worker = client.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await call(worker, 'prepare')
                source = torch.empty(8, dtype=torch.int32, device='cuda')
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with self.assertRaisesRegex(RuntimeError, 'requires staged copies'):
                    await call(worker, 'flush_output_copies')
                for index in range(3):
                    worker.bind_stream(None)
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(100_000_000)
                        source.fill_(index + 21)
                    worker.stage_output_copies(output.grant, [(source, 0, 0, stream.cuda_stream)])
                    waiting = asyncio.create_task(call(worker, 'flush_output_copies'))
                    await asyncio.sleep(0)
                    with self.assertRaisesRegex(RuntimeError, 'not ready for compute'):
                        worker.bind_stream(None)
                    await waiting
                    self.assertFalse(worker.recorded)
                    self.assertTrue(all(not grant.closed for grant in worker.grants))
                    captured = grant_tensor(output.grant, 0, dict(dtype='i32', shape=[8]))
                    self.assertEqual(captured.tolist(), [index + 21] * 8)
                    del captured
                # Cancellation drops only the observer; terminal close must join
                # the final actual copy before either storage can be reused.
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(200_000_000)
                    source.fill_(91)
                worker.stage_output_copies(output.grant, [(source, 0, 0, stream.cuda_stream)])
                waiting = asyncio.create_task(call(worker, 'flush_output_copies'))
                await asyncio.sleep(0)
                waiting.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiting
                worker.record_completion(None)
                await call(worker, 'wait_completion')
                done = await call(worker.producer, 'finish_private')
                await call(done, 'result', timeout=None)
                await call(worker, 'close')
                captured = grant_tensor(output.grant, 0, dict(dtype='i32', shape=[8]))
                self.assertEqual(captured.tolist(), [91] * 8)
                del captured, source
                await call(output, 'close')
                await call(producer, 'close')
                await call(parent, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_batch_restore_validates_all_fields_before_writing(self):
        import torch
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            async def run():
                output = await workspace(resources, client.begin_request('batch-restore'))
                source = torch.arange(16, dtype=torch.int32)
                await call(output.grant, 'copy_from_tensor', tensor=source, index=0, offset=0, stream=None)
                first, second = torch.full((4,), -1, dtype=torch.int32), torch.full((4,), -2, dtype=torch.int32)
                for bindings, message in [
                    ([(first, 0, 0, None), (second, 0, 60, None)], 'capacity'),
                    ([(first, 0, 0, None), (second, 1, 0, None)], 'index'),
                    ([(first, 0, 0, None), (first[1:], 0, 16, None)], 'overlap'),
                    ([], 'fields'),
                ]:
                    with self.assertRaisesRegex(ValueError, message):
                        await call(output.grant, 'copy_to_tensors', bindings=bindings)
                    self.assertEqual(first.tolist(), [-1] * 4)
                    self.assertEqual(second.tolist(), [-2] * 4)
                # Repeated source ranges are legal; only destination aliasing is unsafe.
                await call(output.grant, 'copy_to_tensors', bindings=[
                    (first, 0, 0, None), (second, 0, 0, None)])
                self.assertEqual(first.tolist(), [0, 1, 2, 3])
                self.assertEqual(second.tolist(), first.tolist())
                await call(output, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_batch_restore_cancelled_observer_drains_all_cuda_fields(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        import torch
        with h.fixture(configure=configure) as (client, _):
            resources = adapter(client)
            async def run():
                output = await workspace(resources, client.begin_request('batch-restore-cancel'))
                source = torch.arange(16, dtype=torch.int32)
                await call(output.grant, 'copy_from_tensor', tensor=source, index=0, offset=0, stream=None)
                first = torch.empty((4, 2), dtype=torch.int32, device='cuda').t()
                second = torch.empty(8, dtype=torch.int32, device='cuda')
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(300_000_000)
                    first.fill_(-1)
                    second.fill_(-2)
                waiting = asyncio.create_task(call(output.grant, 'copy_to_tensors', bindings=[
                    (first, 0, 0, stream.cuda_stream), (second, 0, 32, stream.cuda_stream)]))
                await asyncio.sleep(0)
                waiting.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiting
                # Close joins the whole batch even after its observer is cancelled.
                await call(output, 'close')
                self.assertEqual(first.cpu().reshape(-1).tolist(), list(range(8)))
                self.assertEqual(second.cpu().tolist(), list(range(8, 16)))
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))

    def test_activation_checkpoint_drains_copies_before_reuse_cpu(self):
        self.activation_copies('cpu')

    def test_activation_checkpoint_cancelled_observer_keeps_cuda_copy(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        self.activation_copies('cuda')

    def activation_copies(self, device):
        from test_native_forward_handoff import make_parent
        from test_native_resources import Resources
        import torch
        def pools(config):
            config['metadata_domain'] = 'activation-copy-integration'
            config['pools'].append(dict(name='staging', slots=2, page_bytes=32,
                                       storage=dict(medium='host')))
            config.setdefault('pool_domains', {})['staging'] = 'tmp'
        with h.kv_fixture(configure=pools) as (client, _):
            resources = Resources(client, {'cpu': dict(tmp='staging', weight='staging')},
                                  model='checkpoint', revision='r1')
            parent, slots = make_parent(client, 'activation-copy', capacity=4, declared_full=True)
            producer = client.forward_producer_guard(parent, slots, 'cpu')
            async def run():
                output = await workspace(resources, client.begin_request('activation-output'))
                await call(producer, 'prepare')
                worker = client.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['cpu'], rank=0, ordinal=0, host=True,
                    sequence_has_history=False, import_lease=True)
                await call(worker, 'prepare')
                worker.prepare_checkpoints()
                worker.bind_span(0, 2, slots)
                original = worker.producer.ticket_json
                stream = torch.cuda.Stream() if device == 'cuda' else None
                stream_id = None if stream is None else stream.cuda_stream
                source = torch.empty(8, dtype=torch.int32, device=device)
                if stream is not None:
                    stream.wait_stream(torch.cuda.current_stream())
                for cursor in range(3):
                    activation = worker.begin_activation(cursor)
                    worker.bind_stream(None)
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            torch.cuda._sleep(300_000_000)
                            source.fill_(cursor + 11)
                    else:
                        source.fill_(cursor + 11)
                    worker.stage_output_copies(output.grant, [(source, 0, 0, stream_id)])
                    with self.assertRaisesRegex(RuntimeError, 'not ready for compute'):
                        worker.bind_stream(None)
                    activation.record_checkpoint(cursor + 1, None)
                    with self.assertRaisesRegex(RuntimeError, 'active unrecorded'):
                        worker.stage_output_copies(output.grant, [(source, 0, 32, stream_id)])
                    with self.assertRaisesRegex(RuntimeError, 'reserved'):
                        grant_tensor(output.grant, 0, dict(dtype='u8', shape=[64]))
                    if stream is not None and cursor == 1:
                        waiting = asyncio.create_task(call(activation, 'wait_checkpoint'))
                        await asyncio.sleep(0)
                        waiting.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await waiting
                        # Native work owns both buffers despite observer cancellation.
                        # A cursor update is the published physical completion boundary.
                        while worker.cursor != cursor + 1:
                            await asyncio.sleep(0.01)
                    else:
                        await call(activation, 'wait_checkpoint')
                    self.assertEqual(worker.cursor, cursor + 1)
                    self.assertFalse(worker.recorded)
                    self.assertEqual(worker.producer.ticket_json, original)
                    self.assertTrue(all(not grant.closed for grant in worker.grants))
                    # Immediately overwrite the source after activation completion.
                    if stream is not None:
                        with torch.cuda.stream(stream):
                            source.fill_(99)
                    else:
                        source.fill_(99)
                    captured = grant_tensor(output.grant, 0, dict(dtype='u8', shape=[64]))
                    self.assertEqual(captured[:32].view(torch.int32).tolist(), [cursor + 11] * 8)
                    del captured
                worker.record_completion(None)
                await call(worker, 'wait_completion')
                done = await call(worker.producer, 'finish_private')
                await call(done, 'result', timeout=None)
                await call(worker, 'close')
                await call(output, 'close')
                await call(producer, 'close')
                await call(parent, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 30))

    def test_cuda_source_writer_ack_waits_for_output_copy_and_reuse(self):
        if not h.cuda:
            self.skipTest('requires --cuda')
        from test_native_resources import Resources
        import torch
        def pools(config):
            config['pools'].append(dict(name='staging', slots=8, page_bytes=32, storage=dict(medium='host')))
            config.setdefault('pool_domains', {})['staging'] = 'tmp'
        with h.kv_fixture(device=True, configure=pools) as (client, _):
            resources = Resources(client, {'cpu': dict(tmp='staging', weight='staging')}, model='checkpoint', revision='r1')
            request = client.begin_request('cuda-source-copy')
            parent = client.kv_sequence_prepare(json.dumps(dict(resource='state', component='data',
                pool='gpu', rank=None, components=[])), request,
                '{"read_page_ids":[],"cow_source_page_id":null,"private_pages":1}')
            slots = json.loads(parent.summary_json)['assignment']['private_slots']
            mapping = client.map_pool(request, client.next_id(), 'gpu')
            pool = torch.utils.dlpack.from_dlpack(mapping.dlpack('{"dtype":"u8","shape":[16,32]}'))
            producer = client.forward_producer_guard(parent, slots, 'gpu')
            async def run():
                output = await workspace(resources, request)
                await call(producer, 'prepare')
                worker = client.forward_worker_guard(parent.export_forward(), producer.ticket_json,
                    producer.capabilities_json, ['gpu'], rank=0, ordinal=0, host=False,
                    sequence_has_history=False, import_lease=True)
                await call(worker, 'prepare')
                stream = torch.cuda.Stream()
                with self.assertRaisesRegex(RuntimeError, 'no bound compute stream'):
                    _ = worker.compute_stream
                worker.bind_stream(stream.cuda_stream)
                self.assertEqual(worker.compute_stream, stream.cuda_stream)
                source = pool[slots[0]]
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(100_000_000)
                    source.fill_(73)
                worker.stage_output_copies(output.grant, [(source[:16], 0, 0, stream.cuda_stream),
                                                          (source[16:], 0, 32, stream.cuda_stream)])
                worker.record_completion(stream.cuda_stream)
                with self.assertRaises(RuntimeError):
                    _ = worker.compute_stream
                self.assertFalse(worker.poll())
                self.assertTrue(all(not grant.closed for grant in worker.grants))
                await call(worker, 'wait_completion')
                self.assertTrue(worker.poll())
                source.fill_(81)
                torch.cuda.current_stream().synchronize()
                captured = grant_tensor(output.grant, 0, dict(dtype='u8', shape=[64]))
                self.assertEqual(captured[:16].tolist(), [73] * 16)
                self.assertEqual(captured[32:48].tolist(), [73] * 16)
                del captured, source
                done = await call(worker.producer, 'finish_private')
                await call(done, 'result', timeout=None)
                await call(worker, 'close')
                await call(output, 'close')
                await call(producer, 'close')
                await resources.close_resources_async()
            asyncio.run(asyncio.wait_for(run(), 20))
            del pool
            mapping.close()
            parent.close()
            self.assertEqual(h.call(client, 'health')['global_private_reserved_pages'], 0)
            self.assertEqual(h.call(client, 'health')['global_private_quarantined_pages'], 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    h.native = h.load_extension(args.library.resolve(strict=True))
    h.daemon_binary = args.daemon.resolve(strict=True)
    h.cuda = args.cuda
    unittest.main(argv=[__file__], verbosity=2)
