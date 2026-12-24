"""Original request-ledger computation phases, with no storage allocation."""
import argparse
import asyncio
import json
from pathlib import Path
import unittest
import test_native_client as h
from omni_flow.utils.native_runtime.asyncio import call_native


class ServingComputation(unittest.TestCase):
    def test_all_workers_two_phases_and_cancel_wait_for_claimed_completion(self):
        with h.fixture() as (client, config):
            workers = [h.native.Client(config['socket']) for _ in range(2)]
            serving = client.begin_request('compute-serving', 'r1')
            request = client.begin_request('compute-request', 'r1')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                           declaration_json=json.dumps(dict(revision='r1', participants=[2, 7])))
                await call(client, 'bind_serving_participants', request=serving,
                           workers_json=json.dumps([dict(participant=p, owner=h.owner(w))
                                                   for p, w in zip([2, 7], workers)]))
                for cancel in (False, True):
                    operation = await call(client, 'begin_serving_computation', request=request,
                                           serving_request=serving, epoch=1, phases=2)
                    phases = []
                    for participant, worker in zip([2, 7], workers):
                        submitted = worker.submit_claim_serving_computation(
                            ticket_json=operation.ticket_json, participant=participant, phase=0)
                        phases.append(await asyncio.wrap_future(submitted))
                    with self.assertRaises(Exception):
                        await call(workers[1], 'claim_serving_computation', ticket_json=operation.ticket_json,
                                   participant=2, phase=0)
                    for phase in phases:
                        await call(phase, 'finish', stream=0)
                    phase = await call(workers[0], 'claim_serving_computation',
                        ticket_json=operation.ticket_json, participant=2, phase=1)
                    finishing = asyncio.create_task(call(operation, 'finish', cancel=cancel))
                    await asyncio.sleep(.02)
                    self.assertFalse(finishing.done(), 'claim must retain actual compute until its fence')
                    self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                    await call(phase, 'finish', stream=0)
                    if not cancel:
                        other = await call(workers[1], 'claim_serving_computation',
                            ticket_json=operation.ticket_json, participant=7, phase=1)
                        await call(other, 'finish', stream=0)
                    await asyncio.wait_for(finishing, 5)
                    self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 0)
                await call(client, 'end_request_named', name='compute-request', session='r1')
                await call(client, 'end_request_named', name='compute-serving', session='r1')
            asyncio.run(asyncio.wait_for(run(), 20))
            for worker in workers:
                worker.close()

    def test_failed_output_attach_retains_claimed_phase_for_real_cleanup(self):
        with h.fixture() as (client, config):
            worker = h.native.Client(config['socket'])
            serving = client.begin_request('partial-serving', 'r1')
            request = client.begin_request('partial-compute', 'r1')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                await call(client, 'bind_serving_participants', request=serving,
                    workers_json=json.dumps([dict(participant=0, owner=h.owner(worker))]))
                operation = await call(client, 'begin_serving_computation', request=request,
                    serving_request=serving, epoch=1, phases=1)
                invalid = dict(owner=h.owner(client), request=9999999, operation=1,
                               participant=dict(rank=0, component=0))
                prepared = await asyncio.wrap_future(worker.submit_embedding_preparation(
                    participant=0, phase=0, ticket_json=operation.ticket_json,
                    output_capability_json=json.dumps(invalid)))
                self.assertTrue(prepared.failure)
                self.assertIsNotNone(prepared.phase)
                self.assertIsNone(prepared.output_grant)
                self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                await call(prepared.phase, 'finish', stream=0)
                await asyncio.wrap_future(prepared.submit_close())
                await call(operation, 'finish', cancel=True)
                self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 0)
                await call(client, 'end_request_named', name='partial-compute', session='r1')
                await call(client, 'end_request_named', name='partial-serving', session='r1')
            asyncio.run(asyncio.wait_for(run(), 10))
            worker.close()

    def test_disappeared_claimed_worker_does_not_release_serving_admission(self):
        with h.fixture() as (client, config):
            worker = h.native.Client(config['socket'])
            serving = client.begin_request('lost-worker-serving', 'r1')
            request = client.begin_request('lost-worker-compute', 'r1')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                await call(client, 'bind_serving_participants', request=serving,
                    workers_json=json.dumps([dict(participant=0, owner=h.owner(worker))]))
                operation = await call(client, 'begin_serving_computation', request=request,
                    serving_request=serving, epoch=1, phases=1)
                phase = await call(worker, 'claim_serving_computation', ticket_json=operation.ticket_json,
                    participant=0, phase=0)
                worker.close()
                with self.assertRaises(h.native.NativeQuarantined):
                    await asyncio.wait_for(call(operation, 'finish', cancel=True), 5)
                self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 1)
                self.assertIsNotNone(phase)
            asyncio.run(asyncio.wait_for(run(), 10))

    def test_cuda_phase_observer_cancel_retains_real_stream_fence(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("requires actual CUDA")
        with h.fixture() as (client, config):
            worker = h.native.Client(config['socket'])
            serving = client.begin_request('gpu-serving', 'r1')
            request = client.begin_request('gpu-computation', 'r1')
            async def call(target, method, **kw):
                value = await call_native(getattr(target, method + '_async'), h.native.NativeCompletionPort, **kw)
                return json.loads(value) if isinstance(value, str) else value
            async def run():
                await call(client, 'register_serving', request=serving,
                    declaration_json=json.dumps(dict(revision='r1', participants=[0])))
                await call(client, 'bind_serving_participants', request=serving,
                    workers_json=json.dumps([dict(participant=0, owner=h.owner(worker))]))
                operation = await call(client, 'begin_serving_computation', request=request,
                    serving_request=serving, epoch=1, phases=2)
                phase = await call(worker, 'claim_serving_computation', ticket_json=operation.ticket_json,
                    participant=0, phase=0, ordinal=0)
                await call(phase, 'finish', stream=torch.cuda.current_stream(0).cuda_stream)
                phase = await call(worker, 'claim_serving_computation', ticket_json=operation.ticket_json,
                    participant=0, phase=1, ordinal=0)
                stream = torch.cuda.Stream(device=0)
                result = torch.zeros(8, device='cuda:0')
                result.add_(0)  # Warm the real Torch kernel before timed in-flight assertion.
                torch.cuda.synchronize(0)
                stream.wait_stream(torch.cuda.current_stream(0))
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(1_000_000_000)
                    result.add_(1)
                observer = asyncio.create_task(call(phase, 'finish', stream=stream.cuda_stream))
                await asyncio.sleep(0)
                observer.cancel()
                finished = asyncio.create_task(call(operation, 'finish', cancel=False))
                await asyncio.sleep(.01)
                self.assertFalse(finished.done(), 'observer cancellation is not physical completion')
                try:
                    await observer
                except asyncio.CancelledError:
                    pass
                await asyncio.wait_for(finished, 10)
                self.assertEqual(result.cpu().tolist(), [1.0] * 8)
                self.assertEqual((await call(client, 'serving_status', request=serving))['active_activations'], 0)
                await call(client, 'end_request_named', name='gpu-computation', session='r1')
                await call(client, 'end_request_named', name='gpu-serving', session='r1')
            asyncio.run(asyncio.wait_for(run(), 20))
            worker.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--daemon', type=Path, required=True)
    args, rest = parser.parse_known_args()
    h.native = h.load_extension(args.library)
    h.daemon_binary = args.daemon
    unittest.main(argv=[__file__, *rest])
