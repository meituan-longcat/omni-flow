"""Explicit two-rank native Gloo gate; invoked only by test_torch_collective.

Python creates the ORIGINAL group at startup and observes thin native Futures.
No Python torch collective is invoked by a request operation.
"""
import asyncio
import importlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path


def main():
    import torch.distributed as dist
    rank, store, mode, report = int(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    native = importlib.import_module(os.environ.get('OMNI_NATIVE_COLLECTIVE_MODULE', 'omni_flow_data_flow_v2_native'))
    group_type = native.NativeCollectiveGroup  # explicit feature gate must not silently skip
    library = os.environ.get('OMNI_TEST_TORCH_COLLECTIVE_LIBRARY')
    dist.init_process_group('gloo', init_method='file://' + store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    original = dist.group.WORLD
    group = group_type(original, [0, 1], rank, library=library)
    assert group.rank == rank and group.members == [0, 1]
    # Incorrect startup metadata must fail without consuming a collective tag.
    for members, declared in [([1, 0], rank), ([0, 1], 1-rank), ([0, 0], rank)]:
        try:
            group_type(original, members, declared, library=library)
        except Exception:
            pass
        else:
            raise AssertionError('invalid original membership/rank was accepted')
    # A Python group trampoline cannot enter the native provider.
    class PythonGroup(dist.ProcessGroup):
        def __init__(self):
            super().__init__(rank, 2)
        def allgather(self, *args, **kwargs):
            raise AssertionError('native binding called a Python collective')
    try:
        group_type(PythonGroup(), [0, 1], rank, library=library)
    except Exception:
        pass
    else:
        raise AssertionError('Python ProcessGroup was accepted')

    async def run():
        if mode == 'mismatch':
            try:
                await asyncio.wrap_future(group.all_gather_bytes_async(17+rank, list(b'identity')))
            except Exception:
                pass
            else:
                raise AssertionError('different sequence agreed')
            try:
                await asyncio.wrap_future(group.all_gather_bytes_async(20, []))
            except Exception:
                return {'mismatch_rejected': True, 'unknown_blocks_reuse': True}
            raise AssertionError('unconfirmed group was reused')
        for sequence, payload in [(1, b''), (2, bytes([rank])*(rank+1)), (3, b'\x00\xff\x00')]:
            gathered = await asyncio.wrap_future(group.all_gather_bytes_async(sequence, list(payload)))
            expected = [payload, payload] if sequence != 2 else [b'\x00', b'\x01\x01']
            assert gathered == expected, (gathered, expected)
        maximum = await asyncio.wrap_future(group.all_reduce_max_i64_async(4, [-5+rank, 8-rank, rank]))
        assert maximum == [-4, 8, 1], maximum
        assert await asyncio.wrap_future(group.all_reduce_max_i64_async(5, [])) == []
        # Cancel only the observer. The existing group lane must finish this
        # accepted work before the later collective, with no destructor cancel.
        pending = asyncio.wrap_future(group.all_gather_bytes_async(6, [rank]))
        pending.cancel()
        gathered = await asyncio.wrap_future(group.all_gather_bytes_async(7, [9+rank]))
        assert gathered == [b'\x09', b'\x0a'], gathered
        # Equal-sized different logical requests have identical headers. The
        # transport must return bytes, while the actual resource-agreement
        # consumer must reject the identity/order mismatch before using flags.
        cohort = await asyncio.wrap_future(group.all_gather_bytes_async(
            8, list(b'cohort-A' if rank == 0 else b'cohort-B')))
        assert cohort == [b'cohort-A', b'cohort-B'], cohort
        assert any(value != cohort[0] for value in cohort[1:])
        return {'gather_max_empty': True, 'observer_cancel_preserves_order': True,
                'same_shape_needs_consumer_identity_check': True}

    result = asyncio.run(run())
    report.write_text(json.dumps({'rank': rank, 'mode': mode, 'result': result})+'\n')
    if mode != 'mismatch':
        # Test owner shutdown only after actual successful native completions.
        dist.destroy_process_group(original)
    # Unknown mode deliberately has no provider destroy/abort. Test process
    # teardown is not advertised as a successful collective/physical retirement.


if __name__ == '__main__':
    main()
