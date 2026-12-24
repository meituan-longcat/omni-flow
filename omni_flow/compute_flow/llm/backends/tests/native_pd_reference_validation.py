"""Numerical comparison using a caller-owned ordinary fused backend.

The harness supplies the same checkpoint and sampling configuration as P/D and
retains all request and engine lifetime management.
"""
from omni_flow.utils.native_runtime.callbacks import close_async_iterator
from omni_flow.control_flow import native


async def validate_native_pd_reference(backend, meta, prompt, options, decode_frames):
    if not decode_frames or not decode_frames[-1].get('finish'):
        raise AssertionError('P/D reference comparison requires a terminal decode result')
    expected = decode_frames[-1]['full_output_tokens']
    frames = []
    iterator = backend.generate(meta, dict(input_ids=prompt, sampling_params=options))
    try:
        async for frame in iterator:
            if 'native_pd_bootstrap' in frame:
                raise AssertionError('fused reference unexpectedly used disaggregated transport')
            frames.append(frame)
    finally:
        await close_async_iterator(iterator, native=native())
    if not frames or not frames[-1].get('finish'):
        raise AssertionError('fused reference did not reach its real terminal result')
    actual = frames[-1]['full_output_tokens']
    if actual != expected:
        raise AssertionError(f'fused/P-D token mismatch: fused={actual}, P/D={expected}')
    return frames
