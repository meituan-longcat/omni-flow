"""Explicit long-context tiny checkpoint capacity for native PD chunk boundaries.

Only validation geometry changes; no production capability or CI gate changes.
"""
from . import native_mla_moe_checkpoint_fixture as base


def build_checkpoint(directory, tp_size):
    return base.build_checkpoint(directory, tp_size, context_length=16512)


def engine_kwargs(tp_size):
    return dict(base.engine_kwargs(tp_size), max_model_len=16512,
                max_total_tokens=33792, chunked_prefill_size=512,
                max_prefill_tokens=512)


def configure_native(config):
    base.configure_native(config)
    config['registration']['max_device_bytes'] = 512 * 1024**2
    config['max_host_bytes'] = 1024 * 1024**2
    # Both endpoints retain physical + rounded staging bytes concurrently:
    # 258 x 2 participants x (73728 + 131072) x 2 sides = 211353600.
    config['transfers']['max_active_bytes'] = 256 * 1024**2
    # P source and D destination coexist: 258 parents x 2 participants x
    # 2 sides = 1032 separately rounded staging slots, regardless of bytes.
    for pool in config['pools']:
        if pool['name'] == 'pd-staging':
            pool['slots'] = 2048
