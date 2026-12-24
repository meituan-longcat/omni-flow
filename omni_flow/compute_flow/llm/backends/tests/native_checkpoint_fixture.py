"""Use an unchanged pretrained checkpoint with explicit validation capacities.

OMNI_FLOW_VALIDATION_CHECKPOINT names the mounted checkpoint directory.
OMNI_FLOW_VALIDATION_CONFIG names JSON containing native service overrides and
sglang_engine_kwargs. This fixture supports text generation with --skip-embedding;
multimodal history must be exercised through its actual example input pipeline.
"""
import json
import os
from pathlib import Path


def _configuration():
    config = json.loads(Path(os.environ['OMNI_FLOW_VALIDATION_CONFIG']).read_text())
    if set(config) != {'native', 'sglang_engine_kwargs'}:
        raise ValueError('validation configuration requires native and sglang_engine_kwargs')
    if not all(isinstance(value, dict) for value in config.values()):
        raise ValueError('validation configuration sections must be objects')
    return config


def build_checkpoint(directory, tp_size):
    source = Path(os.environ['OMNI_FLOW_VALIDATION_CHECKPOINT']).resolve(strict=True)
    if not (source / 'config.json').is_file():
        raise ValueError('checkpoint directory has no config.json')
    _configuration()
    # Preserve the checkpoint contents and architecture configuration exactly.
    Path(directory).symlink_to(source, target_is_directory=True)
    print('PRETRAINED_CHECKPOINT_SOURCE', str(source), 'tp_size', tp_size, flush=True)
    return None


def configure_native(config):
    def merge(destination, declaration):
        for key, value in declaration.items():
            if isinstance(value, dict) and isinstance(destination.get(key), dict):
                merge(destination[key], value)
            else:
                destination[key] = value
    merge(config, _configuration()['native'])


def sglang_engine_kwargs(tp_size):
    return _configuration()['sglang_engine_kwargs']


def validate_sglang_startup(adapter):
    for row in adapter._serving_descriptors():
        print('PRETRAINED_CHECKPOINT_STATE_SCHEMA', row['participant'],
              row['state_checkpoint_fields'], flush=True)
