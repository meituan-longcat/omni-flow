"""One-time native realtime deployment validation before allocating models."""
from collections.abc import Mapping
import argparse
import json

from omni_flow.deploy.realtime_media.config import native_compute_service
from omni_flow.utils.config_utils import replace_yaml_with_envs, resolve_role_config_with_extends


def validate_config(config_path, *, role='entry'):
    config = replace_yaml_with_envs(input_path=config_path)
    if not isinstance(config, Mapping):
        raise TypeError('realtime startup configuration must be a mapping')
    entry = resolve_role_config_with_extends(role, config)
    if not isinstance(entry, Mapping):
        raise TypeError(f'realtime startup role {role!r} must declare a configuration mapping')
    realtime = entry.get('realtime') or {}
    if not isinstance(realtime, Mapping):
        raise TypeError('realtime startup policy must be a mapping')
    vad = realtime.get('vad') or {}
    if not isinstance(vad, Mapping):
        raise TypeError('realtime VAD startup policy must be a mapping')
    if vad.get('location', 'server') != 'server':
        raise ValueError('raw media preprocessor requires server VAD')
    # Constructor loads the actual versioned numerical provider and libraries.
    # Export the actual ServiceV2 too; hash-valid files alone are insufficient.
    # No detector instance, request, Python numerical factory or worker is made.
    compute = native_compute_service(vad)
    capsule = compute.native_service()
    if capsule is None:
        raise TypeError('native realtime startup did not export its native service')
    return dict(role=role, provider=str(vad.get('provider') or vad.get('strategy') or 'silero'),
                statistics=json.loads(compute.statistics()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-path', required=True)
    parser.add_argument('--role', default='entry')
    args = parser.parse_args()
    try:
        result = validate_config(args.config_path, role=args.role)
    except Exception as error:
        parser.exit(2, f'Native realtime startup validation failed: {error}\n')
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
