"""Offline installation smoke checks; add --cuda to exercise each visible GPU."""
import argparse
import os
import shutil
import ssl
import importlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from omni_flow.utils.redis_management.smoke import verify_redis


def verify_tls_trust():
    context = ssl.create_default_context()
    if not context.check_hostname or context.verify_mode != ssl.CERT_REQUIRED:
        raise RuntimeError('TLS certificate and hostname verification must be enabled')
    if not context.get_ca_certs():
        raise RuntimeError(f'No TLS trust roots loaded: {ssl.get_default_verify_paths()}')
    # Requests uses its own bundle setting instead of SSL_CERT_FILE.
    import requests

    with requests.Session() as session:
        verify = session.merge_environment_settings('https://localhost/', {}, False, None, None)['verify']
    if verify is False:
        raise RuntimeError('Requests TLS verification is disabled')
    bundle = requests.certs.where() if verify is True else verify
    # OpenSSL loads hashed CA directories lazily, after a peer asks for an issuer.
    is_directory = Path(bundle).is_dir()
    requests_context = ssl.create_default_context(**{
        'capath' if is_directory else 'cafile': str(bundle),
    })
    if not is_directory and not requests_context.get_ca_certs():
        raise RuntimeError(f'No Requests TLS trust roots loaded from {bundle}')
    print('TLS TRUST CONFIG OK (Requests CA directory loads on demand)'
          if is_directory else 'TLS TRUST ROOTS OK', flush=True)


def verify_ray_startup_auth():
    from omni_flow.deploy.launch.ray_startup_env import ray_auth_environment

    with tempfile.TemporaryDirectory(prefix='omni-ray-auth-check-') as directory:
        token = Path(directory) / 'token'
        token.touch(mode=0o600)
        token.write_text('installation-check-only')
        resolved = ray_auth_environment({}, default_token_path=token)
        assert resolved == {'RAY_AUTH_MODE': 'token', 'RAY_AUTH_TOKEN_PATH': str(token)}
        # A different user's default HOME cannot change the selected mode/path.
        assert ray_auth_environment(resolved, default_token_path=Path(directory) / 'absent') == resolved
    assert ray_auth_environment({'RAY_AUTH_MODE': 'disabled'}) == {'RAY_AUTH_MODE': 'disabled'}
    print('RAY STARTUP AUTH OK', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cuda', action='store_true')
    args = parser.parse_args()
    verify_tls_trust()
    verify_ray_startup_auth()

    for name in ('omni_flow.deploy.launch.cli', 'ray', 'redis', 'diffusers', 'cache_dit', 'av', 'decord', 'cv2', 'librosa', 'numba', 'gradio', 'ten_vad', 'silero_vad', 'onnxruntime', 'transformers', 'tritonclient.grpc', 'onnx', 'hydra', 'omegaconf', 'hyperpyyaml', 'kaldiio', 'tensorboard', 'sglang.srt.server_args', 'sgl_kernel', 'flashinfer', 'omni_flow.control_flow._native', 'omni_flow_preprocess_rust', 'omni_flow_data_flow_v2_native', 'mooncake.engine'):
        if name in ('sgl_kernel', 'flashinfer') and not args.cuda:
            continue
        module = importlib.import_module(name)
        print('IMPORT OK', name, getattr(module, '__version__', ''), flush=True)
    import numpy as np
    import librosa
    assert librosa.resample(np.zeros(1600, dtype=np.float32), orig_sr=16000, target_sr=8000).shape == (800,)
    import torch
    if args.cuda and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    for device in range(torch.cuda.device_count() if args.cuda else 0):
        x = torch.ones((32,32),device=f'cuda:{device}')
        assert (x @ x).sum().item() == 32768
        print('CUDA OK', device, torch.cuda.get_device_name(device), flush=True)
    verify_redis()


if __name__ == '__main__':
    main()
