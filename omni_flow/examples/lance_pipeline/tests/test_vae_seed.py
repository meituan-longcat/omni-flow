"""The encoder facet must preserve the request's public sampling seed."""
import json
from unittest import mock

import pytest
import torch

from omni_flow.examples.lance_pipeline.role_impl import vae_hook
from .test_lance_pipeline_native_request import native_frames


def _prepare(options):
    hook = object.__new__(vae_hook.LanceVaeEncoderHook)
    hook.model_path = 'unused'
    hook.tokenizer = object()
    hook.new_token_ids = {}
    hook.config = {}
    source = torch.ones(3, 1, 8, 8)
    target = torch.zeros_like(source)
    seen = []

    def batch(_model, request, *_args):
        seen.append(request)
        return {'padded_videos': [source, target],
                'video_sizes': torch.tensor([[1, 8, 8], [1, 8, 8]])}, None, None

    # Keep production request_payload decoding and production prepare; only
    # media tensorization is replaced so the test needs no checkpoint/GPU.
    with mock.patch.object(vae_hook, 'build_request_batch', batch):
        prepared = hook.prepare('reference', options)
    assert prepared.videos == [source]
    assert prepared.video_sizes.tolist() == [[1, 8, 8]]
    return prepared, seen[0]


@pytest.mark.parametrize('seed', [0, 7, 42])
def test_native_encoder_facet_preserves_seed_in_production_prepare(seed):
    frames = native_frames({'task': 'img2img', 'seed': seed,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'Change the collar to blue.'},
            {'type': 'image_url', 'image_url': {'url': 'reference'}}]}]})
    frame = next(frame for frame in frames if 'vae_image' in frame)
    assert 'seed' not in frame  # Original graph facet schema carries compact controls.
    assert isinstance(frame['lance_encoder_request_json'], str)
    envelope = json.loads(frame['lance_encoder_request_json'])
    assert envelope['_normalized_task'] == 'img2img' and envelope['seed'] == seed
    prepared, request = _prepare(frame)
    assert request['seed'] == seed and request['image'] == 'reference'
    assert prepared.seed == seed


@pytest.mark.parametrize('options,expected', [
    ({'seed': 11, 'input_extra_infos': {'seed': 12}, 'diffusion_params': {'seed': 13}}, 11),
    ({'input_extra_infos': {'seed': 12}, 'diffusion_params': {'seed': 13}}, 12),
    ({'diffusion_params': {'seed': 13}}, 13),
    ({'input_extra_infos': '{"seed":12}', 'diffusion_params': '{"seed":13}'}, 12),
    ({'seed': 'invalid'}, 42),
    ({'seed': None}, 7),
])
def test_existing_explicit_seed_precedence_is_preserved(options, expected):
    controls = {'lance_encoder_request_json': json.dumps(
        {'_normalized_task': 'img2img', 'seed': 7}), **options}
    prepared, _request = _prepare(controls)
    assert prepared.seed == expected


@pytest.mark.parametrize('envelope', [None, [], '[]', 'not-json',
                                      '{"_normalized_task":"text2img","seed":7}'])
def test_invalid_encoder_envelope_still_rejected(envelope):
    with pytest.raises(ValueError):
        _prepare({'lance_encoder_request_json': envelope})


def test_missing_seed_keeps_original_default():
    prepared, _request = _prepare({'lance_encoder_request_json': json.dumps(
        {'_normalized_task': 'img2img'})})
    assert prepared.seed == 42
