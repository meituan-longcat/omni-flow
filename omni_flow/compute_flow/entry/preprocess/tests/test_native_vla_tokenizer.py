"""Exact IDs/masks against existing VLA request encoders using checkpoint assets."""
import os
from pathlib import Path
import random
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.entry.preprocess.tokenizer import initialize_preprocessing
from omni_flow.compute_flow.entry.preprocess.tokenizer import NativeRequestTokenizer
from omni_flow.examples.smolvla.role_impl.gpt2_tokenizer import GPT2BPETokenizer
from omni_flow.examples.openvla.role_impl.sentencepiece_tokenizer import LlamaSentencePieceTokenizer

ROOT = Path('/mnt/dolphinfs/ssd_pool/docker/user/hadoop-hldy-nlp/IA/xiaobin14/models')


@pytest.fixture(params=['openvla', 'oft', 'smolvla'])
def source(request):
    if request.param == 'smolvla':
        root = Path(os.environ.get('OMNI_FLOW_SMOLVLM_ROOT', ROOT/'lerobot/smolvla_base/smolvlm2_500m'))
        if not (root/'vocab.json').is_file():
            pytest.skip('SmolVLA tokenizer assets unavailable')
        return GPT2BPETokenizer(root, pad_token_id=2)
    root = Path(os.environ.get('OMNI_FLOW_OPENVLA_ASSETS', ROOT/'openvla/openvla-7b'))
    if not (root/'tokenizer.model').is_file():
        pytest.skip('OpenVLA tokenizer assets unavailable')
    return LlamaSentencePieceTokenizer(root/'tokenizer.model', pad_token_id=32000)


def test_native_vla_exact_ids_and_tensor_contract(source):
    rng = random.Random(42)
    cases = ['', ' ', '\n\t  hello  world ', '中文🙂 café e\u0301', '<s>pick up</s><unk>',
        '<|endoftext|>hello', '12345678901234567890', "can't I'M she'd", '\x00a\r\nb',
        'In: What action should the robot take to pick up the red cup?\nOut:']
    alphabet = ' abcXYZ0129\n\t!?<>🙂中文é'
    cases += [''.join(rng.choices(alphabet, k=rng.randrange(1, 200))) for _ in range(100)]
    native = NativeRequestTokenizer(source, max_wait_ms=0)
    try:
        for text in cases:
            assert native.encode(text) == source.encode(text), repr(text)
            expected = source(text, return_tensors='pt', padding=False)
            actual = native(text, return_tensors='pt', padding=False, return_attention_mask=True)
            for key in ('input_ids', 'attention_mask'):
                assert actual[key].equal(expected[key]), (repr(text), key)
            if isinstance(source, LlamaSentencePieceTokenizer):
                assert native.encode(text, add_special_tokens=False) == source.encode(text, add_special_tokens=False)
        if isinstance(source, GPT2BPETokenizer):
            for truncation_side in ('left', 'right'):
                source.truncation_side = truncation_side
                for padding_side in ('left', 'right'):
                    source.padding_side = padding_side
                    for text in ('', 'pick cup', 'pick up the cup ' * 100):
                        options = dict(padding='max_length', truncation=True, max_length=48, return_tensors='pt')
                        expected, actual = source(text, **options), native(text, return_attention_mask=True, **options)
                        assert all(actual[k].equal(expected[k]) for k in expected)
    finally:
        native.close()


def test_separate_request_tokenizer_is_initialized_with_engine_getter(source):
    role = SimpleNamespace(tokenizer=source, _get_tokenizer=lambda: None)
    initialize_preprocessing(role)
    try:
        assert isinstance(role.tokenizer, NativeRequestTokenizer)
        assert role.tokenizer.encode('pick up the cup') == source.encode('pick up the cup')
    finally:
        role.tokenizer.close()
