"""Native request parity with the Compute-side prefix and shared cache identity."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from omni_flow.control_flow import native
from omni_flow.compute_flow.entry.transforms import transform
from omni_flow.compute_flow.encoder.affinity import encoder_affinity_key
from omni_flow.examples.whisper_asr.role_impl.asr_backend_request import WhisperRequestParser
from omni_flow.examples.whisper_asr.role_impl.modeling.processor import build_whisper_decoder_prefix


class Tokenizer:
    def get_vocab(self):
        return {f'<|{name}|>': index for index, name in enumerate(
            ['en', 'zh', 'yue', 'transcribe', 'translate', 'notimestamps', '0.00'], 1)}

    def convert_tokens_to_ids(self, name):
        return self.get_vocab().get(name)


def config():
    parser = object.__new__(WhisperRequestParser)
    parser.backend_params = {}
    parser._get_tokenizer = lambda: Tokenizer()
    parser._get_request_hf_config = lambda: SimpleNamespace(decoder_start_token_id=10)
    name, result = parser.native_graph_config()
    assert name == 'whisper.parse_request'
    return result


def parse(request, cfg=None):
    return asyncio.run(transform(native().RustImplementation('whisper.prepare_request', cfg or config()),
        {'input_request': request}))


@pytest.mark.parametrize('language', ['en', ' Chinese ', 'ZH', 'yue'])
@pytest.mark.parametrize('task', ['transcribe', ' Translate '])
@pytest.mark.parametrize('timestamps', [None, [], ['word']])
def test_prefix_matches_compute_processor(language, task, timestamps):
    request = dict(audio='file:///sample.wav', language=language, task=task,
        timestamp_granularities=timestamps)
    result = parse(request)
    expected = build_whisper_decoder_prefix(tokenizer=Tokenizer(), hf_config=SimpleNamespace(decoder_start_token_id=10),
        language=language, task=task, timestamps=bool(timestamps))
    assert result['input_ids'] == expected
    controls = json.loads(result['sampling_params'])
    assert controls['language'] == language
    assert controls['task'] == task
    assert controls['skip_special_tokens'] is True


@pytest.mark.parametrize('audio', ['file:///sample.wav', 'data:audio/wav;base64,AAAA',
    {'url': 'https://a', 'id': 'same', 'metadata': '中文'},
    {'url': 'https://b', 'id': 'same', 'metadata': '中文'},
    {'data': [0.1, 1, -0.0], 'sample_rate': 16000}])
def test_affinity_matches_encoder(audio):
    result = parse({'audio': audio})
    assert result['audio'] == audio
    assert result['hash_id'] == encoder_affinity_key(audio)


def test_sampling_grammar_and_explicit_controls():
    result = parse(json.dumps({'messages': [{'role': 'user', 'content': [
        {'type': 'input_audio', 'input_audio': {'data': 'AAAA', 'format': 'wav'}}]}],
        'max_new_tokens': 17, 'regex': '[a-z]+',
        'sampling_params': {'max_new_tokens': 12, 'skip_special_tokens': False, 'stream_interval': 8}}))
    controls = json.loads(result['sampling_params'])
    assert controls['max_new_tokens'] == 17
    assert controls['regex'] == '[a-z]+'
    assert controls['skip_special_tokens'] is False
    assert controls['stream_interval'] == 1
    assert 'regex' not in result


@pytest.mark.parametrize('payload,match', [
    ({}, 'audio'), ({'audio': 'a', 'language': 'invalid'}, 'language'),
    ({'audio': 'a', 'task': 'invalid'}, 'task'),
    ({'audio': 'a', 'max_new_tokens': -1}, 'positive integer'),
    ({'audio': 'a', 'regex': '.*', 'ebnf': 'root ::= "a"'}, 'Only one'),
    ({'audio': 'a', 'tools': [{'type': 'function', 'function': {'name': 'f'}}]}, 'support tools'),
    ('{', 'EOF'), ([], 'JSON object'),
])
def test_invalid_request_fails_explicitly(payload, match):
    with pytest.raises(ValueError, match=match):
        parse(payload)


def test_missing_token_and_override_are_not_silently_ignored():
    cfg = config()
    del cfg['tokens']['<|en|>']
    with pytest.raises(ValueError, match='tokenizer does not define'):
        parse({'audio': 'a'}, cfg)
    parser = object.__new__(WhisperRequestParser)
    parser._parse_request_item = lambda *args: None
    with pytest.raises(TypeError, match='custom _parse_request_item'):
        parser.native_graph_config()
